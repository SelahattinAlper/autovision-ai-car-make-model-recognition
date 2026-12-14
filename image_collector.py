"""
Araç marka/model eğitim veri seti hazırlayıcı.

Her araç için Google, Bing ve DuckDuckGo'dan görsel adayı toplar, adayları
5 aşamalı bir filtreden geçirir ve temiz görselleri train / val / test
klasörlerine böler:

    1) Başlık/URL filtresi   : yanlış model, istenmeyen kelime, yanlış yıl
    2) Kalite + YOLO11       : çözünürlük, netlik, pozlama, araç tespiti, kare kırpma
    3) CLIP doğrulama        : iç mekan, parça, render vb. olmayan temiz dış görünüm
    4) Kopya temizliği       : dHash + aHash ile kopya görselleri eleme
    5) Aykırı temizliği      : CLIP embedding merkezine uzak görselleri ayırma

Kullanım:
    python image_collector.py --liste araclar.txt --adet 200
    python image_collector.py --araclar "Fiat Egea, Renault Clio" --adet 150
    python image_collector.py --sadece-paketle --marka-model-birlestir
"""

from __future__ import annotations

import argparse
import concurrent.futures
import html
import io
import json
import random
import re
import shutil
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import unquote, urlparse

import numpy as np
import requests
import torch
from ddgs import DDGS
from PIL import Image, ImageOps
from transformers import CLIPModel, CLIPProcessor
from ultralytics import YOLO


# ------------------------ SABİTLER VE EŞİK DEĞERLERİ -------------------------

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

DEFAULT_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,"
        "image/avif,image/webp,image/apng,*/*;q=0.8"
    ),
    "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
    "DNT": "1",
    "Upgrade-Insecure-Requests": "1",
}

DEFAULT_CLIP_MODEL = "openai/clip-vit-large-patch14"

# Yıl verilen araçlar için sorgular: farklı açılar + gerçek ilan fotoğrafları
SEARCH_QUERY_TEMPLATES: List[Tuple[str, str]] = [
    ("Ön / Çapraz", "{arac} exterior front view"),
    ("3/4 Ön", "{arac} front three quarter view"),
    ("Yan Profil", "{arac} side profile exterior"),
    ("Arka / Çapraz", "{arac} rear three quarter back view"),
    ("Türkçe Dış", "{arac} dış görünüm"),
    ("Gerçek Çekim", "{arac} ikinci el ilan"),
]

# Sadece "Marka Model" verildiğinde 2015-2026 arası kasaları dengeli tarayan sorgular
MULTI_YEAR_QUERY_TEMPLATES: List[Tuple[str, str]] = [
    ("2015-2018 Kasa", "{arac} 2016 exterior front view"),
    ("2019-2021 Kasa", "{arac} 2020 exterior three quarter"),
    ("2022-2026 Kasa", "{arac} 2024 exterior front view"),
    ("Yan Profil", "{arac} side profile exterior"),
    ("Arka Görünüm", "{arac} rear back view exterior"),
    ("Türkçe Dış", "{arac} dış görünüm"),
    ("Gerçek İlan", "{arac} ikinci el ilan"),
]

# CLIP zero-shot etiketleri: sadece 0. etiket (temiz dış görünüm) kabul edilir
CLIP_EXTERIOR_LABELS: List[str] = [
    "a sharp, clear full exterior photograph of a real car parked or driving outdoors",
    "car interior dashboard, steering wheel, seats, or inside cabin view",
    "close-up photo of a single car part like a wheel, tire, headlight, logo, grille, engine, or open trunk",
    "a 3D computer render, toy diecast model car, sketch, cartoon drawing, blueprint, or crashed damaged car",
]

CLIP_EXTERIOR_TR: Dict[int, str] = {
    0: "Temiz Dış Görünüm",
    1: "İç Mekan / Kabin",
    2: "Parça Yakın Çekim",
    3: "Render / Oyuncak / Kaza",
}

# Başlıkta geçerse adayı eleyen kelimeler (aranan modelin kendi adı hariç tutulur)
NEGATIVE_KEYWORDS: Set[str] = {
    "interior","dashboard","cockpit","seat","seats","engine","trunk","wheel","rim","rims","logo","emblem","badge",
    "toy","diecast","3d","render","sketch","drawing","blueprint","clipart","vector","steering","speedometer","odometer",
    "console","gearbox","pedal","airbag","mirror","crash","accident","wreck","damaged","brochure","manual","wiring",
    "fuse","ic mekan","torpido","koltuk","direksiyon","motor","jant","oyuncak","cizim","kazali","pert","yedek parca",
}

# Küçük önizleme (thumbnail) sunan adresler: düşük çözünürlüklü oldukları için atlanır
BLOCKED_DOMAINS: Tuple[str, ...] = (
    "encrypted-tbn0.gstatic.com",
    "encrypted-tbn1.gstatic.com",
    "encrypted-tbn2.gstatic.com",
    "encrypted-tbn3.gstatic.com",
    "gstatic.com",
    "google.com",
    "googleusercontent.com",
    "ggpht.com",
    "bing.com/th",
    "tse1.mm.bing.net",
    "tse2.mm.bing.net",
    "tse3.mm.bing.net",
    "tse4.mm.bing.net",
)

# Aşama 2: görüntü kalitesi
MIN_WIDTH = 450
MIN_HEIGHT = 300
MIN_SHARPNESS_VAR = 55.0          # Laplacian varyansı; altı bulanık sayılır
MIN_BRIGHTNESS = 28.0             # Ortalama parlaklık (0-255)
MAX_BRIGHTNESS = 240.0

# Aşama 2: YOLO11 araç tespiti ve kırpma
YOLO_VEHICLE_CLASSES = [2, 5, 7]  # COCO: car, bus, truck
YOLO_CONF_THRESHOLD = 0.55
MIN_VEHICLE_AREA_RATIO = 0.18     # Araç, fotoğrafın en az %18'ini kaplamalı
MAX_SECONDARY_OVERLAP_IOU = 0.35  # Başka bir araçla bu kadar üst üste binerse elenir
CROP_PADDING_RATIO = 0.10         # Kırpmada aracın etrafına bırakılan pay

# Aşama 3 ve 5: CLIP
CLIP_EXTERIOR_MIN_PROB = 0.72     # "Temiz dış görünüm" için en düşük olasılık
OUTLIER_Z_THRESHOLD = 1.75        # Merkezden bu kadar standart sapma uzaktaysa aykırı
OUTLIER_MIN_COSINE = 0.70         # Merkeze kosinüs benzerliği bunun altındaysa aykırı

# Aşama 1: yıl kontrolü
YEAR_TOLERANCE = 2                # Hedef yıldan ±2 yıl kabul edilir

# Aşama 4: kopya temizliği (Hamming mesafesi eşikleri)
DHASH_MAX_HAMMING = 8
AHASH_MAX_HAMMING = 6

# İndirme
REQUEST_TIMEOUT = 12
MAX_IMAGE_BYTES = 15 * 1024 * 1024


# ----- VERİ MODELİ VE YARDIMCI FONKSİYONLAR (METİN, URL, HASH, GÖRÜNTÜ) ------

@dataclass
class CandidateImage:
    """Arama motorundan gelen tek bir görsel adayı."""
    url: str
    title: str
    source: str

def normalize_text(text: str) -> str:
    """Türkçe karakterleri sadeleştirip küçük harfli ASCII metne çevirir ('İkinci El' -> 'ikinci el')."""
    if not text:
        return ""
    tr_map = str.maketrans(
        {
            "İ": "i", "I": "i", "ı": "i",
            "Ş": "s", "ş": "s",
            "Ğ": "g", "ğ": "g",
            "Ü": "u", "ü": "u",
            "Ö": "o", "ö": "o",
            "Ç": "c", "ç": "c",
        }
    )
    mapped = text.translate(tr_map)
    normalized = unicodedata.normalize("NFKD", mapped)
    ascii_only = normalized.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", ascii_only.lower()).strip()


def slugify_vehicle_name(vehicle_name: str) -> str:
    """Araç adından klasör adı üretir ('Fiat Egea' -> 'fiat_egea')."""
    norm = normalize_text(vehicle_name)
    slug = re.sub(r"[^a-z0-9]+", "_", norm).strip("_")
    return slug or "arac"


def strip_year_from_slug(slug: str) -> str:
    """
    Baştaki veya sondaki model yılını atar ('2024_peugeot_2008' -> 'peugeot_2008').
    Peugeot 2008 / 3008 gibi model adlarındaki sayılar yıl sanılıp silinmez.
    """
    parts = slug.split("_")
    if len(parts) > 1 and re.fullmatch(r"(19|20)\d{2}", parts[0]):
        parts = parts[1:]
    elif len(parts) > 1 and re.fullmatch(r"(19|20)\d{2}", parts[-1]) and parts[-2] != "peugeot":
        parts = parts[:-1]
    return "_".join(parts) or slug


def parse_vehicle_identity(vehicle_name: str) -> Tuple[List[str], Optional[int]]:
    """Araç adını model kelimeleri ve yıla ayırır ('2016 Fiat Doblo' -> (['fiat', 'doblo'], 2016))."""
    norm = normalize_text(vehicle_name)
    raw_tokens = re.findall(r"[a-z0-9]+", norm)
    target_year: Optional[int] = None
    model_tokens: List[str] = []

    for tok in raw_tokens:
        if target_year is None and re.fullmatch(r"(19|20)\d{2}", tok):
            target_year = int(tok)
        elif len(tok) >= 2:
            model_tokens.append(tok)

    return model_tokens or raw_tokens, target_year


def normalize_url_for_dedup(url: str) -> str:
    """Aynı görselin farklı yazılmış adreslerini eşleştirmek için URL'yi sadeleştirir."""
    parsed = urlparse(url.strip())
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/")
    query = parsed.query
    return f"{scheme}://{netloc}{path}?{query}" if query else f"{scheme}://{netloc}{path}"


def is_valid_image_url(url: str) -> bool:
    """Engelli alan adlarını, data: adreslerini ve svg/gif/ico dosyalarını reddeder."""
    if not url or not url.startswith(("http://", "https://")):
        return False
    lower = url.lower()
    if any(blocked in lower for blocked in BLOCKED_DOMAINS):
        return False
    if lower.startswith("data:") or any(ext in lower for ext in (".svg", ".gif", ".ico")):
        return False
    return True


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Fark hash'i (dHash): komşu piksellerin parlaklık farkından 64 bitlik parmak izi."""
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bit)
    return value


def compute_ahash(image: Image.Image, hash_size: int = 8) -> int:
    """Ortalama hash'i (aHash): her pikselin ortalamadan parlak olup olmadığına bakar."""
    gray = image.convert("L").resize((hash_size, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float32)
    avg = float(pixels.mean())
    value = 0
    for bit in (pixels > avg).flatten():
        value = (value << 1) | int(bit)
    return value


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """İki hash arasındaki farklı bit sayısı; küçükse görseller birbirine benzer."""
    return (hash_a ^ hash_b).bit_count()


def compute_sharpness_and_brightness(image: Image.Image) -> Tuple[float, float]:
    """Netlik (Laplacian varyansı) ve ortalama parlaklığı döndürür."""
    gray = image.convert("L").resize((320, 240), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32)
    brightness = float(arr.mean())
    lap = (
        arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
        - 4.0 * arr[1:-1, 1:-1]
    )
    sharpness_var = float(lap.var())
    return sharpness_var, brightness


def compute_box_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    """İki kutunun kesişim / birleşim oranı (IoU)."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def context_aware_square_crop(
    image: Image.Image,
    box_xyxy: Tuple[float, float, float, float],
    target_size: int = 384,
    padding_ratio: float = CROP_PADDING_RATIO,
) -> Image.Image:
    """
    Aracı bozmadan (en/boy oranını koruyarak) kare kırpar.
    Kutu merkezli kare bölge, fotoğrafın kendi arka plan pikselleriyle doldurulur.
    Sadece fotoğraf sınırını aşan kısım nötr gri (114, 114, 114) ile doldurulur,
    sonra görsel LANCZOS ile `target_size` x `target_size` boyutuna getirilir.
    """
    img_w, img_h = image.size
    x1, y1, x2, y2 = box_xyxy
    box_w = max(1.0, x2 - x1)
    box_h = max(1.0, y2 - y1)

    side = max(box_w, box_h) * (1.0 + 2.0 * padding_ratio)
    side_int = max(16, int(round(side)))
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    sq_x1 = int(round(cx - side_int / 2.0))
    sq_y1 = int(round(cy - side_int / 2.0))
    sq_x2 = sq_x1 + side_int
    sq_y2 = sq_y1 + side_int

    canvas = Image.new("RGB", (side_int, side_int), (114, 114, 114))

    src_x1 = max(0, sq_x1)
    src_y1 = max(0, sq_y1)
    src_x2 = min(img_w, sq_x2)
    src_y2 = min(img_h, sq_y2)

    if src_x2 > src_x1 and src_y2 > src_y1:
        region = image.crop((src_x1, src_y1, src_x2, src_y2))
        dst_x = src_x1 - sq_x1
        dst_y = src_y1 - sq_y1
        canvas.paste(region, (dst_x, dst_y))

    return canvas.resize((target_size, target_size), Image.Resampling.LANCZOS)


# ------------ 1. ÇOKLU ARAMA MOTORU (GOOGLE + BING + DUCKDUCKGO) -------------

class MultiEngineImageSearcher:
    """Aynı sorguyu üç arama motorunda paralel çalıştırıp sonuçları birleştirir."""
    def __init__(self, timeout: int = REQUEST_TIMEOUT) -> None:
        self.timeout = timeout

    @staticmethod
    def _decode_google_string(raw: str) -> str:
        """Google sayfasındaki kaçış karakterli (\\u003d vb.) metni normal metne çevirir."""
        decoded = (
            raw.replace("\\u003d", "=")
            .replace("\\u0026", "&")
            .replace("\\u002f", "/")
            .replace("\\/", "/")
            .replace('\\"', '"')
        )
        return html.unescape(decoded)

    def search_google(self, query: str, max_results: int = 60) -> List[CandidateImage]:
        """Google Görseller sayfasını indirip görsel adreslerini ve başlıklarını regex ile çıkarır."""
        results: List[CandidateImage] = []
        seen: Set[str] = set()
        session = requests.Session()
        session.headers.update(DEFAULT_HEADERS)
        session.headers["Referer"] = "https://www.google.com/"
        session.cookies.set("CONSENT", "YES+cb.20240101-01-p0.en+FX+999", domain=".google.com")

        try:
            pages_to_fetch = 2 if max_results > 40 else 1
            for page in range(pages_to_fetch):
                if len(results) >= max_results:
                    break

                params = {"q": query, "tbm": "isch", "hl": "en", "ijn": str(page)}
                if page > 0:
                    params["asearch"] = "ichunk"

                resp = session.get("https://www.google.com/search", params=params, timeout=self.timeout)
                if resp.status_code in (202, 429, 403):
                    print(f"  [Google] [!] Hız sınırı (HTTP {resp.status_code}), diğer motorlarla devam.")
                    break
                resp.raise_for_status()
                body = resp.text

                entry_pattern = re.compile(
                    r'\["(https?://[^"\\]+(?:\\u00[0-9a-fA-F]{2}[^"\\]*)*)",\s*(\d{3,4}),\s*(\d{3,4})\]'
                )
                title_pattern = re.compile(r'"([A-Za-z0-9ğüşöçıİĞÜŞÖÇ\s\-/|.,]{12,160})"')

                for match in entry_pattern.finditer(body):
                    raw_url = self._decode_google_string(match.group(1))
                    img_h, img_w = int(match.group(2)), int(match.group(3))
                    if img_w < MIN_WIDTH or img_h < MIN_HEIGHT or not is_valid_image_url(raw_url):
                        continue
                    norm_url = normalize_url_for_dedup(raw_url)
                    if norm_url in seen:
                        continue

                    window = body[match.end() : match.end() + 700]
                    title = ""
                    for t_match in title_pattern.finditer(window):
                        cand_title = self._decode_google_string(t_match.group(1)).strip()
                        if (
                            not cand_title.startswith("http")
                            and "gstatic" not in cand_title.lower()
                            and "encrypted-tbn" not in cand_title.lower()
                        ):
                            title = cand_title
                            break

                    seen.add(norm_url)
                    results.append(CandidateImage(url=raw_url, title=title, source="Google"))
                    if len(results) >= max_results:
                        break

                # Yeterli sonuç çıkmadıysa eski sayfa biçimini ("ou"/"pt" alanları) dene
                if len(results) < max_results // 2:
                    fallback_pattern = re.compile(
                        r'"ou"\s*:\s*"(https?://[^"]+)"(?:.*?"pt"\s*:\s*"([^"]*)")?'
                    )
                    for match in fallback_pattern.finditer(body):
                        raw_url = self._decode_google_string(match.group(1))
                        raw_title = self._decode_google_string(match.group(2) or "")
                        if not is_valid_image_url(raw_url):
                            continue
                        norm_url = normalize_url_for_dedup(raw_url)
                        if norm_url in seen:
                            continue
                        seen.add(norm_url)
                        results.append(CandidateImage(url=raw_url, title=raw_title, source="Google"))
                        if len(results) >= max_results:
                            break

                time.sleep(0.35)
        except Exception as exc:
            print(f"  [Google] [!] Arama hatası ({type(exc).__name__}), devam ediliyor.")
        finally:
            session.close()
        return results

    def search_duckduckgo(self, query: str, max_results: int = 60) -> List[CandidateImage]:
        """DuckDuckGo görsel aramasını ddgs kütüphanesiyle yapar."""
        results: List[CandidateImage] = []
        seen: Set[str] = set()
        try:
            with DDGS() as ddgs:
                items = ddgs.images(
                    query=query,
                    region="wt-wt",
                    safesearch="off",
                    type_image="photo",
                    max_results=max_results,
                )
                for item in items or []:
                    url = str(item.get("image") or "").strip()
                    title = str(item.get("title") or "").strip()
                    if not is_valid_image_url(url):
                        continue
                    norm_url = normalize_url_for_dedup(url)
                    if norm_url in seen:
                        continue
                    seen.add(norm_url)
                    results.append(CandidateImage(url=url, title=title, source="DuckDuckGo"))
                    if len(results) >= max_results:
                        break
        except Exception as exc:
            print(f"  [DuckDuckGo] [!] Arama hatası ({type(exc).__name__}), devam ediliyor.")
        return results

    def search_bing(self, query: str, max_results: int = 60) -> List[CandidateImage]:
        """Bing görsel aramasının sayfalı (async) sonuçlarından görsel adreslerini çıkarır."""
        results: List[CandidateImage] = []
        seen: Set[str] = set()
        session = requests.Session()
        session.headers.update(DEFAULT_HEADERS)

        try:
            # Önce ana sayfa: Bing'in çerezlerini almak için
            home_resp = session.get("https://www.bing.com/", timeout=self.timeout)
            if home_resp.status_code in (202, 429):
                print(f"  [Bing] [!] Ana sayfa hız sınırı (HTTP {home_resp.status_code}), devam.")
                return results

            session.headers["Referer"] = "https://www.bing.com/images/search"
            page_size = 35
            first = 1
            max_pages = max(1, (max_results + page_size - 1) // page_size)

            m_attr_pattern = re.compile(r'\bm="(\{[^"]*murl[^"]*\})"')
            murl_pattern = re.compile(r'"murl"\s*:\s*"([^"]+)"')
            title_pattern = re.compile(r'"t"\s*:\s*"([^"]*)"')

            for _ in range(max_pages):
                if len(results) >= max_results:
                    break
                params = {
                    "q": query,
                    "first": str(first),
                    "count": str(page_size),
                    "mmasync": "1",
                    "qft": "+filterui:photo-photo",
                }
                resp = session.get("https://www.bing.com/images/async", params=params, timeout=self.timeout)
                if resp.status_code in (202, 429, 403):
                    print(f"  [Bing] [!] Hız sınırı (HTTP {resp.status_code}), devam.")
                    break
                resp.raise_for_status()

                raw_html = resp.text
                found_on_page = 0

                for m_match in m_attr_pattern.finditer(raw_html):
                    json_blob = html.unescape(m_match.group(1))
                    murl_m = murl_pattern.search(json_blob)
                    if not murl_m:
                        continue
                    url = murl_m.group(1).replace("\\/", "/")
                    title_m = title_pattern.search(json_blob)
                    title = title_m.group(1) if title_m else ""
                    if not is_valid_image_url(url):
                        continue
                    norm_url = normalize_url_for_dedup(url)
                    if norm_url in seen:
                        continue
                    seen.add(norm_url)
                    results.append(CandidateImage(url=url, title=title, source="Bing"))
                    found_on_page += 1
                    if len(results) >= max_results:
                        break

                # Sayfa biçimi farklıysa daha gevşek bir regex ile tekrar dene
                if found_on_page == 0:
                    unescaped = html.unescape(raw_html)
                    direct_pattern = re.compile(r'"murl"\s*:\s*"([^"]+)".*?"t"\s*:\s*"([^"]*)"', re.DOTALL)
                    for match in direct_pattern.finditer(unescaped):
                        url = match.group(1).replace("\\/", "/")
                        title = match.group(2)
                        if not is_valid_image_url(url):
                            continue
                        norm_url = normalize_url_for_dedup(url)
                        if norm_url in seen:
                            continue
                        seen.add(norm_url)
                        results.append(CandidateImage(url=url, title=title, source="Bing"))
                        found_on_page += 1
                        if len(results) >= max_results:
                            break

                if found_on_page == 0:
                    break
                first += page_size
                time.sleep(0.3)
        except Exception as exc:
            print(f"  [Bing] [!] Arama hatası ({type(exc).__name__}), devam ediliyor.")
        finally:
            session.close()
        return results

    def gather_candidates(
        self, query: str, per_engine_limit: int = 60
    ) -> Tuple[List[CandidateImage], Dict[str, int]]:
        """
        Üç motoru paralel çalıştırır, sonuçları sırayla karıştırıp kopyaları atar.
        Sonuçlar Google, Bing, DuckDuckGo sırasıyla birer birer alınır; böylece
        aday listesi tek bir motorun sonuçlarına baskın kalmaz.
        """
        engine_results: Dict[str, List[CandidateImage]] = {"Google": [], "Bing": [], "DuckDuckGo": []}

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            futures = {
                executor.submit(self.search_google, query, per_engine_limit): "Google",
                executor.submit(self.search_bing, query, per_engine_limit): "Bing",
                executor.submit(self.search_duckduckgo, query, per_engine_limit): "DuckDuckGo",
            }
            for future in concurrent.futures.as_completed(futures):
                name = futures[future]
                try:
                    engine_results[name] = future.result()
                except Exception:
                    engine_results[name] = []

        counts = {k: len(v) for k, v in engine_results.items()}
        merged: List[CandidateImage] = []
        seen_urls: Set[str] = set()
        max_len = max((len(v) for v in engine_results.values()), default=0)

        for idx in range(max_len):
            for name in ("Google", "Bing", "DuckDuckGo"):
                items = engine_results[name]
                if idx >= len(items):
                    continue
                cand = items[idx]
                norm_url = normalize_url_for_dedup(cand.url)
                if norm_url in seen_urls:
                    continue
                seen_urls.add(norm_url)
                merged.append(cand)

        return merged, counts


# --- 2. 5 AŞAMALI FİLTRE HATTI (META, KALİTE + YOLO, CLIP, KOPYA, AYKIRI) ----

class TrainingDatasetPipeline:
    """Bir görsel adayını sırayla 5 aşamadan geçiren filtre hattı."""
    @staticmethod
    def _extract_feature_tensor(output: object) -> torch.Tensor:
        """transformers sürümüne göre farklı dönen CLIP çıktısından embedding tensörünü alır."""
        if isinstance(output, torch.Tensor):
            return output
        for attr in ("text_embeds", "image_embeds", "pooler_output"):
            val = getattr(output, attr, None)
            if isinstance(val, torch.Tensor):
                return val
        return output[0]  # type: ignore[index]

    def __init__(self, clip_model_name: str = DEFAULT_CLIP_MODEL, img_size: int = 384) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.img_size = img_size
        print(f"[Sistem] Hesaplama cihazı: {self.device.upper()} | Hedef Eğitim Boyutu: {img_size}x{img_size}")

        print("[Sistem] YOLOv11 (yolo11n.pt) yükleniyor...")
        self.yolo = YOLO("yolo11n.pt")

        print(f"[Sistem] CLIP ({clip_model_name}) yükleniyor...")
        self.clip_processor = CLIPProcessor.from_pretrained(clip_model_name)
        self.clip_model = CLIPModel.from_pretrained(clip_model_name).to(self.device)
        self.clip_model.eval()

        # Etiket metinlerinin embedding'leri bir kez hesaplanır, her görselde tekrar kullanılır
        with torch.no_grad():
            text_inputs = self.clip_processor(
                text=CLIP_EXTERIOR_LABELS, return_tensors="pt", padding=True
            ).to(self.device)
            text_feats = self._extract_feature_tensor(self.clip_model.get_text_features(**text_inputs))
            self.exterior_text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
            self.logit_scale = self.clip_model.logit_scale.exp().item()

        self.download_session = requests.Session()
        self.download_session.headers.update(
            {"User-Agent": USER_AGENT, "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8"}
        )

    @staticmethod
    def stage1_metadata_filter(
        candidate: CandidateImage,
        model_tokens: Sequence[str],
        target_year: Optional[int],
        year_min: int = 2015,
        year_max: int = 2026,
    ) -> Tuple[bool, str]:
        """Aşama 1: indirmeden önce başlık ve URL'ye bakarak yanlış adayları eler."""
        norm_title = normalize_text(candidate.title)
        norm_url = normalize_text(unquote(candidate.url))
        combined = f"{norm_title} {norm_url}".strip()

        token_set = set(model_tokens)
        # Model adının kendisi yasaklı kelime sayılmasın (örn. "motor" geçen bir model)
        active_negatives = {kw for kw in NEGATIVE_KEYWORDS if kw not in token_set}
        # Kasa tipi karışmasın: hatchback isteniyorsa sedan, Corolla isteniyorsa Corolla Cross elenir
        if "hatchback" in token_set:
            active_negatives.add("sedan")
        if "corolla" in token_set and "cross" not in token_set:
            active_negatives.add("cross")

        for neg in active_negatives:
            if re.search(rf"\b{re.escape(neg)}\b", norm_title):
                return False, f"Başlıkta istenmeyen kelime ('{neg}')"

        # Marka ve model adı başlıkta veya URL'de mutlaka geçmeli (kasa tipi kelimeleri hariç)
        required_tokens = [t for t in model_tokens if t not in {"hatchback", "sedan", "suv"}]
        missing = [tok for tok in (required_tokens or model_tokens) if tok not in combined]
        if missing:
            return False, f"Eksik marka/model kimliği ({', '.join(missing)})"

        if norm_title:
            found_years = [int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", norm_title)]
            if target_year is not None:
                if found_years and not any(abs(y - target_year) <= YEAR_TOLERANCE for y in found_years):
                    return False, f"Farklı model yılı (başlık: {found_years}, hedef: {target_year})"
            else:
                # Yıl verilmemişse (Marka + Model modu) year_min..year_max dışındaki eski kasaları ele
                if found_years and not any(year_min <= y <= year_max for y in found_years):
                    return False, f"Hedef yıl aralığı ({year_min}-{year_max}) dışında ({found_years})"

        return True, ""

    def download_to_memory(self, url: str) -> Tuple[Optional[Image.Image], str]:
        """Görseli diske yazmadan belleğe indirir; 15 MB'tan büyük veya görsel olmayan dosyaları reddeder."""
        try:
            resp = self.download_session.get(url, timeout=REQUEST_TIMEOUT, stream=True)
            if resp.status_code != 200:
                return None, f"HTTP {resp.status_code}"
            content_type = resp.headers.get("Content-Type", "").lower()
            if content_type and not ("image" in content_type or "octet-stream" in content_type):
                return None, f"Görsel değil ({content_type})"

            buf = io.BytesIO()
            total_read = 0
            for chunk in resp.iter_content(chunk_size=16384):
                if not chunk:
                    continue
                total_read += len(chunk)
                if total_read > MAX_IMAGE_BYTES:
                    return None, "Dosya çok büyük (>15MB)"
                buf.write(chunk)

            buf.seek(0)
            with Image.open(buf) as img:
                img.load()
                img = ImageOps.exif_transpose(img)
                return img.convert("RGB"), ""
        except Exception as exc:
            return None, f"İndirme/açma hatası ({type(exc).__name__})"

    def stage2_quality_and_yolo(
        self, image: Image.Image
    ) -> Tuple[Optional[Image.Image], float, str]:
        """
        Aşama 2: çözünürlük, netlik, pozlama ve YOLO11 kontrolü, ardından kare kırpma.
        Fotoğraftaki en büyük araç seçilir. Araç çok küçükse veya başka bir araç
        tarafından kapatılıyorsa görsel elenir.
        """
        width, height = image.size
        if width < MIN_WIDTH or height < MIN_HEIGHT:
            return None, 0.0, f"Düşük çözünürlük ({width}x{height})"

        sharpness, brightness = compute_sharpness_and_brightness(image)
        if sharpness < MIN_SHARPNESS_VAR:
            return None, 0.0, f"Bulanık görsel (netlik={sharpness:.1f} < {MIN_SHARPNESS_VAR})"
        if brightness < MIN_BRIGHTNESS or brightness > MAX_BRIGHTNESS:
            return None, 0.0, f"Kötü pozlama/ışık (parlaklık={brightness:.1f})"

        results = self.yolo.predict(
            source=image,
            classes=YOLO_VEHICLE_CLASSES,
            conf=YOLO_CONF_THRESHOLD,
            device=self.device,
            verbose=False,
        )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return None, 0.0, "YOLOv11 araç tespit edemedi"

        boxes_xyxy = [tuple(map(float, b)) for b in results[0].boxes.xyxy.detach().cpu().numpy()]
        total_area = float(width * height)

        # Birden fazla araç varsa alanı en büyük olanı ana araç kabul et
        boxes_sorted = sorted(
            boxes_xyxy,
            key=lambda b: max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]),
            reverse=True,
        )
        best_box = boxes_sorted[0]
        best_area = max(0.0, best_box[2] - best_box[0]) * max(0.0, best_box[3] - best_box[1])
        area_ratio = best_area / total_area

        if area_ratio < MIN_VEHICLE_AREA_RATIO:
            return None, area_ratio, (
                f"Araç kadrajda çok küçük (%{area_ratio * 100:.1f} < %{MIN_VEHICLE_AREA_RATIO * 100:.0f})"
            )

        # Başka bir araç ana aracın üstüne biniyorsa (kısmi kapanma) ele
        for other_box in boxes_sorted[1:]:
            if compute_box_iou(best_box, other_box) > MAX_SECONDARY_OVERLAP_IOU:
                return None, area_ratio, "Ana araç başka bir araç tarafından kapatılıyor (üst üste binme)"

        square_ready = context_aware_square_crop(
            image=image,
            box_xyxy=best_box,
            target_size=self.img_size,
            padding_ratio=CROP_PADDING_RATIO,
        )
        return square_ready, area_ratio, ""

    def stage3_clip_verify_and_embed(
        self, square_image: Image.Image
    ) -> Tuple[bool, float, Optional[np.ndarray], str]:
        """
        Aşama 3: CLIP ile temiz dış görünüm olup olmadığını kontrol eder.
        Kabul edilen görselin embedding'i de döndürülür; Aşama 5'te kullanılır.
        """
        inputs = self.clip_processor(images=square_image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            img_feats = self._extract_feature_tensor(self.clip_model.get_image_features(**inputs))
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
            logits = self.logit_scale * (img_feats @ self.exterior_text_feats.T)
            probs = logits.softmax(dim=-1)[0].detach().cpu().tolist()

        best_idx = int(np.argmax(probs))
        best_prob = float(probs[best_idx])

        if best_idx != 0:
            return False, best_prob, None, f"CLIP '{CLIP_EXTERIOR_TR[best_idx]}' tespit etti (%{best_prob * 100:.0f})"
        if best_prob < CLIP_EXTERIOR_MIN_PROB:
            return False, best_prob, None, (
                f"Dış görünüm güveni düşük (%{best_prob * 100:.0f} < %{CLIP_EXTERIOR_MIN_PROB * 100:.0f})"
            )

        emb = img_feats[0].detach().cpu().numpy().astype(np.float32)
        return True, best_prob, emb, ""

    @staticmethod
    def stage4_is_duplicate(
        image: Image.Image, existing_hashes: List[Tuple[int, int]]
    ) -> Tuple[bool, Tuple[int, int], str]:
        """Aşama 4: dHash veya aHash'i daha önce kaydedilen bir görsele çok yakınsa kopya sayar."""
        d_hash = compute_dhash(image)
        a_hash = compute_ahash(image)
        for prev_d, prev_a in existing_hashes:
            d_dist = hamming_distance(d_hash, prev_d)
            a_dist = hamming_distance(a_hash, prev_a)
            if d_dist <= DHASH_MAX_HAMMING or a_dist <= AHASH_MAX_HAMMING:
                return True, (d_hash, a_hash), f"Tekrar eden görsel (dHash={d_dist}, aHash={a_dist})"
        return False, (d_hash, a_hash), ""

    @staticmethod
    def stage5_filter_class_outliers(
        items: List[Tuple[Path, np.ndarray]],
        outlier_dir: Path,
        multi_year: bool = False,
    ) -> Tuple[List[Path], List[Path]]:
        """
        Aşama 5: sınıfın CLIP embedding merkezine uzak görselleri aykırı klasörüne taşır.
        Eşik dinamik: ortalama benzerlik - z * standart sapma (ve sabit bir alt sınır).
        Çok yıllı (Marka + Model) sınıflarda kasa farkları olacağı için eşik daha gevşektir.
        """
        if len(items) < 8:
            return [p for p, _ in items], []  # Az örnekle merkez güvenilir değil

        embs = np.stack([emb for _, emb in items], axis=0)
        centroid = embs.mean(axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm > 1e-6:
            centroid = centroid / norm

        sims = embs @ centroid
        mean_sim = float(sims.mean())
        std_sim = float(sims.std())
        z_thr = 2.05 if multi_year else OUTLIER_Z_THRESHOLD
        min_cos = 0.65 if multi_year else OUTLIER_MIN_COSINE
        dynamic_thresh = max(min_cos, mean_sim - z_thr * std_sim)

        kept: List[Path] = []
        removed: List[Path] = []

        for (path, _), sim in zip(items, sims):
            if float(sim) < dynamic_thresh:
                outlier_dir.mkdir(parents=True, exist_ok=True)
                dest = outlier_dir / path.name
                shutil.move(str(path), str(dest))
                removed.append(dest)
            else:
                kept.append(path)

        return kept, removed


# ------------------ 3. VERİ SETİ OLUŞTURUCU VE PAKETLEYİCİ -------------------

class CarTrainingDatasetBuilder:
    """Araç listesini sınıf sınıf toplar, filtreler ve train / val / test olarak paketler."""
    def __init__(
        self,
        output_root: str = "egitim_seti",
        clip_model_name: str = DEFAULT_CLIP_MODEL,
        img_size: int = 384,
        save_raw: bool = False,
        seed: int = 42,
        year_min: int = 2015,
        year_max: int = 2026,
    ) -> None:
        self.output_root = Path(output_root)
        self.staging_root = self.output_root / "havuz"
        self.outlier_root = self.output_root / "elenenler"
        self.raw_root = self.output_root / "_ham_orijinaller"
        self.save_raw = save_raw
        self.seed = seed
        self.year_min = year_min
        self.year_max = year_max

        self.searcher = MultiEngineImageSearcher()
        self.pipeline = TrainingDatasetPipeline(
            clip_model_name=clip_model_name, img_size=img_size
        )

    def collect_class(self, vehicle_name: str, target_count: int) -> Tuple[str, List[Path], int]:
        """
        Tek bir araç sınıfı için sorguları çalıştırır ve adayları Aşama 1-5'ten geçirir.
        Dönüş: (klasör adı, kabul edilen dosyalar, elenen aykırı sayısı)
        """
        slug = slugify_vehicle_name(vehicle_name)
        model_tokens, target_year = parse_vehicle_identity(vehicle_name)

        class_stage_dir = self.staging_root / slug
        class_stage_dir.mkdir(parents=True, exist_ok=True)
        if self.save_raw:
            (self.raw_root / slug).mkdir(parents=True, exist_ok=True)

        # Aşama 5'te elenecekleri telafi etmek için hedeften %15 fazla topla
        buffered_target = int(np.ceil(target_count * 1.15))
        existing_hashes: List[Tuple[int, int]] = []
        collected_items: List[Tuple[Path, np.ndarray]] = []
        global_seen_urls: Set[str] = set()

        print("\n" + "=" * 80)
        print(f"ARAÇ: {vehicle_name} | HEDEF TEMİZ ADET: {target_count} (Aykırı tamponlu: {buffered_target})")
        print("=" * 80)

        # Yıl verildiyse açı odaklı sorgular, verilmediyse yıl aralığına yayılan sorgular
        templates = SEARCH_QUERY_TEMPLATES if target_year is not None else MULTI_YEAR_QUERY_TEMPLATES
        num_queries = len(templates)
        per_engine_limit = max(55, (buffered_target // 2) + 35)
        next_idx = 1

        for q_idx, (tag, template) in enumerate(templates, start=1):
            if len(collected_items) >= buffered_target:
                break

            # Kalan hedefi kalan sorgulara paylaştır; tek bir sorgu (tek bir açı) baskın olmasın
            remaining = buffered_target - len(collected_items)
            remaining_queries = num_queries - q_idx + 1
            soft_quota = (
                remaining
                if remaining_queries == 1
                else max(12, int(np.ceil(remaining / remaining_queries)) + 6)
            )
            saved_in_query = 0

            query = template.format(arac=vehicle_name)
            print(f"\n[Sorgu {q_idx}/{num_queries} - {tag}] '{query}' taranıyor...")
            candidates, counts = self.searcher.gather_candidates(query, per_engine_limit)
            print(
                f"[Havuz] Google: {counts['Google']} | Bing: {counts['Bing']} | "
                f"DuckDuckGo: {counts['DuckDuckGo']} | Toplam Aday: {len(candidates)}"
            )

            for cand in candidates:
                if len(collected_items) >= buffered_target or saved_in_query >= soft_quota:
                    break

                norm_url = normalize_url_for_dedup(cand.url)
                if norm_url in global_seen_urls:
                    continue
                global_seen_urls.add(norm_url)

                ok_meta, reason_meta = self.pipeline.stage1_metadata_filter(
                    cand, model_tokens, target_year, self.year_min, self.year_max
                )
                if not ok_meta:
                    print(f"  [{cand.source}] [-] Elendi (Aşama 1): {reason_meta}")
                    continue

                image, dl_err = self.pipeline.download_to_memory(cand.url)
                if image is None:
                    print(f"  [{cand.source}] [-] Elendi (İndirme): {dl_err}")
                    continue

                square_crop, area_ratio, yolo_err = self.pipeline.stage2_quality_and_yolo(image)
                if square_crop is None:
                    print(f"  [{cand.source}] [-] Elendi (Aşama 2): {yolo_err}")
                    continue

                ok_ext, ext_prob, emb, clip_err = self.pipeline.stage3_clip_verify_and_embed(
                    square_crop
                )
                if not ok_ext or emb is None:
                    print(f"  [{cand.source}] [-] Elendi (Aşama 3): {clip_err}")
                    continue

                is_dup, new_hashes, dup_reason = self.pipeline.stage4_is_duplicate(
                    square_crop, existing_hashes
                )
                if is_dup:
                    print(f"  [{cand.source}] [-] Elendi (Aşama 4): {dup_reason}")
                    continue

                filename = f"{slug}_{next_idx:04d}.jpg"
                out_path = class_stage_dir / filename
                square_crop.save(out_path, format="JPEG", quality=95, optimize=True)

                if self.save_raw:
                    image.save(self.raw_root / slug / filename, format="JPEG", quality=92)

                existing_hashes.append(new_hashes)
                collected_items.append((out_path, emb))
                saved_in_query += 1
                next_idx += 1

                print(
                    f"  [{cand.source}] [+] Aday Kabul ({len(collected_items)}/{buffered_target}): "
                    f"{filename} | YOLO %{area_ratio * 100:.1f} | Dış %{ext_prob * 100:.0f}"
                )

        # Aşama 5: CLIP embedding merkezine göre aykırı / yanlış model temizliği
        kept_paths, removed_outliers = self.pipeline.stage5_filter_class_outliers(
            collected_items, self.outlier_root / slug, multi_year=(target_year is None)
        )
        # Tampon yüzünden hedeften fazla kaldıysa fazlasını at
        if len(kept_paths) > target_count:
            kept_paths = kept_paths[:target_count]

        print(
            f"\n[Aşama 5 - Aykırı Temizliği] {vehicle_name}: "
            f"{len(removed_outliers)} aykırı/şüpheli görsel 'elenenler/{slug}' içine ayrıldı. "
            f"Net temiz görsel: {len(kept_paths)}/{target_count}"
        )
        return slug, kept_paths, len(removed_outliers)

    def build_splits_and_report(
        self,
        class_files: Dict[str, List[Path]],
        outlier_counts: Dict[str, int],
        val_ratio: float = 0.15,
        test_ratio: float = 0.10,
        merge_brand_model: bool = False,
    ) -> None:
        """
        Temiz görselleri sınıf bazında karıştırıp train / val / test klasörlerine böler.
        `merge_brand_model` açıksa farklı yıllardaki aynı model tek sınıfta birleştirilir.
        Sonunda `siniflar.json` (sınıf haritası) ve `ozet_rapor.json` (sayılar) yazılır.
        """
        if merge_brand_model:
            merged_files: Dict[str, List[Path]] = {}
            merged_outliers: Dict[str, int] = {}
            for slug, paths in class_files.items():
                base_slug = strip_year_from_slug(slug)
                merged_files.setdefault(base_slug, []).extend(paths)
                merged_outliers[base_slug] = merged_outliers.get(base_slug, 0) + outlier_counts.get(slug, 0)

            # Farklı yıllardan gelen aynı fotoğraflar dHash ile ayıklanır
            deduped_files: Dict[str, List[Path]] = {}
            for base_slug, paths in merged_files.items():
                seen_hashes: List[int] = []
                unique_paths: List[Path] = []
                for img_path in paths:
                    if not img_path.is_file():
                        continue
                    try:
                        with Image.open(img_path) as im:
                            dh = compute_dhash(im.convert("RGB"))
                        if any(hamming_distance(dh, prev) <= DHASH_MAX_HAMMING for prev in seen_hashes):
                            continue
                        seen_hashes.append(dh)
                        unique_paths.append(img_path)
                    except Exception:
                        continue
                deduped_files[base_slug] = unique_paths
            class_files = deduped_files
            outlier_counts = merged_outliers

        rng = random.Random(self.seed)  # Sabit seed: bölme her çalıştırmada aynı çıkar
        report: Dict[str, object] = {
            "toplam_sinif": len(class_files),
            "goruntu_boyutu": f"{self.pipeline.img_size}x{self.pipeline.img_size}",
            "bolme_oranlari": {
                "train": round(1.0 - val_ratio - test_ratio, 2),
                "val": val_ratio,
                "test": test_ratio,
            },
            "siniflar": {},
        }

        for split in ("train", "val", "test"):
            split_dir = self.output_root / split
            if split_dir.exists():
                shutil.rmtree(split_dir)
            split_dir.mkdir(parents=True, exist_ok=True)

        class_names_sorted = sorted(class_files.keys())
        for slug in class_names_sorted:
            files = [f for f in class_files[slug] if f.is_file()]
            if not files:
                continue
            rng.shuffle(files)

            # Çok az görseli olan sınıflarda test / val ayrılmaz
            n = len(files)
            n_test = max(1, int(round(n * test_ratio))) if n >= 10 else 0
            n_val = max(1, int(round(n * val_ratio))) if n >= 5 else 0
            n_train = max(0, n - n_val - n_test)

            splits_map = {
                "train": files[:n_train],
                "val": files[n_train : n_train + n_val],
                "test": files[n_train + n_val :],
            }

            for split_name, split_files in splits_map.items():
                dest_dir = self.output_root / split_name / slug
                dest_dir.mkdir(parents=True, exist_ok=True)
                for idx, src in enumerate(split_files, start=1):
                    dst = dest_dir / f"{slug}_{split_name}_{idx:04d}.jpg"
                    shutil.copy2(str(src), str(dst))

            report["siniflar"][slug] = {  # type: ignore[index]
                "toplam_temiz": n,
                "train": len(splits_map["train"]),
                "val": len(splits_map["val"]),
                "test": len(splits_map["test"]),
                "elenen_aykiri": outlier_counts.get(slug, 0),
            }

        # Sınıf haritası (indeks -> sınıf adı) ve özet raporu kaydet
        class_map = {idx: name for idx, name in enumerate(class_names_sorted)}
        (self.output_root / "siniflar.json").write_text(
            json.dumps(class_map, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (self.output_root / "ozet_rapor.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )


# ------------------- 4. KOMUT SATIRI VE ANA GİRİŞ NOKTASI --------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Araç marka/model eğitim veri seti hazırlayıcı: arama, filtreleme, kırpma ve bölme"
    )
    parser.add_argument(
        "--liste",
        type=str,
        default=None,
        help="Her satırda bir araç adı bulunan .txt dosyası ('#' ile başlayan satırlar atlanır)",
    )
    parser.add_argument(
        "--araclar",
        type=str,
        default=None,
        help='Virgülle ayrılmış araç listesi (örn: "2016 Fiat Doblo, 2015 Hyundai i20")',
    )
    parser.add_argument(
        "--adet",
        type=int,
        default=None,
        help="Her araç modeli için hedef temiz fotoğraf sayısı (önerilen: 120-200)",
    )
    parser.add_argument(
        "--boyut",
        type=int,
        default=384,
        help="Eğitim için kare görsel boyutu (varsayılan: 384 -> 384x384)",
    )
    parser.add_argument(
        "--cikti",
        type=str,
        default="egitim_seti",
        help="Kök çıktı klasörü (varsayılan: egitim_seti)",
    )
    parser.add_argument(
        "--clip-model",
        type=str,
        default=DEFAULT_CLIP_MODEL,
        help=f"CLIP modeli (varsayılan: {DEFAULT_CLIP_MODEL}; hızlı/hafif için: openai/clip-vit-base-patch32)",
    )
    parser.add_argument(
        "--ham-sakla",
        action="store_true",
        help="Kırpılmamış ham orijinal fotoğrafları da `_ham_orijinaller` klasöründe yedekler",
    )
    parser.add_argument(
        "--sadece-paketle",
        action="store_true",
        help="İndirme yapmadan mevcut `havuz` klasörünü doğrudan train/val/test olarak böler",
    )
    parser.add_argument(
        "--yil-min",
        type=int,
        default=2015,
        help="Yıl yazılmayan Marka+Model aramalarında alt yıl sınırı (varsayılan: 2015)",
    )
    parser.add_argument(
        "--yil-max",
        type=int,
        default=2026,
        help="Yıl yazılmayan Marka+Model aramalarında üst yıl sınırı (varsayılan: 2026)",
    )
    parser.add_argument(
        "--marka-model-birlestir",
        action="store_true",
        help="Farklı yıllardaki aynı araçları (örn. 2023_hyundai_i20 + 2024_hyundai_i20) paketlerken tek `hyundai_i20` sınıfında birleştirir",
    )
    return parser.parse_args()


def package_existing_staging(output_root: str, img_size: int = 384, seed: int = 42, merge_brand_model: bool = False) -> None:
    """İndirme yapmadan mevcut `havuz` klasörünü train / val / test olarak böler."""
    root = Path(output_root)
    staging = root / "havuz"
    outlier_root = root / "elenenler"
    if not staging.is_dir():
        print(f"[Hata] `{staging}` klasörü bulunamadı.")
        return

    class_files: Dict[str, List[Path]] = {}
    outlier_counts: Dict[str, int] = {}
    for cls_dir in sorted(staging.iterdir()):
        if not cls_dir.is_dir():
            continue
        imgs = [
            f for f in sorted(cls_dir.iterdir())
            if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        ]
        if imgs:
            class_files[cls_dir.name] = imgs
            o_dir = outlier_root / cls_dir.name
            outlier_counts[cls_dir.name] = len(list(o_dir.glob("*"))) if o_dir.is_dir() else 0

    if not class_files:
        print(f"[Hata] `{staging}` içinde hiç görsel bulunamadı.")
        return

    # Sadece bölme gerektiği için YOLO / CLIP yüklemeden hafif bir builder oluştur
    builder = object.__new__(CarTrainingDatasetBuilder)
    builder.output_root = root
    builder.seed = seed
    builder.pipeline = type("DummyPipe", (), {"img_size": img_size})()
    builder.build_splits_and_report(class_files, outlier_counts, merge_brand_model=merge_brand_model)

    total = sum(len(v) for v in class_files.values())
    print(f"[Tamamlandı] {len(class_files)} sınıf, toplam {total} görsel `{root}/train`, `val`, `test` olarak paketlendi!")
    print(f"Özet rapor: {root}/ozet_rapor.json")


def main() -> None:
    """Araç listesini okur, her sınıfı toplar ve sonunda veri setini paketler."""
    args = parse_args()
    if args.sadece_paketle:
        package_existing_staging(args.cikti, img_size=args.boyut, merge_brand_model=bool(args.marka_model_birlestir))
        return

    vehicles: List[str] = []
    if args.liste:
        list_path = Path(args.liste)
        if not list_path.is_file():
            print(f"[Hata] Liste dosyası bulunamadı: {args.liste}")
            return
        vehicles = [
            line.strip()
            for line in list_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    elif args.araclar:
        vehicles = [v.strip() for v in args.araclar.split(",") if v.strip()]
    else:
        raw = input(
            'Araç listesini virgülle ayırarak girin (veya --liste araclar.txt kullanın): '
        ).strip()
        vehicles = [v.strip() for v in raw.split(",") if v.strip()]

    if not vehicles:
        print("[Çıkış] En az bir araç adı girmelisiniz.")
        return

    target_count = args.adet
    if target_count is None:
        target_count = int(input("Her araç modeli için hedef temiz fotoğraf sayısı (önerilen 120): ").strip())

    builder = CarTrainingDatasetBuilder(
        output_root=args.cikti,
        clip_model_name=args.clip_model,
        img_size=args.boyut,
        save_raw=bool(args.ham_sakla),
        year_min=args.yil_min,
        year_max=args.yil_max,
    )

    class_files: Dict[str, List[Path]] = {}
    outlier_counts: Dict[str, int] = {}

    for idx, vehicle in enumerate(vehicles, start=1):
        print(f"\n>>> [{idx}/{len(vehicles)}] İşleniyor: {vehicle}")
        slug, kept, n_outliers = builder.collect_class(vehicle, target_count)
        class_files[slug] = kept
        outlier_counts[slug] = n_outliers

    print("\n[Paketleme] Train (%75) / Val (%15) / Test (%10) klasörleri oluşturuluyor...")
    builder.build_splits_and_report(class_files, outlier_counts, merge_brand_model=bool(args.marka_model_birlestir))

    total_clean = sum(len(v) for v in class_files.values())
    print("\n" + "#" * 80)
    print(f"TAMAMLANDI! {len(vehicles)} araç modeli için toplam {total_clean} temiz ({args.boyut}x{args.boyut}) görsel hazır.")
    print(f"Eğitim klasörü : {args.cikti}/train, {args.cikti}/val, {args.cikti}/test")
    print(f"Özet rapor     : {args.cikti}/ozet_rapor.json")
    print(f"Aykırı klasörü : {args.cikti}/elenenler (kontrol etmek istersen)")
    print("#" * 80)


if __name__ == "__main__":
    main()