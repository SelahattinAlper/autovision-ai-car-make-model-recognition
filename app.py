"""
AutoVision AI: araç marka/model tanıma için Streamlit demo arayüzü.
Yüklenen veya kamerayla çekilen fotoğrafta YOLO11 ile aracı bulur, eğitimdeki
aynı kare kırpmayı uygular ve eğitilmiş modellerle (ConvNeXt, MobileNetV3,
ResNet50, ViT) TTA ile tahmin yapar. İki mod vardır:

    Tüm Modelleri Karşılaştır : dört model aynı fotoğrafı tahmin eder, ana model ConvNeXt
    Tek Model Tahmini         : seçilen tek modelin ilk K tahmini

Ön işleme, kırpma ve TTA predict.py'den alınır; böylece demo ile eğitim
birebir aynı kodu kullanır.

Çalıştırma (predict.py ve cikti_* klasörleriyle aynı dizinde):
    streamlit run app.py

Font ve tema ayarları: .streamlit/config.toml
"""

import html
import time
from pathlib import Path
from urllib.parse import quote_plus

import pandas as pd
import streamlit as st
import timm
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO

# Eğitimle aynı ön işleme, kırpma ve TTA
from predict import (
    YOLO_VEHICLE_CLASSES,
    build_transforms,
    context_aware_square_crop,
    get_device_and_amp_dtype,
    predict_batch_tta,
)

# ------------------------ SAYFA AYARLARI VE SABİTLER -------------------------

st.set_page_config(
    page_title="AutoVision AI — Araç Modeli Tanıma",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DEVICE, AMP_DTYPE = get_device_and_amp_dtype()
CROP_SIZE = 384          # Eğitim verisindeki kırpma boyutu
MAIN_MODEL = "ConvNeXt"  # Karşılaştırma modunda ana model


MODEL_CONFIGS = {
    "ConvNeXt": {
        "folder": "cikti_convnext",
        "tag": "MODERN CNN",
        "arch": "ConvNeXt-Small"
    },
    "MobileNetV3": {
        "folder": "cikti_mobilenetv3",
        "tag": "HAFİF CNN",
        "arch": "MobileNetV3-Large"
    },
    "ResNet50": {
        "folder": "cikti_resnet50",
        "tag": "KLASİK CNN",
        "arch": "ResNet-50"
    },
    "ViT": {
        "folder": "cikti_vit",
        "tag": "TRANSFORMER",
        "arch": "ViT-Small"
    },
}

# Sınıf adlarının ekranda gösterimi
UPPERCASE_TOKENS = {"bmw", "cla", "gla", "glc"}
NAME_OVERRIDES = {  # Tireli veya özel yazımlı model adları
    "toyota_c_hr": "Toyota C-HR",
    "honda_hr_v": "Honda HR-V",
    "honda_cr_v": "Honda CR-V",
    "volkswagen_t_roc": "Volkswagen T-Roc",
    "nissan_x_trail": "Nissan X-Trail",
    "ssangyong_musso": "SsangYong Musso",
}


def render_html(markup: str):
    """
    HTML'i satır başı boşluklarını temizleyerek basar.
    Girintili satırları Markdown kod bloğu sanmasın diye her satır kırpılır.
    """
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


# ---------------- 1. ÖZEL CSS TASARIMI (KOKPİT / STÜDYO TEMA) ----------------

def inject_custom_css():
    render_html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
        :root {
            --bg-main: #0B0D11;
            --bg-card: #131720;
            --bg-card-hover: #181D29;
            --border-subtle: rgba(255, 255, 255, 0.08);
            --border-accent: rgba(240, 190, 101, 0.35);
            --accent-gold: #F0BE65;
            --accent-cream: #FBE4B8;
            --accent-ember: #D95323;
            --accent-green: #34D399;
            --text-primary: #F3F4F6;
            --text-muted: #9CA3AF;
        }

        html, body, [class*="css"] {
            font-family: 'IBM Plex Sans', sans-serif;
        }

        .stApp {
            background: radial-gradient(circle at 15% 0%, rgba(217, 83, 35, 0.12), transparent 40%),
                        radial-gradient(circle at 85% 10%, rgba(240, 190, 101, 0.08), transparent 35%),
                        var(--bg-main);
            color: var(--text-primary);
        }

        .block-container {
            padding-top: 1.8rem;
            padding-bottom: 3rem;
            max-width: 1320px;
        }

        section[data-testid="stSidebar"] {
            background: #0F1219;
            border-right: 1px solid var(--border-subtle);
        }

        .hero-box {
            background: linear-gradient(135deg, rgba(22, 27, 38, 0.92), rgba(14, 17, 24, 0.96));
            border: 1px solid var(--border-subtle);
            border-radius: 18px;
            padding: 1.6rem 2rem;
            margin-bottom: 1.5rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 1rem;
            box-shadow: 0 12px 35px rgba(0, 0, 0, 0.35);
        }
        .hero-kicker {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.72rem;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            color: var(--accent-gold);
            margin-bottom: 0.35rem;
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #FFFFFF;
            margin: 0;
            line-height: 1.15;
        }
        .hero-sub {
            color: var(--text-muted);
            font-size: 0.95rem;
            margin-top: 0.35rem;
        }
        .status-pills {
            display: flex;
            gap: 0.6rem;
            flex-wrap: wrap;
        }
        .pill {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.75rem;
            padding: 0.4rem 0.75rem;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid var(--border-subtle);
            color: var(--text-primary);
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
        }
        .pill-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
        }
        .dot-green { background: var(--accent-green); box-shadow: 0 0 8px var(--accent-green); }
        .dot-gold { background: var(--accent-gold); box-shadow: 0 0 8px var(--accent-gold); }
        .dot-red { background: #F87171; }

        [data-testid="stFileUploaderDropzone"] {
            background: rgba(19, 23, 32, 0.75) !important;
            border: 1.5px dashed rgba(240, 190, 101, 0.35) !important;
            border-radius: 16px !important;
            padding: 1.2rem !important;
        }

        .intro-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 1rem;
            margin-top: 1.2rem;
        }
        @media (max-width: 900px) {
            .intro-grid { grid-template-columns: repeat(2, 1fr); }
        }
        .intro-card {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
            padding: 1.1rem 1.2rem;
        }
        .intro-tag {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.68rem;
            color: var(--accent-gold);
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }
        .intro-name {
            font-size: 1.1rem;
            font-weight: 700;
            color: #FFF;
            margin: 0.25rem 0;
        }

        .winner-card {
            background: linear-gradient(135deg, rgba(217, 83, 35, 0.16), rgba(19, 23, 32, 0.96) 55%);
            border: 1px solid var(--border-accent);
            border-radius: 18px;
            padding: 1.5rem 1.7rem;
            margin-bottom: 1rem;
            position: relative;
            overflow: hidden;
        }
        .winner-label {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.72rem;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: var(--accent-gold);
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            flex-wrap: wrap;
        }
        .consensus-badge {
            background: rgba(52, 211, 153, 0.14);
            border: 1px solid rgba(52, 211, 153, 0.35);
            color: var(--accent-green);
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
        }
        .winner-main {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            flex-wrap: wrap;
            gap: 1rem;
            margin-top: 0.55rem;
        }
        .winner-car {
            font-size: 2.25rem;
            font-weight: 700;
            color: #FFFFFF;
            letter-spacing: -0.02em;
            line-height: 1.1;
        }
        .winner-score {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 2rem;
            font-weight: 700;
            color: var(--accent-gold);
        }
        .winner-meta {
            margin-top: 0.85rem;
            display: flex;
            gap: 1.2rem;
            flex-wrap: wrap;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.78rem;
            color: var(--text-muted);
        }

        .ext-links-row {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.7rem;
            margin-bottom: 1.25rem;
        }
        @media (max-width: 640px) {
            .ext-links-row { grid-template-columns: 1fr; }
        }
        .ext-btn {
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 0.5rem;
            padding: 0.72rem 0.9rem;
            border-radius: 12px;
            text-decoration: none !important;
            font-weight: 600;
            font-size: 0.86rem;
            border: 1px solid var(--border-subtle);
            background: var(--bg-card);
            color: var(--text-primary) !important;
            transition: transform 0.16s ease, border-color 0.16s ease, background 0.16s ease;
        }
        .ext-btn:hover {
            transform: translateY(-2px);
        }
        .ext-sahibinden {
            border-color: rgba(255, 214, 0, 0.35);
            background: linear-gradient(135deg, rgba(255, 214, 0, 0.12), rgba(19, 23, 32, 0.95));
        }
        .ext-sahibinden:hover {
            border-color: #FFD600;
            background: rgba(255, 214, 0, 0.2);
        }
        .ext-arabam {
            border-color: rgba(228, 0, 48, 0.4);
            background: linear-gradient(135deg, rgba(228, 0, 48, 0.14), rgba(19, 23, 32, 0.95));
        }
        .ext-arabam:hover {
            border-color: #E40030;
            background: rgba(228, 0, 48, 0.22);
        }
        .ext-youtube {
            border-color: rgba(255, 59, 48, 0.4);
            background: linear-gradient(135deg, rgba(255, 0, 0, 0.14), rgba(19, 23, 32, 0.95));
        }
        .ext-youtube:hover {
            border-color: #FF3B30;
            background: rgba(255, 0, 0, 0.22);
        }

        .model-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 0.9rem;
            margin-bottom: 1.3rem;
        }
        @media (max-width: 768px) {
            .model-grid { grid-template-columns: 1fr; }
        }
        .model-card {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
            padding: 1.05rem 1.15rem;
            transition: transform 0.18s ease, border-color 0.18s ease;
        }
        .model-card:hover {
            transform: translateY(-2px);
            border-color: rgba(240, 190, 101, 0.32);
            background: var(--bg-card-hover);
        }
        .model-card-head {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.5rem;
        }
        .model-name {
            font-size: 0.95rem;
            font-weight: 700;
            color: #FFF;
        }
        .speed-badge {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.68rem;
            padding: 0.18rem 0.5rem;
            border-radius: 999px;
            background: rgba(240, 190, 101, 0.15);
            color: var(--accent-gold);
            border: 1px solid rgba(240, 190, 101, 0.35);
        }
        .model-pred {
            font-size: 1.2rem;
            font-weight: 700;
            color: var(--accent-cream);
            margin-bottom: 0.55rem;
        }
        .model-stats {
            display: flex;
            justify-content: space-between;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.76rem;
            color: var(--text-muted);
            margin-bottom: 0.45rem;
        }
        .model-arch-sub {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.68rem;
            color: #6B7280;
            margin-top: 0.5rem;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        .bar-track {
            width: 100%;
            height: 7px;
            background: rgba(255, 255, 255, 0.07);
            border-radius: 999px;
            overflow: hidden;
        }
        .bar-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, var(--accent-ember), var(--accent-gold));
        }

        .topk-box {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 16px;
            padding: 1.2rem 1.35rem;
            margin-bottom: 1rem;
        }
        .section-title {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.75rem;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: var(--text-muted);
            margin-bottom: 0.9rem;
        }
        .topk-row {
            margin-bottom: 0.85rem;
        }
        .topk-row:last-child {
            margin-bottom: 0;
        }
        .topk-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.3rem;
            font-size: 0.92rem;
        }
        .topk-rank {
            font-family: 'IBM Plex Mono', monospace;
            color: var(--accent-gold);
            font-weight: 700;
            margin-right: 0.45rem;
        }
        .topk-pct {
            font-family: 'IBM Plex Mono', monospace;
            font-weight: 600;
            color: var(--text-primary);
        }

        .img-meta-row {
            display: flex;
            gap: 0.5rem;
            flex-wrap: wrap;
            margin-top: 0.65rem;
        }
        .meta-chip {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.73rem;
            padding: 0.3rem 0.6rem;
            border-radius: 8px;
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            color: var(--text-muted);
        }

        .sb-model-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.48rem 0.65rem;
            margin-bottom: 0.4rem;
            border-radius: 10px;
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid var(--border-subtle);
            font-size: 0.84rem;
        }
        .sb-size {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.72rem;
            color: var(--text-muted);
        }
        </style>
        """
    )


# -------------- 2. İSİM BİÇİMLENDİRME, MODEL YÜKLEME VE TAHMİN ---------------

def format_car_name(raw_name: str) -> str:
    """
    Sınıf adını ekranda okunaklı hale getirir.
    'renault_clio' -> 'Renault Clio', 'bmw_320i' -> 'BMW 320i', 'hyundai_i20' -> 'Hyundai i20'
    """
    if raw_name in NAME_OVERRIDES:
        return NAME_OVERRIDES[raw_name]
    words = []
    for token in raw_name.split("_"):
        low = token.lower()
        if (low[:-1].isdigit() and low.endswith("i")) or (low.startswith("i") and low[1:].isdigit()):
            words.append(low)  # 320i, i20 küçük harf kalır
        elif low in UPPERCASE_TOKENS or (any(ch.isdigit() for ch in low) and len(low) <= 5):
            words.append(low.upper())  # BMW, Q3, XC40, C200 büyük harf olur
        else:
            words.append(low.capitalize())
    return " ".join(words)


@st.cache_resource(show_spinner=False)  # Model bir kez yüklenir
def load_model(model_label: str):
    """
    Ağırlık dosyasından modeli kurar.
    Model adı, giriş boyutu ve sınıf isimleri ağırlık dosyasının içinden okunur.
    """
    weight_path = BASE_DIR / MODEL_CONFIGS[model_label]["folder"] / "en_iyi_model.pt"
    if not weight_path.exists():
        raise FileNotFoundError(f"Ağırlık dosyası bulunamadı: {weight_path}")

    checkpoint = torch.load(weight_path, map_location="cpu", weights_only=False)
    class_names = checkpoint["class_names"]
    model = timm.create_model(checkpoint["model_name"], pretrained=False, num_classes=len(class_names))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(DEVICE).eval()

    _, eval_tf = build_transforms(checkpoint["img_size"])  # Eğitimdeki dönüşümün aynısı
    return model, class_names, eval_tf, checkpoint["img_size"], checkpoint["model_name"]


@st.cache_resource(show_spinner=False)
def load_yolo():
    return YOLO("yolo11n.pt")


def crop_vehicle(image: Image.Image) -> tuple[Image.Image, bool]:
    """
    Fotoğraftaki en büyük aracı YOLO11 ile bulup eğitim verisindeki gibi kare kırpar.
    Araç bulunamazsa fotoğrafın tamamı döner.
    """
    results = load_yolo().predict(source=image, classes=YOLO_VEHICLE_CLASSES, conf=0.35, verbose=False)
    if results and results[0].boxes is not None and len(results[0].boxes) > 0:
        boxes = [tuple(map(float, b)) for b in results[0].boxes.xyxy.cpu().numpy()]
        best = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        return context_aware_square_crop(image, best, target_size=CROP_SIZE), True
    return image, False


def predict(model_label: str, image: Image.Image, top_k: int) -> dict:
    """Tek bir modelle TTA'lı tahmin yapar; ilk K sonucu ve süreyi döndürür."""
    model, class_names, eval_tf, img_size, model_name = load_model(model_label)
    tensor = eval_tf(image).unsqueeze(0)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    probs = predict_batch_tta(model, tensor, DEVICE, AMP_DTYPE)[0].float().cpu()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000

    top_probs, top_indices = torch.topk(probs, min(top_k, len(class_names)))
    topk = [
        {
            "raw": class_names[i],
            "label": format_car_name(class_names[i]),
            "conf": round(p * 100, 2),
        }
        for p, i in zip(top_probs.tolist(), top_indices.tolist())
    ]
    return {
        "name": model_label,
        "arch": f"{MODEL_CONFIGS[model_label]['arch']} · {img_size}px",
        "img_size": img_size,
        "topk": topk,
        "raw": topk[0]["raw"],
        "pred": topk[0]["label"],
        "conf": topk[0]["conf"],
        "ms": round(elapsed_ms, 1),
    }


# ------------- 3. ARAYÜZ PARÇALARI (KARTLAR, ÇUBUKLAR, LİNKLER) --------------

def render_winner_card(title: str, badge: str, car: str, conf: float, meta: list[str]):
    """Üstteki büyük sonuç kartı: tahmin edilen araç, güven yüzdesi ve rozet."""
    meta_html = "".join(f"<span>{html.escape(m)}</span>" for m in meta)
    render_html(
        f"""
        <div class="winner-card">
            <div class="winner-label">
                <span>{html.escape(title)}</span>
                <span class="consensus-badge">{html.escape(badge)}</span>
            </div>
            <div class="winner-main">
                <div class="winner-car">{html.escape(car)}</div>
                <div class="winner-score">%{conf:.2f}</div>
            </div>
            <div class="winner-meta">{meta_html}</div>
        </div>
        """
    )


def render_topk_bars(items: list[dict], title: str):
    """İlk K tahmini olasılık çubuklarıyla listeler."""
    rows_html = []
    for idx, item in enumerate(items, start=1):
        width = max(1.5, min(100.0, item["conf"]))
        rows_html.append(
            f"""
            <div class="topk-row">
                <div class="topk-top">
                    <div><span class="topk-rank">#{idx}</span>{html.escape(item["label"])}</div>
                    <div class="topk-pct">%{item["conf"]:.2f}</div>
                </div>
                <div class="bar-track">
                    <div class="bar-fill" style="width: {width:.2f}%;"></div>
                </div>
            </div>
            """
        )
    render_html(
        f"""
        <div class="topk-box">
            <div class="section-title">{html.escape(title)}</div>
            {"".join(rows_html)}
        </div>
        """
    )


def render_external_links(car_name: str):
    """Tanınan araç için Sahibinden, Arabam.com ve YouTube hızlı arama butonları üretir."""
    q = quote_plus(car_name)
    q_yt = quote_plus(f"{car_name} inceleme")
    render_html(
        f"""
        <div class="ext-links-row">
            <a class="ext-btn ext-sahibinden" href="https://www.sahibinden.com/vasita?query_text={q}" target="_blank" rel="noopener noreferrer">
                🟡 Sahibinden İlanları ↗
            </a>
            <a class="ext-btn ext-arabam" href="https://www.arabam.com/ikinci-el?searchText={q}" target="_blank" rel="noopener noreferrer">
                🔴 Arabam.com İlanları ↗
            </a>
            <a class="ext-btn ext-youtube" href="https://www.youtube.com/results?search_query={q_yt}" target="_blank" rel="noopener noreferrer">
                ▶️ YouTube İncelemeleri ↗
            </a>
        </div>
        """
    )


def render_model_cards(results: list[dict]):
    """Dört modelin tahminlerini 2x2 kartlarda gösterir; en hızlı modele rozet koyar."""
    ok = [r for r in results if r["ok"]]
    fastest_ms = min((r["ms"] for r in ok), default=None)
    cards = []
    for r in results:
        badge = '<span class="speed-badge">⚡ En Hızlı</span>' if r["ok"] and r["ms"] == fastest_ms else ""
        cards.append(
            f"""
            <div class="model-card">
                <div class="model-card-head">
                    <span class="model-name">{html.escape(r["name"])}</span>
                    {badge}
                </div>
                <div class="model-pred">{html.escape(r["pred"])}</div>
                <div class="model-stats">
                    <span>Güven: %{r["conf"]:.2f}</span>
                    <span>{r["ms"]:.1f} ms</span>
                </div>
                <div class="bar-track">
                    <div class="bar-fill" style="width: {max(0.0, min(100.0, r["conf"])):.2f}%;"></div>
                </div>
                <div class="model-arch-sub" title="{html.escape(r["arch"])}">{html.escape(r["arch"])}</div>
            </div>
            """
        )
    render_html(f'<div class="model-grid">{"".join(cards)}</div>')


# --------- 4. ARAYÜZ KURULUMU (KENAR MENÜSÜ, BAŞLIK, GÖRSEL GİRİŞİ) ----------

inject_custom_css()

weight_paths = {name: BASE_DIR / cfg["folder"] / "en_iyi_model.pt" for name, cfg in MODEL_CONFIGS.items()}
ready_count = sum(path.exists() for path in weight_paths.values())

# --- Kenar menüsü ---
with st.sidebar:
    st.markdown("### 🎛️ Kontrol Paneli")
    mode = st.radio("Analiz Modu", ["Tüm Modelleri Karşılaştır", "Tek Model Tahmini"], index=0)

    selected_model = None
    if mode == "Tek Model Tahmini":
        selected_model = st.selectbox("Aktif Mimari", list(MODEL_CONFIGS.keys()))

    top_k = st.slider("Gösterilecek Aday Sayısı (Top-K)", min_value=3, max_value=10, value=5)

    st.divider()
    st.markdown("#### 📦 Yüklü Ağırlıklar")
    for name, path in weight_paths.items():
        dot, size = ("dot-green", f"{path.stat().st_size / 1024**2:.1f} MB") if path.exists() else ("dot-red", "Eksik")
        render_html(
            f"""
            <div class="sb-model-row">
                <span><span class="pill-dot {dot}" style="margin-right:8px;"></span>{name}</span>
                <span class="sb-size">{size}</span>
            </div>
            """
        )

# --- Başlık kartı ---
device_label, device_dot = ("GPU / CUDA AKTİF", "dot-green") if DEVICE.type == "cuda" else ("CPU MODU", "dot-gold")
render_html(
    f"""
    <div class="hero-box">
        <div>
            <div class="hero-kicker">AUTOVISION AI // DEEP LEARNING STUDIO</div>
            <h1 class="hero-title">Araç Modeli Tanıma Sistemi</h1>
            <div class="hero-sub">ConvNeXt, MobileNetV3, ResNet50 ve ViT mimarileriyle gerçek zamanlı görsel sınıflandırma ve model karşılaştırması.</div>
        </div>
        <div class="status-pills">
            <span class="pill"><span class="pill-dot {device_dot}"></span>{device_label}</span>
            <span class="pill"><span class="pill-dot dot-gold"></span>{ready_count}/{len(MODEL_CONFIGS)} MODEL HAZIR</span>
        </div>
    </div>
    """
)

# --- Görsel girişi (dosya veya kamera) ---
tab_upload, tab_cam = st.tabs(["📁 Fotoğraf Yükle", "📷 Kamera ile Çek"])
with tab_upload:
    uploaded_file = st.file_uploader(
        "Analiz edilecek araç fotoğrafını sürükleyip bırakın veya seçin",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
    )
with tab_cam:
    camera_file = st.camera_input("Kameradan araç fotoğrafı çekin", label_visibility="collapsed")
uploaded_file = camera_file or uploaded_file  # Kamera fotoğrafı öncelikli

# --- Fotoğraf yoksa model kartlarını göster ---
if uploaded_file is None:
    cards_html = "".join(
        f"""
        <div class="intro-card">
            <div class="intro-tag">{cfg["tag"]}</div>
            <div class="intro-name">{name}</div>
        </div>
        """
        for name, cfg in MODEL_CONFIGS.items()
    )
    render_html(f'<div class="intro-grid">{cards_html}</div>')
    st.stop()


# ------------------------- 5. ANALİZ VE SONUÇ EKRANI -------------------------

raw_image = Image.open(uploaded_file)
image_format = raw_image.format or "RAW"
original = ImageOps.exif_transpose(raw_image).convert("RGB")  # Telefon fotoğraflarının yönünü düzelt

with st.spinner("YOLO11 ile araç aranıyor..."):
    image, vehicle_found = crop_vehicle(original)

col_img, col_res = st.columns([1, 1.45], gap="large")

with col_img:
    st.image(image, use_container_width=True)
    crop_label = "✂️ YOLO11 kare kırpma" if vehicle_found else "⚠️ Araç bulunamadı, tam kare"
    render_html(
        f"""
        <div class="img-meta-row">
            <span class="meta-chip">📐 {original.width} × {original.height} px</span>
            <span class="meta-chip">🖼️ {image_format}</span>
            <span class="meta-chip">{crop_label}</span>
        </div>
        """
    )

with col_res:
    # --- Mod 1: tek model ---
    if mode == "Tek Model Tahmini":
        try:
            with st.spinner(f"{selected_model} ile analiz ediliyor..."):
                r = predict(selected_model, image, top_k)
            render_winner_card(
                f"AKTİF MODEL TAHMİNİ // {selected_model.upper()}",
                f"⚡ {r['ms']:.1f} ms",
                r["pred"],
                r["conf"],
                [f"MİMARİ: {r['arch']}", f"GİRİŞ: {r['img_size']}×{r['img_size']}"],
            )
            render_external_links(r["pred"])
            render_topk_bars(r["topk"], f"Top-{len(r['topk'])} Olasılık Dağılımı")
        except Exception as e:
            st.error(f"Model yüklenirken hata oluştu:\n\n{e}")

    # --- Mod 2: dört model karşılaştırma ---
    else:
        results, errors = [], {}
        progress = st.progress(0)
        for idx, name in enumerate(MODEL_CONFIGS):
            try:
                results.append({**predict(name, image, top_k), "ok": True})
            except Exception as e:
                results.append({"name": name, "arch": "Hata", "pred": "Yüklenemedi", "raw": "",
                                "conf": 0.0, "ms": 0.0, "topk": [], "ok": False})
                errors[name] = str(e)
            progress.progress((idx + 1) / len(MODEL_CONFIGS))
        progress.empty()

        ok_results = [r for r in results if r["ok"]]
        main = next((r for r in ok_results if r["name"] == MAIN_MODEL), None)

        if main:
            agree = sum(r["raw"] == main["raw"] for r in ok_results)
            render_winner_card(
                f"ANA MODEL // {MAIN_MODEL.upper()}",
                f"✓ {agree}/{len(ok_results)} MODEL AYNI TAHMİNDE",
                main["pred"],
                main["conf"],
                [f"MİMARİ: {main['arch']}", f"{main['ms']:.1f} ms"],
            )
            render_external_links(main["pred"])

        render_model_cards(results)

        if main:
            render_topk_bars(main["topk"], f"{MAIN_MODEL} Top-{len(main['topk'])} Olasılık Dağılımı")

        if ok_results:
            with st.expander("📊 Ham Karşılaştırma Tablosu"):
                st.dataframe(
                    pd.DataFrame([
                        {"Model": r["name"], "Mimari": r["arch"], "Tahmin": r["pred"],
                         "Güven (%)": r["conf"], "Süre (ms)": r["ms"]}
                        for r in results
                    ]),
                    use_container_width=True,
                    hide_index=True,
                )

        if errors:
            with st.expander("🔍 Hata Detayları", expanded=True):
                for name, msg in errors.items():
                    st.markdown(f"**{name}**")
                    st.code(msg)