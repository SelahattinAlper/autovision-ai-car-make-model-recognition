#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Araç marka/model sınıflandırma: eğitim, test ve tahmin.
image_collector.py ile hazırlanan train / val / test klasörleri üzerinde
timm'den gelen önceden eğitilmiş bir modeli (varsayılan: ConvNeXt-Small)
fine-tune eder, test setinde değerlendirir ve hata analizi üretir.

Eğitim sonunda çıktı klasörüne yazılanlar:
    en_iyi_model.pt          : en yüksek doğrulama doğruluğuna sahip model
    config.json, history.csv : hiperparametreler ve epoch bazında kayıp / doğruluk
    training_curves.png      : kayıp ve doğruluk eğrileri
    test_metrics.json        : test doğruluğu, top-5, makro F1, marka doğruluğu
    test_class_report.csv    : sınıf bazında precision / recall / F1
    confused_pairs.csv/png, confusion_matrix_top.png, error_examples.png : hata analizi

Ek kurulum:
    pip install timm torchvision scikit-learn matplotlib ultralytics

Kullanım:
    1) Eğit ve test et:
       python predict.py egit --veri egitim_seti
       python predict.py egit --cikti cikti_vit --model vit_small_patch16_384.augreg_in21k_ft_in1k --lr 5e-5

    2) Tek fotoğraf tahmin et:
       python predict.py tahmin --gorsel ornek_araba.jpg

    3) Klasördeki tüm fotoğrafları tahmin et:
       python predict.py tahmin --klasor test_fotolari
"""

from __future__ import annotations

import argparse
import json
import os
import time
import random
import csv
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from ultralytics import YOLO


# ------------------ SABİTLER VE VARSAYILAN EĞİTİM AYARLARI -------------------

# Varsayılanlar RTX 4070 Laptop (8 GB VRAM) için seçildi
DEFAULT_MODEL_NAME = "convnext_small.fb_in22k_ft_in1k_384"
DEFAULT_IMG_SIZE = 384
DEFAULT_BATCH_SIZE = 16
DEFAULT_EPOCHS = 25
DEFAULT_LR = 1.5e-4

# Önceden eğitilmiş modellerin beklediği ImageNet normalizasyonu
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

YOLO_VEHICLE_CLASSES = [2, 5, 7]  # COCO: car, bus, truck


# --------- ORTAK YARDIMCILAR (SEED, CİHAZ, DÖNÜŞÜMLER, KIRPMA, TTA) ----------

def set_seed(seed: int) -> None:
    """Python, NumPy ve PyTorch rastgeleliğini sabitler (tekrar üretilebilirlik için)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device_and_amp_dtype() -> Tuple[torch.device, torch.dtype]:
    """
    GPU varsa onu ve mixed precision tipini seçer.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return device, amp_dtype
    return torch.device("cpu"), torch.float32


def build_transforms(img_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                img_size,
                scale=(0.82, 1.0),
                ratio=(0.90, 1.12),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.04),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.12)),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize(
                (img_size, img_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


def context_aware_square_crop(
    image: Image.Image,
    box_xyxy: Tuple[float, float, float, float],
    target_size: int = 384,
    padding_ratio: float = 0.10,
) -> Image.Image:
    """
    Aracı bozmadan (en/boy oranını koruyarak) kare kırpar.Tahmin sırasında model,
    eğitimde gördüğü kırpma biçimiyle aynı görüntüyü alır. Fotoğraf sınırını
    aşan kısım nötr gri (114, 114, 114) ile doldurulur.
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
    src_x1, src_y1 = max(0, sq_x1), max(0, sq_y1)
    src_x2, src_y2 = min(img_w, sq_x2), min(img_h, sq_y2)

    if src_x2 > src_x1 and src_y2 > src_y1:
        region = image.crop((src_x1, src_y1, src_x2, src_y2))
        canvas.paste(region, (src_x1 - sq_x1, src_y1 - sq_y1))

    return canvas.resize((target_size, target_size), Image.Resampling.LANCZOS)


def predict_batch_tta(
    model: nn.Module,
    images: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> torch.Tensor:
    """Test-time augmentation: orijinal ve yatay çevrilmiş görselin olasılık ortalaması."""
    images = images.to(device, non_blocking=True)
    flipped = torch.flip(images, dims=[3])
    use_amp = device.type == "cuda"
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        probs_orig = torch.softmax(model(images), dim=1)
        probs_flip = torch.softmax(model(flipped), dim=1)
    return 0.5 * (probs_orig + probs_flip)


# --------------------- 1. GRAFİKLER VE EĞİTİM KAYITLARI ----------------------

def save_confusion_matrix_plot(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str],
    out_path: Path,
    title: str = "Test Seti Hata Matrisi (TTA)",
) -> None:
    """Hata matrisini hücre değerleriyle birlikte PNG olarak kaydeder."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    fig_size = max(8, int(len(class_names) * 0.85))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="Gerçek Sınıf",
        xlabel="Tahmin Edilen Sınıf",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_history(history: List[Dict[str, float]], out_path: Path) -> None:
    """Epoch bazında kayıp / doğruluk geçmişini CSV olarak kaydeder."""
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def save_training_curves(history: List[Dict[str, float]], out_path: Path) -> None:
    """
    Kayıp ve doğruluk eğrilerini yan yana çizer; en iyi doğrulama epoch'unu işaretler.
    Renkler sunumdaki mavi (train) ve turuncu (validation) ile aynıdır.
    """
    epochs = [h["epoch"] for h in history]
    best = max(history, key=lambda h: h["val_acc"])
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax_loss.plot(epochs, [h["train_loss"] for h in history], label="Train", color="#257de0", linewidth=2)
    ax_loss.plot(epochs, [h["val_loss"] for h in history], label="Validation", color="#f47230", linewidth=2)
    ax_loss.set(title="Kayıp (Loss)", xlabel="Epoch", ylabel="Cross-entropy (label smoothing 0.1)")
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)

    ax_acc.plot(epochs, [h["train_acc"] for h in history], label="Train", color="#257de0", linewidth=2)
    ax_acc.plot(epochs, [h["val_acc"] for h in history], label="Validation (TTA)", color="#f47230", linewidth=2)
    ax_acc.scatter([best["epoch"]], [best["val_acc"]], color="#f47230", s=60, zorder=5)
    ax_acc.annotate(
        f"En iyi: %{best['val_acc']:.2f} (epoch {best['epoch']})",
        (best["epoch"], best["val_acc"]),
        textcoords="offset points",
        xytext=(-8, -18),
        ha="right",
        fontsize=9,
    )
    ax_acc.set(title="Doğruluk (Accuracy)", xlabel="Epoch", ylabel="%")
    ax_acc.legend()
    ax_acc.grid(alpha=0.3)

    for ax in (ax_loss, ax_acc):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


# ------------------------------ 2. HATA ANALİZİ ------------------------------

# İki kelimeden oluşan marka adları (sınıf adından marka çıkarırken birlikte tutulur)
MULTI_WORD_BRANDS = {"alfa_romeo", "aston_martin", "land_rover", "mercedes_benz", "rolls_royce"}


def brand_of(class_name: str) -> str:
    """Sınıf adından markayı çıkarır ('bmw_320i' -> 'bmw', 'land_rover_defender' -> 'land_rover')."""
    parts = class_name.lower().split("_")
    if len(parts) > 1 and parts[0].isdigit():
        parts = parts[1:]
    two_words = "_".join(parts[:2])
    return two_words if two_words in MULTI_WORD_BRANDS else parts[0]


def pretty(class_name: str) -> str:
    """Grafiklerde okunaklı görünmesi için alt çizgileri boşluğa çevirir."""
    return class_name.replace("_", " ")

def analyze_errors(
    probs: np.ndarray,
    y_true: np.ndarray,
    class_names: List[str],
    image_paths: List[str],
    out_dir: Path,
) -> Dict[str, float]:
    """
    Test setindeki hataları 4 açıdan inceler ve grafiklerini kaydeder.
    1) En çok karışan sınıf çiftleri (CSV + çubuk grafik)
    2) Sadece bu sınıflardan oluşan, okunabilir boyutta hata matrisi
    3) Modelin en emin olduğu 16 yanlış tahmin
    4) Marka doğruluğu ve hataların ne kadarının aynı marka içinde olduğu
    """
    y_pred = probs.argmax(axis=1)
    num_classes = len(class_names)

    # 1) En çok karışan sınıf çiftleri: köşegen dışındaki hücreleri büyükten küçüğe sırala
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    off_diag = cm.copy()
    np.fill_diagonal(off_diag, 0)
    pairs = [(int(off_diag[i, j]), i, j) for i, j in zip(*np.nonzero(off_diag))]
    pairs.sort(reverse=True)
    support = cm.sum(axis=1)

    with (out_dir / "confused_pairs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["gercek", "tahmin", "adet", "gercek_sinifin_yuzdesi", "ayni_marka"])
        for count, i, j in pairs[:30]:
            writer.writerow([
                class_names[i], class_names[j], count,
                round(100 * count / max(1, support[i]), 1),
                brand_of(class_names[i]) == brand_of(class_names[j]),
            ])

    top_pairs = pairs[:15]
    if top_pairs:
        fig, ax = plt.subplots(figsize=(10, 0.4 * len(top_pairs) + 1.5))
        ypos = np.arange(len(top_pairs))[::-1]
        ax.barh(ypos, [c for c, _, _ in top_pairs], color="#f47230", height=0.6)
        ax.set_yticks(ypos)
        ax.set_yticklabels([f"{pretty(class_names[i])}  →  {pretty(class_names[j])}" for _, i, j in top_pairs])
        ax.set(title="En çok karıştırılan sınıf çiftleri (Gerçek → Tahmin)", xlabel="Yanlış tahmin sayısı")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "confused_pairs.png", dpi=180)
        plt.close(fig)

        # 2) 98x98 matris okunamaz; en çok karışan çiftlerdeki en fazla 16 sınıfı seç
        selected: List[int] = []
        for _, i, j in pairs:
            for k in (i, j):
                if k not in selected:
                    selected.append(k)
            if len(selected) >= 16:
                break
        selected = selected[:16]
        mask = np.isin(y_true, selected) & np.isin(y_pred, selected)
        remap = {k: n for n, k in enumerate(selected)}
        save_confusion_matrix_plot(
            [remap[int(t)] for t in y_true[mask]],
            [remap[int(p)] for p in y_pred[mask]],
            [pretty(class_names[k]) for k in selected],
            out_dir / "confusion_matrix_top.png",
            title="Hata matrisi: en çok karışan sınıflar",
        )

    # 3) Modelin en yüksek tahminli yanlış tahminler: etiket hatalarını yakalama
    wrong = np.nonzero(y_pred != y_true)[0]
    wrong = wrong[np.argsort(-probs[wrong].max(axis=1))][:16]
    if len(wrong) > 0:
        cols = 4
        rows_n = int(np.ceil(len(wrong) / cols))
        fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 3.4, rows_n * 3.8))
        axes = np.atleast_1d(axes).ravel()
        for ax in axes:
            ax.axis("off")
        for ax, idx in zip(axes, wrong):
            with Image.open(image_paths[idx]) as im:
                ax.imshow(im.convert("RGB").resize((224, 224)))
            ax.set_title(
                f"Gerçek: {pretty(class_names[y_true[idx]])}\n"
                f"Tahmin: {pretty(class_names[y_pred[idx]])} (%{probs[idx].max() * 100:.0f})",
                fontsize=8.5,
                loc="left",
            )
        fig.suptitle("Modelin en emin olduğu yanlış tahminler", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(out_dir / "error_examples.png", dpi=150)
        plt.close(fig)

    # 4) Marka seviyesinde analiz: model yanılsa bile markayı doğru buluyor mu?
    brands = np.array([brand_of(c) for c in class_names])
    errors = y_pred != y_true
    brand_acc = float((brands[y_pred] == brands[y_true]).mean() * 100)
    same_brand_share = float((brands[y_pred[errors]] == brands[y_true[errors]]).mean() * 100) if errors.any() else 0.0
    return {
        "num_errors": int(errors.sum()),
        "brand_accuracy": round(brand_acc, 2),
        "same_brand_error_share": round(same_brand_share, 2),
    }


# ----------------------------- 3. EĞİTİM VE TEST -----------------------------

def run_training(args: argparse.Namespace) -> None:
    """
    Modeli eğitir, en iyi ağırlığı kaydeder ve test setinde değerlendirir.
    Her epoch sonunda doğrulama doğruluğu TTA ile ölçülür. Doğruluk `patience`
    epoch boyunca artmazsa eğitim erken durdurulur.
    """
    data_dir = Path(args.veri)
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    test_dir = data_dir / "test"

    if not train_dir.is_dir() or not val_dir.is_dir():
        raise FileNotFoundError(
            f"'{train_dir}' veya '{val_dir}' klasörü bulunamadı. Önce image_collector.py çalıştırın."
        )

    out_dir = Path(args.cikti)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    device, amp_dtype = get_device_and_amp_dtype()
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[Sistem] Cihaz: {gpu_name} | Hassasiyet: {amp_dtype} | Model: {args.model}")

    train_tf, eval_tf = build_transforms(args.boyut)
    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    val_ds = datasets.ImageFolder(val_dir, transform=eval_tf)
    class_names = train_ds.classes
    num_classes = len(class_names)

    print(f"[Veri] {num_classes} sınıf | Train: {len(train_ds)} | Val: {len(val_ds)}")
    num_workers = min(4, os.cpu_count() or 0)  # Görselleri paralel yükleyen işlem sayısı
    pin = device.type == "cuda"

    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True, num_workers=num_workers, pin_memory=pin, drop_last=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False, num_workers=num_workers, pin_memory=pin
    )

    # ImageNet ağırlıklarıyla başla, son katmanı sınıf sayısına göre yeniden oluştur
    model = timm.create_model(
        args.model,
        pretrained=True,
        num_classes=num_classes,
        drop_path_rate=0.2,  # Eğitimde blokları rastgele atlayarak aşırı öğrenmeyi azaltır
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epoch, eta_min=1e-6
    )

    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_val_acc = 0.0
    best_model_path = out_dir / "en_iyi_model.pt"
    patience = 6
    config = {
        "model": args.model,
        "img_size": args.boyut,
        "batch_size": args.batch,
        "max_epochs": args.epoch,
        "learning_rate": args.lr,
        "weight_decay": 1e-2,
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR (eta_min=1e-6)",
        "loss": "CrossEntropyLoss (label_smoothing=0.1)",
        "drop_path_rate": 0.2,
        "early_stopping_patience": patience,
        "augmentation": "RandomResizedCrop, HorizontalFlip, ColorJitter, RandomErasing",
        "seed": args.seed,
        "num_classes": num_classes,
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "device": gpu_name,
        "precision": str(amp_dtype),
    }
    # Eğitim ayarlarını kaydet
    (out_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    no_improve = 0
    start_all = time.time()
    history: List[Dict[str, float]] = []

    for epoch in range(1, args.epoch + 1):
        ep_start = time.time()
        current_lr = optimizer.param_groups[0]["lr"]
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        # --- Eğitim adımı ---
        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, targets)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            train_loss_sum += float(loss.item()) * targets.size(0)
            train_correct += int((logits.argmax(dim=1) == targets).sum().item())
            train_total += int(targets.size(0))

        scheduler.step()

        # --- Doğrulama: kayıp orijinal görselle, doğruluk TTA ile ölçme ---
        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                    logits = model(images)
                    logits_flip = model(torch.flip(images, dims=[3]))
                loss = criterion(logits.float(), targets)
                probs = 0.5 * (torch.softmax(logits.float(), dim=1) + torch.softmax(logits_flip.float(), dim=1))
                val_loss_sum += float(loss.item()) * targets.size(0)
                val_correct += int((probs.argmax(dim=1) == targets).sum().item())
                val_total += int(targets.size(0))

        train_loss = train_loss_sum / max(1, train_total)
        train_acc = 100.0 * train_correct / max(1, train_total)
        val_loss = val_loss_sum / max(1, val_total)
        val_acc = 100.0 * val_correct / max(1, val_total)
        ep_sec = time.time() - ep_start

        history.append(
            {
                "epoch": epoch,
                "lr": float(f"{current_lr:.3e}"),
                "train_loss": round(train_loss, 5),
                "train_acc": round(train_acc, 3),
                "val_loss": round(val_loss, 5),
                "val_acc": round(val_acc, 3),
                "epoch_sec": round(ep_sec, 1),
            }
        )
        save_history(history, out_dir / "history.csv")

        # Sadece doğrulama doğruluğu arttığında modeli kaydet
        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            no_improve = 0
            torch.save(
                {
                    "model_name": args.model,
                    "img_size": args.boyut,
                    "class_names": class_names,
                    "val_acc": best_val_acc,
                    "state_dict": model.state_dict(),
                },
                best_model_path,
            )
            marker = "  <-- EN İYİ MODEL KAYDEDİLDİ"
        else:
            no_improve += 1

        print(
            f"Epoch {epoch:02d}/{args.epoch:02d} ({ep_sec:4.1f}s) | "
            f"Train Loss: {train_loss:.4f} | Train Acc: %{train_acc:5.2f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc (TTA): %{val_acc:5.2f}{marker}"
        )

        if no_improve >= patience:
            print(f"[Early Stopping] {patience} epoch boyunca iyileşme olmadı, eğitim sonlandırıldı.")
            break

    total_min = (time.time() - start_all) / 60.0
    curves_path = out_dir / "training_curves.png"
    save_training_curves(history, curves_path)
    print(f"[Kaydedildi] Eğitim eğrileri: {curves_path}")
    print(f"\n[Eğitim Bitti] Süre: {total_min:.1f} dk | En iyi Val Doğruluğu: %{best_val_acc:.2f}")

    # --- Test seti değerlendirmesi (en iyi model ile) ---
    if not test_dir.is_dir():
        return
    test_ds = datasets.ImageFolder(test_dir, transform=eval_tf)
    if len(test_ds) == 0:
        return
    if test_ds.classes != class_names:
        raise ValueError("Test klasöründeki sınıflar eğitimdeki sınıflarla aynı değil.")

    ckpt = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    test_loader = DataLoader(
        test_ds, batch_size=args.batch, shuffle=False, num_workers=num_workers, pin_memory=pin
    )

    probs_tta_parts: List[np.ndarray] = []
    probs_orig_parts: List[np.ndarray] = []
    y_true_list: List[int] = []
    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = model(images)
                logits_flip = model(torch.flip(images, dims=[3]))
            p_orig = torch.softmax(logits.float(), dim=1)
            p_tta = 0.5 * (p_orig + torch.softmax(logits_flip.float(), dim=1))
            probs_orig_parts.append(p_orig.cpu().numpy())
            probs_tta_parts.append(p_tta.cpu().numpy())
            y_true_list.extend(targets.tolist())

    probs = np.concatenate(probs_tta_parts)
    probs_orig = np.concatenate(probs_orig_parts)
    y_true = np.array(y_true_list)
    y_pred = probs.argmax(axis=1)
    top5 = np.argsort(-probs, axis=1)[:, :5]
    image_paths = [path for path, _ in test_ds.samples]
    error_stats = analyze_errors(probs, y_true, class_names, image_paths, out_dir)

    labels = list(range(num_classes))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    metrics = {
        "test_size": int(len(y_true)),
        "num_classes": num_classes,
        "accuracy_tta": round(float((y_pred == y_true).mean() * 100), 2),
        "accuracy_no_tta": round(float((probs_orig.argmax(axis=1) == y_true).mean() * 100), 2),
        "top5_accuracy": round(float((top5 == y_true[:, None]).any(axis=1).mean() * 100), 2),
        "macro_precision": round(float(macro_p * 100), 2),
        "macro_recall": round(float(macro_r * 100), 2),
        "macro_f1": round(float(macro_f1 * 100), 2),
        "weighted_f1": round(float(weighted_f1 * 100), 2),
        "best_val_acc": round(best_val_acc, 2),
        "training_minutes": round(total_min, 1),
        **error_stats,
    }
    (out_dir / "test_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    report = classification_report(
        y_true, y_pred, labels=labels, target_names=class_names, zero_division=0, output_dict=True
    )
    rows = [
        {
            "class": name,
            "precision": round(report[name]["precision"], 4),
            "recall": round(report[name]["recall"], 4),
            "f1": round(report[name]["f1-score"], 4),
            "support": int(report[name]["support"]),
        }
        for name in class_names
    ]
    rows.sort(key=lambda r: r["f1"])  # En zayıf sınıflar en üstte
    with (out_dir / "test_class_report.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 75)
    print(f"TEST SETİ ({metrics['test_size']} fotoğraf, {num_classes} sınıf)")
    print(f"  Doğruluk (TTA)      : %{metrics['accuracy_tta']:.2f}")
    print(f"  Doğruluk (TTA'sız)  : %{metrics['accuracy_no_tta']:.2f}")
    print(f"  Top-5 doğruluk      : %{metrics['top5_accuracy']:.2f}")
    print(f"  Makro F1            : %{metrics['macro_f1']:.2f}")
    print(f"  Marka doğruluğu     : %{metrics['brand_accuracy']:.2f}")
    print(f"  Hataların aynı marka içinde olma oranı: %{metrics['same_brand_error_share']:.1f}")
    print("=" * 75)
    print("En düşük F1 skoruna sahip 5 sınıf:")
    for r in rows[:5]:
        print(f"  {r['class']:35s} F1={r['f1']:.3f} (test: {r['support']})")
    print(f"[Kaydedildi] {out_dir / 'test_metrics.json'}, {out_dir / 'test_class_report.csv'}")
    print(f"[Kaydedildi] Hata analizi: confused_pairs.csv/png, confusion_matrix_top.png, error_examples.png")


# ---------------------- 4. TAHMİN (YOLO11 KIRPMA + TTA) ----------------------

def run_prediction(args: argparse.Namespace) -> None:
    """
    Kayıtlı modelle bir veya birden fazla fotoğrafı tahmin eder, ilk 3 sonucu yazdırır.
    Model adı, giriş boyutu ve sınıf isimleri ağırlık dosyasının içinden okunur.
    """
    ckpt_path = Path(args.agirlik)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Model dosyası bulunamadı: {ckpt_path}")

    device, amp_dtype = get_device_and_amp_dtype()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_name: str = ckpt["model_name"]
    img_size: int = int(ckpt["img_size"])
    class_names: List[str] = list(ckpt["class_names"])

    model = timm.create_model(model_name, pretrained=False, num_classes=len(class_names)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    yolo = YOLO("yolo11n.pt")
    _, eval_tf = build_transforms(img_size)

    image_paths: List[Path] = []
    if args.gorsel:
        image_paths.append(Path(args.gorsel))
    elif args.klasor:
        folder = Path(args.klasor)
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                image_paths.append(p)
    else:
        raise ValueError("Tahmin için --gorsel veya --klasor parametresi verin.")

    for img_path in image_paths:
        with Image.open(img_path) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")

        # Önce YOLO11 ile en büyük aracı bul, eğitimdeki aynı kare kırpmayı uygula.
        # Araç bulunamazsa fotoğrafın tamamı kullanılır.
        results = yolo.predict(
            source=image,
            classes=YOLO_VEHICLE_CLASSES,
            conf=0.35,
            device=str(device),
            verbose=False,
        )
        crop_note = "Tam Kare (YOLO araç bulamadı)"
        ready_img = image
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = [tuple(map(float, b)) for b in results[0].boxes.xyxy.detach().cpu().numpy()]
            best_box = max(boxes, key=lambda b: max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]))
            ready_img = context_aware_square_crop(image, best_box, target_size=img_size)
            crop_note = "YOLOv11 Kare Kırpma"

        tensor = eval_tf(ready_img).unsqueeze(0)
        probs = predict_batch_tta(model, tensor, device, amp_dtype)[0].cpu().numpy()
        top_indices = np.argsort(probs)[::-1][:3]

        print(f"\n[{img_path.name}] ({crop_note})")
        for rank, idx in enumerate(top_indices, start=1):
            print(f"  {rank}. {class_names[int(idx)]:30s} -> %{probs[int(idx)] * 100:5.2f}")


# ------------------- 5. KOMUT SATIRI VE ANA GİRİŞ NOKTASI --------------------

def main() -> None:
    """Komut satırını okur: `egit` eğitim + test, `tahmin` fotoğraf tahmini yapar."""
    parser = argparse.ArgumentParser(description="Araç marka/model sınıflandırma: eğitim, test ve tahmin")
    sub = parser.add_subparsers(dest="komut", required=True)

    p_train = sub.add_parser("egit", help="Veri seti üzerinde modeli eğit ve test et")
    p_train.add_argument("--veri", type=str, default="egitim_seti", help="Veri seti kök klasörü")
    p_train.add_argument("--cikti", type=str, default="egitim_cikti", help="Model ve grafik çıktı klasörü")
    p_train.add_argument("--model", type=str, default=DEFAULT_MODEL_NAME, help="timm model adı")
    p_train.add_argument("--boyut", type=int, default=DEFAULT_IMG_SIZE, help="Giriş görsel boyutu")
    p_train.add_argument("--batch", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size (8 GB VRAM için 16 ideal)")
    p_train.add_argument("--epoch", type=int, default=DEFAULT_EPOCHS, help="Maksimum epoch sayısı")
    p_train.add_argument("--lr", type=float, default=DEFAULT_LR, help="Başlangıç öğrenme oranı")
    p_train.add_argument("--seed", type=int, default=42, help="Tekrar üretilebilirlik için rastgelelik tohumu")

    p_pred = sub.add_parser("tahmin", help="Eğitilmiş model ile fotoğraf tahmin et")
    p_pred.add_argument("--agirlik", type=str, default="egitim_cikti/en_iyi_model.pt", help="Model ağırlık dosyası")
    p_pred.add_argument("--gorsel", type=str, default=None, help="Tahmin edilecek tek görsel yolu")
    p_pred.add_argument("--klasor", type=str, default=None, help="Tahmin edilecek görsellerin klasörü")

    args = parser.parse_args()
    if args.komut == "egit":
        run_training(args)
    elif args.komut == "tahmin":
        run_prediction(args)


if __name__ == "__main__":
    main()