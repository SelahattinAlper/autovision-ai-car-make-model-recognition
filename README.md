# 🚗 AutoVision AI — Araç Marka ve Model Tanıma

Kendi topladığımız **98 sınıflı** araç veri seti üzerinde *fine-grained* görüntü sınıflandırma.
Proje üç parçadan oluşur:

| Dosya | Görevi |
|---|---|
| `image_collector.py` | İnternetten görsel toplar, 5 aşamalı filtreden geçirir, `train / val / test` klasörleri üretir |
| `predict.py` | Modeli eğitir, test setinde değerlendirir, hata analizi üretir, tek fotoğraf tahmini yapar |
| `app.py` | Streamlit demo arayüzü: fotoğraf yükle veya kamerayla çek, dört modelin tahminini karşılaştır |

---

## 📊 Sonuçlar

Test seti: **1.953 fotoğraf, 98 sınıf**. Dört model aynı veri bölmesi ve aynı eğitim koduyla eğitildi.

| Model | Parametre | Girdi | Test doğruluğu (TTA) | Top-5 | Makro F1 | Hata | Eğitim süresi |
|---|---|---|---|---|---|---|---|
| **ConvNeXt-Small** | ≈50M | 384 | **%98,57** | **%99,54** | **%98,57** | **28** | 116 dk |
| ViT-Small | ≈22M | 384 | %95,70 | %99,33 | %95,70 | 84 | 65 dk |
| ResNet50 | ≈24M | 224 | %94,01 | %99,44 | %94,13 | 117 | 38 dk |
| MobileNetV3-Large | ≈4M | 224 | %92,52 | %98,87 | %92,53 | 146 | 24 dk |

ConvNeXt-Small için ek bulgular:
- **Marka doğruluğu %99,6:** Model yanıldığında bile markayı neredeyse her zaman doğru buluyor.
- **Hataların %75'i aynı markanın modelleri arasında:** Chery Tiggo 8 Pro ↔ 7 Pro, Peugeot 3008 ↔ 5008, BMW 320i ↔ 520i gibi.
- **Bazı hatalar etiket hatası:** Ford Focus klasöründe bir Fiesta ST, Opel Mokka klasöründe bir Crossland vardı ve model bunları doğru bildi.

Her modelin ayrıntılı sonuçları kendi çıktı klasöründe:

| Model | Metrikler | Sınıf bazında rapor | Eğitim ayarları |
|---|---|---|---|
| ConvNeXt-Small | [test_metrics.json](cikti_convnext/test_metrics.json) | [test_class_report.csv](cikti_convnext/test_class_report.csv) | [config.json](cikti_convnext/config.json) |
| ViT-Small | [test_metrics.json](cikti_vit/test_metrics.json) | [test_class_report.csv](cikti_vit/test_class_report.csv) | [config.json](cikti_vit/config.json) |
| ResNet50 | [test_metrics.json](cikti_resnet50/test_metrics.json) | [test_class_report.csv](cikti_resnet50/test_class_report.csv) | [config.json](cikti_resnet50/config.json) |
| MobileNetV3-Large | [test_metrics.json](cikti_mobilenetv3/test_metrics.json) | [test_class_report.csv](cikti_mobilenetv3/test_class_report.csv) | [config.json](cikti_mobilenetv3/config.json) |

### Eğitim eğrileri (ConvNeXt-Small)

![ConvNeXt-Small eğitim ve doğrulama eğrileri](cikti_convnext/training_curves.png)

### Hata analizi (ConvNeXt-Small)

![En çok karıştırılan sınıf çiftleri](cikti_convnext/confused_pairs.png)

![Modelin en emin olduğu yanlış tahminler](cikti_convnext/error_examples.png)

---

## 🗂️ Veri Seti

| | |
|---|---|
| Sınıf / marka | 98 model, 25 marka |
| Temiz fotoğraf | 19.541 (sınıf başına 119–264, ortalama ≈199) |
| Bölme | %75 train (14.654) · %15 val (2.934) · %10 test (1.953) |
| Görsel boyutu | 384×384, araç merkezli kare kırpma |

---

## 🔍 Veri Toplama Hattı (`image_collector.py`)

Google, Bing ve DuckDuckGo'da **API anahtarı olmadan** paralel arama yapılır. Adaylar ucuzdan pahalıya sıralanmış 5 aşamadan geçer:

1. **Başlık / URL filtresi:** Marka + model eşleşmesi, yıl kontrolü (±2), istenmeyen kelimeler
2. **Kalite + YOLO11:** Çözünürlük, netlik (Laplacian), pozlama, araç tespiti ve kare kırpma
3. **CLIP doğrulama:** İç mekan, parça yakın çekimi, render ve kaza fotoğraflarını eler
4. **Kopya temizliği:** dHash + aHash ile aynı görselleri ayıklar
5. **Aykırı temizliği:** CLIP embedding merkezine uzak görselleri ayırır

Kare kırpma, aracın en/boy oranını bozmaz. Aynı kırpma fonksiyonu tahmin sırasında da kullanılır, böylece model demoda eğitimde gördüğü biçimde görüntü alır.

---

## 🧠 Model ve Eğitim (`predict.py`)

ImageNet üzerinde önceden eğitilmiş `timm` modelleri fine-tune edilir. Varsayılan model `convnext_small.fb_in22k_ft_in1k_384`.

| Ayar | Değer |
|---|---|
| Optimizasyon | AdamW (lr 1.5e-4, weight decay 0.01) |
| LR scheduler | CosineAnnealing → 1e-6 |
| Kayıp fonksiyonu | CrossEntropy, label smoothing 0.1 |
| Batch / epoch | 16 / en fazla 25 |
| Erken durdurma | 6 epoch iyileşme yoksa |
| Regularization | drop_path 0.2 |
| Mixed precision | bfloat16 |
| Veri artırma | RandomResizedCrop, HorizontalFlip, ColorJitter, RandomErasing |
| TTA | Orijinal + yatay çevrilmiş görüntünün olasılık ortalaması |
| Seed | 42 |

---

## 📦 Kurulum

Python 3.10 veya üstü önerilir.

```bash
git clone https://github.com/SelahattinAlper/autovision-ai-car-make-model-recognition.git
cd autovision-ai-car-make-model-recognition
python -m venv .venv
```

Sanal ortamı etkinleştir:

```bash
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
```

**NVIDIA GPU kullanacaksan** önce PyTorch'un CUDA sürümünü kur:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Ardından diğer paketleri kur:

```bash
pip install -r requirements.txt
```

> GPU yoksa doğrudan `pip install -r requirements.txt` yeterli. Her şey CPU'da da çalışır, sadece daha yavaştır.
> YOLO11, CLIP ve `timm` ağırlıkları ilk çalıştırmada otomatik indirilir.

---

## 🚀 Kullanım

### 1. Veri setini topla

Her satırda bir araç olacak şekilde bir liste hazırla (örnek: `ornek_arac_liste.txt`):

```text
Fiat Egea
Renault Clio
2024 Togg T10X
```

> Yıl yazılmazsa 2015–2026 arası kasalar taranır. Boş satırlar ve `#` ile başlayan satırlar atlanır.

```bash
python image_collector.py --liste ornek_arac_liste.txt --adet 200
```

Liste dosyası yerine araçları doğrudan da verebilirsin:

```bash
python image_collector.py --araclar "Fiat Egea, Renault Clio" --adet 200
```

| Parametre | Varsayılan | Açıklama |
|---|---|---|
| `--liste` | – | Her satırda bir araç adı olan `.txt` dosyası |
| `--araclar` | – | Virgülle ayrılmış araç listesi |
| `--adet` | (sorulur) | Her araç için hedef temiz görsel sayısı |
| `--boyut` | `384` | Kare görsel boyutu (piksel) |
| `--cikti` | `egitim_seti` | Çıktı klasörü |
| `--clip-model` | `openai/clip-vit-large-patch14` | Daha hızlı ve hafif bir seçenek: `openai/clip-vit-base-patch32` |
| `--ham-sakla` | kapalı | Kırpılmamış orijinal görselleri de yedekler |
| `--sadece-paketle` | kapalı | İndirme yapmadan mevcut havuzu yeniden train/val/test olarak böler |
| `--yil-min` / `--yil-max` | `2015` / `2026` | Yıl yazılmayan aramalar için yıl aralığı |
| `--marka-model-birlestir` | kapalı | Farklı yıllardaki aynı modeli tek sınıfta birleştirir (`2023_hyundai_i20` + `2024_hyundai_i20` → `hyundai_i20`) |

Çıktı yapısı:

```text
egitim_seti/
├── train/
│   ├── fiat_egea/
│   └── ...
├── val/
├── test/
├── havuz/            # Filtreden geçen tüm görseller
├── elenenler/        # Aykırı bulunup ayrılan görseller (kontrol için)
├── siniflar.json     # Sınıf listesi
└── ozet_rapor.json   # Sınıf başına görsel ve eleme sayıları
```

### 2. Modeli eğit ve test et

```bash
python predict.py egit --veri egitim_seti --cikti cikti_convnext
```

Farklı bir mimari denemek için `--model` ile herhangi bir `timm` modeli verilebilir. Sonuçlar tablosundaki dört model şu komutlarla eğitildi:

```bash
python predict.py egit --veri egitim_seti --cikti cikti_convnext
python predict.py egit --veri egitim_seti --cikti cikti_vit --model vit_small_patch16_384.augreg_in21k_ft_in1k --boyut 384 --batch 16 --lr 5e-5
python predict.py egit --veri egitim_seti --cikti cikti_resnet50 --model resnet50.a1_in1k --boyut 224 --batch 32 --lr 3e-4
python predict.py egit --veri egitim_seti --cikti cikti_mobilenetv3 --model mobilenetv3_large_100.ra_in1k --boyut 224 --batch 64 --lr 5e-4
```

Her eğitimin çıktı klasörüne yazılanlar:

| Dosya | İçerik |
|---|---|
| `en_iyi_model.pt` | En yüksek doğrulama doğruluğuna sahip model |
| `config.json` | Eğitimde kullanılan tüm ayarlar |
| `history.csv`, `training_curves.png` | Epoch bazında kayıp ve doğruluk |
| `test_metrics.json` | Test doğruluğu, top-5, makro F1, marka doğruluğu |
| `test_class_report.csv` | Sınıf bazında precision / recall / F1 |
| `confused_pairs.csv/png`, `confusion_matrix_top.png`, `error_examples.png` | Hata analizi |

> Model ağırlıkları (`.pt`) GitHub'ın 100 MB sınırı nedeniyle repoda yoktur.

Eğitilen modelle komut satırından tahmin:

```bash
# Tek fotoğraf
python predict.py tahmin --agirlik cikti_convnext/en_iyi_model.pt --gorsel araba.jpg

# Klasördeki tüm fotoğraflar
python predict.py tahmin --agirlik cikti_convnext/en_iyi_model.pt --klasor test_fotolari
```

### 3. Demo arayüzü

```bash
streamlit run app.py
```

Tarayıcıda `http://localhost:8501` açılır. Fotoğraf yükle veya kamerayla çek; YOLO11 aracı bulup kırpar, modeller TTA ile tahmin yapar.

- **Tüm Modelleri Karşılaştır:** Dört modelin tahmini yan yana gösterilir, ana model ConvNeXt'tir.
- **Tek Model Tahmini:** Seçilen modelin ilk K tahmini gösterilir.

Uygulama, `cikti_convnext`, `cikti_vit`, `cikti_resnet50` ve `cikti_mobilenetv3` klasörlerindeki `en_iyi_model.pt` dosyalarını kullanır. Yazı tipi ve tema ayarları `.streamlit/config.toml` dosyasındadır.

---

## 📁 Repo Yapısı

```text
autovision-ai-car-make-model-recognition/
├── image_collector.py      # Veri toplama ve filtreleme hattı
├── predict.py              # Eğitim, test, hata analizi ve tahmin
├── app.py                  # Streamlit demo arayüzü
├── ornek_arac_liste.txt    # Örnek araç listesi
├── requirements.txt
├── .streamlit/
│   └── config.toml         # Tema ve yazı tipi ayarları
└── cikti_*/                # Eğitim çıktıları (grafikler ve metrikler)
```

---

## ⚠️ Sınırlılıklar

- **Veri sızıntısı riski:** Kopya temizliği aynı fotoğrafı yakalar, ama aynı ilandaki aynı aracın farklı açılardan çekilmiş fotoğraflarını yakalamaz. Bu fotoğraflar train ve test setlerine dağılmış olabilir, bu yüzden test doğruluğu gerçek dünyaya göre biraz iyimser olabilir.
- **Model kimliği otomatik doğrulanmıyor:** CLIP sadece temiz bir dış görünüm fotoğrafı olup olmadığını kontrol ediyor. Hangi model olduğunu kontrol etmiyor, bu yüzden bazı etiket hataları veri setine girdi.
- **Model yılı ayrımı yok:** Aynı modelin farklı kasaları (facelift) tek sınıfta.
- **Arama sonuçları değişebilir:** Google ve Bing sayfa yapısını değiştirirse toplama kısmı güncelleme gerektirebilir.

---

## 👥 Ekip

| İsim | Görev |
|---|---|
| Selahattin Alper Özdoğan | Veri toplama, model eğitimi |
| Başar Demir | Demo arayüzü, veri toplama |
| Yusuf Uzun | Model eğitimi, rapor |

---

## 📄 Not

Toplanan görseller internetten gelir ve telif hakları sahiplerine aittir. Bu proje eğitim ve araştırma amaçlıdır. Toplanan görselleri yeniden dağıtmadan önce kullanım koşullarını kontrol et.
