<div align="center">

# VibraNet

**Klasifikasi Kondisi Bearing dari Sinyal Getaran Mentah dengan 1D-CNN, MLP NumPy dari Nol, & ONNX Runtime**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-1D--CNN-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-CPU_Inference-005CED?logo=onnx&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-automated-0A9EDC?logo=pytest&logoColor=white)

</div>

---

## Apa Itu VibraNet?

**VibraNet** adalah proyek machine learning & deep learning untuk **mendeteksi kerusakan bearing (bantalan) motor industri secara otomatis** hanya dari sinyal getaran mentah (*raw vibration waveform*).

Bayangkan sebuah motor listrik berputar terus-menerus. Ketika salah satu komponen bearing mulai aus atau retak—misalnya cincin dalam (*inner race*), cincin luar (*outer race*), atau bola baja (*ball*)—pola getarannya berubah. VibraNet mengambil potongan sinyal getaran sepanjang **1024 sampel** (~85 milidetik pada 12 kHz), lalu mengklasifikasikannya ke salah satu dari 4 kondisi:

| Kelas | Arti |
|---|---|
| `normal` | Bearing sehat, tidak ada kerusakan |
| `inner_race` | Kerusakan pada cincin dalam bearing |
| `outer_race` | Kerusakan pada cincin luar bearing |
| `bola` | Kerusakan pada elemen gelinding (bola baja) |

### Kenapa Proyek Ini Dibuat?

Alih-alih langsung memakai satu model "kotak hitam", VibraNet membangun **perbandingan jujur dan terukur (benchmark end-to-end)** di atas split bebas kebocoran data (*leakage-free*), mulai dari metode klasik hingga deployment siap pakai:

1. **Baseline Klasik** — Random Forest & XGBoost menggunakan 16 fitur domain (statistik waktu + FFT spektral).
2. **MLP dari Nol (NumPy)** — Forward pass, backpropagation, SGD momentum, dan Adam ditulis manual tanpa framework deep learning, lalu diverifikasi dengan *gradient checking*.
3. **1D-CNN (PyTorch)** — Belajar langsung dari gelombang getaran mentah tanpa ekstraksi fitur manual, lengkap dengan augmentasi sinyal dan eksperimen *ablation*.
4. **ONNX Runtime Export** — Memangkas latensi inferensi CPU dari **0.592 ms → 0.283 ms** per jendela dengan selisih output (*logit*) nyaris nol (`9.54e-07`).
5. **FastAPI Serving & Automated Tests** — API siap pakai di port `8001` lengkap dengan validasi input, CORS, dan suite tes otomatis `pytest`.
6. **Stretch Goals** — Evaluasi generalisasi lintas beban motor, ekspor header C++ **TinyML** untuk mikrokontroler, dan visualisasi interpretabilitas **1D Grad-CAM**.

---

## Arsitektur Pipeline

```mermaid
flowchart LR
    A["Dataset CWRU (.mat)\n12 kHz Drive End"] --> B["Windowing\n1024 sampel (~85 ms)\nnon-overlapping"]
    B --> C["Split Lintas Beban\nTrain: 0 & 2 HP\nVal: 1 HP | Test: 3 HP"]
    C --> D["16 Fitur Domain\n(RMS, Kurtosis, FFT)"]
    C --> E["Gelombang Mentah\n(1 x 1024)"]
    D --> F["Random Forest\nXGBoost"]
    D --> G["MLP NumPy\n(From Scratch)"]
    E --> H["1D-CNN PyTorch\n(+ Augmentasi & Ablation)"]
    H --> I["Export ONNX\n(0.283 ms / window)"]
    H --> J["TinyML Header\n(vibranet_tinyml.h)"]
    H --> K["1D Grad-CAM\nSaliency Plot"]
    I --> L["FastAPI Service\n/health | /benchmark | /predict"]
```

---

## Struktur Folder

```text
VibraNet/
├── data/
│   └── cwru/                        # File .mat dataset CWRU (otomatis diunduh jika belum ada)
├── tests/
│   └── test_vibranet.py             # Tes otomatis: gradient check, split, API, CORS
├── vibranet/
│   ├── __init__.py
│   ├── data.py                      # Download CWRU, windowing, 16 fitur domain, split lintas beban
│   ├── baselines.py                 # Random Forest & XGBoost (+ audit dedup raw.csv opsional)
│   ├── mlp_numpy.py                 # MLP dari nol (NumPy) + gradient check + SGD/Adam
│   ├── cnn_pytorch.py               # Arsitektur VibraCNN1D, augmentasi, training & ablation
│   ├── export_onnx.py               # Export PyTorch -> ONNX & benchmark latensi CPU
│   ├── stretch.py                   # Cross-load matrix, TinyML C++ header, 1D Grad-CAM
│   ├── api.py                       # REST API FastAPI (ONNX Runtime)
│   ├── run_all.py                   # Runner eksperimen end-to-end
│   └── artifacts/                   # Output model, metrik JSON, header C++, dan grafik
│       ├── benchmark_results.json
│       ├── cnn_pytorch.pt
│       ├── confusion_matrices.png
│       ├── gradcam_saliency.png
│       ├── mlp_numpy.npz
│       ├── onnx_norm.npz
│       ├── rf_cwru.joblib
│       ├── vibranet_cnn.onnx
│       ├── vibranet_tinyml.h
│       └── xgb_cwru.joblib
├── .gitignore
├── pyproject.toml
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## Dataset & Split Bebas Kebocoran

- **Sumber**: [Case Western Reserve University (CWRU) Bearing Data Center](https://engineering.case.edu/bearingdatacenter) — 12 kHz Drive End, diameter cacat `0.007"` & `0.021"` ditambah rekaman normal baseline (total 28 file `.mat`). Lisensi: penggunaan akademik/riset publik.
- **Windowing**: jendela non-overlapping **`1024` sampel** (~85 ms per jendela).
- **Split Lintas Beban Motor (*Cross-Load Split*)**:
  Jika data diacak per jendela, potongan sinyal dari rekaman yang sama bisa masuk ke data *train* sekaligus *test* sehingga akurasi menjadi menipu (*data leakage*). VibraNet memisahkan data **secara ketat berdasarkan beban motor (HP)**:
  - **Train** (`0 & 2 HP`): **2.134** jendela
  - **Validation** (`1 HP`): **1.183** jendela
  - **Test** (`3 HP`): **1.188** jendela
- **16 Fitur Domain** (untuk RF, XGBoost, dan MLP NumPy):
  - *Time-domain*: `rms`, `peak_to_peak`, `abs_max`, `std`, `kurtosis`, `skewness`, `crest_factor`, `impulse_factor`, `shape_factor`, `zero_crossing_rate`.
  - *Frequency-domain (FFT)*: `spectral_centroid`, `spectral_bandwidth`, `dominant_freq_hz`, `band_energy_low` (0–1 kHz), `band_energy_mid` (1–3 kHz), `band_energy_high` (≥3 kHz).
- **Audit Kebocoran `data/raw.csv` (Opsional)**: pada pengujian data VibraCheck sebelumnya, ditemukan **220** baris `id_rekaman` duplikat. Setelah deduplikasi (15.000 baris unik), baseline bebas kebocoran menghasilkan RF Macro F1 **0.7710** (Acc `0.8117`) dan XGBoost Macro F1 **0.8040** (Acc `0.8470`).

---

## Cara Kerja Model & Hasil Eksperimen

### 1. Perbandingan Utama (CWRU Test Set — Beban 3 HP)

| Model | Accuracy | Macro F1 | Recall per Kelas (`normal` / `inner` / `outer` / `bola`) | Latensi CPU | Ukuran Model |
|---|---:|---:|---|---:|---:|
| **Random Forest** | 1.0000 | **1.0000** | 1.000 / 1.000 / 1.000 / 1.000 | 112.801 ms | 84.7 KB |
| **XGBoost** | 0.9899 | **0.9874** | 1.000 / 1.000 / 1.000 / 0.949 | 0.672 ms | 75.0 KB |
| **MLP (NumPy)** | 0.9975 | **0.9968** | 1.000 / 0.996 / 1.000 / 0.992 | 0.015 ms | 26.5 KB |
| **1D-CNN (PyTorch)** | 1.0000 | **1.0000** | 1.000 / 1.000 / 1.000 / 1.000 | 0.592 ms | 195.1 KB |
| **1D-CNN (ONNX)** | 1.0000 | **1.0000** | 1.000 / 1.000 / 1.000 / 1.000 | **0.283 ms** | 187.0 KB |

> **Analisis Jujur:** Pada beban 3 HP, **Random Forest** dan **1D-CNN (ONNX)** sama-sama mencapai Macro F1 **1.0000**, namun keduanya memiliki trade-off yang sangat jelas:
> - **Random Forest** sangat akurat pada fitur domain yang sudah dirancang manusia, tetapi lambat di CPU (**112.8 ms** per sampel) karena overhead prediksi banyak pohon secara serial.
> - **MLP (NumPy)** paling ringan (**26.5 KB**) dan tercepat (**0.015 ms**), cocok saat ekstraksi fitur tersedia.
> - **1D-CNN (ONNX)** bekerja **langsung di sinyal mentah** tanpa feature engineering manual, tetap mencapai Macro F1 **1.0000**, dan jauh lebih cepat dari PyTorch murni maupun Random Forest (**0.283 ms** per jendela).

---

### 2. Verifikasi MLP NumPy (Dibangun dari Nol)

Untuk memastikan backpropagation ditulis dengan benar tanpa bug matematis:
- **Gradient Check** (*Central Finite Difference vs Backprop*): max relative error = **`1.53e-06`** (ambang batas `< 1e-5` → **PASS**)
- **SGD + Momentum** Macro F1: `0.9779`
- **Adam** Macro F1: `0.9968`
- **Pembanding `sklearn.MLPClassifier`**: Macro F1 `1.0000` (Accuracy `1.0000`)

---

### 3. Eksperimen Ablation 1D-CNN (PyTorch)

Arsitektur `VibraCNN1D` terdiri dari blok berulang `Conv1d → (BatchNorm1d) → ReLU → MaxPool1d`, diikuti `AdaptiveAvgPool1d(1)` (*Global Average Pooling*), `Dropout(0.2)`, dan `Linear`. Selama training diterapkan augmentasi: *amplitude scaling*, *Gaussian noise*, dan *random circular shift*.

| Konfigurasi | Blok | Kernel | BatchNorm | Jumlah Params | Val Macro F1 (1 HP) | Test Macro F1 (3 HP) |
|---|---:|---:|---|---:|---:|---:|
| **`4blk_k7_bn`** *(dipilih)* | 4 | 7 | `True` | 47.316 | **1.0000** | **1.0000** |
| `3blk_k7_bn` | 3 | 7 | `True` | 18.516 | 1.0000 | 0.9822 |
| `4blk_k15_bn` | 4 | 15 | `True` | 100.692 | 1.0000 | 1.0000 |
| `4blk_k7_nobn` | 4 | 7 | `False` | 47.140 | 0.9968 | 0.9979 |

---

### 4. Paritas Ekspor ONNX

- Selisih logit maksimum (**PyTorch vs ONNX Runtime**): **`9.54e-07`**
- Percepatan latensi CPU per jendela: **0.592 ms → 0.283 ms** (~**2.1× lebih cepat**)

---

### 5. Stretch Goals

#### Generalisasi Lintas Beban (*Leave-Three-Loads-Out*)
Setiap baris hanya dilatih pada **1 beban motor**, lalu diuji pada **3 beban lain** yang belum pernah dilihat:

| Train Load | Test Loads | RF Macro F1 | 1D-CNN Macro F1 |
|---|---|---:|---:|
| `0 HP` | `[1, 2, 3]` | 0.9972 | **1.0000** |
| `1 HP` | `[0, 2, 3]` | 0.9895 | **0.9993** |
| `2 HP` | `[0, 1, 3]` | 0.9933 | **1.0000** |
| `3 HP` | `[0, 1, 2]` | **0.9933** | 0.9532 |

#### TinyML C++ Header
Model 1D-CNN terbaik diekspor menjadi satu file header C++ *self-contained* (bobot Conv1D dengan BatchNorm yang sudah di-*fold*, ReLU, MaxPool, GAP, dan Linear):
- [`vibranet/artifacts/vibranet_tinyml.h`](vibranet/artifacts/vibranet_tinyml.h) (**532.7 KB**)

#### Visualisasi Hasil & Interpretabilitas (1D Grad-CAM)

**Confusion Matrices (5 Model pada Test Set 3 HP):**
![Confusion Matrices](vibranet/artifacts/confusion_matrices.png)

**1D Grad-CAM Saliency (bagian sinyal getaran yang paling diperhatikan CNN):**
![1D Grad-CAM Saliency](vibranet/artifacts/gradcam_saliency.png)

---

## Cara Menjalankan

> **Penting:** Semua perintah wajib dijalankan dari **root folder** `VibraNet/` (bukan dari dalam subfolder `vibranet/`) agar import modul `vibranet.*` terbaca dengan benar.

### 1. Persiapan Environment

```powershell
cd D:\Projek\2026\VibraNet
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Catatan versi Python:** [`pyproject.toml`](pyproject.toml) mensyaratkan Python **`>=3.11`**. Jika kamu menggunakan Python 3.14 dan `pip` gagal menemukan *wheel* untuk `torch` atau `onnxruntime`, buat `.venv` menggunakan **Python 3.11–3.13**.

### 2. Jalankan FastAPI Server (Langsung Pakai)

Karena artefak model (`vibranet_cnn.onnx`, `onnx_norm.npz`, dan `benchmark_results.json`) sudah tersedia di `vibranet/artifacts/`, kamu bisa langsung menjalankan API tanpa training ulang:

```powershell
.\.venv\Scripts\uvicorn.exe vibranet.api:app --port 8001
```

Buka dokumentasi interaktif Swagger UI di: `http://127.0.0.1:8001/docs`

### 3. Jalankan Tes Otomatis

```powershell
.\.venv\Scripts\pytest.exe tests/test_vibranet.py -v
```

### 4. Jalankan Ulang Eksperimen Penuh (Opsional)

Untuk mengulang seluruh pipeline (baseline RF/XGB → MLP NumPy → 1D-CNN + ablation → ONNX export → cross-load matrix → TinyML header → grafik & ringkasan):

```powershell
.\.venv\Scripts\python.exe -m vibranet.run_all
```

> Jika file `data/cwru/*.mat` belum ada, script akan mengunduhnya secara otomatis dari situs resmi CWRU. Tahap audit `data/raw.csv` akan otomatis dilewati bila file tersebut tidak tersedia.

---

## Referensi REST API

Base URL default: `http://127.0.0.1:8001`

| Method | Endpoint | Deskripsi |
|---|---|---|
| `GET` | `/health` | Cek status server dan kesiapan ONNX Runtime |
| `GET` | `/benchmark` | Mengembalikan seluruh isi `benchmark_results.json` |
| `POST` | `/predict` | Prediksi kondisi bearing dari 1 jendela sinyal (**tepat 1024 angka float**) |

### Contoh Request `POST /predict` (PowerShell)

```powershell
$signal = 0..1023 | ForEach-Object { [Math]::Sin($_ * 0.1) }
$body = @{ signal = $signal } | ConvertTo-Json -Compress
Invoke-RestMethod -Uri "http://127.0.0.1:8001/predict" -Method Post -ContentType "application/json" -Body $body
```

### Contoh Response

```json
{
  "predicted_class": "normal",
  "confidence": 0.9984,
  "probabilities": {
    "normal": 0.9984,
    "inner_race": 0.0007,
    "outer_race": 0.0005,
    "bola": 0.0004
  },
  "latency_ms": 0.412,
  "backend": "onnxruntime"
}
```

> Jika panjang array `signal` bukan `1024`, API akan menolak request dengan status **`422 Unprocessable Entity`**.

---

## Ringkasan Teknis

- **Model utama**: `VibraCNN1D` (4 blok Conv1D, kernel 7, BatchNorm, GAP, 47.316 parameter) yang diekspor ke ONNX Runtime CPU.
- **Validasi ketat**: bebas kebocoran lintas beban motor + unit test gradient check NumPy MLP (`max_rel_error = 1.53e-06`).
- **Keterlacakan**: seluruh metrik numerik tersimpan di [`vibranet/artifacts/benchmark_results.json`](vibranet/artifacts/benchmark_results.json).
