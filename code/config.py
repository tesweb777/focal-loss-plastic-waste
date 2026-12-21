"""Konfigurasi terpusat penelitian (mengacu pada Bab III proposal tesis).

Analisis Pengaruh Parameter Focal Loss terhadap Kinerja CNN pada
Klasifikasi Sampah Plastik Multikelas Tidak Seimbang.
"""
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

# ---------------------------------------------------------------- Dataset
# Urutan kelas dikunci agar indeks label & vektor alpha selalu konsisten.
CLASS_NAMES = ["Bottle", "Cup", "Plastic Bag"]
NUM_CLASSES = len(CLASS_NAMES)
IMG_SIZE = (224, 224)

# Tabel III.1: subset dataset publik dengan rasio 50:35:15
SUBSET_COUNTS = {"Bottle": 500, "Cup": 350, "Plastic Bag": 150}
# Stratified split train/val/test
SPLIT = (0.70, 0.15, 0.15)
SEED = 42

# ---------------------------------------------------------------- Preprocessing
# Normalisasi statistik ImageNet (piksel/255 lalu (x-mean)/std).
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype="float32")
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype="float32")
# "imagenet": (x/255 - mean)/std  -> sesuai Bab III (default)
# "caffe"   : RGB->BGR, kurangi mean (gaya bobot ResNet50 bawaan Keras), untuk uji pembanding
PREPROCESS = "imagenet"
CAFFE_MEAN_BGR = np.array([103.939, 116.779, 123.68], dtype="float32")

# Augmentasi geometrik (hanya training set) - Tabel parameter Data Augmentation.
# rotation_range tetap moderat; rotasi 90 derajat ditangani lossless oleh domain_augment.
AUGMENTATION = dict(
    rotation_range=25,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.25,
    brightness_range=[0.75, 1.3],
    horizontal_flip=True,
    vertical_flip=True,
    fill_mode="reflect",
)

# ---------------------------------------------------------------- Augmentasi domain
# Dataset latih (TrashBox) didominasi foto katalog: objek tegak, latar putih/polos.
# Data uji eksternal berupa foto lapangan: objek tergeletak, latar lantai bertekstur.
# Augmentasi berikut mempersempit jarak domain tersebut dan diterapkan identik
# pada seluruh skenario E1-E5 sehingga perbandingan loss tetap adil.
DOMAIN_AUG = True
# Sejak citra TACO (domain lapangan) masuk ke data latih, variasi domain sudah
# datang dari datanya sendiri. Dosis augmentasi sintetis diturunkan agar model
# tidak underfitting (gejalanya: akurasi latih < akurasi validasi).
# Penggantian latar tetap tinggi karena hanya aktif pada foto katalog berlatar polos.
DOMAIN_AUG_P = dict(
    rot90=1.0,      # orientasi bebas (objek tergeletak), tanpa artefak pengisian
    bg=0.75,        # ganti latar putih studio dengan tekstur acak
    zoom_out=0.15,  # objek mengecil, porsi latar bertambah
    jitter=0.60,    # white balance, saturasi, kontras
    gray=0.05,
    blur=0.15,      # fokus/goyang kamera ponsel
    noise=0.20,     # derau sensor
    cutout=0.15,    # oklusi sebagian (objek bertumpuk di bank sampah)
)

# Test-time augmentation: rata-rata softmax atas 4 cerminan (asli, h, v, hv).
USE_TTA = True

# ---------------------------------------------------------------- Model & training (Tabel III.5)
BATCH_SIZE = 32
DROPOUT_RATE = 0.5
LR_STAGE1 = 1e-4          # tahap 1: backbone dibekukan
LR_STAGE2 = 1e-5          # tahap 2: fine-tuning
# Layer awal yang dibuka pada tahap 2. 143 = blok conv5 saja (rancangan awal);
# 80 = conv4 + conv5. Dinaikkan karena dataset gabungan (katalog + lapangan) jauh
# lebih beragam sehingga conv5 saja membuat model underfitting
# (gejala: akurasi latih masih di bawah akurasi validasi saat epoch habis).
FINE_TUNE_FROM = 80
# Tahap 1 maupun tahap 2 sebelumnya terhenti saat kurva masih menanjak.
EPOCHS_STAGE1 = 30
EPOCHS_STAGE2 = 45
EARLY_STOP_PATIENCE = 10
RLROP_FACTOR = 0.5
RLROP_PATIENCE = 5
RLROP_MIN_LR = 1e-7

# Metrik yang dipantau early stopping / checkpoint / penurunan LR.
# Memakai macro-F1 validasi, bukan val_loss, karena dua alasan:
#  (1) skala loss berbeda antar skenario (CCE vs focal gamma 1-5), sehingga
#      val_loss membuat aturan berhenti tidak setara antar E1-E5;
#  (2) macro-F1 adalah metrik utama penelitian, dan val_loss terbaik ternyata
#      tidak berimpit dengan kinerja klasifikasi terbaik.
MONITOR = "val_macro_f1"
MONITOR_MODE = "max"

# Setiap skenario dijalankan 3 kali. Pembagian data tetap seed 42 (SEED di atas);
# seed per run hanya mengatur inisialisasi head, urutan batch, augmentasi, dropout.
# Catatan: dengan seed sama [42,42,42] hasil di GPU Kaggle identik (std = 0),
# sehingga digunakan tiga seed berbeda agar rata-rata ± std bermakna.
N_RUNS = 3
RUN_SEEDS = [42, 43, 44, 45, 46]   # N_RUNS tetap 3 -> perilaku semula; seed 45-46 dipakai via --run_start 4 --runs 5

# ---------------------------------------------------------------- Skenario eksperimen (Tabel III.4)
EXPERIMENTS = {
    # Kontrol pengisolasi: focal dengan gamma=0 identik dengan cross entropy berbobot
    # alpha. Tanpa skenario ini, perbandingan E1 vs E2-E5 mencampur pengaruh alpha
    # (pembobotan kelas) dengan pengaruh gamma (pemfokusan contoh sulit).
    "E0": {"loss": "focal", "gamma": 0.0, "label": "CE + alpha (g=0)"},
    "E1": {"loss": "cce", "gamma": None, "label": "Cross Entropy"},
    "E2": {"loss": "focal", "gamma": 1.0, "label": "Focal g=1"},
    "E3": {"loss": "focal", "gamma": 2.0, "label": "Focal g=2"},
    "E4": {"loss": "focal", "gamma": 3.0, "label": "Focal g=3"},
    "E5": {"loss": "focal", "gamma": 5.0, "label": "Focal g=5"},

    # ---- Eksperimen alpha (revisi naskah). Kunci "alpha": "balanced" (default, N/(K n_i)),
    # "none" (alpha = 1) atau "cb" (effective number, Cui et al. 2019, butuh "beta").
    # F1-F4: bentuk dasar Lin et al. (2017) tanpa alpha; gamma=0 tanpa alpha = E1 (CCE).
    "F1": {"loss": "focal", "gamma": 1.0, "alpha": "none", "label": "Focal g=1 tanpa alpha"},
    "F2": {"loss": "focal", "gamma": 2.0, "alpha": "none", "label": "Focal g=2 tanpa alpha"},
    "F3": {"loss": "focal", "gamma": 3.0, "alpha": "none", "label": "Focal g=3 tanpa alpha"},
    "F4": {"loss": "focal", "gamma": 5.0, "alpha": "none", "label": "Focal g=5 tanpa alpha"},
    # G1-G4: alpha class-balanced (effective number), gamma 0 vs 2 pada dua kekuatan beta.
    "G1": {"loss": "focal", "gamma": 0.0, "alpha": "cb", "beta": 0.99,  "label": "CB b=0.99 g=0"},
    "G2": {"loss": "focal", "gamma": 2.0, "alpha": "cb", "beta": 0.99,  "label": "CB b=0.99 g=2"},
    "G3": {"loss": "focal", "gamma": 0.0, "alpha": "cb", "beta": 0.999, "label": "CB b=0.999 g=0"},
    "G4": {"loss": "focal", "gamma": 2.0, "alpha": "cb", "beta": 0.999, "label": "CB b=0.999 g=2"},
}
