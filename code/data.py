"""Persiapan dataset (subset 50:35:15, stratified split 70/15/15) dan generator."""
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy import ndimage
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator

import config

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ------------------------------------------------------------------ util
def infer_class(path: Path, root: Path):
    """Tebak kelas dari nama folder terdekat (bottle / cup / bag)."""
    parts = [p.lower() for p in path.relative_to(root).parts[:-1]]
    # Kata kunci Inggris + Indonesia (mis. "100MEDIA botol", "kantong plastik", "gelas")
    keywords = (
        ("Bottle", ("bottle", "botol")),
        ("Cup", ("cup", "gelas")),
        ("Plastic Bag", ("bag", "kantong", "kresek")),
    )
    for part in reversed(parts):
        for cls, words in keywords:
            if any(w in part for w in words):
                return cls
    return None


def scan_images(root: Path):
    by_class = {c: [] for c in config.CLASS_NAMES}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMG_EXT:
            c = infer_class(p, root)
            if c:
                by_class[c].append(p)
    return by_class


def _copy(files_labels, out_root: Path):
    for i, (p, c) in enumerate(files_labels):
        dst = out_root / c
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst / f"{i:05d}_{p.name}")


# ------------------------------------------------------------------ dataset publik
def prepare_public_dataset(raw_dir, out_dir, counts=None, split=None, seed=None, overwrite=False,
                           priority_tag=None, priority_frac=0.5):
    """Kurasi subset (default 500/350/150) lalu stratified split 70/15/15.

    priority_tag: bila diisi (mis. "taco_"), berkas yang namanya memuat penanda itu
    diambil lebih dulu. Dipakai agar citra domain lapangan tidak tenggelam oleh
    foto katalog.
    priority_frac: batas atas porsi berkas prioritas per kelas (default 0.5). Tanpa
    batas ini, kelas berkuota kecil (Plastic Bag = 150) bisa terisi 100% oleh citra
    prioritas sehingga domain katalog hilang sama sekali.
    """
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    counts = counts or config.SUBSET_COUNTS
    split = split or config.SPLIT
    seed = config.SEED if seed is None else seed

    if out_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{out_dir} sudah ada. Gunakan --overwrite untuk membuat ulang.")
        shutil.rmtree(out_dir)

    by_class = scan_images(raw_dir)
    print("Citra ditemukan di dataset mentah:", {c: len(v) for c, v in by_class.items()})

    rng = random.Random(seed)
    items = []
    for c in config.CLASS_NAMES:
        files = by_class[c]
        if len(files) < counts[c]:
            raise ValueError(
                f"Kelas {c}: butuh {counts[c]} citra, hanya ditemukan {len(files)} di {raw_dir}. "
                "Periksa nama folder (harus mengandung 'bottle', 'cup', atau 'bag')."
            )
        if priority_tag:
            prio = [p for p in files if priority_tag in p.name]
            rest = [p for p in files if priority_tag not in p.name]
            rng.shuffle(prio)
            cap = min(len(prio), int(round(counts[c] * priority_frac)))
            cap = min(cap, counts[c], len(prio))
            # bila berkas non-prioritas tak cukup, naikkan porsi prioritas
            cap = max(cap, counts[c] - len(rest))
            take = prio[:cap]
            n_prio = len(take)
            take = take + rng.sample(rest, counts[c] - n_prio)
            print(f"  {c}: {n_prio} '{priority_tag}' (lapangan) + {counts[c] - n_prio} katalog")
        else:
            take = rng.sample(files, counts[c])
        items += [(p, c) for p in take]

    paths = [p for p, _ in items]
    labels = [c for _, c in items]
    holdout = split[1] + split[2]
    tr_p, tmp_p, tr_l, tmp_l = train_test_split(
        paths, labels, test_size=holdout, stratify=labels, random_state=seed)
    va_p, te_p, va_l, te_l = train_test_split(
        tmp_p, tmp_l, test_size=split[2] / holdout, stratify=tmp_l, random_state=seed)

    rows = []
    for name, ps, ls in (("train", tr_p, tr_l), ("val", va_p, va_l), ("test", te_p, te_l)):
        _copy(list(zip(ps, ls)), out_dir / name)
        rows += [{"split": name, "class": l, "source": str(p)} for p, l in zip(ps, ls)]
    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_dir / "manifest.csv", index=False)
    print("\nDistribusi per split:")
    print(pd.crosstab(manifest["split"], manifest["class"], margins=True))
    return manifest


def prepare_real_world(raw_dir, out_dir, overwrite=False, adapt_frac=0.0, seed=None,
                       adapt_dir=None):
    """Salin dataset real-world ke data/real_world/<kelas>/.

    adapt_frac > 0 menjalankan Protokol B (adaptasi domain): sebagian foto
    real-world dipisahkan secara stratified ke adapt_dir untuk ditambahkan ke data
    latih, sisanya tetap menjadi himpunan uji eksternal. Pemisahan memakai seed
    tetap sehingga foto uji tidak pernah ikut melatih model pada run mana pun.
    """
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    seed = config.SEED if seed is None else seed
    for d in (out_dir, Path(adapt_dir) if adapt_dir else None):
        if d and d.exists():
            if not overwrite:
                raise FileExistsError(f"{d} sudah ada. Gunakan --overwrite.")
            shutil.rmtree(d)

    by_class = scan_images(raw_dir)
    if adapt_frac <= 0:
        for c, files in by_class.items():
            _copy([(p, c) for p in files], out_dir)
        print("Dataset real-world:", {c: len(v) for c, v in by_class.items()})
        return

    rng = random.Random(seed)
    adapt_dir = Path(adapt_dir)
    n_adapt, n_test = {}, {}
    for c, files in by_class.items():
        files = sorted(files)
        rng.shuffle(files)
        k = int(round(len(files) * adapt_frac))
        _copy([(p, c) for p in files[:k]], adapt_dir)
        _copy([(p, c) for p in files[k:]], out_dir)
        n_adapt[c], n_test[c] = k, len(files) - k
    print(f"Protokol B (adapt_frac={adapt_frac}) -> adaptasi: {n_adapt} | uji: {n_test}")


def merge_into_train(src_dir, train_dir, tag="rw_"):
    """Tambahkan citra adaptasi domain ke split train dataset publik."""
    src_dir, train_dir = Path(src_dir), Path(train_dir)
    n = 0
    for c in config.CLASS_NAMES:
        d = src_dir / c
        if not d.exists():
            continue
        dst = train_dir / c
        dst.mkdir(parents=True, exist_ok=True)
        for p in sorted(d.iterdir()):
            shutil.copy2(p, dst / f"{tag}{p.name}")
            n += 1
    print(f"{n} citra adaptasi ditambahkan ke {train_dir}")


# ------------------------------------------------------------------ generator
def imagenet_preprocess(x):
    if config.PREPROCESS == "caffe":
        return x.astype("float32")[..., ::-1] - config.CAFFE_MEAN_BGR
    x = x.astype("float32") / 255.0
    return (x - config.IMAGENET_MEAN) / config.IMAGENET_STD


# ------------------------------------------------------- augmentasi domain (katalog -> lapangan)
_AUG_RNG = np.random.default_rng(0)


def set_aug_seed(seed):
    """RNG terpisah agar augmentasi domain ikut reproducible per run."""
    global _AUG_RNG
    _AUG_RNG = np.random.default_rng(seed)


def _texture(h, w, rng):
    """Latar sintetis bertekstur (meniru lantai/tanah/meja) pengganti latar studio."""
    # Variasi utama pada luminansi (lantai/tanah/meja umumnya netral), rona warna kecil.
    # Dibangkitkan pada 16x16 lalu di-upsample bicubic: jauh lebih murah daripada
    # menapis citra penuh, dan cukup menyerupai gradasi latar alami.
    base = np.clip(rng.uniform(40, 195) + rng.normal(0, 10, size=3), 20, 235)
    low = rng.normal(0, 1, size=(16, 16, 1)) + rng.normal(0, 0.12, size=(16, 16, 3))
    low = base + low * rng.uniform(12, 50)
    tex = np.asarray(Image.fromarray(np.clip(low, 0, 255).astype("uint8"))
                     .resize((w, h), Image.BICUBIC), dtype="float32")
    tex += rng.normal(0, rng.uniform(2, 12), size=(h, w, 1))      # butiran sensor
    return np.clip(tex, 0, 255).astype("float32")


def _replace_background(img, rng):
    """Ganti latar studio dengan tekstur acak.

    Latar diambil lewat flood-fill dari tepi citra (komponen terhubung ke bingkai),
    bukan sekadar ambang warna, agar objek bening yang warnanya mirip latar putih
    tidak ikut terhapus.
    """
    h, w, _ = img.shape
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]], axis=0)
    bg = border.mean(0)
    if bg.min() < 165 or border.std(0).mean() > 25:
        return img                                    # bukan foto katalog/studio
    lab, n = ndimage.label(np.abs(img - bg).max(-1) < 32)
    if n == 0:
        return img
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    edge = edge[edge > 0]
    if edge.size == 0:
        return img
    mask = np.isin(lab, edge)
    frac = float(mask.mean())
    if frac < 0.08 or frac > 0.98:                    # objek terlalu besar/kecil -> lewati
        return img
    m = ndimage.gaussian_filter(mask.astype("float32"), 1.0)[..., None]  # tepi halus
    return img * (1.0 - m) + _texture(h, w, rng) * m


def _zoom_out(img, rng):
    """Perkecil objek dan tempel pada kanvas bertekstur (objek jauh / banyak latar)."""
    h, w, _ = img.shape
    s = float(rng.uniform(0.65, 0.95))
    nh, nw = max(8, int(h * s)), max(8, int(w * s))
    small = np.asarray(Image.fromarray(np.clip(img, 0, 255).astype("uint8"))
                       .resize((nw, nh), Image.BILINEAR), dtype="float32")
    canvas = _texture(h, w, rng)
    y, x = int(rng.integers(0, h - nh + 1)), int(rng.integers(0, w - nw + 1))
    pad = np.zeros((h, w), dtype="float32")
    pad[y:y + nh, x:x + nw] = 1.0
    patch = canvas.copy()
    patch[y:y + nh, x:x + nw] = small
    m = ndimage.gaussian_filter(pad, 1.5)[..., None]   # tepi tempelan dilunakkan
    return canvas * (1.0 - m) + patch * m


def _color_jitter(img, rng):
    img = img * rng.uniform(0.85, 1.15, size=3)                  # white balance
    g = img.mean(-1, keepdims=True)
    img = g + (img - g) * rng.uniform(0.45, 1.45)                # saturasi
    m = img.mean()
    img = m + (img - m) * rng.uniform(0.70, 1.35)                # kontras
    return np.clip(img, 0, 255)


def _blur(img, rng):
    pil = Image.fromarray(np.clip(img, 0, 255).astype("uint8"))
    pil = pil.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.4, 2.0))))
    return np.asarray(pil, dtype="float32")


def _cutout(img, rng):
    h, w, _ = img.shape
    for _ in range(int(rng.integers(1, 3))):
        ch, cw = int(h * rng.uniform(0.10, 0.28)), int(w * rng.uniform(0.10, 0.28))
        y, x = int(rng.integers(0, h - ch)), int(rng.integers(0, w - cw))
        img[y:y + ch, x:x + cw] = _texture(ch, cw, rng)   # oklusi menyerupai benda lain
    return img


def domain_augment(img, rng=None):
    """Augmentasi fotometrik + latar untuk memperkecil jarak domain katalog -> lapangan."""
    rng = _AUG_RNG if rng is None else rng
    p = config.DOMAIN_AUG_P
    img = np.array(img, dtype="float32")              # selalu salin (operasi in-place aman)
    if rng.random() < p["rot90"]:
        k = int(rng.integers(0, 4))
        if k:
            img = np.ascontiguousarray(np.rot90(img, k))
    if rng.random() < p["bg"]:
        img = _replace_background(img, rng)
    if rng.random() < p["zoom_out"]:
        img = _zoom_out(img, rng)
    if rng.random() < p["jitter"]:
        img = _color_jitter(img, rng)
    if rng.random() < p["gray"]:
        img = np.repeat(img.mean(-1, keepdims=True), 3, axis=-1)
    if rng.random() < p["blur"]:
        img = _blur(img, rng)
    if rng.random() < p["noise"]:
        img = img + rng.normal(0, rng.uniform(2, 14), size=img.shape)
    if rng.random() < p["cutout"]:
        img = _cutout(img, rng)
    return np.clip(img, 0, 255).astype("float32")


def train_preprocess(x):
    """Dipakai generator latih: augmentasi domain lalu normalisasi."""
    if getattr(config, "DOMAIN_AUG", False):
        x = domain_augment(x)
    return imagenet_preprocess(x)


def make_train_generator(directory, seed, batch_size=None):
    set_aug_seed(seed)
    gen = ImageDataGenerator(preprocessing_function=train_preprocess, **config.AUGMENTATION)
    return gen.flow_from_directory(
        directory, target_size=config.IMG_SIZE, classes=config.CLASS_NAMES,
        class_mode="categorical", batch_size=batch_size or config.BATCH_SIZE,
        shuffle=True, seed=seed)


def make_eval_generator(directory, batch_size=None):
    """Tanpa augmentasi, tanpa shuffle (urutan prediksi = urutan label)."""
    gen = ImageDataGenerator(preprocessing_function=imagenet_preprocess)
    return gen.flow_from_directory(
        directory, target_size=config.IMG_SIZE, classes=config.CLASS_NAMES,
        class_mode="categorical", batch_size=batch_size or config.BATCH_SIZE,
        shuffle=False)
