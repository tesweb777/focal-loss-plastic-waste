"""Agregasi hasil (rata-rata +- std dari 3 run), tabel CSV/Markdown, dan grafik."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

METRICS = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
SETS = {
    "public_test": "Test Publik (internal)",
    "real_world": "Real-World (generalisasi)",
    # Ablasi: hasil tanpa test-time augmentation (hanya ada bila --tta on)
    "public_test_plain": "Test Publik (internal) - tanpa TTA",
    "real_world_plain": "Real-World (generalisasi) - tanpa TTA",
}


def load_runs(results_dir):
    rows = []
    for f in sorted(Path(results_dir).glob("E*/run*/metrics.json")):
        rows.append(json.loads(f.read_text()))
    return rows


def flat_table(runs, split):
    recs = []
    for r in runs:
        if split not in r:
            continue
        m = r[split]
        rec = {"experiment": r["experiment"], "run": r["run"]}
        rec.update({k: m[k] for k in METRICS})
        rec.update({f"recall_{c}": m["per_class_recall"][c] for c in config.CLASS_NAMES})
        recs.append(rec)
    return pd.DataFrame(recs)


def summarize(df):
    cols = [c for c in df.columns if c not in ("experiment", "run")]
    g = df.groupby("experiment")[cols]
    mean, std = g.mean(), g.std(ddof=1).fillna(0.0)
    return mean, std


def fmt_table(mean, std, cols):
    out = pd.DataFrame(index=mean.index)
    for c in cols:
        out[c] = [f"{m:.4f} ± {s:.4f}" for m, s in zip(mean[c], std[c])]
    out.insert(0, "Skenario", [config.EXPERIMENTS[e]["label"] for e in mean.index])
    return out


def bar_with_err(mean, std, cols, titles, path, title):
    exps = list(mean.index)
    x = np.arange(len(exps))
    w = 0.8 / len(cols)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for i, (c, t) in enumerate(zip(cols, titles)):
        ax.bar(x + i * w - 0.4 + w / 2, mean[c], w, yerr=std[c], capsize=3, label=t)
    ax.set_xticks(x, [config.EXPERIMENTS[e]["label"] for e in exps])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Nilai")
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=len(cols))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def mean_confusion(runs, split, out_path, title):
    exps = sorted({r["experiment"] for r in runs if split in r})
    if not exps:
        return
    fig, axes = plt.subplots(1, len(exps), figsize=(3.6 * len(exps), 3.6), squeeze=False)
    for ax, e in zip(axes[0], exps):
        cms = [np.array(r[split]["confusion_matrix"]) for r in runs
               if r["experiment"] == e and split in r]
        cm = np.mean(cms, axis=0)
        ax.imshow(cm, cmap="Blues")
        ax.set_title(config.EXPERIMENTS[e]["label"], fontsize=9)
        ax.set_xticks(range(3), config.CLASS_NAMES, rotation=40, fontsize=7)
        ax.set_yticks(range(3), config.CLASS_NAMES, fontsize=7)
        thr = cm.max() / 2 if cm.max() else 0
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]:.1f}", ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > thr else "black")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def training_curves(results_dir, out_path):
    """Kurva validasi run 1. Pakai macro-F1 bila tersedia: skalanya sama untuk semua
    fungsi loss, sedangkan val_loss tidak sebanding antara CCE dan focal."""
    col = "val_loss"
    for e in config.EXPERIMENTS:
        f = Path(results_dir) / e / "run1" / "history.csv"
        if f.exists() and "val_macro_f1" in pd.read_csv(f, nrows=1).columns:
            col = "val_macro_f1"
        break
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for e in config.EXPERIMENTS:
        f = Path(results_dir) / e / "run1" / "history.csv"
        if f.exists():
            h = pd.read_csv(f)
            if col in h:
                ax.plot(range(1, len(h) + 1), h[col], label=config.EXPERIMENTS[e]["label"])
    ax.set_xlabel("Epoch (tahap 1 + tahap 2)")
    ax.set_ylabel("Macro-F1 validasi" if col == "val_macro_f1" else "Validation loss")
    ax.set_title(f"Kurva {col} (run 1)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default=str(config.RESULTS_DIR))
    a = ap.parse_args()
    res = Path(a.results_dir)
    runs = load_runs(res)
    if not runs:
        raise SystemExit(f"Tidak ada metrics.json di {res}. Jalankan run_experiments.py dulu.")

    out = res / "report"
    out.mkdir(exist_ok=True)
    md = ["# Ringkasan Hasil Eksperimen\n",
          "Nilai = rata-rata ± simpangan baku sampel dari run yang tersedia per skenario.\n"]

    for split, name in SETS.items():
        df = flat_table(runs, split)
        if df.empty:
            continue
        df.to_csv(out / f"all_runs_{split}.csv", index=False)
        mean, std = summarize(df)
        mean.to_csv(out / f"summary_mean_{split}.csv")
        std.to_csv(out / f"summary_std_{split}.csv")

        n_runs = df.groupby("experiment").size()
        md.append(f"\n## {name}\n")
        md.append(f"Jumlah run per skenario: {n_runs.to_dict()}\n")
        md.append("\n### Metrik keseluruhan\n")
        md.append(fmt_table(mean, std, METRICS).to_markdown(index=False))
        rc = [f"recall_{c}" for c in config.CLASS_NAMES]
        md.append("\n\n### Per-class recall\n")
        t = fmt_table(mean, std, rc)
        t.columns = ["Skenario"] + config.CLASS_NAMES
        md.append(t.to_markdown(index=False))

        focal = mean[mean.index != "E1"]
        if not focal.empty:
            best = focal.sort_values(["macro_f1", "macro_recall"], ascending=False).index[0]
            md.append(f"\n\n**γ terbaik ({name}) berdasarkan macro-F1 (tie-break macro-recall): "
                      f"{config.EXPERIMENTS[best]['label']}** "
                      f"(macro-F1 = {mean.loc[best, 'macro_f1']:.4f}, "
                      f"macro-recall = {mean.loc[best, 'macro_recall']:.4f})\n")
            # Bandingkan eksplisit dengan baseline, dan uji apakah selisihnya berarti.
            if "E1" in mean.index:
                d = mean.loc[best, "macro_f1"] - mean.loc["E1", "macro_f1"]
                pooled = float(np.hypot(std.loc[best, "macro_f1"], std.loc["E1", "macro_f1"]))
                verdict = ("LEBIH TINGGI dari" if d > 0 else "LEBIH RENDAH dari") if abs(d) > 1e-9 \
                    else "SAMA DENGAN"
                sig = "di dalam rentang simpangan baku (tidak dapat diklaim berbeda)" \
                    if abs(d) <= pooled else "di luar rentang simpangan baku gabungan"
                md.append(f"\nPembanding baseline: macro-F1 skenario terbaik {verdict} "
                          f"E1 Cross Entropy sebesar {abs(d):.4f}; selisih ini {sig} "
                          f"(σ gabungan = {pooled:.4f}, n = {int(n_runs.min())} run per skenario).\n")

        bar_with_err(mean, std, ["macro_precision", "macro_recall", "macro_f1"],
                     ["Macro Precision", "Macro Recall", "Macro F1"],
                     out / f"macro_metrics_{split}.png", f"Metrik macro - {name}")
        bar_with_err(mean, std, rc, config.CLASS_NAMES,
                     out / f"per_class_recall_{split}.png", f"Per-class recall - {name}")
        mean_confusion(runs, split, out / f"confusion_mean_{split}.png",
                       f"Rata-rata confusion matrix - {name}")

    training_curves(res, out / "val_loss_curves.png")
    (out / "ringkasan_hasil.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\nLaporan tersimpan di: {out}")


if __name__ == "__main__":
    main()
