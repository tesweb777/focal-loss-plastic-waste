"""Metrik evaluasi: accuracy, macro P/R/F1, per-class recall, confusion matrix."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)

import config


def predict_probs(model, gen, tta=False):
    """Softmax rata-rata atas 4 cerminan bila tta=True (asli, horizontal, vertikal, keduanya).

    Normalisasi hanya menggeser kanal, sehingga mencerminkan tensor ternormalisasi
    setara dengan mencerminkan citra aslinya.
    """
    gen.reset()
    if not tta:
        return model.predict(gen, verbose=0)
    x = np.concatenate([gen[i][0] for i in range(len(gen))], axis=0)
    bs = gen.batch_size
    acc = model.predict(x, verbose=0, batch_size=bs)
    for axes in ((1,), (2,), (1, 2)):
        acc = acc + model.predict(np.ascontiguousarray(np.flip(x, axis=axes)),
                                  verbose=0, batch_size=bs)
    return acc / 4.0


def evaluate_generator(model, gen, tta=False):
    probs = predict_probs(model, gen, tta=tta)
    y_pred = probs.argmax(axis=1)
    y_true = np.asarray(gen.classes)
    labels = list(range(config.NUM_CLASSES))
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "tta": bool(tta),
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "macro_f1": float(np.mean(f)),
        "per_class_recall": {c: float(v) for c, v in zip(config.CLASS_NAMES, r)},
        "per_class_precision": {c: float(v) for c, v in zip(config.CLASS_NAMES, p)},
        "per_class_f1": {c: float(v) for c, v in zip(config.CLASS_NAMES, f)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def plot_confusion_matrix(cm, path, title):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(config.NUM_CLASSES), config.CLASS_NAMES, rotation=30)
    ax.set_yticks(range(config.NUM_CLASSES), config.CLASS_NAMES)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title(title, fontsize=10)
    thr = cm.max() / 2 if cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:g}", ha="center", va="center",
                    color="white" if cm[i, j] > thr else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
