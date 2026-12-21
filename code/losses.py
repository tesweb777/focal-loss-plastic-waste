"""Categorical Cross Entropy (baseline) dan Categorical Focal Loss.

FL = -alpha_c * (1 - p_t)^gamma * log(p_t)   (persamaan 3.2)
alpha_i = N / (K * n_i)                      (balanced class weight, persamaan 3.3)
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras


def balanced_class_weights(labels, num_classes):
    """alpha_i = N / (K * n_i) dari label integer data latih."""
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=num_classes)
    if np.any(counts == 0):
        raise ValueError(f"Ada kelas tanpa sampel pada data latih: {counts}")
    n = counts.sum()
    return (n / (num_classes * counts)).astype("float32")


def class_balanced_weights(labels, num_classes, beta):
    """Bobot class-balanced (Cui et al., 2019): w_i proporsional 1/E_n, E_n = (1-beta^n)/(1-beta),
    dinormalkan agar jumlah bobot = jumlah kelas."""
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=num_classes).astype("float64")
    if np.any(counts == 0):
        raise ValueError(f"Ada kelas tanpa sampel pada data latih: {counts}")
    effective = (1.0 - np.power(beta, counts)) / (1.0 - beta)
    w = 1.0 / effective
    return (w * num_classes / w.sum()).astype("float32")


@keras.utils.register_keras_serializable(package="thesis")
class CategoricalFocalLoss(keras.losses.Loss):
    """Focal loss multikelas dengan vektor alpha per kelas.

    Untuk label one-hot, loss tiap sampel = -alpha[c] * (1-p_c)^gamma * log(p_c)
    dengan c kelas sebenarnya. gamma=0 dan alpha=1 setara dengan categorical
    cross entropy.
    """

    def __init__(self, gamma=2.0, alpha=None, name="categorical_focal_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.gamma = float(gamma)
        self.alpha = None if alpha is None else [float(a) for a in alpha]

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, y_pred.dtype)
        eps = keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
        ce = -y_true * tf.math.log(y_pred)
        modulator = tf.pow(1.0 - y_pred, self.gamma)
        loss = modulator * ce
        if self.alpha is not None:
            loss = loss * tf.constant(self.alpha, dtype=y_pred.dtype)
        return tf.reduce_sum(loss, axis=-1)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"gamma": self.gamma, "alpha": self.alpha})
        return cfg


def build_loss(spec, alpha):
    """Buat loss sesuai spesifikasi skenario (config.EXPERIMENTS)."""
    if spec["loss"] == "cce":
        return keras.losses.CategoricalCrossentropy()
    if spec["loss"] == "focal":
        return CategoricalFocalLoss(gamma=spec["gamma"], alpha=alpha)
    raise ValueError(f"Loss tidak dikenal: {spec['loss']}")
