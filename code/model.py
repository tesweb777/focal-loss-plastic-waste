"""ResNet50 transfer learning: GAP -> Dropout(0.5) -> Dense(3, softmax)."""
from tensorflow import keras
from tensorflow.keras import layers

import config


def build_model(weights="imagenet"):
    """Kembalikan (model, base). weights='imagenet' atau None (untuk uji cepat)."""
    base = keras.applications.ResNet50(
        include_top=False,
        weights=weights,
        input_shape=(*config.IMG_SIZE, 3),
    )
    inputs = keras.Input(shape=(*config.IMG_SIZE, 3))
    # training=False: BatchNorm tetap mode inferensi (statistik ImageNet terjaga)
    # pada tahap 1 maupun fine-tuning.
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(config.DROPOUT_RATE)(x)
    outputs = layers.Dense(config.NUM_CLASSES, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="resnet50_waste")
    return model, base


def freeze_backbone(base):
    """Tahap 1: seluruh backbone dibekukan."""
    base.trainable = False


def unfreeze_conv5(base, start=config.FINE_TUNE_FROM):
    """Tahap 2: buka layer start..akhir (blok conv5); layer awal tetap beku."""
    base.trainable = True
    for layer in base.layers[:start]:
        layer.trainable = False
