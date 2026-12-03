"""MobileNet-based classifier for tomato leaf disease."""
from __future__ import annotations

from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from ml.config import ARTIFACT_DIR, Config

BACKBONES = {
    "MobileNetV3Small": keras.applications.MobileNetV3Small,
    "MobileNetV3Large": keras.applications.MobileNetV3Large,
    "MobileNetV2": keras.applications.MobileNetV2,
}


class SparseCategoricalCrossentropySmooth(keras.losses.Loss):
    """Sparse categorical CE with label smoothing (Keras 3 compatible)."""

    def __init__(self, label_smoothing: float = 0.0, name: str = "sparse_ce_smooth", **kwargs):
        super().__init__(name=name, **kwargs)
        self.label_smoothing = float(label_smoothing)

    def get_config(self):
        config = super().get_config()
        config.update({"label_smoothing": self.label_smoothing})
        return config

    def call(self, y_true, y_pred):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        num_classes = tf.shape(y_pred)[-1]
        onehot = tf.one_hot(y_true, num_classes, dtype=y_pred.dtype)
        if self.label_smoothing > 0:
            onehot = onehot * (1.0 - self.label_smoothing) + self.label_smoothing / tf.cast(
                num_classes, y_pred.dtype
            )
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0)
        return -tf.reduce_sum(onehot * tf.math.log(y_pred), axis=-1)


def _augmentation() -> keras.Sequential:
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.12),
            layers.RandomContrast(0.12),
            layers.RandomBrightness(0.10),
        ],
        name="augmentation",
    )


def build_model(cfg: Config, num_classes: int, augment: bool = True) -> keras.Model:
    if cfg.backbone not in BACKBONES:
        raise ValueError(f"Unsupported backbone {cfg.backbone}. Choose from {list(BACKBONES)}")

    inputs = keras.Input(shape=(cfg.img_size, cfg.img_size, 3), name="image")
    x = _augmentation()(inputs) if augment else inputs

    if cfg.backbone == "MobileNetV2":
        x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="preprocess")(x)
        base = keras.applications.MobileNetV2(
            input_shape=(cfg.img_size, cfg.img_size, 3),
            include_top=False,
            weights="imagenet",
        )
    else:
        # V3 variants include their own rescaling/normalisation layer.
        base = BACKBONES[cfg.backbone](
            input_shape=(cfg.img_size, cfg.img_size, 3),
            include_top=False,
            weights="imagenet",
        )

    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(cfg.dropout, name="dropout_1")(x)
    x = layers.Dense(cfg.dense_units, activation="relu", name="embedding")(x)
    x = layers.Dropout(cfg.dropout / 2, name="dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32", name="predictions")(x)

    model = keras.Model(inputs, outputs, name=f"tomato_{cfg.backbone.lower()}")
    return model


def compile_model(model: keras.Model, lr: float, label_smoothing: float = 0.0) -> keras.Model:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss=SparseCategoricalCrossentropySmooth(label_smoothing),
        metrics=["accuracy"],
    )
    return model


def unfreeze_top(model: keras.Model, n_layers: int = 40) -> keras.Model:
    """Unfreeze the last n_layers of the backbone, keeping BatchNorm frozen."""
    # Look up by name: the Keras 3 `tf.keras` shim can break isinstance checks.
    base = next((layer for layer in model.layers if layer.name.lower().startswith("mobilenet")), None)
    if base is None or not hasattr(base, "layers"):
        names = [layer.name for layer in model.layers]
        raise RuntimeError(f"Backbone not found in model. Layers: {names}")

    base.trainable = True
    for layer in base.layers[: max(0, len(base.layers) - n_layers)]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    print(f"[model] fine-tuning last {n_layers} of {len(base.layers)} backbone layers")
    return model


def callbacks(cfg: Config, run_dir: Path = ARTIFACT_DIR) -> list[keras.callbacks.Callback]:
    run_dir.mkdir(parents=True, exist_ok=True)
    return [
        keras.callbacks.ModelCheckpoint(
            str(cfg.best_model_path), monitor="val_accuracy", mode="max", save_best_only=True, verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", mode="max", patience=cfg.early_stop_patience, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7, verbose=1),
        keras.callbacks.CSVLogger(str(run_dir / "training_log.csv")),
        keras.callbacks.TerminateOnNaN(),
    ]


def inference_model(model: keras.Model) -> keras.Model:
    """Rebuild the graph without training-only augmentation layers.

    Random flip/rotation/zoom/contrast layers are no-ops at inference, but they
    add unsupported ops to the TFLite conversion. This shares the trained
    weights and yields a clean mobile graph.
    """
    inputs = keras.Input(shape=model.input_shape[1:], name="image")
    x = inputs
    for layer in model.layers:
        if isinstance(layer, layers.InputLayer) or layer.name == "augmentation":
            continue
        x = layer(x)
    return keras.Model(inputs, x, name=f"{model.name}_inference")


def load_trained(path: Path | None = None) -> keras.Model:
    path = path or (ARTIFACT_DIR / "best_model.keras")
    if not path.exists():
        raise FileNotFoundError(f"No trained model at {path}. Run `python -m ml.train` first.")
    return keras.models.load_model(str(path), compile=False)


def save_model(model: keras.Model, path: Path | None = None) -> Path:
    path = path or (ARTIFACT_DIR / "model.keras")
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(path))
    return path


def summary(model: keras.Model) -> None:
    trainable = sum(tf.size(w).numpy() for w in model.trainable_weights)
    total = sum(tf.size(w).numpy() for w in model.weights)
    print(f"[model] trainable params: {trainable:,} / {total:,}")
