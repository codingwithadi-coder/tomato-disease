"""Grad-CAM heatmaps so users can see *where* the model looks."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow import keras

from ml.config import ARTIFACT_DIR, Config, display_name


def _feature_extractor(model: keras.Model) -> keras.Model:
    """Return a model exposing the backbone's 4-D feature map and the predictions.

    The graph is replayed layer by layer on a fresh input instead of reusing
    `backbone.output`; after a Keras 3 round-trip that tensor belongs to the
    nested model's own graph and is reported as "not connected to inputs".
    """
    from tensorflow.keras import layers as keras_layers

    candidates = [
        layer
        for layer in model.layers
        if hasattr(layer, "layers") and layer.name.lower().startswith("mobilenet")
    ]
    if not candidates:
        raise RuntimeError("Could not find the MobileNet backbone for Grad-CAM")
    backbone = candidates[-1]

    inputs = keras.Input(shape=model.input_shape[1:], name="image")
    x = inputs
    features = None
    for layer in model.layers:
        if isinstance(layer, keras_layers.InputLayer) or layer.name == "augmentation":
            continue
        x = layer(x)
        if layer is backbone:
            features = x
    if features is None:
        raise RuntimeError("Could not tap the MobileNet backbone for Grad-CAM")
    return keras.Model(inputs, [features, x])


def gradcam(path: Path, cfg: Config | None = None, alpha: float = 0.45) -> tuple[np.ndarray, str, float]:
    cfg = cfg or Config.load()
    model = keras.models.load_model(cfg.model_path, compile=False)
    grad_model = _feature_extractor(model)

    size = int(model.input_shape[1])
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)[None, ...]

    with tf.GradientTape() as tape:
        features, preds = grad_model(arr)
        idx = int(np.argmax(preds[0]))
        class_score = preds[:, idx]

    grads = tape.gradient(class_score, features)
    if grads is None:
        raise RuntimeError("Grad-CAM failed: no gradient for the feature map")

    pooled = np.mean(grads[0], axis=(0, 1))
    cam = np.maximum(np.sum(features[0] * pooled, axis=-1), 0)
    if cam.max() > 0:
        cam = cam / cam.max()

    heat = np.uint8(255 * cam)
    heat_img = Image.fromarray(heat).resize(img.size, Image.BILINEAR)
    colored = np.uint8(cm.jet(np.asarray(heat_img) / 255.0)[..., :3] * 255)

    base = np.asarray(img, dtype=np.float32)
    overlay = np.uint8(np.clip((1 - alpha) * base + alpha * colored, 0, 255))
    return overlay, display_name(cfg.classes[idx]), float(preds[0][idx])


def main() -> None:
    parser = argparse.ArgumentParser(description="Grad-CAM for a tomato leaf image")
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    overlay, label, confidence = gradcam(args.image)
    out = args.out or (ARTIFACT_DIR / f"gradcam_{args.image.stem}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay).save(out)
    print(f"{label} ({confidence * 100:.1f}%) -> {out}")


if __name__ == "__main__":
    main()
