"""Predict a single image with either the Keras model or the exported TFLite model.

Usage:
    python -m ml.predict path/to/leaf.jpg
    python -m ml.predict path/to/leaf.jpg --tflite --top-k 3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from tensorflow import keras

from ml.config import Config, class_advice, display_name


def load_image(path: Path, size: int) -> np.ndarray:
    # BILINEAR matches keras.utils.image_dataset_from_directory (the training pipeline).
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32)[None, ...]


def predict_keras(path: Path, cfg: Config, top_k: int = 3) -> list[dict]:
    model = keras.models.load_model(cfg.model_path, compile=False)
    size = int(model.input_shape[1])
    probs = model.predict(load_image(path, size), verbose=0)[0]
    return _top_k(probs, cfg, top_k)


def predict_tflite(path: Path, cfg: Config, top_k: int = 3) -> list[dict]:
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(cfg.tflite_path))
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    size = int(inp["shape"][1])
    interpreter.set_tensor(inp["index"], load_image(path, size))
    interpreter.invoke()
    probs = interpreter.get_tensor(out["index"])[0]
    return _top_k(probs, cfg, top_k)


def _top_k(probs: np.ndarray, cfg: Config, top_k: int) -> list[dict]:
    order = np.argsort(probs)[::-1][:top_k]
    results = []
    for i in order:
        raw = cfg.classes[int(i)]
        results.append(
            {
                "class": raw,
                "label": display_name(raw),
                "confidence": round(float(probs[int(i)]), 4),
                **{k: v for k, v in class_advice(raw).items() if k != "display"},
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--tflite", action="store_true")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    cfg = Config.load()
    if not cfg.classes:
        labels = cfg.labels_path
        if labels.exists():
            cfg.classes = json.loads(labels.read_text(encoding="utf-8"))
    results = (predict_tflite if args.tflite else predict_keras)(args.image, cfg, args.top_k)

    if args.json:
        print(json.dumps(results, indent=2))
        return
    print(f"\n{args.image.name}")
    for r in results:
        print(f"  {r['confidence'] * 100:6.2f}%  {r['label']} ({r['severity']})")
    print(f"\nAdvice: {results[0]['advice']}\n")


if __name__ == "__main__":
    main()
