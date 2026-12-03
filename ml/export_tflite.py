"""Export the Keras model to TensorFlow Lite (float32 / float16 / int8)."""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from ml import model as model_lib
from ml.config import ARTIFACT_DIR, REPORT_DIR, SPLIT_DIR, Config, class_advice, display_name


def _representative_dataset(cfg: Config, n_samples: int = 200):
    files = sorted((SPLIT_DIR / "train").rglob("*.jpg")) + sorted((SPLIT_DIR / "train").rglob("*.png"))
    files = files[:n_samples]
    if not files:
        raise SystemExit("No training images found; run ml.dataset first")

    def gen():
        for f in files:
            img = keras.utils.load_img(f, target_size=(cfg.img_size, cfg.img_size))
            arr = keras.utils.img_to_array(img)[None, ...].astype(np.float32)
            yield [arr]

    return gen


def convert(cfg: Config, quantization: str = "float16") -> Path:
    model = model_lib.inference_model(model_lib.load_trained(cfg.model_path))
    # Use the model's real input size for metadata and any calibration data.
    cfg.img_size = int(model.input_shape[1])
    converter = tf.lite.TFLiteConverter.from_saved_model(_export_saved_model(model))

    if quantization == "float16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
    elif quantization == "int8":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = _representative_dataset(cfg)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.float32
        converter.inference_output_type = tf.float32
    elif quantization != "float32":
        raise ValueError("quantization must be float32, float16 or int8")

    tflite_model = converter.convert()
    cfg.tflite_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.tflite_path.write_bytes(tflite_model)

    size_mb = len(tflite_model) / (1024 * 1024)
    print(f"[export] {quantization} model -> {cfg.tflite_path} ({size_mb:.2f} MB)")

    _write_metadata(cfg, quantization, size_mb)
    _sanity_check(cfg)
    return cfg.tflite_path


def _export_saved_model(model: keras.Model) -> str:
    tmp = tempfile.mkdtemp(prefix="tomato_savedmodel_")
    try:
        model.export(tmp)  # Keras 3
    except Exception:  # Keras 2 fallback
        tf.saved_model.save(model, tmp)
    return tmp


def _write_metadata(cfg: Config, quantization: str, size_mb: float) -> None:
    metrics = {}
    metrics_file = REPORT_DIR / "metrics.json"
    if metrics_file.exists():
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))

    metadata = {
        "model": f"tomato_{cfg.backbone.lower()}",
        "backbone": cfg.backbone,
        "input_size": cfg.img_size,
        "quantization": quantization,
        "size_mb": round(size_mb, 2),
        "num_classes": len(cfg.classes),
        "labels": cfg.classes,
        "display_names": [display_name(c) for c in cfg.classes],
        "class_info": {c: class_advice(c) for c in cfg.classes},
        "normalization": "0-255 input; the model rescales internally (MobileNetV2)",
        "test_accuracy": metrics.get("test_accuracy"),
        "top3_accuracy": metrics.get("top3_accuracy"),
    }
    cfg.metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    cfg.labels_path.write_text(json.dumps(cfg.classes, indent=2), encoding="utf-8")
    print(f"[export] metadata -> {cfg.metadata_path}")


def _sanity_check(cfg: Config) -> None:
    interpreter = tf.lite.Interpreter(model_path=str(cfg.tflite_path))
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    dummy = np.zeros(inp["shape"], dtype=np.float32)
    interpreter.set_tensor(inp["index"], dummy)
    interpreter.invoke()
    probs = interpreter.get_tensor(out["index"])[0]
    assert abs(float(probs.sum()) - 1.0) < 1e-3, "TFLite output is not a probability distribution"
    print(f"[export] sanity check ok - input {inp['shape']}, output {out['shape']}, sum={probs.sum():.3f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quantization", default=None, choices=["float32", "float16", "int8"])
    args = parser.parse_args()
    cfg = Config.load()
    convert(cfg, args.quantization or cfg.tflite_quantization)


if __name__ == "__main__":
    main()
