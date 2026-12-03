"""Model loading and inference shared by the API endpoints."""
from __future__ import annotations

import io
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

# Allow `uvicorn main:app` from api/ to import the ml package for class metadata.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
MAX_IMAGE_BYTES = 10 * 1024 * 1024


class TomatoModel:
    """Wraps the exported TFLite model (falls back to the Keras model)."""

    def __init__(self, artifact_dir: Path = ARTIFACT_DIR) -> None:
        self.artifact_dir = artifact_dir
        self.lock = threading.Lock()
        self._keras = None
        self._interpreter = None
        self._input = None
        self._output = None
        self.metadata = self._load_metadata()
        self.img_size = int(self.metadata.get("input_size", 224))
        self.labels: list[str] = self.metadata["labels"]
        self.display_names: list[str] = self.metadata.get(
            "display_names", [label.split("___")[-1].replace("_", " ") for label in self.labels]
        )
        self.class_info: dict[str, dict] = self.metadata.get("class_info", {})
        self.backend = "uninitialised"

    # ------------------------------------------------------------------
    def _load_metadata(self) -> dict:
        path = self.artifact_dir / "metadata.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))

        # Fallback: build metadata from the training artefacts (no export yet).
        labels_path = self.artifact_dir / "labels.json"
        if not labels_path.exists():
            raise RuntimeError(
                f"{path} not found. Train + export the model first: "
                "python -m ml.train && python -m ml.export_tflite"
            )
        from ml.config import Config, class_advice, display_name

        cfg = Config.load(self.artifact_dir / "config.json")
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
        return {
            "model": f"tomato_{cfg.backbone.lower()}",
            "input_size": cfg.img_size,
            "labels": labels,
            "display_names": [display_name(c) for c in labels],
            "class_info": {c: class_advice(c) for c in labels},
            "quantization": "none",
        }

    def load(self) -> "TomatoModel":
        tflite = self.artifact_dir / "model.tflite"
        if tflite.exists():
            try:
                import tensorflow as tf

                self._interpreter = tf.lite.Interpreter(model_path=str(tflite), num_threads=2)
                self._interpreter.allocate_tensors()
                self._input = self._interpreter.get_input_details()[0]
                self._output = self._interpreter.get_output_details()[0]
                self.backend = "tflite"
                return self
            except Exception as exc:  # pragma: no cover - fallback path
                print(f"[api] TFLite load failed ({exc}); falling back to Keras")

        from tensorflow import keras

        keras_path = self.artifact_dir / "model.keras"
        self._keras = keras.models.load_model(str(keras_path), compile=False)
        self.backend = "keras"
        return self

    # ------------------------------------------------------------------
    def preprocess(self, raw: bytes) -> np.ndarray:
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError("Image is larger than 10 MB")
        try:
            img = Image.open(io.BytesIO(raw)).convert("RGB")
        except UnidentifiedImageError as exc:
            raise ValueError("Unsupported or corrupt image file") from exc
        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32)
        return arr[None, ...]

    def predict(self, raw: bytes, top_k: int = 3) -> dict:
        arr = self.preprocess(raw)
        t0 = time.perf_counter()
        if self.backend == "tflite":
            with self.lock:
                self._interpreter.set_tensor(self._input["index"], arr)
                self._interpreter.invoke()
                probs = self._interpreter.get_tensor(self._output["index"])[0]
        else:
            probs = self._keras(arr, training=False).numpy()[0]
        latency_ms = (time.perf_counter() - t0) * 1000

        order = np.argsort(probs)[::-1][: max(1, min(top_k, len(self.labels)))]
        predictions = []
        for i in order:
            label = self.labels[int(i)]
            info = self.class_info.get(label, {})
            predictions.append(
                {
                    "class": label,
                    "label": self.display_names[int(i)],
                    "confidence": round(float(probs[int(i)]), 4),
                    "severity": info.get("severity", "unknown"),
                    "advice": info.get("advice", ""),
                }
            )

        best = predictions[0]
        return {
            "prediction": best["label"],
            "class": best["class"],
            "confidence": best["confidence"],
            "severity": best["severity"],
            "advice": best["advice"],
            "is_confident": best["confidence"] >= 0.45,
            "predictions": predictions,
            "latency_ms": round(latency_ms, 2),
            "backend": self.backend,
            "model": {
                "name": self.metadata.get("model"),
                "input_size": self.img_size,
                "quantization": self.metadata.get("quantization"),
                "test_accuracy": self.metadata.get("test_accuracy"),
            },
        }


_model: TomatoModel | None = None
_model_lock = threading.Lock()


def get_model() -> TomatoModel:
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                _model = TomatoModel().load()
    return _model
