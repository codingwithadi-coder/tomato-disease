"""Tomato Doctor - Gradio demo for Hugging Face Spaces.

Self-contained: loads the exported float16 TFLite model and its metadata,
so the Space needs no training code or Keras weights.
"""
from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image

HERE = Path(__file__).resolve().parent
META = json.loads((HERE / "model" / "metadata.json").read_text(encoding="utf-8"))

LABELS: list[str] = META["labels"]
DISPLAY: list[str] = META.get("display_names") or [
    label.split("___")[-1].replace("_", " ") for label in LABELS
]
INFO: dict[str, dict] = META.get("class_info", {})
SIZE = int(META.get("input_size", 128))
THRESHOLD = 0.45

INTERPRETER = tf.lite.Interpreter(
    model_path=str(HERE / "model" / "model.tflite"), num_threads=2
)
INTERPRETER.allocate_tensors()
INPUT = INTERPRETER.get_input_details()[0]
OUTPUT = INTERPRETER.get_output_details()[0]

SEVERITY_EMOJI = {
    "none": "\u2705",
    "medium": "\U0001F7E0",
    "high": "\U0001F534",
    "critical": "\U0001F6A8",
    "unknown": "\u2753",
}


def diagnose(image: np.ndarray | None):
    if image is None:
        return {}, "Upload or take a photo of a single tomato leaf."

    img = Image.fromarray(image).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)[None, ...]

    INTERPRETER.set_tensor(INPUT["index"], arr)
    INTERPRETER.invoke()
    probs = INTERPRETER.get_tensor(OUTPUT["index"])[0]

    order = np.argsort(probs)[::-1][:3]
    confidences = {DISPLAY[int(i)]: float(probs[int(i)]) for i in order}

    best = int(order[0])
    confidence = float(probs[best])
    info = INFO.get(LABELS[best], {})
    emoji = SEVERITY_EMOJI.get(info.get("severity", "unknown"), "")

    markdown = f"""### {emoji} {DISPLAY[best]}

**Confidence:** {confidence * 100:.1f}%
**Severity:** {info.get("severity", "unknown")}
**Recommended action:** {info.get("advice", "Consult a local agronomist.")}
"""
    if confidence < THRESHOLD:
        markdown += (
            "\n> \u26a0\ufe0f **Low confidence** \u2014 retake the photo with one leaf, "
            "plain background and good light.\n"
        )
    return confidences, markdown


with gr.Blocks(title="Tomato Doctor", theme=gr.themes.Soft(primary_hue="green")) as demo:
    gr.Markdown(
        "# \U0001F345 Tomato Doctor\n"
        "MobileNetV2 classifier for **10 tomato leaf conditions**, exported to a "
        "4.9 MB float16 TFLite model. Runs on-device in the Android app; this Space "
        "is the browser demo.\n\n"
        f"_Test accuracy {META.get('test_accuracy', 0) * 100:.2f}% on 2,179 held-out "
        "PlantVillage images._"
    )
    with gr.Row():
        with gr.Column():
            image = gr.Image(
                type="numpy", sources=["upload", "webcam"], label="Leaf photo", height=320
            )
            button = gr.Button("Diagnose", variant="primary")
            gr.Examples(
                examples=sorted(str(p) for p in (HERE / "examples").glob("*.jpg")),
                inputs=image,
                label="Try a sample",
            )
        with gr.Column():
            label = gr.Label(num_top_classes=3, label="Predictions")
            details = gr.Markdown("Upload or take a photo of a single tomato leaf.")

    button.click(diagnose, inputs=image, outputs=[label, details])
    image.change(diagnose, inputs=image, outputs=[label, details])

    gr.Markdown(
        "> Educational decision support only \u2014 confirm treatment with a local "
        "agronomist. Dataset: PlantVillage."
    )

if __name__ == "__main__":
    demo.launch()
