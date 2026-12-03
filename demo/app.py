"""Mobile-friendly browser demo (no Flutter required).

    pip install -r api/requirements.txt gradio
    python demo/app.py
    # open http://localhost:7860 on your phone (same Wi-Fi, use the LAN IP)

Uses the same exported model + metadata as the API and the app.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))

import gradio as gr

from inference import TomatoModel

MODEL = TomatoModel().load()

SEVERITY_EMOJI = {"none": "✅", "medium": "⚠️", "high": "🔴", "critical": "🚨", "unknown": "❔"}


def diagnose(image_path: str | None):
    if not image_path:
        return {}, "Upload or take a photo of a single tomato leaf."

    raw = Path(image_path).read_bytes()
    result = MODEL.predict(raw, top_k=3)
    top = result["predictions"][0]
    emoji = SEVERITY_EMOJI.get(top["severity"], "❔")

    confidences = {p["label"]: p["confidence"] for p in result["predictions"]}
    confidence_note = "" if result["is_confident"] else (
        "\n\n> ⚠️ **Low confidence** — retake the photo with one leaf, plain background, good light."
    )
    markdown = f"""### {emoji} {top['label']}

**Confidence:** {top['confidence'] * 100:.1f}%  
**Severity:** {top['severity']}  
**Inference:** {result['latency_ms']:.0f} ms on {result['backend']}

**Recommended action:** {top['advice']}

_{result['model']['name']} · {result['model']['quantization']} · input {result['model']['input_size']}px_
{confidence_note}
"""
    return confidences, markdown


with gr.Blocks(title="Tomato Doctor", theme=gr.themes.Soft(primary_hue="green")) as demo:
    gr.Markdown(
        "# 🍅 Tomato Doctor\n"
        "MobileNetV2 · 10 tomato leaf conditions · runs offline in the Android app, "
        "or here through the server."
    )
    with gr.Row():
        with gr.Column():
            image = gr.Image(type="filepath", sources=["upload", "webcam"], label="Leaf photo")
            button = gr.Button("Diagnose", variant="primary")
        with gr.Column():
            label = gr.Label(num_top_classes=3, label="Predictions")
            details = gr.Markdown("Upload or take a photo of a single tomato leaf.")

    button.click(diagnose, inputs=image, outputs=[label, details])
    image.change(diagnose, inputs=image, outputs=[label, details])

    gr.Markdown(
        "> Educational decision support only. Confirm treatment with a local agronomist. "
        "Dataset: PlantVillage (Kaggle)."
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, show_error=True)
