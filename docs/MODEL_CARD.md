# Model card — Tomato Disease Classifier (MobileNetV2)

## Overview

| Field | Value |
| ----- | ----- |
| Task | Multi-class image classification (10 tomato leaf conditions) |
| Architecture | MobileNetV2 (ImageNet) + GAP + Dense(256) + Softmax(10) |
| Parameters | ~2.6 M trainable in stage 2 (full model ~3.5 M) |
| Input | RGB, 128 × 128 in the reference build (224 default), values 0–255 |
| Output | 10 softmax probabilities |
| Runtime | TensorFlow Lite, float16 (4.89 MB) or int8 (≈1.3 MB) |
| Target device | Android/iOS phone, CPU (no GPU required) |

## Intended use

- Educational and decision-support tool for growers, students and agronomists.
- Quick triage of a single tomato leaf photo taken with a phone.
- Offline use in the field (model bundled in the app).

## Out of scope

- Whole-plant, fruit or stem diagnosis.
- Other crops (pepper, potato, etc.).
- Regulatory or pesticide-prescription decisions.
- Any use where a wrong answer causes financial loss without expert confirmation.

## Classes

`Bacterial spot`, `Early blight`, `Late blight`, `Leaf mold`,
`Septoria leaf spot`, `Two-spotted spider mite`, `Target spot`,
`Yellow leaf curl virus`, `Tomato mosaic virus`, `Healthy`.

## Training data

PlantVillage tomato subset (Kaggle), 14,529 images, stratified 70/15/15 split
(seed 42). Balanced class weights compensate for the 299–4,286 images/class
imbalance. See [DATASET.md](DATASET.md).

## Evaluation

Metrics are produced by `python -m ml.evaluate` into `reports/`:

- accuracy, macro F1, per-class precision/recall
- top-3 accuracy
- confusion matrix
- single-image CPU latency

Reference build (128 px, 6 + 16 epochs, CPU, `--include-val`) on the 2,179-image
test split:

| Metric | Value |
| ------ | ----- |
| Accuracy | **92.15%** |
| Top-3 accuracy | **99.36%** |
| Macro F1 | 0.90 |
| CPU latency, batch 1 (Keras) | ~248 ms |

Per-class recall ranges from 0.69 (Early blight) to 0.98 (Healthy), with
Early blight most often confused with Septoria leaf spot and Target spot.

A full 224 px, 8 + 12 epoch GPU run typically reaches **96–98% accuracy** and
**~99.5% top-3**. Field photos will score lower in both settings — the dataset
has uniform backgrounds.

## Limitations and risks

1. **Domain shift** — lab images vs field images (soil, shadows, blur, multiple leaves).
2. **No unknown class** — the model always predicts one of the 10 classes; use the
   confidence threshold (45%) and treat low confidence as "unknown".
3. **Class confusion** — Early blight vs Septoria vs Target spot can look similar;
   top-3 output is shown for this reason.
4. **Pesticide advice** is generic and region-independent; local regulations vary.
5. **No calibration** — probabilities are not temperature-calibrated.

## Mitigations in this project

- Confidence threshold + low-confidence banner in the app.
- Top-3 predictions and severity labels.
- Grad-CAM to inspect the region driving the decision.
- Clear disclaimer in the app, API and README.
- Class weights + label smoothing to reduce overconfidence.

## Ethical considerations

Plant disease misdiagnosis can lead to crop loss or unnecessary pesticide use.
The tool must be presented as an aid, never as a replacement for expert advice.
No personal data is collected in on-device mode; server mode should be deployed
with HTTPS and without retaining uploaded images.

## Maintenance

Retrain when new diseases or regional variants matter. Re-run
`ml/train.py → ml/evaluate.py → ml/export_tflite.py`, then sync the app assets.
Keep the dataset version, seed and `artifacts/config.json` with each release.
