# Architecture

## 1. Data pipeline

```
Kaggle / local folder
        │  ml/dataset.py
        ▼
discover_classes()   keep folders named Tomato___*
        │
        ▼
build_split()        stratified 70/15/15, seeded, copied to data/split/
        │
        ├── artifacts/labels.json      (ordered class list)
        └── artifacts/metadata.json    (per-split counts)
```

Images are copied rather than symlinked so the split is portable (Windows,
Colab, Docker). `keras.utils.image_dataset_from_directory` then builds
`tf.data` pipelines with prefetching.

## 2. Model

```
Input 224×224×3 (128×128 in the reference build)
  │
  ├─ Augmentation (train only): flip, rotation, zoom, contrast, brightness
  │
  ├─ Rescaling to [-1, 1]
  │
  ├─ MobileNetV2 (ImageNet weights, include_top=False)   ~2.2M params
  │
  ├─ GlobalAveragePooling2D
  ├─ Dropout 0.30
  ├─ Dense 256, ReLU
  ├─ Dropout 0.15
  └─ Dense 10, Softmax
```

Why MobileNetV2: depthwise-separable convolutions give ~96% ImageNet accuracy at
a fraction of the FLOPs of ResNet/VGG, which is what makes 30–60 ms inference on
a phone possible. `MobileNetV3Small` is a lighter alternative (slightly lower
accuracy, ~40% faster); switch with `--backbone MobileNetV3Small`.

### Two-stage training

| Stage | Backbone | LR | Epochs | Rationale |
| ----- | -------- | -- | ------ | --------- |
| 1 | frozen | 1e-3 | 8 | Train the new head without destroying pretrained features |
| 2 | last 40 layers | 1e-5 | 12 | Adapt high-level filters to leaf textures |

BatchNorm layers stay frozen in stage 2 (small batch sizes make BN statistics
unstable). `ReduceLROnPlateau`, early stopping on `val_accuracy`, and balanced
class weights handle overfitting and imbalance. Label smoothing 0.05 reduces
overconfidence, which matters because the app shows raw probabilities.

## 3. Evaluation

- Accuracy, macro F1, per-class precision/recall (`classification_report`)
- Top-3 accuracy (useful when the top-2 classes are visually similar)
- Confusion matrix heatmap
- Single-image CPU latency (20-run average) as a proxy for phone performance

## 4. Export

| Mode | Size | Accuracy | Use |
| ---- | ---- | -------- | --- |
| float32 | ~9.8 MB | baseline | debugging |
| **float16** | **4.89 MB** (measured) | ~identical | default mobile build |
| int8 | ~2.4 MB | −0.3 to −1% | low-end devices, batch servers |

The converter uses a `SavedModel` export so it works with both Keras 2 and
Keras 3. int8 uses 200 representative training images. A sanity check runs the
TFLite interpreter on a dummy input and asserts the output sums to 1.

## 5. Serving paths

### On-device (default)

```
Camera/Gallery → image_picker → decode + resize (package:image)
      → Float32List[1,H,W,3] (from metadata.json) → tflite_flutter Interpreter
      → top-K softmax → ResultScreen
```

No network, no image upload, works in the field. Model + class metadata are
bundled assets (`assets/model.tflite`, `assets/metadata.json`).

### Server fallback

```
Flutter → multipart POST /predict → FastAPI
        → PIL decode + resize → TFLite interpreter (thread lock)
        → JSON {prediction, confidence, advice, predictions[], latency_ms}
```

`inference.py` prefers `model.tflite` and falls back to `model.keras`, so the
same service works before and after export. A `threading.Lock` serialises
interpreter access because TFLite interpreters are not thread-safe.

## 6. Failure modes and mitigations

| Failure | Mitigation |
| ------- | ---------- |
| Non-leaf image | Confidence threshold + low-confidence banner; add OOD detector later |
| Blurry/dark photo | UI tips, retake prompt, confidence warning |
| Model missing in app | Status chip + automatic server fallback |
| Class imbalance | Balanced class weights |
| Overconfident wrong answers | Label smoothing, top-3 display, disclaimer |
| Keras 3 TFLite conversion | SavedModel round-trip in `export_tflite.py` |
| TF not installed (Python 3.13+) | Use Python 3.10/3.11 or Colab/Kaggle notebook |
