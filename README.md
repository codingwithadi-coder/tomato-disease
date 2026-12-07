# 🍅 Tomato Disease Identification & Detection — MobileNetV2

End-to-end project that detects **10 tomato leaf conditions** (9 diseases + healthy)
from a phone photo. It trains a **MobileNetV2** transfer-learning model on the
Kaggle PlantVillage dataset, exports it to **TensorFlow Lite**, and ships it in a
**Flutter app** that runs fully offline — with an optional **FastAPI** server for
low-end devices or batch scans.

> `MobileNet` = the lightweight CNN family designed for phones ("mobile network").
> This project uses **MobileNetV2** (`--backbone MobileNetV3Small` is also supported).

---

## What's in the box

| Layer | Tech | Purpose |
| ----- | ---- | ------- |
| Dataset pipeline | `kagglehub`, Python | Download PlantVillage, keep the 10 tomato classes, stratified 70/15/15 split |
| Model | TensorFlow / Keras, MobileNetV2 | Transfer learning, 2-stage fine-tuning, class weights |
| Evaluation | scikit-learn, matplotlib | Accuracy, top-3, confusion matrix, per-class report, latency |
| Explainability | Grad-CAM | Heatmap of the leaf region driving the prediction |
| Export | TFLite | float16 / int8 quantisation, ~5 MB float16 model |
| Backend | FastAPI + Uvicorn | `/predict`, `/predict/batch`, `/classes`, `/health` |
| Mobile app | Flutter + `tflite_flutter` | Camera/gallery, offline inference, diagnosis + treatment advice |
| Ops | Docker, GitHub Actions | Reproducible builds and CI |

**Classes:** Bacterial spot · Early blight · Late blight · Leaf mold ·
Septoria leaf spot · Two-spotted spider mite · Target spot ·
Yellow leaf curl virus · Tomato mosaic virus · Healthy

**This repository is self-contained.** `data/split/` holds the 14,529-image
stratified split (10,171 / 2,179 / 2,179). The reference model trains on the
train folder **plus** the validation folder (11,362 + 988 holdout) and reports on
the untouched test split; `artifacts/` holds the trained Keras models, the float16
TFLite export and its metadata. The only thing left out is `data/raw/` — the same
images extracted twice from the source zip, which `python -m ml.dataset` regenerates.

---

## Architecture

```
                    ┌──────────────────────────────┐
   Kaggle ─────────▶│  ml/dataset.py               │
   PlantVillage     │  filter + stratified split   │
                    └──────────────┬───────────────┘
                                   ▼
                    ┌──────────────────────────────┐
                    │  ml/train.py                 │
                    │  MobileNetV2 + custom head   │
                    │  stage 1 frozen, stage 2 FT  │
                    └──────────────┬───────────────┘
                                   ▼
              ┌────────────────────┴────────────────────┐
              ▼                                         ▼
   ┌─────────────────────┐                  ┌───────────────────────┐
   │ ml/evaluate.py      │                  │ ml/export_tflite.py   │
   │ reports/ + Grad-CAM │                  │ model.tflite (float16)│
   └─────────────────────┘                  └───────────┬───────────┘
                                                        ▼
                             ┌──────────────────────────┴───────────────────┐
                             ▼                                              ▼
                  ┌─────────────────────┐                        ┌──────────────────────┐
                  │ Flutter app         │                        │ FastAPI service      │
                  │ offline inference   │◀── HTTP fallback ─────▶│ Docker / cloud       │
                  └─────────────────────┘                        └──────────────────────┘
```

---

## Quickstart

### 0. Requirements

- Python **3.10 or 3.11** (TensorFlow 2.16 does not support 3.13+)
- Kaggle account + API token (`~/.kaggle/kaggle.json`) **or** a local copy of the dataset
- Flutter 3.50+ with JDK 17 and Android SDK 36 (only for the mobile app)

### 1. Install

```bash
cd tomato-disease
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Get the data

**Option A — Kaggle (automatic)**

```bash
python -m ml.dataset --dataset abdallahalidev/plantvillage-dataset
```

**Option B — your own folder** (e.g. a downloaded Drive folder)

```bash
python -m ml.dataset --data-dir "C:/Users/you/Downloads/TomatoDataset"
```

Any nested layout works as long as the leaf folders are named `Tomato___*`
(e.g. `Tomato___Early_blight`). Other tomato datasets that work:

- `abdallahalidev/plantvillage-dataset` — 10 tomato classes (default)
- `kaustubhb999/tomatoleaf` — tomato-only, pre-split
- `vipoooool/new-plant-diseases-dataset` — larger, augmented

**Option C — the zip attached to this project**

```bash
# extracts to data/raw/plantvillage/Tomato___*
python -c "import zipfile; zipfile.ZipFile(r'C:\Users\you\Downloads\plantvillage-tomato-leaf-dataset.zip').extractall('data/raw')"
python -m ml.dataset --data-dir data/raw
```

**No TensorFlow on Python 3.13/3.14?** Use `uv` to get a 3.11 runtime:

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### 3. Train

```bash
python -m ml.train                    # MobileNetV2, 224px, 2 stages
python -m ml.train --backbone MobileNetV3Small --epochs-finetune 8
```

No GPU? This reference build was trained on an 8-core CPU at 128 px:

```bash
python -m ml.train --img-size 128 --batch-size 64 --epochs-head 6 --epochs-finetune 16
```

Every unique tomato image is already in the split, so `--include-val` is the way
to train on more of them: it folds the validation folder into the training pool
(12,350 images) and holds out a small slice for early stopping, leaving the test
split untouched.

```bash
python -m ml.train --img-size 128 --batch-size 64 \
  --epochs-head 6 --epochs-finetune 16 --include-val
```

Outputs: `artifacts/best_model.keras`, `artifacts/model.keras`,
`artifacts/labels.json`, `artifacts/config.json`, `reports/training_history.png`.

### 4. Evaluate

```bash
python -m ml.evaluate
```

Writes `reports/metrics.json`, `reports/classification_report.json`,
`reports/confusion_matrix.png` and prints accuracy, top-3 accuracy and CPU latency.

### 5. Export for mobile

```bash
python -m ml.export_tflite --quantization float16
# smaller + faster on mid-range phones:
python -m ml.export_tflite --quantization int8
```

### 6. Predict from the CLI

```bash
python -m ml.predict sample.jpg --top-k 3
python -m ml.predict sample.jpg --tflite      # test the exact mobile model
python -m ml.gradcam sample.jpg               # explainability heatmap
```

### 7. Run the API

```bash
cd api
uvicorn main:app --reload --port 8000
# docs: http://127.0.0.1:8000/docs
```

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -F "file=@sample.jpg" -G -d "top_k=3"
```

**Browser demo (no Flutter needed, works on a phone browser):**

```bash
pip install gradio
python demo/app.py        # http://localhost:7860
```

**Lightweight browser demo (no Gradio, ~30 MB of dependencies):**

```bash
pip install numpy pillow ai-edge-litert
python space/serve.py --host 0.0.0.0   # http://localhost:7860
```

`space/serve.py` is a stdlib HTTP server around the TFLite model; `space/app.py`
is the same demo as a Hugging Face Space.

### 8. Run the app

```bash
cd app
flutter pub get
.\app\tool\sync_assets.ps1          # or ./app/tool/sync_assets.sh
flutter run --dart-define=API_BASE_URL=http://10.0.2.2:8000

# offline release APK (model bundled, no server needed)
flutter build apk --release
```

See [`app/README.md`](app/README.md) for device-specific URLs, the APK output
path and the Android/JDK toolchain versions. The submission zip also ships
prebuilt APKs under `release/` (arm64-v8a, armeabi-v7a, x86_64 and a universal
build) with an `INSTALL.txt`; install one with
`adb install -r release/tomato-doctor-1.0.0-arm64-v8a.apk`.

---

## Project structure

```
tomato-disease/
├── ml/
│   ├── config.py          # dataclass config, class names, treatment advice
│   ├── dataset.py         # Kaggle download / local folder -> split
│   ├── model.py           # MobileNetV2 backbone, augmentation, callbacks
│   ├── train.py           # 2-stage training
│   ├── evaluate.py        # metrics + confusion matrix + latency
│   ├── export_tflite.py   # float32 / float16 / int8 TFLite
│   ├── predict.py         # single-image CLI (Keras or TFLite)
│   └── gradcam.py         # Grad-CAM heatmaps
├── api/
│   ├── main.py            # FastAPI routes
│   ├── inference.py       # TFLite/Keras loader, preprocessing, top-K
│   └── requirements.txt
├── app/                   # Flutter application
│   ├── lib/               # screens, services, models
│   ├── assets/            # model.tflite + metadata.json (synced)
│   └── tool/              # asset sync scripts
├── demo/app.py            # Gradio web demo (mobile browser)
├── tests/test_config.py
├── docs/
│   ├── ARCHITECTURE.md
│   ├── DATASET.md
│   ├── MODEL_CARD.md
│   └── TRAINING.md
├── artifacts/             # generated (gitignored)
├── reports/               # generated (gitignored)
├── Dockerfile
└── requirements.txt
```

---

## Results (reference run)

Trained on an 8-core CPU (Intel i3-N305, no GPU) at **128 px**, batch 64,
6 frozen-head epochs + 16 fine-tune epochs. This reference run uses
`--include-val`: 11,362 training images plus a 988-image holdout carved from the
old validation folder; the test split (2,179 images) was never trained on.

| Metric | Value |
| ------ | ----- |
| Test accuracy | **92.15%** |
| Top-3 accuracy | **99.36%** |
| Macro F1 | 0.90 |
| Model size (float16 TFLite) | 4.89 MB |
| Keras latency, batch 1 (CPU) | ~248 ms |
| TFLite latency, batch 1 (CPU) | ~5–15 ms inference; ~25–40 ms per HTTP request |
| Best validation accuracy | 93.93% (stage 2, epoch 15) |

Per-class recall is highest for Healthy (0.98), Bacterial spot (0.96),
Yellow leaf curl virus (0.94), Target spot (0.93) and Late blight (0.93);
the weakest is Early blight (0.69), which is frequently confused with Septoria
leaf spot and Target spot — a known PlantVillage ambiguity. Top-3 accuracy of
~99% is why the app shows ranked predictions.

> This is a deliberately **CPU-cheap reference build**. For higher accuracy,
> train with the defaults (224 px, 8 + 12 epochs) on a GPU; the architecture and
> data pipeline are unchanged. PlantVillage is a clean lab dataset, so expect
> lower numbers on field photos.

Exact numbers depend on the split, seed and augmentation. Run `ml/evaluate.py`
after training to fill in `reports/metrics.json`; the API and app read those
numbers into their metadata automatically.

> **Reality check:** PlantVillage images are single leaves on uniform backgrounds.
> Field photos (soil, shadows, multiple leaves) are harder. For real deployment,
> add a field dataset, use background augmentation, and validate on your own farm
> photos. The app shows a low-confidence warning below 45%.

---

## API reference

| Method | Path | Description |
| ------ | ---- | ----------- |
| `GET` | `/health` | Backend (`tflite`/`keras`), model name, class count |
| `GET` | `/classes` | All classes with severity and treatment advice |
| `POST` | `/predict?top_k=3` | Multipart `file` → top prediction + ranked list |
| `POST` | `/predict/batch` | Up to 16 files → per-file results |

Example response:

```json
{
  "prediction": "Early blight",
  "class": "Tomato___Early_blight",
  "confidence": 0.9731,
  "severity": "medium",
  "advice": "Prune lower leaves, mulch to stop soil splash...",
  "is_confident": true,
  "predictions": [
    {"class": "Tomato___Early_blight", "label": "Early blight", "confidence": 0.9731},
    {"class": "Tomato___Septoria_leaf_spot", "label": "Septoria leaf spot", "confidence": 0.0192},
    {"class": "Tomato___Target_Spot", "label": "Target spot", "confidence": 0.0041}
  ],
  "latency_ms": 38.4,
  "backend": "tflite",
  "model": {"name": "tomato_mobilenetv2", "input_size": 128, "quantization": "float16", "test_accuracy": 0.9215}
}
```

---

## Docker

```bash
docker build -t tomato-api .
docker run -p 8000:8000 tomato-api
```

The image expects `artifacts/` to exist (train + export locally first).

---

## Deployment notes

- **Fully offline app:** ship `model.tflite` in the APK/IPA. No server, no data leaves the phone.
- **Server mode:** use HTTPS, restrict CORS, add auth/rate limiting, and prefer
  `tflite-runtime` on Linux to cut the image from ~2 GB to ~200 MB.
- **Edge case:** reject non-leaf images — the softmax always sums to 1. Add an
  "unknown" threshold (already exposed as `is_confident`) or an OOD detector.

---

## Ethics & disclaimer

This is an educational/decision-support tool. It is not a substitute for a
qualified agronomist or plant pathologist. Pesticide use must follow local
regulations and label instructions.

## License

MIT — dataset licenses follow the original Kaggle sources (PlantVillage is
CC BY-SA 3.0 / public domain depending on the mirror).
