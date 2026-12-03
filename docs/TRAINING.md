# Training runbook (Windows, CPU-only)

This is the exact path used to produce the reference model in `artifacts/`.
It also records the traps that cost time, so a retrain is painless.

## Environment

| Item | Value |
| ---- | ----- |
| OS | Windows 11 |
| CPU | Intel Core i3-N305 (8 cores, no GPU) |
| Python | 3.11.16 via `uv` |
| TensorFlow | 2.16.1 (Keras 3.15.1) |
| Dataset | `plantvillage-tomato-leaf-dataset.zip` (PlantVillage tomato subset) |

```powershell
uv venv --python 3.11 .venv
$env:UV_CONCURRENT_DOWNLOADS=1     # avoids connection resets on big wheels
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

## Data

```powershell
# 1. extract (the zip contains the dataset twice: plantvillage/ and plantvillage/plantvillage/)
python -c "import zipfile; zipfile.ZipFile(r'C:\Users\you\Downloads\plantvillage-tomato-leaf-dataset.zip').extractall('data/raw')"

# 2. discover + de-duplicate + stratified split
python -m ml.dataset --data-dir data/raw --force
```

Result: **14,529 images**, 14,529 duplicates dropped, split
10,171 / 2,179 / 2,179 (train/val/test).

## Train

```powershell
$env:TF_CPP_MIN_LOG_LEVEL="2"
.venv\Scripts\python.exe -m ml.train --img-size 128 --batch-size 64 --epochs-head 6 --epochs-finetune 16 --no-prepare
```

- 159 steps/epoch at batch 64, ≈0.8–1.0 s/step → ≈2.5–3 min/epoch.
- The reference 6 + 16 epoch run takes ≈90 min on the i3-N305.
- Early stopping (patience 5 on `val_accuracy`) may end stage 2 sooner.
- Checkpoints: `artifacts/best_model.keras`, final `artifacts/model.keras`.
- Logs: `artifacts/training_log.csv`, `artifacts/history_stage*.json`,
  `reports/training_history.png`.

> If stage 1 finished but stage 2 was interrupted, resume without retraining
> the head:
>
> ```powershell
> .venv\Scripts\python.exe -m ml.train --img-size 128 --batch-size 64 --epochs-finetune 4 --resume --no-prepare
> ```
>
> `--resume` loads `artifacts/best_model.keras` (with `compile=False`) and runs
> only the fine-tuning stage.

> For higher accuracy on a GPU, use the defaults (224 px, 8 + 12 epochs).

## Evaluate

```powershell
.venv\Scripts\python.exe -m ml.evaluate
```

Writes `reports/metrics.json`, `reports/classification_report.json`,
`reports/confusion_matrix.png`.

## Export + app assets

```powershell
.venv\Scripts\python.exe -m ml.export_tflite --quantization float16
.\app\tool\sync_assets.ps1
```

## Smoke test

```powershell
.venv\Scripts\python.exe -m ml.predict samples/early_blight.jpg --top-k 3
.venv\Scripts\python.exe -m ml.predict samples/early_blight.jpg --tflite
```

## Serve

```powershell
cd api
..\.venv\Scripts\python.exe -m uvicorn main:app --port 8000
# then POST samples/early_blight.jpg to http://127.0.0.1:8000/predict
```

---

## Traps hit (and fixes)

| Symptom | Cause | Fix |
| ------- | ----- | --- |
| `No module named 'ml'` when running a script outside the repo | Python puts the script's folder on `sys.path`, not the cwd | Run `python -m ml.<module>` from the project root, or set `PYTHONPATH` |
| TF install fails with `connection reset` on `tensorflow-intel`/`libclang` | flaky network, parallel downloads | `UV_CONCURRENT_DOWNLOADS=1`, `UV_HTTP_TIMEOUT=300`, retry (cache resumes) |
| `retrieval incomplete: got only 8503296 out of 9406464 bytes` | Keras weight download truncated | fetch with curl and resume: `curl -L --retry 20 -C - -o %USERPROFILE%\.keras\models\<file> <url>` |
| `SparseCategoricalCrossentropy.__init__() got an unexpected keyword argument 'label_smoothing'` | Keras 3 removed it from the sparse variant | `ml/model.py` ships `SparseCategoricalCrossentropySmooth` |
| `module 'keras._tf_keras.keras' has no attribute 'saving'` | `tf.keras` shim lacks `saving` in this combo | load with `compile=False`; no custom-object registration needed |
| Export fails on random augmentation ops | augmentation layers inside the model | `ml/model.py::inference_model()` rebuilds the graph without them |
| Duplicate images leak across train/test | zip contains two copies | `discover_classes()` de-duplicates by file name |
| TF won't install on Python 3.13/3.14 | no wheels | use `uv venv --python 3.11` |

## Determinism

- Split seed: `42` (`Config.seed`).
- Training shuffle seed: same value.
- `TF_ENABLE_ONEDNN_OPTS=1` can change floating-point rounding slightly; exact
  metrics may vary by ~0.1–0.3% between runs.
