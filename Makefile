PY ?= python
DATASET ?= abdallahalidev/plantvillage-dataset
QUANT ?= float16

.PHONY: help setup data train train-cpu eval export api demo test assets clean

help:
	@echo "setup   - create venv and install requirements"
	@echo "data    - download Kaggle dataset + build split"
	@echo "train   - train MobileNetV2 (2 stages)"
	@echo "train-cpu - train at 128px, 4+4 epochs (CPU friendly)"
	@echo "eval    - evaluate on the test split"
	@echo "export  - export TFLite ($(QUANT))"
	@echo "api     - run FastAPI on :8000"
	@echo "demo    - run the Gradio browser demo on :7860"
	@echo "assets  - copy model into the Flutter app"
	@echo "test    - run unit tests"
	@echo "clean   - remove generated data/artifacts/reports"

setup:
	$(PY) -m venv .venv
	.venv/bin/python -m pip install --upgrade pip
	.venv/bin/python -m pip install -r requirements.txt

data:
	$(PY) -m ml.dataset --dataset $(DATASET)

train:
	$(PY) -m ml.train

train-cpu:
	$(PY) -m ml.train --img-size 128 --batch-size 64 --epochs-head 4 --epochs-finetune 4

eval:
	$(PY) -m ml.evaluate

export:
	$(PY) -m ml.export_tflite --quantization $(QUANT)

api:
	cd api && uvicorn main:app --reload --port 8000

demo:
	$(PY) demo/app.py

assets:
	./app/tool/sync_assets.sh

test:
	$(PY) -m pytest tests -q

clean:
	rm -rf data artifacts reports
