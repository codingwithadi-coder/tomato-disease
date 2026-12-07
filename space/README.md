---
title: Tomato Doctor
emoji: 🍅
colorFrom: green
colorTo: yellow
sdk: gradio
app_file: app.py
python_version: "3.11"
pinned: false
license: mit
short_description: Tomato leaf disease classifier (MobileNetV2, 92.2% test accuracy)
---

# 🍅 Tomato Doctor

MobileNetV2 transfer-learning classifier for **10 tomato leaf conditions**
(Bacterial spot, Early blight, Late blight, Leaf mold, Septoria leaf spot,
Two-spotted spider mite, Target spot, Yellow leaf curl virus, Tomato mosaic
virus, Healthy).

- **Test accuracy:** 92.15% on 2,179 held-out PlantVillage images (top-3 99.36%)
- **Model:** float16 TFLite, 4.89 MB, 128×128 input
- **Source:** https://github.com/codingwithadi-coder/tomato-disease

The same model is bundled in the Android app (offline inference) and served by a
FastAPI backend.

> Educational decision support only — confirm treatment with a local agronomist.
