# Dataset

## Primary source — PlantVillage (Kaggle)

- Slug: `abdallahalidev/plantvillage-dataset`
- ~54,000 images, 38 classes; **10 tomato classes** are used here
- Colour images, single leaf on a uniform background, 256×256 (resized to the
  model input — 128 in the reference build, 224 default)
- License: PlantVillage is released under CC BY-SA 3.0; check the Kaggle page

| Class folder | Display name | Images (approx.) | Severity |
| ------------ | ------------ | ---------------- | -------- |
| `Tomato___Bacterial_spot` | Bacterial spot | 2,127 | high |
| `Tomato___Early_blight` | Early blight | 1,000 | medium |
| `Tomato___Late_blight` | Late blight | 1,909 | critical |
| `Tomato___Leaf_Mold` | Leaf mold | 952 | medium |
| `Tomato___Septoria_leaf_spot` | Septoria leaf spot | 1,771 | medium |
| `Tomato___Spider_mites Two-spotted_spider_mite` | Two-spotted spider mite | 1,676 | medium |
| `Tomato___Target_Spot` | Target spot | 1,401 | medium |
| `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | Yellow leaf curl virus | 5,357 | critical |
| `Tomato___Tomato_mosaic_virus` | Tomato mosaic virus | 373 | high |
| `Tomato___healthy` | Healthy | 1,591 | none |

Total ≈ 18,000 tomato images. The 14× imbalance between mosaic virus (373) and
YLCV (5,357) is handled with **balanced class weights** during training.

## Alternative sources

| Dataset | Slug | Why use it |
| ------- | ---- | ---------- |
| Tomato Leaf Disease | `kaustubhb999/tomatoleaf` | Tomato-only, already split train/val |
| New Plant Diseases | `vipoooool/new-plant-diseases-dataset` | Augmented, ~87k images |
| PlantVillage (original) | `emmarex/plantdisease` | Smaller, same classes |

All work with the same pipeline because `ml/dataset.py` discovers folders whose
name starts with `Tomato`.

## Using your own / Drive folder

1. Download the folder from Google Drive (Drive links require sign-in; the
   pipeline cannot fetch private folders).
2. Point the pipeline at it:

```bash
python -m ml.dataset --data-dir "C:/Users/you/Downloads/TomatoDataset"
python -m ml.train --no-prepare
```

Supported layouts:

```
TomatoDataset/
├── Tomato___Early_blight/*.jpg
├── Tomato___Late_blight/*.jpg
└── ...
```

```
TomatoDataset/
└── plantvillage dataset/color/Tomato___Early_blight/*.jpg
```

The split is stratified per class (70/15/15) with a fixed seed (`42`), and images
are copied to `data/split/{train,val,test}/<class>/`.

> **Duplicate protection:** some PlantVillage archives (including the
> `plantvillage-tomato-leaf-dataset.zip` used during development) contain the
> dataset twice, e.g. `plantvillage/...` and `plantvillage/plantvillage/...`.
> `discover_classes()` de-duplicates by file name so the same photo can never
> land in both train and test. On that zip it drops 14,529 duplicates and keeps
> 14,529 images (10,171 train / 2,179 val / 2,179 test). The reference model
> additionally folds the val folder into training (`--include-val`) and holds
> out a random 988-image slice of that merged pool; the test folder above is
> never used for training.

## Known limitations

- **Lab vs field gap.** Uniform backgrounds make accuracy look high. Field photos
  with soil, shadows, multiple leaves and blur are much harder.
- **Leaves only.** Fruits, stems and whole-plant images are out of distribution.
- **No "unknown" class.** Softmax always returns something; the app flags
  predictions below 45% confidence.
- **Duplicates.** Some mirrors contain near-duplicate images across splits. If
  you publish results, de-duplicate with perceptual hashing first.

## Recommended improvements

1. Add field images from your region and label them with local experts.
2. Train with stronger augmentation (cutout, colour jitter, background mixing).
3. Add an OOD/unknown detector (energy score or a background class).
4. Validate with a leave-one-farm-out split, not a random split.
