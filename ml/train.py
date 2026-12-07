"""Two-stage transfer learning: train head, then fine-tune the top of MobileNet."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import tensorflow as tf
from tensorflow import keras

from ml import dataset, model as model_lib
from ml.config import ARTIFACT_DIR, REPORT_DIR, SPLIT_DIR, Config


def load_split(cfg: Config, split: str, shuffle: bool = False) -> tf.data.Dataset:
    ds = keras.utils.image_dataset_from_directory(
        str(SPLIT_DIR / split),
        labels="inferred",
        label_mode="int",
        image_size=(cfg.img_size, cfg.img_size),
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        seed=cfg.seed,
        class_names=cfg.classes,
    )
    return ds.prefetch(tf.data.AUTOTUNE)


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _class_files(cfg: Config, split: str, cls: str) -> list[Path]:
    return [p for p in (SPLIT_DIR / split / cls).glob("*") if p.suffix.lower() in IMG_EXTS]


def load_merged_split(
    cfg: Config, val_fraction: float = 0.08
) -> tuple[tf.data.Dataset, tf.data.Dataset]:
    """Train on train + val, holding out a small slice of the merged pool.

    PlantVillage has no unused tomato images left, so the largest honest
    training set is train + val (the test split stays untouched). Merging the
    two adds ~2,179 images (+21%) over the default 70/15/15 setup.
    """
    paths: list[str] = []
    labels: list[int] = []
    for split in ("train", "val"):
        for idx, cls in enumerate(cfg.classes):
            for path in _class_files(cfg, split, cls):
                paths.append(str(path))
                labels.append(idx)

    if not paths:
        raise SystemExit(f"No images found under {SPLIT_DIR}/train or /val")

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.shuffle(len(paths), seed=cfg.seed, reshuffle_each_iteration=True)

    def decode(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        raw = tf.io.read_file(path)
        img = tf.io.decode_image(raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, [cfg.img_size, cfg.img_size], method="bilinear")
        img = tf.cast(img, tf.float32)
        img.set_shape([cfg.img_size, cfg.img_size, 3])
        return img, label

    n_val = max(1, int(round(len(paths) * val_fraction)))
    val_ds = (
        ds.take(n_val)
        .map(decode, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(cfg.batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    train_ds = (
        ds.skip(n_val)
        .map(decode, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(cfg.batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    print(
        f"[train] merged pool: {len(paths)} images "
        f"({len(paths) - n_val} train / {n_val} val)"
    )
    return train_ds, val_ds


def compute_class_weights(
    cfg: Config, splits: tuple[str, ...] = ("train",)
) -> dict[int, float]:
    counts: Counter[str] = Counter()
    for cls in cfg.classes:
        counts[cls] = sum(len(_class_files(cfg, split, cls)) for split in splits)
    total = sum(counts.values())
    n_classes = len(cfg.classes)
    weights = {i: total / (n_classes * max(1, counts[c])) for i, c in enumerate(cfg.classes)}
    print("[train] class weights:", {cfg.classes[i]: round(w, 2) for i, w in weights.items()})
    return weights


def plot_history(history_files: list[Path], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for hist_path in history_files:
        hist = json.loads(hist_path.read_text(encoding="utf-8"))
        label = hist_path.stem
        axes[0].plot(hist["accuracy"], label=f"{label} train")
        axes[0].plot(hist["val_accuracy"], "--", label=f"{label} val")
        axes[1].plot(hist["loss"], label=f"{label} train")
        axes[1].plot(hist["val_loss"], "--", label=f"{label} val")
    axes[0].set_title("Accuracy")
    axes[1].set_title("Loss")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"[train] history plot -> {out}")


def _save_history(name: str, hist) -> Path:
    path = ARTIFACT_DIR / f"history_{name}.json"
    path.write_text(
        json.dumps({k: [float(x) for x in v] for k, v in hist.history.items()}, indent=2),
        encoding="utf-8",
    )
    return path


def train(
    cfg: Config,
    prepare_data: bool = True,
    resume: bool = False,
    include_val: bool = False,
    val_fraction: float = 0.08,
) -> Path:
    if prepare_data or not cfg.labels_path.exists():
        dataset.prepare(cfg)
    else:
        cfg.classes = json.loads(cfg.labels_path.read_text(encoding="utf-8"))

    if include_val:
        train_ds, val_ds = load_merged_split(cfg, val_fraction=val_fraction)
        class_weights = compute_class_weights(cfg, splits=("train", "val"))
    else:
        train_ds = load_split(cfg, "train", shuffle=True)
        val_ds = load_split(cfg, "val")
        class_weights = compute_class_weights(cfg)

    hist_files: list[Path] = []

    if resume:
        if not cfg.best_model_path.exists():
            raise FileNotFoundError(
                f"--resume needs a checkpoint at {cfg.best_model_path}. Run stage 1 first."
            )
        print(f"[train] resuming from {cfg.best_model_path} (skipping stage 1)")
        model = keras.models.load_model(str(cfg.best_model_path), compile=False)
        model_lib.summary(model)
        stage1_path = ARTIFACT_DIR / "history_stage1.json"
        if stage1_path.exists():
            hist_files.append(stage1_path)
    else:
        model = model_lib.build_model(cfg, len(cfg.classes))
        model_lib.summary(model)
        model_lib.compile_model(model, cfg.lr_head, cfg.label_smoothing)

        print("\n=== Stage 1: frozen backbone ===")
        hist_head = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=cfg.epochs_head,
            class_weight=class_weights,
            callbacks=model_lib.callbacks(cfg),
        )
        hist_files.append(_save_history("stage1", hist_head))

    print("\n=== Stage 2: fine-tuning top layers ===")
    model_lib.unfreeze_top(model, cfg.unfreeze_layers)
    model_lib.compile_model(model, cfg.lr_finetune, cfg.label_smoothing)
    hist_ft = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg.epochs_finetune,
        class_weight=class_weights,
        callbacks=model_lib.callbacks(cfg),
    )
    hist_files.append(_save_history("stage2", hist_ft))

    plot_history(hist_files, REPORT_DIR / "training_history.png")

    best = keras.models.load_model(str(cfg.best_model_path), compile=False) if cfg.best_model_path.exists() else model
    model_lib.save_model(best, cfg.model_path)
    cfg.save()
    cfg.labels_path.write_text(json.dumps(cfg.classes, indent=2), encoding="utf-8")
    print(f"[train] saved model -> {cfg.model_path}")
    return cfg.model_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the tomato disease classifier")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--data-dir", default=None, help="Local dataset folder (skips Kaggle)")
    parser.add_argument("--backbone", default=None, choices=list(model_lib.BACKBONES))
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs-head", type=int, default=None)
    parser.add_argument("--epochs-finetune", type=int, default=None)
    parser.add_argument("--no-prepare", action="store_true", help="Reuse an existing split")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Load artifacts/best_model.keras and run only stage 2 (fine-tuning)",
    )
    parser.add_argument(
        "--include-val",
        action="store_true",
        help=(
            "Also train on the validation images (train+val). A small slice of "
            "the merged pool is held out for early stopping; the test split is "
            "never touched."
        ),
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.08,
        help="Holdout fraction of the merged pool when --include-val is used (default 0.08)",
    )
    args = parser.parse_args()

    cfg = Config()
    if args.dataset:
        cfg.dataset_slug = args.dataset
    if args.data_dir:
        cfg.data_dir = args.data_dir
    if args.backbone:
        cfg.backbone = args.backbone
    if args.img_size:
        cfg.img_size = args.img_size
    if args.batch_size:
        cfg.batch_size = args.batch_size
    if args.epochs_head is not None:
        cfg.epochs_head = args.epochs_head
    if args.epochs_finetune is not None:
        cfg.epochs_finetune = args.epochs_finetune

    train(
        cfg,
        prepare_data=not args.no_prepare,
        resume=args.resume,
        include_val=args.include_val,
        val_fraction=args.val_fraction,
    )


if __name__ == "__main__":
    main()
