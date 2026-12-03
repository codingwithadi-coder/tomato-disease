"""Evaluate the trained model on the held-out test split."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras

from ml import model as model_lib
from ml.config import ARTIFACT_DIR, REPORT_DIR, SPLIT_DIR, Config, display_name


def _load_cfg() -> Config:
    """Load config, backfilling classes from labels.json if needed."""
    cfg = Config.load()
    if not cfg.classes:
        labels = ARTIFACT_DIR / "labels.json"
        if labels.exists():
            cfg.classes = json.loads(labels.read_text(encoding="utf-8"))
    return cfg


def evaluate(cfg: Config | None = None, model_path: Path | None = None) -> dict:
    cfg = cfg or _load_cfg()
    model = model_lib.load_trained(model_path or cfg.model_path)

    # Derive geometry from the model itself so a stale config.json cannot break eval.
    cfg.img_size = int(model.input_shape[1])
    if not cfg.classes:
        raise RuntimeError("No class list found; run ml.dataset first.")

    ds = keras.utils.image_dataset_from_directory(
        str(SPLIT_DIR / "test"),
        labels="inferred",
        label_mode="int",
        image_size=(cfg.img_size, cfg.img_size),
        batch_size=cfg.batch_size,
        shuffle=False,
        class_names=cfg.classes,
    )

    y_true = np.concatenate([y.numpy() for _, y in ds])
    y_prob = model.predict(ds, verbose=0)
    y_pred = y_prob.argmax(axis=1)

    top3 = np.mean([t in np.argsort(p)[-3:] for t, p in zip(y_true, y_prob)])
    acc = float((y_true == y_pred).mean())

    # Inference latency (CPU, batch 1) for the mobile story.
    sample = tf.random.uniform((1, cfg.img_size, cfg.img_size, 3))
    model(sample, training=False)
    t0 = time.perf_counter()
    for _ in range(20):
        model(sample, training=False)
    latency_ms = (time.perf_counter() - t0) / 20 * 1000

    names = [display_name(c) for c in cfg.classes]
    report = classification_report(y_true, y_pred, target_names=names, output_dict=True, zero_division=0)
    print(classification_report(y_true, y_pred, target_names=names, zero_division=0))

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "classification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (REPORT_DIR / "metrics.json").write_text(
        json.dumps(
            {
                "test_accuracy": acc,
                "top3_accuracy": float(top3),
                "latency_ms_cpu_batch1": round(latency_ms, 2),
                "n_test": int(len(y_true)),
                "classes": cfg.classes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    cm = confusion_matrix(y_true, y_pred)
    _plot_confusion(cm, names, REPORT_DIR / "confusion_matrix.png")
    return {"accuracy": acc, "top3": float(top3), "latency_ms": latency_ms}


def _plot_confusion(cm: np.ndarray, names: list[str], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=names, yticklabels=names, ax=ax, cbar=False)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix - test split")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"[eval] confusion matrix -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    cfg = _load_cfg()
    metrics = evaluate(cfg, Path(args.model) if args.model else None)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
