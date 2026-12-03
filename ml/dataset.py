"""Download a Kaggle dataset, keep only tomato classes, and build a clean split.

Usage:
    python -m ml.dataset --dataset abdallahalidev/plantvillage-dataset
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

from ml.config import Config, RAW_DIR, SPLIT_DIR, display_name

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def download_dataset(slug: str, dest: Path = RAW_DIR) -> Path:
    """Download a Kaggle dataset with kagglehub and return its local path."""
    try:
        import kagglehub
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("Install kagglehub: pip install kagglehub") from exc

    dest.mkdir(parents=True, exist_ok=True)
    path = Path(kagglehub.dataset_download(slug, path=str(dest)))
    print(f"[dataset] downloaded to {path}")
    return path


def discover_classes(root: Path, prefix: str = "Tomato") -> dict[str, list[Path]]:
    """Collect every tomato leaf image, grouped by class folder name.

    The same image can appear more than once in a downloaded archive (some
    PlantVillage zips contain a nested duplicate copy). Duplicates are dropped
    by file name so they cannot leak across train/val/test.
    """
    grouped: dict[str, list[Path]] = defaultdict(list)
    seen: dict[str, set[str]] = defaultdict(set)
    duplicates = 0

    for file in root.rglob("*"):
        if not file.is_file() or file.suffix.lower() not in IMG_EXTS:
            continue
        parts = file.parts
        # Nearest ancestor folder that names the class.
        for part in reversed(parts[:-1]):
            if part.lower().startswith(prefix.lower()) or part.lower().startswith("tomato"):
                if file.name in seen[part]:
                    duplicates += 1
                    break
                seen[part].add(file.name)
                grouped[part].append(file)
                break

    if duplicates:
        print(f"[dataset] skipped {duplicates} duplicate images")
    return {k: sorted(v) for k, v in sorted(grouped.items()) if len(v) >= 20}


def _split_counts(n: int, val_split: float, test_split: float) -> tuple[int, int, int]:
    n_test = max(1, int(round(n * test_split)))
    n_val = max(1, int(round(n * val_split)))
    n_train = max(1, n - n_val - n_test)
    return n_train, n_val, n_test


def build_split(
    grouped: dict[str, list[Path]],
    out_dir: Path = SPLIT_DIR,
    val_split: float = 0.15,
    test_split: float = 0.15,
    seed: int = 42,
) -> dict:
    """Copy images into out_dir/{train,val,test}/<class>/<file>."""
    if out_dir.exists():
        shutil.rmtree(out_dir)

    rng = random.Random(seed)
    stats: dict[str, dict[str, int]] = {}

    for cls, files in grouped.items():
        files = list(files)
        rng.shuffle(files)
        n_train, n_val, n_test = _split_counts(len(files), val_split, test_split)
        buckets = {
            "train": files[:n_train],
            "val": files[n_train : n_train + n_val],
            "test": files[n_train + n_val : n_train + n_val + n_test],
        }
        stats[cls] = {}
        for split, items in buckets.items():
            target = out_dir / split / cls
            target.mkdir(parents=True, exist_ok=True)
            for i, src in enumerate(items):
                shutil.copy2(src, target / f"{i:05d}{src.suffix.lower()}")
            stats[cls][split] = len(items)

    return stats


def prepare(cfg: Config, force: bool = False) -> dict:
    """End-to-end: download (if needed) -> filter -> split -> write labels."""
    labels_file = cfg.labels_path
    if not force and labels_file.exists() and (SPLIT_DIR / "train").exists():
        stats_file = cfg.stats_path
        if stats_file.exists():
            cfg.classes = json.loads(labels_file.read_text(encoding="utf-8"))
            cfg.class_display_names = {c: display_name(c) for c in cfg.classes}
            print(f"[dataset] reusing existing split ({len(cfg.classes)} classes)")
            return json.loads(stats_file.read_text(encoding="utf-8"))

    if cfg.data_dir:
        root = Path(cfg.data_dir).expanduser().resolve()
        if not root.exists():
            raise SystemExit(f"data_dir does not exist: {root}")
        print(f"[dataset] using local folder {root}")
    else:
        root = download_dataset(cfg.dataset_slug)

    grouped = discover_classes(root, cfg.class_prefix)
    if not grouped:
        raise SystemExit(f"No tomato class folders found under {root}")

    print(f"[dataset] found {len(grouped)} classes, {sum(map(len, grouped.values()))} images")
    stats = build_split(grouped, SPLIT_DIR, cfg.val_split, cfg.test_split, cfg.seed)

    cfg.classes = list(grouped)
    cfg.class_display_names = {c: display_name(c) for c in grouped}

    cfg.labels_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.labels_path.write_text(json.dumps(cfg.classes, indent=2), encoding="utf-8")
    cfg.stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    cfg.save()
    print(f"[dataset] labels -> {cfg.labels_path}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the tomato leaf dataset")
    parser.add_argument("--dataset", default=None, help="Kaggle dataset slug")
    parser.add_argument("--data-dir", default=None, help="Local dataset folder (skips Kaggle)")
    parser.add_argument("--force", action="store_true", help="Rebuild the split from scratch")
    args = parser.parse_args()

    cfg = Config()
    if args.dataset:
        cfg.dataset_slug = args.dataset
    if args.data_dir:
        cfg.data_dir = args.data_dir
    stats = prepare(cfg, force=args.force)
    total = sum(sum(v.values()) for v in stats.values())
    print(f"[dataset] done: {total} images across {len(stats)} classes")


if __name__ == "__main__":
    main()
