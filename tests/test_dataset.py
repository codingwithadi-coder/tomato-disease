"""Dataset discovery and split tests (no TensorFlow needed)."""
from pathlib import Path

from ml.dataset import build_split, discover_classes


def _make_class(root: Path, cls: str, n: int) -> Path:
    d = root / cls
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        (d / f"{i:03d}.jpg").write_bytes(b"fake")
    return d


def test_discovers_only_tomato_classes(tmp_path):
    _make_class(tmp_path, "Tomato___healthy", 25)
    _make_class(tmp_path, "Tomato___Early_blight", 22)
    _make_class(tmp_path, "Potato___Late_blight", 40)
    _make_class(tmp_path, "Tomato___tiny", 5)  # below the 20-image floor

    grouped = discover_classes(tmp_path)

    assert set(grouped) == {"Tomato___healthy", "Tomato___Early_blight"}


def test_nested_duplicate_copy_is_dropped(tmp_path):
    outer = _make_class(tmp_path / "plantvillage", "Tomato___healthy", 30)
    inner = _make_class(tmp_path / "plantvillage" / "plantvillage", "Tomato___healthy", 30)
    assert len(list(outer.glob("*"))) == 30
    assert len(list(inner.glob("*"))) == 30

    grouped = discover_classes(tmp_path)

    assert len(grouped["Tomato___healthy"]) == 30


def test_split_is_disjoint_and_complete(tmp_path):
    src = tmp_path / "raw"
    _make_class(src, "Tomato___healthy", 100)
    grouped = discover_classes(src)

    stats = build_split(grouped, tmp_path / "split", 0.15, 0.15, seed=1)

    assert stats["Tomato___healthy"] == {"train": 70, "val": 15, "test": 15}
    for split, expected in (("train", 70), ("val", 15), ("test", 15)):
        files = list((tmp_path / "split" / split / "Tomato___healthy").glob("*"))
        assert len(files) == expected
        assert all(f.stat().st_size == 4 for f in files)
