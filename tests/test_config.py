"""Smoke tests that do not require TensorFlow or the dataset."""
from ml.config import Config, class_advice, display_name


def test_display_names():
    assert display_name("Tomato___Early_blight") == "Early blight"
    assert display_name("Tomato___healthy") == "Healthy"


def test_advice_covers_all_plantvillage_classes():
    raw = "Tomato___Tomato_Yellow_Leaf_Curl_Virus"
    info = class_advice(raw)
    assert info["severity"] == "critical"
    assert "whitefl" in info["advice"].lower()


def test_config_roundtrip(tmp_path):
    cfg = Config(classes=["Tomato___healthy"], backbone="MobileNetV3Small")
    path = tmp_path / "config.json"
    cfg.save(path)
    loaded = Config.load(path)
    assert loaded.classes == cfg.classes
    assert loaded.img_size == cfg.img_size
