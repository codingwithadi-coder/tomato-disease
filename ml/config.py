"""Central configuration for the tomato leaf disease pipeline."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SPLIT_DIR = DATA_DIR / "split"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
REPORT_DIR = PROJECT_ROOT / "reports"


@dataclass
class Config:
    # ---- data -------------------------------------------------------------
    # Kaggle dataset slug. Default: PlantVillage (contains 10 tomato classes).
    # Alternative tomato-only dataset: "kaustubhb999/tomatoleaf"
    dataset_slug: str = "abdallahalidev/plantvillage-dataset"
    # Optional: local folder with the dataset (e.g. a downloaded Drive folder).
    # When set and it exists, the Kaggle download is skipped entirely.
    data_dir: str = ""
    # Only keep folders whose name starts with this token.
    class_prefix: str = "Tomato"
    val_split: float = 0.15
    test_split: float = 0.15
    seed: int = 42

    # ---- model ------------------------------------------------------------
    img_size: int = 224
    backbone: str = "MobileNetV2"  # MobileNetV2 | MobileNetV3Small | MobileNetV3Large
    dropout: float = 0.3
    dense_units: int = 256

    # ---- training ---------------------------------------------------------
    batch_size: int = 32
    epochs_head: int = 8          # frozen backbone
    epochs_finetune: int = 12     # unfrozen top blocks
    lr_head: float = 1e-3
    lr_finetune: float = 1e-5
    unfreeze_layers: int = 40     # last N layers fine-tuned
    label_smoothing: float = 0.05
    early_stop_patience: int = 5

    # ---- export -----------------------------------------------------------
    tflite_quantization: str = "float16"  # float32 | float16 | int8

    # ---- inference --------------------------------------------------------
    confidence_threshold: float = 0.45

    classes: list[str] = field(default_factory=list)
    class_display_names: dict[str, str] = field(default_factory=dict)

    # ------------------------------------------------------------------
    @property
    def model_path(self) -> Path:
        return ARTIFACT_DIR / "model.keras"

    @property
    def best_model_path(self) -> Path:
        return ARTIFACT_DIR / "best_model.keras"

    @property
    def tflite_path(self) -> Path:
        return ARTIFACT_DIR / "model.tflite"

    @property
    def labels_path(self) -> Path:
        return ARTIFACT_DIR / "labels.json"

    @property
    def metadata_path(self) -> Path:
        return ARTIFACT_DIR / "metadata.json"

    @property
    def stats_path(self) -> Path:
        return ARTIFACT_DIR / "dataset_stats.json"

    def save(self, path: Path | None = None) -> None:
        path = path or (ARTIFACT_DIR / "config.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | None = None) -> "Config":
        path = path or (ARTIFACT_DIR / "config.json")
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in raw.items() if k in known})


# Human friendly labels + short agronomy advice used by the API and the app.
CLASS_INFO: dict[str, dict[str, str]] = {
    "Tomato___Bacterial_spot": {
        "display": "Bacterial spot",
        "severity": "high",
        "advice": "Remove infected leaves, avoid overhead irrigation, and apply a copper-based bactericide. Rotate crops for at least one season.",
    },
    "Tomato___Early_blight": {
        "display": "Early blight",
        "severity": "medium",
        "advice": "Prune lower leaves, mulch to stop soil splash, and spray chlorothalonil or mancozeb every 7-10 days.",
    },
    "Tomato___Late_blight": {
        "display": "Late blight",
        "severity": "critical",
        "advice": "Act immediately: remove and destroy infected plants. Apply metalaxyl or cymoxanil based fungicide and keep foliage dry.",
    },
    "Tomato___Leaf_Mold": {
        "display": "Leaf mold",
        "severity": "medium",
        "advice": "Increase ventilation, reduce humidity below 85%, and apply copper fungicide. Avoid wetting leaves.",
    },
    "Tomato___Septoria_leaf_spot": {
        "display": "Septoria leaf spot",
        "severity": "medium",
        "advice": "Remove infected foliage, mulch, and spray a protectant fungicide. Do not compost infected debris.",
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "display": "Two-spotted spider mite",
        "severity": "medium",
        "advice": "Spray plants with water to dislodge mites, apply neem oil or insecticidal soap, and check leaf undersides weekly.",
    },
    "Tomato___Target_Spot": {
        "display": "Target spot",
        "severity": "medium",
        "advice": "Improve air circulation, remove affected leaves, and apply azoxystrobin or chlorothalonil as directed.",
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "display": "Yellow leaf curl virus",
        "severity": "critical",
        "advice": "There is no cure. Remove infected plants and control whiteflies with yellow sticky traps and appropriate insecticide.",
    },
    "Tomato___Tomato_mosaic_virus": {
        "display": "Tomato mosaic virus",
        "severity": "high",
        "advice": "Destroy infected plants, disinfect tools and hands, and avoid tobacco use near plants. Plant resistant varieties next season.",
    },
    "Tomato___healthy": {
        "display": "Healthy",
        "severity": "none",
        "advice": "No disease detected. Keep watering at the base, maintain spacing, and inspect leaves weekly.",
    },
}


def display_name(raw: str) -> str:
    """'Tomato___Early_blight' -> 'Early blight'."""
    info = CLASS_INFO.get(raw)
    if info:
        return info["display"]
    name = raw.split("___")[-1].replace("_", " ").strip()
    return name[:1].upper() + name[1:].lower() if name else raw


def class_advice(raw: str) -> dict[str, str]:
    return CLASS_INFO.get(
        raw,
        {"display": display_name(raw), "severity": "unknown", "advice": "Consult a local agricultural extension officer."},
    )
