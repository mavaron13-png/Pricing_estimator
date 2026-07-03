"""Load the persisted production model and predict precio_m2. Never requires
mvalorventa as input; if it's supplied anyway, it is ignored and logged."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .pipeline import PRODUCTION_FEATURES

logger = logging.getLogger(__name__)


class ModelNotFoundError(RuntimeError):
    pass


def load_production_model(artifact_dir: str, *, filename_prefix: str = "model"):
    directory = Path(artifact_dir)
    model_path = directory / f"{filename_prefix}.joblib"
    metadata_path = directory / f"{filename_prefix}.json"

    if not model_path.exists() or not metadata_path.exists():
        raise ModelNotFoundError(f"No production model found at {directory}. Run `train` first.")

    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return model, metadata


def predict_precio_m2(model: Any, metadata: dict[str, Any], features: dict[str, Any]) -> dict[str, Any]:
    """Return {"predicted_precio_m2": ...} and, when `mareac` is supplied, also
    {"estimated_mvalorventa": predicted_precio_m2 * mareac}."""
    if "mvalorventa" in features:
        logger.warning(
            "Ignoring 'mvalorventa' supplied to predict(): the production model never "
            "uses sale price as an input feature (it is the value being estimated)."
        )
        features = {k: v for k, v in features.items() if k != "mvalorventa"}

    expected = metadata.get("features", PRODUCTION_FEATURES)
    missing = [f for f in expected if f not in features]
    if missing:
        raise ValueError(f"Missing required feature(s) for prediction: {missing}")

    row = pd.DataFrame([{f: features[f] for f in expected}])
    predicted_precio_m2 = float(model.predict(row)[0])

    result: dict[str, Any] = {"predicted_precio_m2": predicted_precio_m2}
    mareac = features.get("mareac")
    if isinstance(mareac, (int, float)) and not isinstance(mareac, bool) and mareac > 0:
        result["estimated_mvalorventa"] = predicted_precio_m2 * mareac

    return result
