from __future__ import annotations

import logging

from metrocuadrado_pipeline.ml import train as train_mod
from metrocuadrado_pipeline.ml.predict import load_production_model, predict_precio_m2
from tests.conftest import make_synthetic_dataframe


def _trained_production_model(fast_training_config):
    df = make_synthetic_dataframe(n=40, seed=9)
    result = train_mod.train_model(df, training_config=fast_training_config, leakage_experiment=False)
    train_mod.save_artifact(result, fast_training_config.model_artifact_dir)
    return load_production_model(fast_training_config.model_artifact_dir)


def test_predict_succeeds_without_mvalorventa(fast_training_config):
    model, metadata = _trained_production_model(fast_training_config)

    result = predict_precio_m2(model, metadata, {"mareac": 100.0, "marea": 110.0, "categoria": "Bodega"})

    assert "predicted_precio_m2" in result
    assert "estimated_mvalorventa" in result
    assert result["estimated_mvalorventa"] == result["predicted_precio_m2"] * 100.0


def test_predict_ignores_mvalorventa_and_logs_warning(fast_training_config, caplog):
    model, metadata = _trained_production_model(fast_training_config)

    with caplog.at_level(logging.WARNING, logger="metrocuadrado_pipeline.ml.predict"):
        result = predict_precio_m2(
            model, metadata,
            {"mareac": 100.0, "marea": 110.0, "categoria": "Bodega", "mvalorventa": 999_999_999},
        )

    assert "predicted_precio_m2" in result
    assert any("mvalorventa" in record.message for record in caplog.records)
