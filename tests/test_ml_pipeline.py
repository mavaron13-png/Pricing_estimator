from __future__ import annotations

from metrocuadrado_pipeline.ml import train as train_mod
from metrocuadrado_pipeline.ml.pipeline import DIAGNOSTIC_FEATURES, PRODUCTION_FEATURES
from metrocuadrado_pipeline.ml.predict import predict_precio_m2
from tests.conftest import make_synthetic_dataframe


def test_production_feature_allowlist_never_contains_mvalorventa():
    assert "mvalorventa" not in PRODUCTION_FEATURES
    assert "mvalorventa" in DIAGNOSTIC_FEATURES


def test_default_training_excludes_mvalorventa_and_predicts_without_it(fast_training_config):
    df = make_synthetic_dataframe(n=40, seed=1)

    result = train_mod.train_model(df, training_config=fast_training_config, leakage_experiment=False)

    assert "mvalorventa" not in result.features
    assert result.leakage_experiment is False
    assert set(result.features) == set(PRODUCTION_FEATURES)

    metadata = {"features": result.features}
    prediction = predict_precio_m2(
        result.model, metadata, {"mareac": 120.0, "marea": 130.0, "categoria": "Bodega"}
    )
    assert isinstance(prediction["predicted_precio_m2"], float)


def test_training_fails_clearly_below_min_training_rows(fast_training_config):
    tiny_config = fast_training_config
    df = make_synthetic_dataframe(n=3, seed=2)

    try:
        train_mod.train_model(df, training_config=tiny_config, leakage_experiment=False)
        assert False, "expected InsufficientDataError"
    except train_mod.InsufficientDataError as exc:
        assert "MIN_TRAINING_ROWS" in str(exc)
