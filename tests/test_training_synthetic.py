from __future__ import annotations

from metrocuadrado_pipeline.ml import train as train_mod
from metrocuadrado_pipeline.ml.predict import load_production_model, predict_precio_m2
from tests.conftest import make_synthetic_dataframe


def test_end_to_end_training_and_prediction_on_synthetic_data(fast_training_config):
    df = make_synthetic_dataframe(n=50, seed=7)

    result = train_mod.train_model(df, training_config=fast_training_config, leakage_experiment=False)
    model_path = train_mod.save_artifact(result, fast_training_config.model_artifact_dir)

    assert model_path.exists()
    assert result.dataset_size == 50
    assert set(result.metrics.keys()) == {"mae", "rmse", "r2"}
    for metric_value in result.metrics.values():
        assert metric_value == metric_value  # not NaN

    model, metadata = load_production_model(fast_training_config.model_artifact_dir)
    assert metadata["target_definition"] == "precio_m2 = mvalorventa / mareac"
    assert metadata["dataset_size"] == 50

    prediction = predict_precio_m2(
        model, metadata, {"mareac": 150.0, "marea": 160.0, "categoria": "Local"}
    )
    assert isinstance(prediction["predicted_precio_m2"], float)
    assert prediction["predicted_precio_m2"] > 0
