from __future__ import annotations

from pathlib import Path

from metrocuadrado_pipeline.ml import train as train_mod
from tests.conftest import make_synthetic_dataframe


def test_diagnostic_run_includes_mvalorventa_and_is_labeled_leakage_prone(fast_training_config):
    df = make_synthetic_dataframe(n=40, seed=3)

    result = train_mod.train_model(df, training_config=fast_training_config, leakage_experiment=True)

    assert "mvalorventa" in result.features
    assert result.leakage_experiment is True


def test_diagnostic_artifact_is_stored_separately_from_production(fast_training_config):
    df = make_synthetic_dataframe(n=40, seed=4)

    production_result = train_mod.train_model(df, training_config=fast_training_config, leakage_experiment=False)
    train_mod.save_artifact(production_result, fast_training_config.model_artifact_dir)

    diagnostic_result = train_mod.train_model(df, training_config=fast_training_config, leakage_experiment=True)
    diagnostic_path = train_mod.save_artifact(diagnostic_result, fast_training_config.diagnostic_artifact_dir)

    production_dir = Path(fast_training_config.model_artifact_dir)
    diagnostic_dir = Path(fast_training_config.diagnostic_artifact_dir)

    assert production_dir != diagnostic_dir
    assert diagnostic_path.parent == diagnostic_dir

    # The diagnostic run must never overwrite the production artifact.
    production_metadata = (production_dir / "model.json").read_text(encoding="utf-8")
    assert '"leakage_experiment": false' in production_metadata

    diagnostic_metadata = (diagnostic_dir / "model.json").read_text(encoding="utf-8")
    assert '"leakage_experiment": true' in diagnostic_metadata
    assert "leakage-prone" in diagnostic_metadata
