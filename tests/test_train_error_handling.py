from __future__ import annotations

from unittest.mock import patch

import mongomock
import pandas as pd
import pytest

from metrocuadrado_pipeline import cli
from metrocuadrado_pipeline.config import MongoConfig
from metrocuadrado_pipeline.ml import train as train_mod
from metrocuadrado_pipeline.ml.pipeline import PRODUCTION_FEATURES


def test_empty_dataframe_fails_with_clear_message_not_keyerror(fast_training_config):
    """Simulates an empty MongoDB collection: _load_training_dataframe would return
    pd.DataFrame([]), which has no columns at all -- dropna(subset=['precio_m2'])
    used to raise a raw KeyError instead of a message a user can act on."""
    empty_df = pd.DataFrame([])

    with pytest.raises(train_mod.InsufficientDataError) as exc_info:
        train_mod.train_model(empty_df, training_config=fast_training_config, leakage_experiment=False)

    assert str(exc_info.value) == train_mod.NO_VALID_TRAINING_ROWS_MESSAGE


def test_rows_exist_but_none_have_numeric_precio_m2(fast_training_config):
    df = pd.DataFrame({
        "midinmueble": ["MID-001", "MID-002"],
        "mareac": [90.0, 120.0],
        "marea": [100.0, 130.0],
        "categoria": ["Bodega", "Bodega"],
        "precio_m2": [None, None],
    })

    with pytest.raises(train_mod.InsufficientDataError) as exc_info:
        train_mod.train_model(df, training_config=fast_training_config, leakage_experiment=False)

    assert str(exc_info.value) == train_mod.NO_VALID_TRAINING_ROWS_MESSAGE


def test_rows_exist_but_precio_m2_column_is_missing(fast_training_config):
    df = pd.DataFrame({
        "midinmueble": ["MID-001", "MID-002"],
        "mareac": [90.0, 120.0],
        "marea": [100.0, 130.0],
        "categoria": ["Bodega", "Bodega"],
    })

    with pytest.raises(train_mod.InsufficientDataError) as exc_info:
        train_mod.train_model(df, training_config=fast_training_config, leakage_experiment=False)

    assert str(exc_info.value) == train_mod.NO_VALID_TRAINING_ROWS_MESSAGE


def test_end_to_end_empty_mongodb_collection_via_loader(fast_training_config):
    """Goes through the actual MongoDB-loading path (_load_training_dataframe) with a
    genuinely empty mongomock collection, matching the originally reported bug."""
    mongo_config = MongoConfig(
        uri="mongodb://localhost:27017",
        db="testdb_empty_train",
        collection="listings",
        runs_collection="scraping_runs",
    )

    with patch("metrocuadrado_pipeline.persistence.MongoClient", mongomock.MongoClient):
        df = cli._load_training_dataframe(mongo_config, include_leakage_feature=False)

    with pytest.raises(train_mod.InsufficientDataError) as exc_info:
        train_mod.train_model(df, training_config=fast_training_config, leakage_experiment=False)

    assert str(exc_info.value) == train_mod.NO_VALID_TRAINING_ROWS_MESSAGE


def test_error_paths_never_include_mvalorventa_in_production_features(fast_training_config):
    """The error-handling fix must not change what a successful production run trains
    on: mvalorventa stays out of PRODUCTION_FEATURES regardless of these edge cases."""
    assert "mvalorventa" not in PRODUCTION_FEATURES
