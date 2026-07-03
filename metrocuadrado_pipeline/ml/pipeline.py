"""Leakage-safe model pipeline construction.

PRODUCTION_FEATURES intentionally excludes mvalorventa: precio_m2 = mvalorventa /
mareac, so mvalorventa is target-construction-only. Including it as a feature would
let the model "predict" price-per-area from the price itself, which is useless in the
real scenario where the sale price is the unknown being estimated. See
openspec/changes/add-metrocuadrado-knn-m2-pipeline/design.md decisions 5-7.

DIAGNOSTIC_FEATURES exists only for the explicitly opt-in diagnostic-train path, which
measures leakage on purpose and is never used for production predictions.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES: list[str] = ["mareac", "marea"]
CATEGORICAL_FEATURES: list[str] = ["categoria"]

PRODUCTION_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
DIAGNOSTIC_FEATURES: list[str] = PRODUCTION_FEATURES + ["mvalorventa"]

assert "mvalorventa" not in PRODUCTION_FEATURES, (
    "mvalorventa must never be a production feature: it is mathematically part of "
    "the precio_m2 target (precio_m2 = mvalorventa / mareac)."
)


def build_preprocessor(
    numeric_features: Sequence[str], categorical_features: Sequence[str]
) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), list(numeric_features)),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), list(categorical_features)),
        ]
    )


def build_model_pipeline(
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
    *,
    use_log_target: bool = False,
):
    """A single sklearn Pipeline (preprocessing + KNeighborsRegressor) so that
    cross-validation/Bayesian search fits scaling and encoding only on each training
    fold, never on validation/test data. When use_log_target=True the whole pipeline
    is wrapped in a TransformedTargetRegressor applying log1p/expm1 to the target."""
    preprocessor = build_preprocessor(numeric_features, categorical_features)
    pipeline = Pipeline(steps=[("preprocess", preprocessor), ("knn", KNeighborsRegressor())])

    if use_log_target:
        return TransformedTargetRegressor(regressor=pipeline, func=np.log1p, inverse_func=np.expm1)
    return pipeline
