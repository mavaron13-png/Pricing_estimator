"""Bayesian-optimized KNN training, shared identically by the production `train` path
and the diagnostic `diagnostic-train` path (leakage_experiment=True is the only
difference in inputs -- everything else, from CV folds to scoring, is the same
methodology so the two are comparable)."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from skopt import BayesSearchCV
from skopt.space import Categorical, Integer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from ..config import TrainingConfig
from .pipeline import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_model_pipeline

logger = logging.getLogger(__name__)

TARGET_COLUMN = "precio_m2"
TARGET_DEFINITION = "precio_m2 = mvalorventa / mareac"
LEAKAGE_WARNING = (
    "This model was trained WITH mvalorventa as a feature. It is diagnostic-only, "
    "leakage-prone, and MUST NOT be used for production predictions."
)
DEFAULT_SCORING = "neg_mean_absolute_error"


class InsufficientDataError(RuntimeError):
    """Raised when the dataset is too small to train/cross-validate reliably."""


NO_VALID_TRAINING_ROWS_MESSAGE = (
    "No valid training rows found. Run scrape/enrich first or insert seed listings."
)


@dataclass
class TrainResult:
    model: Any
    best_params: dict[str, Any]
    metrics: dict[str, float]
    features: list[str]
    target_definition: str
    trained_at: str
    dataset_size: int
    leakage_experiment: bool
    use_log_target: bool


def _param_prefix(use_log_target: bool) -> str:
    return "regressor__knn__" if use_log_target else "knn__"


def _build_search_space(prefix: str, max_n_neighbors: int) -> dict[str, Any]:
    upper = max(2, max_n_neighbors)
    return {
        f"{prefix}n_neighbors": Integer(1, upper),
        f"{prefix}weights": Categorical(["uniform", "distance"]),
        f"{prefix}p": Integer(1, 2),
        f"{prefix}leaf_size": Integer(10, 60),
        f"{prefix}metric": Categorical(["minkowski", "manhattan", "chebyshev"]),
    }


def train_model(
    df: pd.DataFrame,
    *,
    training_config: TrainingConfig,
    leakage_experiment: bool = False,
    use_log_target: bool = False,
    numeric_features: Optional[list[str]] = None,
    categorical_features: Optional[list[str]] = None,
    scoring: str = DEFAULT_SCORING,
) -> TrainResult:
    """Train the leakage-safe production pipeline, or (leakage_experiment=True) the
    diagnostic pipeline that additionally includes mvalorventa. Fails with
    InsufficientDataError rather than training on too little data."""
    numeric = list(numeric_features or NUMERIC_FEATURES)
    categorical = list(categorical_features or CATEGORICAL_FEATURES)
    if leakage_experiment and "mvalorventa" not in numeric:
        numeric = numeric + ["mvalorventa"]
    all_features = numeric + categorical

    # An empty MongoDB result set (pd.DataFrame([])) has no columns at all, and a
    # projection/filter mismatch can produce a non-empty frame that still lacks
    # TARGET_COLUMN -- dropna(subset=[TARGET_COLUMN]) raises a raw KeyError in both
    # cases instead of a message a CLI user can act on, so check explicitly first.
    if df.empty or TARGET_COLUMN not in df.columns:
        raise InsufficientDataError(NO_VALID_TRAINING_ROWS_MESSAGE)

    clean_df = df.dropna(subset=[TARGET_COLUMN])
    if "midinmueble" in clean_df.columns:
        clean_df = clean_df.drop_duplicates(subset=["midinmueble"])

    if clean_df.empty:
        raise InsufficientDataError(NO_VALID_TRAINING_ROWS_MESSAGE)

    if len(clean_df) < training_config.min_training_rows:
        raise InsufficientDataError(
            f"Training dataset has {len(clean_df)} valid rows, below "
            f"MIN_TRAINING_ROWS={training_config.min_training_rows}. Scrape/enrich more "
            "data before training."
        )

    X = clean_df[all_features]
    y = clean_df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=training_config.test_size, random_state=training_config.random_state
    )

    cv_folds = min(training_config.cv_folds, len(X_train))
    if cv_folds < 2:
        raise InsufficientDataError(
            f"Only {len(X_train)} training rows available after the train/test split; "
            "need at least 2 for cross-validation. Lower CV_FOLDS or provide more data."
        )

    smallest_fold_size = max(1, len(X_train) // cv_folds)
    prefix = _param_prefix(use_log_target)
    search_space = _build_search_space(prefix, max_n_neighbors=max(1, smallest_fold_size - 1))

    base_pipeline = build_model_pipeline(
        numeric_features=numeric, categorical_features=categorical, use_log_target=use_log_target
    )

    search = BayesSearchCV(
        base_pipeline,
        search_space,
        n_iter=training_config.bayes_n_iter,
        cv=cv_folds,
        scoring=scoring,
        random_state=training_config.random_state,
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    predictions = best_model.predict(X_test)

    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
        "r2": float(r2_score(y_test, predictions)),
    }

    return TrainResult(
        model=best_model,
        best_params=dict(search.best_params_),
        metrics=metrics,
        features=all_features,
        target_definition=TARGET_DEFINITION,
        trained_at=datetime.now(timezone.utc).isoformat(),
        dataset_size=len(clean_df),
        leakage_experiment=leakage_experiment,
        use_log_target=use_log_target,
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def save_artifact(result: TrainResult, artifact_dir: str, *, filename_prefix: str = "model") -> Path:
    """Persist the joblib model plus a JSON sidecar with hyperparameters, metrics,
    feature list, target definition, timestamp, and dataset size (and a leakage
    warning when applicable)."""
    directory = Path(artifact_dir)
    directory.mkdir(parents=True, exist_ok=True)

    model_path = directory / f"{filename_prefix}.joblib"
    joblib.dump(result.model, model_path)

    metadata: dict[str, Any] = {
        "best_params": _json_safe(result.best_params),
        "metrics": result.metrics,
        "features": result.features,
        "target_definition": result.target_definition,
        "trained_at": result.trained_at,
        "dataset_size": result.dataset_size,
        "leakage_experiment": result.leakage_experiment,
        "use_log_target": result.use_log_target,
    }
    if result.leakage_experiment:
        metadata["warning"] = LEAKAGE_WARNING

    metadata_path = directory / f"{filename_prefix}.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return model_path
