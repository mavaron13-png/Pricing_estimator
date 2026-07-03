"""Typed configuration loaded from environment variables / .env.

Every name here matches .env.example exactly -- keep them in sync.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv is optional at runtime
    pass


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or malformed."""


def _get_str(name: str, *, default: str | None = None, required: bool = False) -> str | None:
    value = os.getenv(name, default)
    if required and not value:
        raise ConfigError(f"Missing required environment variable: {name}")
    return value


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"Environment variable {name} must be a number, got {raw!r}") from exc


@dataclass(frozen=True)
class MongoConfig:
    uri: str
    db: str
    collection: str
    runs_collection: str


@dataclass(frozen=True)
class ScraperConfig:
    base_url: str
    search_url: str
    user_agent: str
    max_pages: int
    page_size: int
    delay_seconds: float
    timeout_seconds: float


@dataclass(frozen=True)
class TrainingConfig:
    random_state: int
    test_size: float
    cv_folds: int
    bayes_n_iter: int
    min_training_rows: int
    model_artifact_dir: str
    diagnostic_artifact_dir: str


def load_mongo_config() -> MongoConfig:
    return MongoConfig(
        uri=_get_str("MONGO_URI", required=True),
        db=_get_str("MONGO_DB", required=True),
        collection=_get_str("MONGO_COLLECTION", required=True),
        runs_collection=_get_str("MONGO_RUNS_COLLECTION", default="scraping_runs"),
    )


def load_scraper_config() -> ScraperConfig:
    return ScraperConfig(
        base_url=_get_str("METRO_BASE_URL", default="https://www.metrocuadrado.com"),
        search_url=_get_str(
            "METRO_SEARCH_URL",
            default="/bodega/venta/usado/bogota/jorge-eliecer-gaitan/?search=save&from=0",
        ),
        user_agent=_get_str("SCRAPER_USER_AGENT", default="MetrocuadradoPipelineBot/0.1"),
        max_pages=_get_int("SCRAPER_MAX_PAGES", 5),
        page_size=_get_int("SCRAPER_PAGE_SIZE", 50),
        delay_seconds=_get_float("SCRAPER_DELAY_SECONDS", 3.0),
        timeout_seconds=_get_float("SCRAPER_TIMEOUT_SECONDS", 20.0),
    )


def load_training_config() -> TrainingConfig:
    return TrainingConfig(
        random_state=_get_int("RANDOM_STATE", 42),
        test_size=_get_float("TEST_SIZE", 0.2),
        cv_folds=_get_int("CV_FOLDS", 5),
        bayes_n_iter=_get_int("BAYES_N_ITER", 30),
        min_training_rows=_get_int("MIN_TRAINING_ROWS", 30),
        model_artifact_dir=_get_str("MODEL_ARTIFACT_DIR", default="models/production"),
        diagnostic_artifact_dir=_get_str(
            "DIAGNOSTIC_ARTIFACT_DIR", default="models/diagnostic_leakage"
        ),
    )
