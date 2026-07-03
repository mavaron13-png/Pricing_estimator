"""CLI entry point: scrape, enrich, train, diagnostic-train, predict, import-json."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Any, Optional

import pandas as pd

from . import features as features_mod
from . import import_json as import_json_mod
from . import persistence
from .config import ConfigError, load_mongo_config, load_scraper_config, load_training_config
from .features import apply_quantile_filter
from .ml import train as train_mod
from .ml.pipeline import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from .ml.predict import load_production_model, predict_precio_m2
from .scraper import run_scrape

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def _cmd_scrape(args: argparse.Namespace) -> int:
    scraper_config = load_scraper_config()
    write = not args.dry_run
    mongo_config = load_mongo_config() if (write and not args.no_fetch) else None

    persist_fn = None
    if mongo_config is not None:
        def persist_fn(listings: list[dict[str, Any]]) -> int:
            client = persistence.get_client(mongo_config)
            try:
                collection = persistence.get_listings_collection(client, mongo_config)
                persistence.ensure_indexes(collection)
                return persistence.upsert_listings(collection, listings)
            finally:
                client.close()

    result = run_scrape(scraper_config, write=write, fetch=not args.no_fetch, persist_fn=persist_fn)

    if mongo_config is not None:
        client = persistence.get_client(mongo_config)
        try:
            runs_collection = persistence.get_runs_collection(client, mongo_config)
            persistence.insert_run_metadata(runs_collection, result.as_document())
        finally:
            client.close()

    print(json.dumps(result.as_document(), default=str, indent=2))
    return 0


def _cmd_import_json(args: argparse.Namespace) -> int:
    mongo_config = load_mongo_config()
    summary = import_json_mod.import_listings(args.file, mongo_config)
    print(json.dumps(summary.as_dict(), indent=2))
    return 0


def _cmd_enrich(args: argparse.Namespace) -> int:
    mongo_config = load_mongo_config()
    client = persistence.get_client(mongo_config)
    try:
        collection = persistence.get_listings_collection(client, mongo_config)
        updated = 0
        for document in collection.find({}):
            enriched = features_mod.enrich_document(document)
            collection.update_one({"_id": document["_id"]}, {"$set": enriched})
            updated += 1
        print(json.dumps({"updated": updated}))
    finally:
        client.close()
    return 0


def _load_training_dataframe(mongo_config, *, include_leakage_feature: bool) -> pd.DataFrame:
    client = persistence.get_client(mongo_config)
    try:
        collection = persistence.get_listings_collection(client, mongo_config)
        columns = ["midinmueble", "precio_m2"] + NUMERIC_FEATURES + CATEGORICAL_FEATURES
        if include_leakage_feature:
            columns = columns + ["mvalorventa"]
        projection = {c: 1 for c in columns}
        rows = list(collection.find({"precio_m2": {"$type": "number"}}, projection))
    finally:
        client.close()
    return pd.DataFrame(rows)


def _apply_optional_quantile_filter(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    if args.quantile_lower is None and args.quantile_upper is None:
        return df
    filtered_rows = apply_quantile_filter(
        df.to_dict("records"),
        field="precio_m2",
        lower_quantile=args.quantile_lower,
        upper_quantile=args.quantile_upper,
    )
    return pd.DataFrame(filtered_rows)


def _cmd_train(args: argparse.Namespace) -> int:
    mongo_config = load_mongo_config()
    training_config = load_training_config()
    df = _load_training_dataframe(mongo_config, include_leakage_feature=False)
    df = _apply_optional_quantile_filter(df, args)
    result = train_mod.train_model(
        df, training_config=training_config, leakage_experiment=False, use_log_target=args.log_target,
    )
    path = train_mod.save_artifact(result, training_config.model_artifact_dir)
    print(json.dumps(
        {"model_path": str(path), "metrics": result.metrics, "best_params": train_mod._json_safe(result.best_params)},
        default=str, indent=2,
    ))
    return 0


def _cmd_diagnostic_train(args: argparse.Namespace) -> int:
    mongo_config = load_mongo_config()
    training_config = load_training_config()
    df = _load_training_dataframe(mongo_config, include_leakage_feature=True)
    df = _apply_optional_quantile_filter(df, args)
    result = train_mod.train_model(
        df, training_config=training_config, leakage_experiment=True, use_log_target=args.log_target,
    )
    path = train_mod.save_artifact(result, training_config.diagnostic_artifact_dir)
    print(json.dumps(
        {"model_path": str(path), "metrics": result.metrics, "leakage_experiment": True},
        default=str, indent=2,
    ))
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    training_config = load_training_config()
    model, metadata = load_production_model(training_config.model_artifact_dir)

    features: dict[str, Any] = {}
    if args.mareac is not None:
        features["mareac"] = args.mareac
    if args.marea is not None:
        features["marea"] = args.marea
    if args.categoria is not None:
        features["categoria"] = args.categoria
    if args.mvalorventa is not None:
        features["mvalorventa"] = args.mvalorventa

    result = predict_precio_m2(model, metadata, features)
    print(json.dumps(result, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="metrocuadrado-pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    scrape = subparsers.add_parser("scrape", help="Scrape permitted listing pages into MongoDB.")
    scrape.add_argument("--dry-run", action="store_true", help="Fetch/parse but write nothing to MongoDB.")
    scrape.add_argument("--no-fetch", action="store_true", help="Validate config/robots policy only; fetch nothing.")
    scrape.set_defaults(func=_cmd_scrape)

    import_json = subparsers.add_parser(
        "import-json", help="Import a JSON array of listing records into MongoDB (no mongoimport needed)."
    )
    import_json.add_argument("--file", required=True, help="Path to a JSON file containing an array of listing records.")
    import_json.set_defaults(func=_cmd_import_json)

    enrich = subparsers.add_parser("enrich", help="Recompute precio_m2 for stored listings.")
    enrich.set_defaults(func=_cmd_enrich)

    def _add_training_options(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "--quantile-lower", type=float, default=None,
            help="Drop training rows with precio_m2 below this quantile (0-1) of the loaded dataset.",
        )
        subparser.add_argument(
            "--quantile-upper", type=float, default=None,
            help="Drop training rows with precio_m2 above this quantile (0-1) of the loaded dataset.",
        )
        subparser.add_argument(
            "--log-target", action="store_true",
            help="Train on log1p(precio_m2) via TransformedTargetRegressor instead of the raw target.",
        )

    train = subparsers.add_parser("train", help="Train the leakage-safe production model.")
    _add_training_options(train)
    train.set_defaults(func=_cmd_train)

    diagnostic_train = subparsers.add_parser(
        "diagnostic-train", help="Train the leakage-prone diagnostic model (includes mvalorventa)."
    )
    _add_training_options(diagnostic_train)
    diagnostic_train.set_defaults(func=_cmd_diagnostic_train)

    predict = subparsers.add_parser("predict", help="Predict precio_m2 from the production model.")
    predict.add_argument("--mareac", type=float, default=None)
    predict.add_argument("--marea", type=float, default=None)
    predict.add_argument("--categoria", type=str, default=None)
    predict.add_argument(
        "--mvalorventa", type=float, default=None,
        help="Ignored by the production model; logged as a warning if supplied.",
    )
    predict.set_defaults(func=_cmd_predict)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ConfigError as exc:
        logger.error("Configuration error: %s", exc)
        return 2
    except Exception as exc:  # top-level CLI error boundary
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
