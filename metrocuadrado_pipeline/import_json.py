"""Import a JSON array of listing records into MongoDB -- for seeding/backfilling
from hand-crafted or previously-exported data through the same validation and
persistence path as the scraper. Uses pymongo directly; never shells out to
mongoimport."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

from metrocuadrado_scraper import _coerce_numeric

from . import persistence
from .config import MongoConfig
from .features import compute_precio_m2

logger = logging.getLogger(__name__)

REQUIRED_FIELDS = ["title", "midinmueble", "mvalorventa", "marea", "mareac", "categoria"]
NUMERIC_FIELDS = ["mvalorventa", "marea", "mareac"]


@dataclass(frozen=True)
class ImportSummary:
    matched: int
    modified: int
    upserted: int
    total_input: int
    db: str
    collection: str
    skipped: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "matched": self.matched,
            "modified": self.modified,
            "upserted": self.upserted,
            "total_input": self.total_input,
            "db": self.db,
            "collection": self.collection,
            "skipped": self.skipped,
        }


def load_records(file_path: Union[str, Path]) -> list[dict[str, Any]]:
    """Read and parse a JSON file expected to contain a top-level array of listing
    records. Raises ValueError with a clear message if the file isn't a JSON array."""
    path = Path(file_path)
    data = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(data, list):
        raise ValueError(
            f"Expected a JSON array of listing records in {path}, got {type(data).__name__}"
        )
    return data


def _validate_record(record: Any) -> Optional[str]:
    """Return None if the record has every required field, else a reason string."""
    if not isinstance(record, dict):
        return f"record is not a JSON object (got {type(record).__name__})"

    missing = [field for field in REQUIRED_FIELDS if field not in record]
    if missing:
        return f"missing required field(s): {missing}"

    if not record.get("midinmueble"):
        return "midinmueble is empty"

    return None


def _prepare_record(record: dict[str, Any]) -> dict[str, Any]:
    """Coerce numeric fields and compute precio_m2 when the record doesn't already
    provide a valid one, mirroring the scraper's normalize_property + enrichment
    behavior so imported and scraped listings end up structurally identical."""
    prepared = dict(record)

    for field in NUMERIC_FIELDS:
        prepared[field] = _coerce_numeric(prepared.get(field))

    existing_precio_m2 = _coerce_numeric(prepared.get("precio_m2"))
    prepared["precio_m2"] = (
        existing_precio_m2
        if existing_precio_m2 is not None
        else compute_precio_m2(prepared.get("mvalorventa"), prepared.get("mareac"))
    )

    prepared.setdefault("scraped_at", datetime.now(timezone.utc))
    return prepared


def import_listings(file_path: Union[str, Path], mongo_config: MongoConfig) -> ImportSummary:
    """Validate, enrich, and upsert every record in `file_path` into MongoDB, creating
    the same indexes the scraper/persistence layer relies on."""
    records = load_records(file_path)

    prepared_listings = []
    skipped = 0
    for record in records:
        reason = _validate_record(record)
        if reason is not None:
            identifier = record.get("midinmueble") if isinstance(record, dict) else record
            logger.warning("Skipping invalid record (%s): %r", reason, identifier)
            skipped += 1
            continue
        prepared_listings.append(_prepare_record(record))

    client = persistence.get_client(mongo_config)
    try:
        collection = persistence.get_listings_collection(client, mongo_config)
        persistence.ensure_indexes(collection)
        stats = persistence.upsert_listings_with_stats(collection, prepared_listings)
    finally:
        client.close()

    return ImportSummary(
        matched=stats.matched,
        modified=stats.modified,
        upserted=stats.upserted,
        total_input=len(records),
        db=mongo_config.db,
        collection=mongo_config.collection,
        skipped=skipped,
    )
