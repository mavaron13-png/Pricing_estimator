"""MongoDB persistence: listings collection (deduped by midinmueble) and a separate
run-metadata collection (MONGO_RUNS_COLLECTION)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable

from pymongo import ASCENDING, MongoClient
from pymongo.collection import Collection

from .config import MongoConfig


@dataclass(frozen=True)
class UpsertStats:
    """Raw MongoDB update-result counters, aggregated across every listing in one
    upsert batch: matched (filter matched an existing doc), modified (matched AND the
    write changed it), upserted (a new doc was inserted)."""

    matched: int
    modified: int
    upserted: int

    @property
    def written(self) -> int:
        return self.upserted + self.modified


def get_client(mongo_config: MongoConfig) -> MongoClient:
    return MongoClient(mongo_config.uri)


def get_listings_collection(client: MongoClient, mongo_config: MongoConfig) -> Collection:
    return client[mongo_config.db][mongo_config.collection]


def get_runs_collection(client: MongoClient, mongo_config: MongoConfig) -> Collection:
    return client[mongo_config.db][mongo_config.runs_collection]


def ensure_indexes(collection: Collection) -> None:
    collection.create_index([("midinmueble", ASCENDING)], unique=True, name="uniq_midinmueble")
    collection.create_index([("precio_m2", ASCENDING)], name="idx_precio_m2")
    collection.create_index([("categoria", ASCENDING)], name="idx_categoria")
    collection.create_index([("source_url", ASCENDING)], name="idx_source_url")
    collection.create_index([("scraped_at", ASCENDING)], name="idx_scraped_at")


def upsert_listings_with_stats(collection: Collection, listings: Iterable[dict[str, Any]]) -> UpsertStats:
    """Upsert listings keyed by midinmueble. created_at is set only on insert
    ($setOnInsert) and preserved across updates; updated_at is refreshed every write.
    Records without a midinmueble are skipped. Returns raw matched/modified/upserted
    counters from MongoDB's update results.

    Uses one update_one(..., upsert=True) call per listing rather than bulk_write:
    scrape/import runs are page-sized (tens to low hundreds of documents), so
    bulk_write's throughput advantage isn't worth it here, and per-document upserts
    sidestep driver/mock incompatibilities in bulk_write's newer options across
    pymongo versions.
    """
    now = datetime.now(timezone.utc)
    matched = modified = upserted = 0

    for listing in listings:
        midinmueble = listing.get("midinmueble")
        if not midinmueble:
            continue

        payload = dict(listing)
        payload["updated_at"] = now
        payload.pop("created_at", None)

        result = collection.update_one(
            {"midinmueble": midinmueble},
            {"$set": payload, "$setOnInsert": {"created_at": now}},
            upsert=True,
        )
        matched += result.matched_count
        modified += result.modified_count
        if result.upserted_id is not None:
            upserted += 1

    return UpsertStats(matched=matched, modified=modified, upserted=upserted)


def upsert_listings(collection: Collection, listings: Iterable[dict[str, Any]]) -> int:
    """Convenience wrapper over upsert_listings_with_stats for callers (the scraper)
    that only need a single written-count, not the full matched/modified/upserted
    breakdown."""
    return upsert_listings_with_stats(collection, listings).written


def insert_run_metadata(runs_collection: Collection, run_document: dict[str, Any]) -> None:
    runs_collection.insert_one(dict(run_document))
