from __future__ import annotations

from datetime import datetime, timezone

import mongomock

from metrocuadrado_pipeline import persistence


def _collection():
    client = mongomock.MongoClient()
    return client["testdb"]["listings"]


def test_new_listing_is_inserted_with_created_and_updated_at():
    collection = _collection()
    listing = {"midinmueble": "MID-001", "title": "Bodega A", "mvalorventa": 100.0}

    upserted = persistence.upsert_listings(collection, [listing])

    assert upserted == 1
    doc = collection.find_one({"midinmueble": "MID-001"})
    assert doc["title"] == "Bodega A"
    assert doc["created_at"] is not None
    assert doc["updated_at"] is not None


def test_duplicate_midinmueble_updates_instead_of_duplicating():
    collection = _collection()
    persistence.upsert_listings(collection, [{"midinmueble": "MID-001", "title": "Bodega A"}])
    first = collection.find_one({"midinmueble": "MID-001"})
    original_created_at = first["created_at"]

    persistence.upsert_listings(collection, [{"midinmueble": "MID-001", "title": "Bodega A (actualizada)"}])

    assert collection.count_documents({"midinmueble": "MID-001"}) == 1
    updated = collection.find_one({"midinmueble": "MID-001"})
    assert updated["title"] == "Bodega A (actualizada)"
    # created_at must be preserved across updates.
    assert updated["created_at"] == original_created_at
    assert updated["updated_at"] >= original_created_at


def test_missing_midinmueble_is_skipped():
    collection = _collection()
    upserted = persistence.upsert_listings(collection, [{"title": "Sin id"}, {"midinmueble": "", "title": "Vacio"}])

    assert upserted == 0
    assert collection.count_documents({}) == 0


def test_run_metadata_is_persisted_separately():
    client = mongomock.MongoClient()
    runs_collection = client["testdb"]["scraping_runs"]

    persistence.insert_run_metadata(runs_collection, {
        "run_id": "abc123",
        "started_at": datetime.now(timezone.utc),
        "listings_upserted": 5,
    })

    doc = runs_collection.find_one({"run_id": "abc123"})
    assert doc["listings_upserted"] == 5
