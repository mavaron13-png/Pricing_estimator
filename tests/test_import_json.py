from __future__ import annotations

import json
from unittest.mock import patch

import mongomock
import pytest

from metrocuadrado_pipeline import import_json as import_json_mod
from metrocuadrado_pipeline.config import MongoConfig


def _mongo_config(db_name: str) -> MongoConfig:
    return MongoConfig(
        uri="mongodb://localhost:27017",
        db=db_name,
        collection="listings",
        runs_collection="scraping_runs",
    )


def _write_json(tmp_path, records, name: str = "seed.json") -> str:
    path = tmp_path / name
    path.write_text(json.dumps(records), encoding="utf-8")
    return str(path)


class _ImportHarness:
    """A shared mongomock client so the import call and test assertions see the same
    in-memory database (separate mongomock.MongoClient(...) instances do NOT share
    state, even with an identical URI)."""

    def __init__(self, mongo_config: MongoConfig):
        self.mongo_config = mongo_config
        self.client = mongomock.MongoClient(mongo_config.uri)
        self.collection = self.client[mongo_config.db][mongo_config.collection]

    def import_file(self, file_path: str):
        with patch("metrocuadrado_pipeline.persistence.MongoClient", return_value=self.client):
            return import_json_mod.import_listings(file_path, self.mongo_config)


def test_valid_import_upserts_all_records_and_reports_summary(tmp_path):
    harness = _ImportHarness(_mongo_config("test_import_valid"))
    records = [
        {
            "title": "Bodega A",
            "midinmueble": "MID-001",
            "mvalorventa": 500_000_000,
            "marea": 100,
            "mareac": 90,
            "categoria": "Bodega",
        },
        {
            "title": "Bodega B",
            "midinmueble": "MID-002",
            "mvalorventa": 300_000_000,
            "marea": 60,
            "mareac": 55,
            "categoria": "Bodega",
        },
    ]
    file_path = _write_json(tmp_path, records)

    summary = harness.import_file(file_path)
    result = summary.as_dict()

    assert result["total_input"] == 2
    assert result["upserted"] == 2
    assert result["matched"] == 0
    assert result["modified"] == 0
    assert result["skipped"] == 0
    assert result["db"] == "test_import_valid"
    assert result["collection"] == "listings"

    assert harness.collection.count_documents({}) == 2
    doc = harness.collection.find_one({"midinmueble": "MID-001"})
    assert doc["title"] == "Bodega A"
    assert doc["precio_m2"] == pytest.approx(500_000_000 / 90)


def test_duplicate_midinmueble_is_upserted_not_duplicated(tmp_path):
    harness = _ImportHarness(_mongo_config("test_import_duplicate"))
    record = {
        "title": "Bodega A",
        "midinmueble": "MID-001",
        "mvalorventa": 500_000_000,
        "marea": 100,
        "mareac": 90,
        "categoria": "Bodega",
    }

    first_summary = harness.import_file(_write_json(tmp_path, [record], "seed1.json"))
    assert first_summary.upserted == 1
    assert first_summary.modified == 0

    updated_record = dict(record, title="Bodega A (renovada)", mvalorventa=520_000_000)
    second_summary = harness.import_file(_write_json(tmp_path, [updated_record], "seed2.json"))

    assert second_summary.upserted == 0
    assert second_summary.matched == 1
    assert second_summary.modified == 1

    assert harness.collection.count_documents({"midinmueble": "MID-001"}) == 1
    doc = harness.collection.find_one({"midinmueble": "MID-001"})
    assert doc["title"] == "Bodega A (renovada)"
    assert doc["precio_m2"] == pytest.approx(520_000_000 / 90)


def test_missing_midinmueble_is_skipped_and_reported(tmp_path):
    harness = _ImportHarness(_mongo_config("test_import_missing_id"))
    records = [
        {
            "title": "Bodega Sin Id",
            "midinmueble": "",
            "mvalorventa": 500_000_000,
            "marea": 100,
            "mareac": 90,
            "categoria": "Bodega",
        },
        {
            "title": "Bodega Con Id",
            "midinmueble": "MID-002",
            "mvalorventa": 300_000_000,
            "marea": 60,
            "mareac": 55,
            "categoria": "Bodega",
        },
    ]
    file_path = _write_json(tmp_path, records)

    summary = harness.import_file(file_path)

    assert summary.total_input == 2
    assert summary.skipped == 1
    assert summary.upserted == 1

    assert harness.collection.count_documents({}) == 1
    assert harness.collection.find_one({"midinmueble": "MID-002"}) is not None


def test_record_missing_a_required_field_is_skipped(tmp_path):
    harness = _ImportHarness(_mongo_config("test_import_missing_field"))
    records = [
        {
            # no "categoria" key at all
            "title": "Bodega Incompleta",
            "midinmueble": "MID-003",
            "mvalorventa": 500_000_000,
            "marea": 100,
            "mareac": 90,
        },
    ]
    file_path = _write_json(tmp_path, records)

    summary = harness.import_file(file_path)

    assert summary.skipped == 1
    assert summary.upserted == 0
    assert harness.collection.count_documents({}) == 0


def test_precio_m2_is_computed_when_missing_from_input(tmp_path):
    harness = _ImportHarness(_mongo_config("test_import_compute_precio_m2"))
    records = [
        {
            "title": "Bodega Sin precio_m2",
            "midinmueble": "MID-004",
            "mvalorventa": 400_000_000,
            "marea": 90,
            "mareac": 80,
            "categoria": "Bodega",
        },
    ]
    file_path = _write_json(tmp_path, records)

    harness.import_file(file_path)

    doc = harness.collection.find_one({"midinmueble": "MID-004"})
    assert doc["precio_m2"] == pytest.approx(400_000_000 / 80)


def test_precio_m2_is_null_when_inputs_invalid_not_a_crash(tmp_path):
    harness = _ImportHarness(_mongo_config("test_import_invalid_precio_m2"))
    records = [
        {
            "title": "Bodega Area Invalida",
            "midinmueble": "MID-005",
            "mvalorventa": 400_000_000,
            "marea": 90,
            "mareac": 0,
            "categoria": "Bodega",
        },
    ]
    file_path = _write_json(tmp_path, records)

    summary = harness.import_file(file_path)

    assert summary.upserted == 1
    doc = harness.collection.find_one({"midinmueble": "MID-005"})
    assert doc["precio_m2"] is None


def test_existing_precio_m2_in_input_is_respected(tmp_path):
    harness = _ImportHarness(_mongo_config("test_import_explicit_precio_m2"))
    records = [
        {
            "title": "Bodega Con precio_m2 Explicito",
            "midinmueble": "MID-006",
            "mvalorventa": 400_000_000,
            "marea": 90,
            "mareac": 80,
            "categoria": "Bodega",
            "precio_m2": 9_999_999,
        },
    ]
    file_path = _write_json(tmp_path, records)

    harness.import_file(file_path)

    doc = harness.collection.find_one({"midinmueble": "MID-006"})
    assert doc["precio_m2"] == 9_999_999


def test_indexes_are_created(tmp_path):
    harness = _ImportHarness(_mongo_config("test_import_indexes"))
    records = [
        {
            "title": "Bodega A",
            "midinmueble": "MID-001",
            "mvalorventa": 500_000_000,
            "marea": 100,
            "mareac": 90,
            "categoria": "Bodega",
        },
    ]
    file_path = _write_json(tmp_path, records)

    harness.import_file(file_path)

    index_names = set(harness.collection.index_information().keys())
    assert {"uniq_midinmueble", "idx_precio_m2", "idx_categoria", "idx_source_url", "idx_scraped_at"} <= index_names


def test_non_array_json_raises_clear_error(tmp_path):
    harness = _ImportHarness(_mongo_config("test_import_bad_json"))
    path = tmp_path / "not_a_list.json"
    path.write_text(json.dumps({"title": "not an array"}), encoding="utf-8")

    with pytest.raises(ValueError, match="Expected a JSON array"):
        harness.import_file(str(path))
