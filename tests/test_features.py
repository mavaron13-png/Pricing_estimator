from __future__ import annotations

import pytest

from metrocuadrado_pipeline.features import (
    apply_quantile_filter,
    compute_precio_m2,
    enrich_document,
    flag_outliers,
)


def test_valid_inputs_compute_precio_m2():
    assert compute_precio_m2(500_000_000, 100) == 5_000_000.0


@pytest.mark.parametrize(
    "mvalorventa,mareac",
    [
        (None, 100),
        (500_000_000, None),
        (0, 100),
        (500_000_000, 0),
        ("not-a-number", 100),
        (500_000_000, "not-a-number"),
        (-500_000_000, 100),
        (500_000_000, -100),
    ],
)
def test_invalid_inputs_yield_none(mvalorventa, mareac):
    assert compute_precio_m2(mvalorventa, mareac) is None


def test_enrich_document_sets_precio_m2_and_outlier_flags():
    document = {"mvalorventa": 500_000_000, "mareac": 100, "marea": 110}
    enriched = enrich_document(document)

    assert enriched["precio_m2"] == 5_000_000.0
    assert enriched["is_outlier"] is False
    assert enriched["outlier_fields"] == []


def test_enrich_document_with_invalid_target_inputs_sets_null_and_flags_no_crash():
    document = {"mvalorventa": None, "mareac": 0, "marea": 50}
    enriched = enrich_document(document)

    assert enriched["precio_m2"] is None


def test_outlier_flagging_does_not_delete_or_raise():
    document = {"mvalorventa": 500_000_000, "mareac": 100, "marea": 110, "precio_m2": 999_999_999}
    flags = flag_outliers(document)
    assert "precio_m2" in flags


def test_quantile_filter_excludes_extremes_without_touching_storage():
    rows = [{"precio_m2": v} for v in [1, 2, 3, 4, 5, 6, 7, 8, 9, 1000]]
    filtered = apply_quantile_filter(rows, lower_quantile=0.05, upper_quantile=0.9)

    assert all(r["precio_m2"] < 1000 for r in filtered)
    assert len(filtered) < len(rows)


def test_quantile_filter_is_noop_when_bounds_not_provided():
    rows = [{"precio_m2": v} for v in [1, 2, 3]]
    assert apply_quantile_filter(rows) == rows
