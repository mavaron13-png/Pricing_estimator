from __future__ import annotations

from metrocuadrado_scraper import extract_initial_results, normalize_property


def test_extracts_required_fields_from_fixture(sample_listings_html):
    raw_results = extract_initial_results(sample_listings_html)
    assert len(raw_results) == 2

    listings = [normalize_property(item, source_url="https://example.test/page") for item in raw_results]

    first = listings[0]
    assert first["title"] == "Bodega Zona Industrial"
    assert first["midinmueble"] == "MID-001"
    assert first["mvalorventa"] == 500000000.0
    assert first["marea"] == 100.0
    assert first["mareac"] == 90.0
    assert first["categoria"] == "Bodega"
    assert first["source_url"] == "https://example.test/page"
    assert first["scraped_at"] is not None


def test_malformed_numeric_field_becomes_none_without_crashing(sample_listings_html):
    raw_results = extract_initial_results(sample_listings_html)
    listings = [normalize_property(item, source_url="https://example.test/page") for item in raw_results]

    malformed = listings[1]
    assert malformed["midinmueble"] == "MID-002"
    # "no-es-un-numero" cannot be coerced to a number -> None, not a crash.
    assert malformed["mvalorventa"] is None
    # mareac=0 is numeric and coerces fine (0.0); precio_m2 rules treat 0 as invalid,
    # not the parser -- the parser's job is just numeric coercion.
    assert malformed["mareac"] == 0.0
    assert malformed["marea"] == 80.0
