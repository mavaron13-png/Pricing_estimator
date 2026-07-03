from __future__ import annotations

from unittest.mock import patch

from metrocuadrado_pipeline.config import ScraperConfig
from metrocuadrado_pipeline.robots import RobotsPolicy
from metrocuadrado_pipeline.scraper import run_scrape
from urllib.robotparser import RobotFileParser


def _allow_all_policy() -> RobotsPolicy:
    parser = RobotFileParser()
    parser.parse(["User-agent: *", "Allow: /"])
    return RobotsPolicy(parser=parser, source="local", content_hash="test")


def _disallow_all_policy() -> RobotsPolicy:
    parser = RobotFileParser()
    parser.parse(["User-agent: *", "Disallow: /"])
    return RobotsPolicy(parser=parser, source="local", content_hash="test")


def _scraper_config(**overrides) -> ScraperConfig:
    defaults = dict(
        base_url="https://example.test",
        search_url="/bodega/venta/usado/bogota/x/?search=save&from=0",
        user_agent="TestBot/1.0",
        max_pages=3,
        page_size=50,
        delay_seconds=0,
        timeout_seconds=5,
    )
    defaults.update(overrides)
    return ScraperConfig(**defaults)


def test_no_fetch_evaluates_robots_but_requests_nothing():
    with patch("metrocuadrado_pipeline.scraper.load_robots_policy", return_value=_allow_all_policy()):
        with patch("metrocuadrado_pipeline.scraper.requests.get") as mocked_get:
            result = run_scrape(_scraper_config(), fetch=False)

    mocked_get.assert_not_called()
    assert result.pages_attempted == 0
    assert result.pages_allowed == 1
    assert result.listings == []


def test_disallowed_seed_url_is_skipped_without_fetching():
    with patch("metrocuadrado_pipeline.scraper.load_robots_policy", return_value=_disallow_all_policy()):
        with patch("metrocuadrado_pipeline.scraper.requests.get") as mocked_get:
            result = run_scrape(_scraper_config())

    mocked_get.assert_not_called()
    assert result.pages_skipped == 1
    assert result.listings_parsed == 0


def test_anti_bot_response_stops_collection_for_that_url(sample_listings_html):
    class ChallengeResponse:
        status_code = 403
        text = "Incapsula incident id 12345 - access denied"

        def raise_for_status(self):  # pragma: no cover - not reached, detection stops first
            raise AssertionError("raise_for_status should not be called after anti-bot detection")

    with patch("metrocuadrado_pipeline.scraper.load_robots_policy", return_value=_allow_all_policy()):
        with patch("metrocuadrado_pipeline.scraper.requests.get", return_value=ChallengeResponse()):
            result = run_scrape(_scraper_config())

    assert result.anti_bot_detected is True
    assert result.listings_parsed == 0


def test_dry_run_never_calls_persist_fn(sample_listings_html):
    class OkResponse:
        status_code = 200
        text = sample_listings_html

        def raise_for_status(self):
            return None

    persist_calls = []

    def fake_persist(listings):
        persist_calls.append(listings)
        return len(listings)

    with patch("metrocuadrado_pipeline.scraper.load_robots_policy", return_value=_allow_all_policy()):
        with patch("metrocuadrado_pipeline.scraper.requests.get", return_value=OkResponse()):
            result = run_scrape(_scraper_config(), write=False, persist_fn=fake_persist)

    assert result.listings_parsed == 2
    assert persist_calls == []
