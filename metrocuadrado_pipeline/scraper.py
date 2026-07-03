"""Compliant fetch + pagination layer built on top of metrocuadrado_scraper.py's
extraction core (extract_initial_results / _balanced_json_from_index / _decode_candidate
are reused unchanged; only normalize_property was broadened, in metrocuadrado_scraper.py
itself, with numeric coercion).

Every request goes through RobotsPolicy.can_fetch(...) first and is screened for
anti-bot responses after. No CAPTCHA solving, header spoofing beyond a transparent
user agent, proxy rotation, or auth/paywall bypass happens anywhere in this module.
"""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, urlencode, urljoin, urlparse, urlunparse

import requests

from metrocuadrado_scraper import extract_initial_results, normalize_property

from .antibot import detect_anti_bot
from .config import ScraperConfig
from .robots import RobotsPolicy, load_robots_policy

logger = logging.getLogger(__name__)


class RobotsDisallowedError(RuntimeError):
    def __init__(self, url: str):
        super().__init__(f"robots.txt disallows fetching {url}")
        self.url = url


class AntiBotDetectedError(RuntimeError):
    def __init__(self, url: str, reason: str):
        super().__init__(f"Anti-bot response detected at {url}: {reason}")
        self.url = url
        self.reason = reason


@dataclass
class ScrapeRunResult:
    run_id: str
    started_at: datetime
    finished_at: datetime
    seed_url: str
    robots_policy_source: str
    robots_policy_hash: str
    pages_attempted: int
    pages_allowed: int
    pages_skipped: int
    listings_parsed: int
    listings_upserted: int
    anti_bot_detected: bool
    listings: list[dict[str, Any]] = field(default_factory=list, repr=False)

    def as_document(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "seed_url": self.seed_url,
            "robots_policy_source": self.robots_policy_source,
            "robots_policy_hash": self.robots_policy_hash,
            "pages_attempted": self.pages_attempted,
            "pages_allowed": self.pages_allowed,
            "pages_skipped": self.pages_skipped,
            "listings_parsed": self.listings_parsed,
            "listings_upserted": self.listings_upserted,
            "anti_bot_detected": self.anti_bot_detected,
        }


def _set_from_param(url: str, offset: int) -> str:
    parsed = urlparse(url)
    query = parse_qs(parsed.query)
    query["from"] = [str(offset)]
    return urlunparse(parsed._replace(query=urlencode(query, doseq=True)))


def fetch_page(
    url: str,
    *,
    robots_policy: RobotsPolicy,
    user_agent: str,
    timeout: float,
) -> requests.Response:
    """Fetch one URL, but only after confirming robots.txt allows it, and only
    returning the response if no anti-bot challenge was detected."""
    if not robots_policy.can_fetch(user_agent, url):
        raise RobotsDisallowedError(url)

    headers = {
        "User-Agent": user_agent,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "es-CO,es;q=0.9,en;q=0.8",
    }
    response = requests.get(url, headers=headers, timeout=timeout)

    detection = detect_anti_bot(response.status_code, response.text)
    if detection.detected:
        raise AntiBotDetectedError(url, detection.reason or "unknown")

    response.raise_for_status()
    return response


def run_scrape(
    scraper_config: ScraperConfig,
    *,
    write: bool = True,
    fetch: bool = True,
    persist_fn: Optional[Callable[[list[dict[str, Any]]], int]] = None,
) -> ScrapeRunResult:
    """Run one scraping pass.

    fetch=False evaluates robots policy for the seed URL only and requests nothing
    (the `scrape --no-fetch` CLI command).
    write=False fetches/parses normally but never calls persist_fn (`scrape --dry-run`).
    """
    run_id = str(uuid.uuid4())
    started_at = datetime.now(timezone.utc)
    seed_url = urljoin(scraper_config.base_url, scraper_config.search_url)

    robots_policy = load_robots_policy(scraper_config.base_url, timeout=scraper_config.timeout_seconds)

    if not fetch:
        allowed = robots_policy.can_fetch(scraper_config.user_agent, seed_url)
        finished_at = datetime.now(timezone.utc)
        return ScrapeRunResult(
            run_id=run_id,
            started_at=started_at,
            finished_at=finished_at,
            seed_url=seed_url,
            robots_policy_source=robots_policy.source,
            robots_policy_hash=robots_policy.content_hash,
            pages_attempted=0,
            pages_allowed=1 if allowed else 0,
            pages_skipped=0 if allowed else 1,
            listings_parsed=0,
            listings_upserted=0,
            anti_bot_detected=False,
            listings=[],
        )

    pages_attempted = 0
    pages_allowed = 0
    pages_skipped = 0
    listings_parsed = 0
    listings_upserted = 0
    anti_bot_detected = False
    all_listings: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    offset = 0

    for _ in range(scraper_config.max_pages):
        page_url = _set_from_param(seed_url, offset)
        pages_attempted += 1

        if not robots_policy.can_fetch(scraper_config.user_agent, page_url):
            logger.info("Skipping disallowed URL: %s", page_url)
            pages_skipped += 1
            break

        try:
            response = fetch_page(
                page_url,
                robots_policy=robots_policy,
                user_agent=scraper_config.user_agent,
                timeout=scraper_config.timeout_seconds,
            )
        except AntiBotDetectedError as exc:
            logger.warning("%s", exc)
            anti_bot_detected = True
            break
        except RobotsDisallowedError:
            pages_skipped += 1
            break

        pages_allowed += 1

        try:
            raw_results = extract_initial_results(response.text)
        except ValueError as exc:
            logger.warning("Failed to parse page %s: %s", page_url, exc)
            break

        if not raw_results:
            break

        page_listings = [normalize_property(item, source_url=page_url) for item in raw_results]
        new_listings = [
            listing for listing in page_listings if listing.get("midinmueble") not in seen_ids
        ]

        if not new_listings:
            break

        for listing in new_listings:
            seen_ids.add(listing["midinmueble"])
        all_listings.extend(new_listings)
        listings_parsed += len(new_listings)

        if len(page_listings) < scraper_config.page_size:
            break

        offset += scraper_config.page_size
        time.sleep(scraper_config.delay_seconds)

    if write and persist_fn is not None and all_listings:
        listings_upserted = persist_fn(all_listings)

    finished_at = datetime.now(timezone.utc)
    return ScrapeRunResult(
        run_id=run_id,
        started_at=started_at,
        finished_at=finished_at,
        seed_url=seed_url,
        robots_policy_source=robots_policy.source,
        robots_policy_hash=robots_policy.content_hash,
        pages_attempted=pages_attempted,
        pages_allowed=pages_allowed,
        pages_skipped=pages_skipped,
        listings_parsed=listings_parsed,
        listings_upserted=listings_upserted,
        anti_bot_detected=anti_bot_detected,
        listings=all_listings,
    )
