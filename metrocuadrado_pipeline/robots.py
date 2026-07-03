"""robots.txt policy loading and enforcement.

Every fetch in this project must be gated by RobotsPolicy.can_fetch(...) before the
request is made. If neither a live nor a local robots.txt can be loaded, this module
fails closed (raises) rather than defaulting to "allow everything".
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests

logger = logging.getLogger(__name__)

LOCAL_ROBOTS_PATH = Path(__file__).resolve().parent.parent / "robots.txt"


class RobotsUnavailableError(RuntimeError):
    """Neither a live nor a local robots.txt policy could be loaded."""


@dataclass(frozen=True)
class RobotsPolicy:
    parser: RobotFileParser
    source: str  # "live" or "local"
    content_hash: str

    def can_fetch(self, user_agent: str, url: str) -> bool:
        return self.parser.can_fetch(user_agent, url)


def _hash_lines(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _parse_lines(lines: list[str]) -> RobotFileParser:
    # Python's stdlib RobotFileParser treats a blank line as a record separator: if a
    # blank line appears between "User-agent: *" and its Disallow/Allow rules (common
    # in hand-formatted robots.txt files, including the local snapshot in this repo),
    # it silently discards the entire rule block and every subsequent directive with
    # no error -- can_fetch() then returns True for everything. Blank lines are only
    # meaningful as separators between distinct User-agent blocks, and a new
    # "User-agent:" line already triggers that separation on its own, so stripping
    # blank lines entirely is safe and avoids this correctness trap.
    non_blank_lines = [line for line in lines if line.strip()]
    parser = RobotFileParser()
    parser.parse(non_blank_lines)
    return parser


def load_robots_policy(base_url: str, *, timeout: float = 10.0) -> RobotsPolicy:
    """Load robots.txt for base_url: try a live fetch first, fall back to the local
    snapshot committed in the repo, and fail closed if neither is available."""
    robots_url = urlparse(base_url)._replace(path="/robots.txt", query="", fragment="").geturl()

    try:
        response = requests.get(robots_url, timeout=timeout)
        response.raise_for_status()
        lines = response.text.splitlines()
        logger.info("Loaded live robots.txt from %s", robots_url)
        return RobotsPolicy(parser=_parse_lines(lines), source="live", content_hash=_hash_lines(lines))
    except Exception as exc:
        logger.warning("Live robots.txt fetch failed (%s); falling back to local snapshot", exc)

    if LOCAL_ROBOTS_PATH.exists():
        lines = LOCAL_ROBOTS_PATH.read_text(encoding="utf-8").splitlines()
        logger.info("Loaded local robots.txt snapshot from %s", LOCAL_ROBOTS_PATH)
        return RobotsPolicy(parser=_parse_lines(lines), source="local", content_hash=_hash_lines(lines))

    raise RobotsUnavailableError(
        f"Could not load robots.txt from {robots_url} or local snapshot "
        f"{LOCAL_ROBOTS_PATH}; failing closed, no scraping will be performed."
    )
