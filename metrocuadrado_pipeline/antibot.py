"""Anti-bot / access-control response detection.

Detection only ever leads to *stopping* collection for the affected URL -- never to
retrying with different headers, rotating proxies, solving CAPTCHAs, or any other
form of evasion.
"""
from __future__ import annotations

from dataclasses import dataclass

CHALLENGE_STATUS_CODES = {403, 429, 503}

CHALLENGE_BODY_MARKERS = (
    "incapsula",
    "_incapsula_resource",
    "captcha",
    "access denied",
    "request unsuccessful",
)

EXPECTED_PAYLOAD_MARKER = "initialresults"
MIN_EXPECTED_PAYLOAD_LENGTH = 3000


@dataclass(frozen=True)
class AntiBotDetection:
    detected: bool
    reason: str | None = None


def detect_anti_bot(status_code: int, body: str) -> AntiBotDetection:
    lowered = (body or "").lower()
    marker = next((m for m in CHALLENGE_BODY_MARKERS if m in lowered), None)

    if marker:
        return AntiBotDetection(True, f"body marker '{marker}'")
    if status_code in CHALLENGE_STATUS_CODES:
        return AntiBotDetection(True, f"blocked status {status_code}")
    if (
        status_code == 200
        and EXPECTED_PAYLOAD_MARKER not in lowered
        and len(lowered) < MIN_EXPECTED_PAYLOAD_LENGTH
    ):
        return AntiBotDetection(True, "200 response without expected initialResults payload")
    return AntiBotDetection(False)
