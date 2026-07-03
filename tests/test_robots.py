from __future__ import annotations

from unittest.mock import patch

import pytest
import requests

from metrocuadrado_pipeline import robots as robots_mod

BASE_URL = "https://www.metrocuadrado.com"
USER_AGENT = "TestBot/1.0"


def _fail_live_fetch(*args, **kwargs):
    raise requests.ConnectionError("simulated network failure")


def test_allowed_url_falls_back_to_local_snapshot_and_permits_search_path():
    with patch.object(robots_mod.requests, "get", side_effect=_fail_live_fetch):
        policy = robots_mod.load_robots_policy(BASE_URL)

    assert policy.source == "local"
    allowed_url = BASE_URL + "/bodega/venta/usado/bogota/jorge-eliecer-gaitan/?search=save&from=0"
    assert policy.can_fetch(USER_AGENT, allowed_url) is True


def test_disallowed_url_is_rejected():
    with patch.object(robots_mod.requests, "get", side_effect=_fail_live_fetch):
        policy = robots_mod.load_robots_policy(BASE_URL)

    disallowed_url = BASE_URL + "/detail/some-listing-123"
    assert policy.can_fetch(USER_AGENT, disallowed_url) is False


def test_live_robots_txt_is_preferred_when_reachable():
    class FakeResponse:
        status_code = 200
        text = "User-agent: *\nDisallow: /private/\n"

        def raise_for_status(self):
            return None

    with patch.object(robots_mod.requests, "get", return_value=FakeResponse()):
        policy = robots_mod.load_robots_policy(BASE_URL)

    assert policy.source == "live"
    assert policy.can_fetch(USER_AGENT, BASE_URL + "/private/x") is False
    assert policy.can_fetch(USER_AGENT, BASE_URL + "/public/x") is True


def test_fails_closed_when_neither_live_nor_local_policy_available(monkeypatch):
    monkeypatch.setattr(robots_mod, "LOCAL_ROBOTS_PATH", robots_mod.LOCAL_ROBOTS_PATH.parent / "does-not-exist.txt")

    with patch.object(robots_mod.requests, "get", side_effect=_fail_live_fetch):
        with pytest.raises(robots_mod.RobotsUnavailableError):
            robots_mod.load_robots_policy(BASE_URL)
