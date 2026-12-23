"""PRD-293 US-202: the three limits of D25 are read per request, without a restart.

* Requests a minute from one address: with the policy plane off and nothing set on the screen, no
  request is limited; with the plane on, the environment's limit applies as before; set on the screen
  with the plane off, it applies. The routes a server key reaches limit their other callers on the
  same rule.
* Requests a minute for one server key: the value set on the screen is the ceiling every key meets.
* A value set on the screen below the floor is refused at save with a plain sentence, and one stored
  anyway is read as the floor; the environment's value applies as it is.
* Each limit follows a saved row once the refresher has read it (real rows, through the resolver's session
  seam, in a transaction rolled back at the end), and the daily spend limit follows D24's order.
* main.py installs the limiter with its middleware whatever the plane says.
"""
from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text
from starlette.requests import Request

from config import config
from core.auth import request_limits
from core.auth import server_key_ip_limit as ip_limit
from core.auth.app_rate_limit import AppRateLimitMiddleware, install_app_rate_limit
from core.auth.request_limit_sync import RequestLimitSync
from core.auth.request_limits import (
    CATEGORY,
    MIN_REQUESTS_PER_MINUTE as FLOOR,
    REQUESTS_KEY,
    SERVER_KEY_REQUESTS_KEY,
    floor_refusal,
    keep_limit_rows,
    limit_applies,
    requests_per_minute,
    server_key_requests_per_minute,
)
from core.settings_register import resolver
from core.settings_register.resolver import StoredRow
from services import credit_watch, daily_spend_guard, key_limits
from services.daily_spend_guard import SOURCE_ENVIRONMENT, SOURCE_SETTING, SpendLimit

ORCH = Path(__file__).resolve().parents[1]
TWINS = ("APP_RATE_LIMIT_PER_MINUTE", "SERVER_KEY_REQUESTS_PER_MINUTE", "SPEND_CEILING_USD")
SPEND_CATEGORY, SPEND_KEY = "llm_cost_audit", "spend_ceiling_usd"
MARK = "prd293-us202-test"
SPENT = 30.0
REFUSAL = (f"Choose at least {FLOOR} requests a minute. A lower limit would refuse the requests "
           "the app's own pages make.")

DELETE_ROWS = "DELETE FROM system_settings WHERE category = :category AND key = :key"
INSERT_ROW = (
    "INSERT INTO system_settings (category, key, value, default_value, value_type, is_sensitive, "
    "is_required, created_by, set_at) VALUES (:category, :key, :value, '', 'number', false, false, :mark, :set_at)"
)


# --------------------------------------------------------------------------- stand-ins


@pytest.fixture
def screen(monkeypatch) -> dict:
    """The values set on the screen (empty: nothing set), as the rows the request limits keep: a value here
    is a row set here, and a key with none has no row kept. The lock is off."""
    stored: dict = {}
    monkeypatch.setattr(config, "SETTINGS_ENVIRONMENT_LOCK", False)
    monkeypatch.setattr(request_limits, "_row", lambda key: (
        StoredRow(value=str(stored[(CATEGORY, key)]), set_here=True) if (CATEGORY, key) in stored else None))
    return stored


def _plane(monkeypatch, on: bool, mode: str = "on") -> None:
    monkeypatch.setattr(config, "POLICY_PLANE_ENABLED", on)
    monkeypatch.setattr(config, "POLICY_PLANE_MODE", mode if on else "off")


def _client() -> TestClient:
    app = FastAPI()

    @app.get("/ping")
    def ping() -> dict:
        return {"ok": True}

    install_app_rate_limit(app)
    return TestClient(app)


def _answers(client: TestClient, count: int) -> list:
    return [client.get("/ping").status_code for _ in range(count)]


def _refused_on_the_last(answers: list, allowed: int) -> bool:
    return answers == [200] * allowed + [429]


class _KeyRow:
    """A session that answers one key's own limits, (requests, tokens), as ``limits_for`` asks."""

    def __init__(self, own=(None, None)):
        self.own = own

    def query(self, *_columns):
        return self

    def filter(self, *_criteria):
        return self

    def first(self):
        return self.own


class _Window:
    """A request window that records each limit it was asked to count against."""

    def __init__(self):
        self.limits: list = []

    def check(self, key_id, limit, window=None, *, quiet=False, label=""):
        self.limits.append(limit)
        return (True, limit, limit - 1, 60)


def _request() -> Request:
    return Request({"type": "http", "method": "POST", "path": "/api/agents/1/execute", "query_string": b"",
                    "headers": [(b"x-forwarded-for", b"203.0.113.7")], "client": ("203.0.113.7", 1234)})


# --------------------------------------------------------------------------- requests a minute from one address


def test_with_the_plane_off_and_nothing_set_no_request_is_limited(screen, monkeypatch):
    _plane(monkeypatch, False)
    monkeypatch.setattr(config, "APP_RATE_LIMIT_PER_MINUTE", 3)
    assert limit_applies() is False
    assert set(_answers(_client(), FLOOR + 5)) == {200}


def test_while_the_plane_is_on_the_environments_limit_applies_as_before(screen, monkeypatch):
    _plane(monkeypatch, True)
    monkeypatch.setattr(config, "APP_RATE_LIMIT_PER_MINUTE", 3)
    assert _refused_on_the_last(_answers(_client(), 4), 3)


def test_a_plane_that_only_watches_limits_no_request(screen, monkeypatch):
    """PRD-192: ``shadow`` records what enforcement would do. A limit there would be the plane changing requests."""
    _plane(monkeypatch, True, mode="shadow")
    monkeypatch.setattr(config, "APP_RATE_LIMIT_PER_MINUTE", 3)
    assert limit_applies() is False
    assert set(_answers(_client(), 6)) == {200}


def test_a_value_set_on_the_screen_applies_with_the_plane_off(screen, monkeypatch):
    _plane(monkeypatch, False)
    screen[(CATEGORY, REQUESTS_KEY)] = FLOOR
    assert limit_applies() is True
    assert _refused_on_the_last(_answers(_client(), FLOOR + 1), FLOOR)


def test_the_server_key_routes_limit_their_other_callers_on_the_same_rule(screen, monkeypatch):
    _plane(monkeypatch, False)
    window = _Window()
    ip_limit.limit_this_caller(_request(), store=window)
    ip_limit.limit_failed_key(_request(), store=window)
    assert window.limits == []

    screen[(CATEGORY, REQUESTS_KEY)] = FLOOR + 10
    ip_limit.limit_this_caller(_request(), store=window)
    ip_limit.limit_failed_key(_request(), store=window)
    assert window.limits == [FLOOR + 10, FLOOR + 10]


# --------------------------------------------------------------------------- the floor


def test_a_value_set_here_under_the_floor_is_read_as_the_floor(screen):
    screen[(CATEGORY, REQUESTS_KEY)] = 5
    screen[(CATEGORY, SERVER_KEY_REQUESTS_KEY)] = 1
    assert (requests_per_minute(), server_key_requests_per_minute()) == (FLOOR, FLOOR)


def test_the_environments_value_applies_as_it_is(screen, monkeypatch):
    monkeypatch.setattr(config, "APP_RATE_LIMIT_PER_MINUTE", 5)
    monkeypatch.setattr(config, "SERVER_KEY_REQUESTS_PER_MINUTE", 7)
    assert (requests_per_minute(), server_key_requests_per_minute()) == (5, 7)


def test_a_value_set_here_that_is_not_a_whole_number_gives_way_to_the_environment(screen, monkeypatch):
    monkeypatch.setattr(config, "APP_RATE_LIMIT_PER_MINUTE", 60)
    screen[(CATEGORY, REQUESTS_KEY)] = "lots"
    assert requests_per_minute() == 60


@pytest.mark.parametrize("value", [FLOOR, FLOOR + 1, str(FLOOR), "600", 10000])
def test_a_save_at_or_over_the_floor_is_allowed(value):
    assert floor_refusal(value) is None


@pytest.mark.parametrize("value", [FLOOR - 1, 1, 0, -5, "29"])
def test_a_save_under_the_floor_is_refused_with_a_plain_sentence(value):
    assert floor_refusal(value) == REFUSAL


@pytest.mark.parametrize("value", ["", None, "lots", 30.5])
def test_a_save_that_is_not_a_whole_number_is_refused(value):
    assert floor_refusal(value) == "Requests a minute must be a whole number."


# --------------------------------------------------------------------------- requests a minute for one server key


def test_the_server_key_ceiling_is_the_value_set_on_the_screen(screen, monkeypatch):
    monkeypatch.setattr(config, "SERVER_KEY_REQUESTS_PER_MINUTE", 600)
    assert key_limits.limits_for(_KeyRow(), "key-1").requests == 600
    screen[(CATEGORY, SERVER_KEY_REQUESTS_KEY)] = 45
    assert key_limits.limits_for(_KeyRow(), "key-1").requests == 45
    assert key_limits.limits_for(_KeyRow((40, None)), "key-1").requests == 40  # a key's own lower limit


# --------------------------------------------------------------------------- real rows, through the resolver


@pytest.fixture
def rows(monkeypatch, db_session):
    """Saves a row as a save does (its value, and ``set_at`` when set here) and tells the resolver; the
    resolver reads through this test's session, and the request limits' refresher reads the rows once (its
    next tick). No twin is set and the lock is off."""
    for name in TWINS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config, "SETTINGS_ENVIRONMENT_LOCK", False)
    monkeypatch.setattr(resolver, "_session_scope", lambda: nullcontext(db_session))
    resolver.forget()
    keep_limit_rows({})

    def save(category: str, key: str, value: str, *, here: bool = True) -> None:
        db_session.execute(text(DELETE_ROWS), {"category": category, "key": key})
        db_session.execute(text(INSERT_ROW), {"category": category, "key": key, "value": value, "mark": MARK,
                                              "set_at": datetime.now(timezone.utc) if here else None})
        db_session.flush()
        resolver.forget(category, key)
        assert RequestLimitSync().tick() is True

    yield save
    resolver.forget()
    keep_limit_rows({})


def test_the_address_limit_follows_a_saved_value_on_the_next_request(rows, monkeypatch):
    _plane(monkeypatch, False)
    rows(CATEGORY, REQUESTS_KEY, "100", here=False)  # a value on the row nobody set here
    client = _client()
    assert set(_answers(client, FLOOR + 1)) == {200}

    rows(CATEGORY, REQUESTS_KEY, str(FLOOR))
    assert _refused_on_the_last(_answers(client, FLOOR + 1), FLOOR)


def test_the_server_key_ceiling_follows_a_saved_value_on_the_next_request(rows, monkeypatch):
    monkeypatch.setattr(config, "SERVER_KEY_REQUESTS_PER_MINUTE", 600)
    rows(CATEGORY, SERVER_KEY_REQUESTS_KEY, "45")
    assert key_limits.limits_for(_KeyRow(), "key-1").requests == 45
    rows(CATEGORY, SERVER_KEY_REQUESTS_KEY, "50")
    assert key_limits.limits_for(_KeyRow(), "key-1").requests == 50
    rows(CATEGORY, SERVER_KEY_REQUESTS_KEY, "5")
    assert key_limits.limits_for(_KeyRow(), "key-1").requests == FLOOR


def test_the_spend_limit_follows_a_saved_value_in_d24s_order(rows, monkeypatch):
    monkeypatch.setattr(config, "SPEND_CEILING_USD", 10.0)
    monkeypatch.setattr(daily_spend_guard, "spent_today_usd", lambda db, workspace_id: SPENT)
    monkeypatch.setattr(credit_watch, "_schedule_check", lambda workspace_id: None)

    def refused() -> bool:
        return daily_spend_guard.refuse_new_work(None, "ws-1", "board task 1") is not None

    rows(SPEND_CATEGORY, SPEND_KEY, "100", here=False)  # nobody set it here: the environment's 10 applies
    assert daily_spend_guard.spend_limit() == SpendLimit(usd=10.0, source=SOURCE_ENVIRONMENT)
    assert refused() is True

    rows(SPEND_CATEGORY, SPEND_KEY, "100")  # set here: it wins over the environment
    assert daily_spend_guard.spend_limit() == SpendLimit(usd=100.0, source=SOURCE_SETTING)
    assert refused() is False

    rows(SPEND_CATEGORY, SPEND_KEY, "0")  # 0 set here: no limit, the environment not consulted
    assert daily_spend_guard.spend_limit() == SpendLimit(usd=0.0, source=None)
    assert refused() is False

    rows(SPEND_CATEGORY, SPEND_KEY, "25")
    assert refused() is True


# --------------------------------------------------------------------------- the app


def test_main_installs_the_limiter_and_its_middleware_whatever_the_plane_says():
    from main import app, limiter

    assert app.state.limiter is limiter
    assert AppRateLimitMiddleware in [middleware.cls for middleware in app.user_middleware]
    main_src = (ORCH / "main.py").read_text(encoding="utf-8")
    assert "limiter = install_app_rate_limit(app)\n" in main_src
    assert "_policy_plane_on" not in main_src and "APP_RATE_LIMIT_PER_MINUTE" not in main_src


def test_the_limiter_reads_the_address_one_way_and_its_limit_per_request(screen, monkeypatch):
    from core.security.client_ip import client_ip

    limiter = install_app_rate_limit(SimpleNamespace(
        state=SimpleNamespace(), add_exception_handler=lambda *_a: None, add_middleware=lambda *_a: None))
    assert limiter._key_func is client_ip
    (group,) = limiter._default_limits
    screen[(CATEGORY, REQUESTS_KEY)] = FLOOR + 1
    assert [limit.limit.amount for limit in group] == [FLOOR + 1]
    screen[(CATEGORY, REQUESTS_KEY)] = FLOOR + 2
    assert [limit.limit.amount for limit in group] == [FLOOR + 2]
