"""PRD-293 US-110: no install is stopped by a daily spend limit nobody set.

* The guard reads ``llm_cost_audit.spend_ceiling_usd`` through the settings resolver, in PRD-293 D24's
  order: a value set here, then ``SPEND_CEILING_USD``, and nothing else. With nothing set there is no
  limit and nothing is stopped; a value set here stops at that value; the environment's value applies
  when none is set here; ``daily_budget_alert_usd`` is never read. A value set here that is not a finite
  number is no limit, logged as a warning naming the key.
* A save of the limit (the system-settings routes and Auto's settings tool, both through the resolver's
  ``write_refusal``) refuses ``nan``, ``inf``, a negative number and anything else that is not a number,
  with a 422 and one sentence.
* The seed holds ``spend_ceiling_usd`` with no limit and no ``daily_budget_alert_usd``.
* ``GET /api/kpi/daily-spend`` answers a system admin with the limit in force, where it comes from,
  the workspace's spend so far in the spend day and when that day ends; it refuses everyone else.

PURE: no database (the resolver, the ledger and the database are stand-ins; the guard's reads of real
rows are in ``test_prd293_us202_limits``).
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

import core.seeds.seed_system_settings as seed_module
from config import config
from core.settings_register import resolver
from core.auth.super_admin import SYSTEM_ADMIN_ONLY
from services import credit_watch, daily_spend_guard
from services.daily_spend_guard import SOURCE_ENVIRONMENT, SOURCE_SETTING, SpendLimit
from tests.test_prd143_obs_routers_batch2 import (
    API_KEY_ADMIN,
    CK_MEMBER,
    CK_WS_ADMIN,
    CK_WS_OWNER,
    SUPER_ADMIN,
    _WS,
    _kpi_client,
    _session_user,
)
from tests.test_prd293_us101_seed_settings import _Session

CATEGORY, LIMIT_KEY, OLD_KEY = "llm_cost_audit", "spend_ceiling_usd", "daily_budget_alert_usd"
DAILY_SPEND = "/api/kpi/daily-spend"
SPENT = 30.0


@pytest.fixture
def settings(monkeypatch) -> SimpleNamespace:
    """The values set here (``stored``, empty: nothing set) and every key the guard asks the resolver
    for; the environment's limit is unset and today's spend is ``SPENT``. The resolver answers as its
    contract says: a value set here, else the environment's value the reader passes."""
    stored: dict = {}
    asked: list = []

    def _value(category, key, env_value, default):
        asked.append((category, key))
        return stored.get((category, key), env_value)

    def _source(category, key):
        asked.append((category, key))
        return resolver.SOURCE_HERE if (category, key) in stored else resolver.SOURCE_DEFAULT

    monkeypatch.setattr(resolver, "setting_value", _value)
    monkeypatch.setattr(resolver, "source_of", _source)
    monkeypatch.setattr(config, "SPEND_CEILING_USD", 0)
    monkeypatch.setattr(daily_spend_guard, "spent_today_usd", lambda db, workspace_id: SPENT)
    monkeypatch.setattr(credit_watch, "_schedule_check", lambda workspace_id: None)
    return SimpleNamespace(stored=stored, asked=asked)


def _refused(workspace="ws-1") -> bool:
    return daily_spend_guard.refuse_new_work(None, workspace, "board task 1") is not None


# --------------------------------------------------------------------------- the guard


def test_with_nothing_set_there_is_no_limit_and_nothing_is_stopped(settings):
    assert daily_spend_guard.spend_limit() == SpendLimit(usd=0.0, source=None)
    assert daily_spend_guard.ceiling_usd(None) == 0.0
    assert _refused() is False


def test_an_empty_row_is_no_limit(settings):
    settings.stored[(CATEGORY, LIMIT_KEY)] = ""
    assert daily_spend_guard.spend_limit() == SpendLimit(usd=0.0, source=None)
    assert _refused() is False


def test_a_limit_on_the_row_stops_at_that_value(settings):
    settings.stored[(CATEGORY, LIMIT_KEY)] = "25"
    assert daily_spend_guard.spend_limit() == SpendLimit(usd=25.0, source=SOURCE_SETTING)
    assert _refused() is True

    settings.stored[(CATEGORY, LIMIT_KEY)] = "50"
    assert _refused() is False


def test_the_environments_value_applies_when_the_row_holds_none(settings, monkeypatch):
    monkeypatch.setattr(config, "SPEND_CEILING_USD", 10.0)
    assert daily_spend_guard.spend_limit() == SpendLimit(usd=10.0, source=SOURCE_ENVIRONMENT)
    assert _refused() is True

    settings.stored[(CATEGORY, LIMIT_KEY)] = "100"
    assert daily_spend_guard.spend_limit() == SpendLimit(usd=100.0, source=SOURCE_SETTING)
    assert _refused() is False


def test_zero_on_the_row_is_no_limit_and_the_environment_is_not_consulted(settings, monkeypatch):
    monkeypatch.setattr(config, "SPEND_CEILING_USD", 10.0)
    settings.stored[(CATEGORY, LIMIT_KEY)] = "0"
    assert daily_spend_guard.spend_limit() == SpendLimit(usd=0.0, source=None)
    assert _refused() is False


@pytest.mark.parametrize("stored", ["nan", "inf", "-inf", "1e400", "twenty"])
def test_a_value_set_here_that_is_not_a_finite_number_is_no_limit_and_is_logged(settings, caplog, stored):
    settings.stored[(CATEGORY, LIMIT_KEY)] = stored
    with caplog.at_level(logging.WARNING, logger=daily_spend_guard.logger.name):
        assert daily_spend_guard.spend_limit() == SpendLimit(usd=0.0, source=None)
        assert _refused() is False
    assert f"{CATEGORY}.{LIMIT_KEY}" in caplog.text


def test_an_empty_value_set_here_is_not_logged(settings, caplog):
    settings.stored[(CATEGORY, LIMIT_KEY)] = "  "
    with caplog.at_level(logging.WARNING, logger=daily_spend_guard.logger.name):
        assert daily_spend_guard.spend_limit() == SpendLimit(usd=0.0, source=None)
    assert f"{CATEGORY}.{LIMIT_KEY}" not in caplog.text


def test_a_value_set_here_that_is_not_a_number_leaves_the_environments_limit_and_its_source(settings, monkeypatch):
    monkeypatch.setattr(config, "SPEND_CEILING_USD", 10.0)
    settings.stored[(CATEGORY, LIMIT_KEY)] = "twenty"
    assert daily_spend_guard.spend_limit() == SpendLimit(usd=10.0, source=SOURCE_ENVIRONMENT)


class _OneRow:
    """A session that answers every query with one row: the settings tool finds its setting, no database."""

    def __init__(self, row):
        self._row = row

    def query(self, *_models):
        return self

    def filter(self, *_criteria):
        return self

    def first(self):
        return self._row

    def rollback(self) -> None:
        return None


@pytest.mark.parametrize("value", ["nan", "NaN", "inf", "-inf", "Infinity", "1e400", "-1", "twenty"])
def test_a_save_of_a_spend_limit_that_is_not_a_number_of_0_or_more_is_refused(value, monkeypatch):
    import asyncio

    from fastapi import HTTPException

    from api import system_settings as settings_api
    from modules.tools.discovery import handlers_workspace as tools

    monkeypatch.setattr(config, "SETTINGS_ENVIRONMENT_LOCK", False)
    refusal = resolver.write_refusal(CATEGORY, LIMIT_KEY, value)
    assert refusal is not None and refusal.status_code == 422 and refusal.message
    with pytest.raises(HTTPException) as refused:
        settings_api._refuse_write(CATEGORY, LIMIT_KEY, value)
    assert (refused.value.status_code, refused.value.detail) == (422, refusal.message)
    row = SimpleNamespace(category=CATEGORY, key=LIMIT_KEY, value="", is_sensitive=False)
    by_tool = asyncio.run(tools.update_system_setting(_OneRow(row), "ws-1", {
        "category": CATEGORY, "key": LIMIT_KEY, "value": value}))
    assert by_tool == {"success": False, "error": refusal.message, "status_code": 422}
    assert row.value == ""


@pytest.mark.parametrize("value", ["", "  ", "0", "25", " 12.50 "])
def test_a_spend_limit_that_is_empty_or_a_number_of_0_or_more_may_be_saved(value, monkeypatch):
    monkeypatch.setattr(config, "SETTINGS_ENVIRONMENT_LOCK", False)
    assert resolver.write_refusal(CATEGORY, LIMIT_KEY, value) is None


def test_a_failed_read_stops_nothing(monkeypatch):
    def _fails():
        raise RuntimeError("the database is away")

    monkeypatch.setattr(resolver, "_session_scope", _fails)
    monkeypatch.setattr(config, "SPEND_CEILING_USD", 0)
    monkeypatch.setattr(daily_spend_guard, "spent_today_usd", lambda db, workspace_id: SPENT)
    monkeypatch.setattr(credit_watch, "_schedule_check", lambda workspace_id: None)
    resolver.forget()
    try:
        assert daily_spend_guard.spend_limit() == SpendLimit(usd=0.0, source=None)
        assert _refused() is False
    finally:
        resolver.forget()


def test_the_old_alert_row_is_never_read(settings):
    settings.stored[(CATEGORY, OLD_KEY)] = "1.00"
    assert _refused() is False
    assert settings.asked and all(key == LIMIT_KEY for _category, key in settings.asked)
    assert not hasattr(daily_spend_guard, "SPEND_CEILING_KEY")


def test_the_spend_day_ends_a_day_after_it_began(monkeypatch):
    monkeypatch.setattr(config, "SPEND_TIMEZONE", "UTC")
    monkeypatch.setattr(config, "SPEND_DAY_START_HOUR", 12)
    since, ends = daily_spend_guard.spend_day()
    assert (ends - since).total_seconds() == 24 * 3600
    assert since <= datetime.now(timezone.utc) < ends
    assert since.hour == 12 and daily_spend_guard.window_start() == since


# --------------------------------------------------------------------------- the seed


def test_the_seed_holds_the_limit_with_no_value_and_not_the_old_row(monkeypatch):
    monkeypatch.setattr(seed_module, "active_seed_policy", lambda: None)
    db = _Session()
    seed_module.seed_system_settings(db)
    rows = {(row.category, row.key): row for row in db.added}
    assert (CATEGORY, OLD_KEY) not in rows
    limit = rows[(CATEGORY, LIMIT_KEY)]
    assert (limit.value, limit.default_value, limit.value_type) == ("", "", "number")


# --------------------------------------------------------------------------- the read


@pytest.fixture
def read(monkeypatch) -> list:
    """The guard's answers behind the route: a $50 limit from the row, ``SPENT`` today. Returns the
    workspaces the spend was read for."""
    workspaces: list = []

    def _spent(db, workspace_id):
        workspaces.append(workspace_id)
        return SPENT

    monkeypatch.setattr(daily_spend_guard, "spend_limit", lambda: SpendLimit(usd=50.0, source=SOURCE_SETTING))
    monkeypatch.setattr(daily_spend_guard, "spent_today_usd", _spent)
    return workspaces


def test_the_read_answers_a_super_admin_for_their_workspace(read):
    resp = _kpi_client(SUPER_ADMIN, auth_type="clerk", is_admin_member=False).get(DAILY_SPEND)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert (body["limit_usd"], body["limit_source"], body["spent_today_usd"]) == (50.0, SOURCE_SETTING, SPENT)
    started = datetime.fromisoformat(body["spend_day_started_at"])
    ends = datetime.fromisoformat(body["spend_day_ends_at"])
    assert started <= datetime.now(timezone.utc) < ends
    assert read == [_WS]


def test_the_read_answers_a_system_admin_who_manages_the_workspace(read):
    from core.auth.session_lane import SESSION_AUTH_TYPE

    install_admin = _session_user(42, system_role="admin")
    resp = _kpi_client(install_admin, auth_type=SESSION_AUTH_TYPE, is_admin_member=True).get(DAILY_SPEND)
    assert resp.status_code == 200, resp.text


def test_with_no_limit_the_read_says_none_and_still_gives_the_spend(read, monkeypatch):
    monkeypatch.setattr(daily_spend_guard, "spend_limit", lambda: SpendLimit(usd=0.0, source=None))
    body = _kpi_client(SUPER_ADMIN, auth_type="clerk", is_admin_member=False).get(DAILY_SPEND).json()
    assert (body["limit_usd"], body["limit_source"], body["spent_today_usd"]) == (None, None, SPENT)


def test_the_read_refuses_a_workspace_owner_or_admin_who_is_not_a_system_admin(read):
    for user in (CK_WS_OWNER, CK_WS_ADMIN):
        resp = _kpi_client(user, auth_type="clerk", is_admin_member=True).get(DAILY_SPEND)
        assert resp.status_code == 403, resp.text
        assert resp.json()["detail"] == SYSTEM_ADMIN_ONLY
    assert read == []


@pytest.mark.parametrize("user, auth_type, is_admin_member", [
    (CK_MEMBER, "clerk", False),
    (API_KEY_ADMIN, "api_key", True),
    (None, "anonymous", False),
])
def test_the_read_refuses_everyone_else(read, user, auth_type, is_admin_member):
    resp = _kpi_client(user, auth_type=auth_type, is_admin_member=is_admin_member).get(DAILY_SPEND)
    assert resp.status_code == 403, resp.text
    assert read == []
