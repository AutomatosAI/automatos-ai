"""PRD-287 Wave 1 (US-103, R3 and R9): the model lists refresh themselves.

* A Save that passes hands a provider with a list (``SYNCABLE_PROVIDERS``) to a refresh on a thread of
  its own: the Save neither waits for it nor fails because of it, and nothing else is refreshed. The
  refresh runs only when the provider's last completed sync, as its record says, is older than
  ``SAVE_REFRESH_INTERVAL``; the daily refresh is never held to it.
* The daily job (``models.catalog_refresh``) refreshes every syncable provider the install can call,
  then checks each workspace key not checked for ``MODEL_KEY_RECHECK_AFTER_HOURS``. It is a scheduled
  service with its own switch and hour, and its handler module is loaded by the worker.
* The daily check of keys checks only a key whose workspace's "use my key" switch is on for its provider,
  the keys checked longest ago first (never checked before all others), at most ``MAX_KEYS_PER_RUN`` of
  them, and starts none after ``RUN_DEADLINE_SECONDS``; the log counts the keys left for the next run.
* An unreachable, failing or empty answer changes no model's state: OpenRouter's projection is not
  run, NVIDIA deprecates nothing. (Anthropic's, and R9's workspace key: test_829.)
* The catalogue sync routes are install-wide: a workspace owner who is not a system admin is refused,
  a system admin is not.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sqlalchemy import text

import api.user_api_keys as uak
from core.llm import key_check
from core.services import catalog_refresh
from core.services.provider_catalog_sync import SYNCABLE_PROVIDERS, ProviderCatalogSync

RAW_KEY = "sk-prd287-lists-example-0000"
REFRESH_SEEN_OUT_SECONDS = 5.0  # how long a test waits for a refresh it released to finish


# ── a Save that passes refreshes its provider's list ────────────────────────


class _KeysDB:
    def __init__(self):
        self.added = []

    def query(self, _model):
        return SimpleNamespace(get=lambda _id: None)

    def add(self, row):
        row.id, row.created_at = 1, datetime.utcnow()
        self.added.append(row)

    def commit(self):
        pass

    def refresh(self, _row):
        pass


@pytest.fixture
def save(monkeypatch):
    """``add_api_key`` with a check this test answers; keys stored as they are."""
    answer = {"valid": True}

    async def _check(*_args, **_kwargs):
        if answer["valid"]:
            return key_check.ApiKeyValidation(valid=True, message=key_check.KEY_VALID, tested_at=datetime.utcnow())
        return key_check.ApiKeyValidation(valid=False, message="Invalid key: refused", tested_at=datetime.utcnow(),
                                          failure=key_check.FAILED_KEY)

    monkeypatch.setattr(uak, "current_install_policy", lambda: None)
    monkeypatch.setattr(uak, "validate_provider_key", _check)
    monkeypatch.setattr(uak, "clear_cache", lambda: None)
    monkeypatch.setattr(uak, "get_encryption_service", lambda: SimpleNamespace(encrypt=lambda s: s, decrypt=lambda s: s))

    def _save(provider: str):
        body = uak.ApiKeyCreate(provider=provider, api_key=RAW_KEY)
        return asyncio.run(uak.add_api_key(body, ctx=SimpleNamespace(workspace_id="ws-1"), db=_KeysDB()))

    return SimpleNamespace(answer=answer, run=_save)


@pytest.fixture
def handed(monkeypatch):
    calls = []
    monkeypatch.setattr(catalog_refresh, "_submit", lambda provider, workspace_id: calls.append((provider, workspace_id)))
    return calls


@pytest.mark.parametrize("provider", SYNCABLE_PROVIDERS)
def test_a_passing_save_refreshes_a_syncable_providers_list(save, handed, provider):
    save.run(provider)
    assert handed == [(provider, "ws-1")]


# PRD-287 Wave 2 gave OpenAI and DeepSeek a list (US-201); HuggingFace and Cohere still have none.
@pytest.mark.parametrize("provider", ["huggingface", "cohere"])
def test_a_provider_with_no_list_is_not_refreshed(save, handed, provider):
    save.run(provider)
    assert handed == []


def test_a_save_that_fails_its_check_refreshes_nothing(save, handed):
    save.answer["valid"] = False
    save.run("openrouter")
    assert handed == []


def test_the_save_never_waits_for_the_refresh(save, monkeypatch):
    release, started = threading.Event(), threading.Event()

    def _slow(provider, workspace_id=None):
        started.set()
        release.wait(5)
        return "completed"

    monkeypatch.setattr(catalog_refresh, "refresh_catalog", _slow)
    monkeypatch.setattr(catalog_refresh, "refreshed_lately", lambda _provider: False)  # no sync on record
    try:
        out = save.run("nvidia")  # returns while the refresh is still running
        assert out.is_active is True and started.wait(5)
        assert catalog_refresh._submit("nvidia", "ws-2") is None  # one refresh per provider at a time
    finally:
        release.set()
        # The refresh is seen out before the test returns, so no later test finds "nvidia" still in flight.
        seen_out = time.monotonic() + REFRESH_SEEN_OUT_SECONDS
        while "nvidia" in catalog_refresh._in_flight and time.monotonic() < seen_out:
            time.sleep(0.01)


def test_a_refresh_that_cannot_start_never_fails_the_save(save, monkeypatch):
    def _broken(*_args):
        raise RuntimeError("no threads left")

    monkeypatch.setattr(catalog_refresh, "_submit", _broken)
    assert save.run("anthropic").is_active is True


@pytest.mark.parametrize("sent, logged", [("nvidia", "nvidia"), ("as-typed", catalog_refresh.NOT_IN_REGISTRY)])
def test_a_refresh_that_cannot_start_logs_the_registrys_name_never_what_was_sent(monkeypatch, caplog, sent, logged):
    def _broken(*_args):
        raise RuntimeError("no threads left")

    monkeypatch.setattr("core.services.provider_catalog_sync.SYNCABLE_PROVIDERS", (sent,))
    monkeypatch.setattr(catalog_refresh, "_submit", _broken)
    assert catalog_refresh.refresh_after_save(sent, "ws-1") is None
    assert f"the {logged} list could not be handed to its refresh" in caplog.text
    assert sent == logged or sent not in caplog.text


def test_a_refresh_the_pool_refuses_is_taken_back_out_of_flight(monkeypatch, caplog):
    class _Refusing:
        def submit(self, *_args):
            raise RuntimeError("cannot schedule new futures after shutdown")

    monkeypatch.setattr("core.services.provider_catalog_sync.SYNCABLE_PROVIDERS", ("nvidia",))
    monkeypatch.setattr(catalog_refresh, "_executor", _Refusing())
    monkeypatch.setattr(catalog_refresh, "_in_flight", set())

    assert catalog_refresh.refresh_after_save("nvidia", "ws-1") is None
    assert "the nvidia list could not be handed to its refresh" in caplog.text
    assert catalog_refresh._in_flight == set()  # a later Save can start one
    with pytest.raises(RuntimeError):
        catalog_refresh._submit("nvidia", "ws-1")  # the error reaches the caller, not swallowed here
    assert catalog_refresh._in_flight == set()


def test_a_failed_refresh_is_logged_and_answered_never_raised(monkeypatch, caplog):
    class _Failing:
        def __init__(self, _db):
            pass

        def sync(self, *_args, **_kwargs):
            raise RuntimeError("NVIDIA unreachable")

    monkeypatch.setattr("core.database.database.SessionLocal", lambda: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr("core.services.provider_catalog_sync.ProviderCatalogSync", _Failing)
    assert catalog_refresh.refresh_catalog("nvidia") == catalog_refresh.FAILED
    assert "could not be refreshed" in caplog.text


# ── a Save refreshes a list at most once in SAVE_REFRESH_INTERVAL ──────────


@pytest.fixture
def last_sync(monkeypatch):
    """The provider's last completed sync, as its record says (``ProviderCatalogSync.last_synced``), and
    the syncs that ran; no database."""
    from datetime import timezone

    record, synced = {"at": None}, []

    def _last_synced(_self):
        at = record["at"]
        return {provider: at.isoformat() if at else None for provider in SYNCABLE_PROVIDERS}

    def _sync(_self, provider, api_key=None, workspace_id=None):
        synced.append((provider, workspace_id))
        return {"status": "completed"}

    monkeypatch.setattr(ProviderCatalogSync, "last_synced", _last_synced)
    monkeypatch.setattr(ProviderCatalogSync, "sync", _sync)
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: SimpleNamespace(close=lambda: None))
    now = datetime.now(timezone.utc)
    return SimpleNamespace(record=record, synced=synced, now=now)


def test_a_second_save_inside_the_interval_starts_no_sync(last_sync):
    last_sync.record["at"] = last_sync.now - catalog_refresh.SAVE_REFRESH_INTERVAL + timedelta(minutes=1)

    assert catalog_refresh.refresh_after_save("openrouter", "ws-1").result(timeout=5) == catalog_refresh.FRESH
    assert last_sync.synced == []


def test_a_save_after_the_interval_starts_a_sync(last_sync):
    last_sync.record["at"] = last_sync.now - catalog_refresh.SAVE_REFRESH_INTERVAL - timedelta(minutes=1)

    assert catalog_refresh.refresh_after_save("openrouter", "ws-1").result(timeout=5) == "completed"
    assert last_sync.synced == [("openrouter", "ws-1")]


def test_a_save_with_no_sync_on_record_starts_one(last_sync):
    assert catalog_refresh.refresh_after_save("nvidia", "ws-1").result(timeout=5) == "completed"
    assert last_sync.synced == [("nvidia", "ws-1")]


def test_a_record_that_cannot_be_read_starts_no_sync_from_a_save(last_sync, monkeypatch):
    def _unreadable(_self):
        raise RuntimeError("database gone")

    monkeypatch.setattr(ProviderCatalogSync, "last_synced", _unreadable)
    assert catalog_refresh.refresh_after_save("nvidia", "ws-1").result(timeout=5) == catalog_refresh.FRESH
    assert last_sync.synced == []


def test_the_daily_refresh_ignores_the_interval(last_sync, monkeypatch):
    last_sync.record["at"] = last_sync.now  # every list refreshed just now
    monkeypatch.setattr(catalog_refresh, "install_can_refresh", lambda _provider: True)

    outcomes = catalog_refresh.refresh_install_catalogs()

    assert outcomes == {provider: "completed" for provider in SYNCABLE_PROVIDERS}
    assert last_sync.synced == [(provider, None) for provider in SYNCABLE_PROVIDERS]


# ── the daily refresh ───────────────────────────────────────────────────────


def test_the_daily_refresh_takes_only_what_the_install_can_call_and_goes_on_after_a_failure(monkeypatch):
    refreshed = []
    monkeypatch.setattr(catalog_refresh, "install_can_refresh", lambda provider: provider != "nvidia")

    def _refresh(provider, workspace_id=None):
        refreshed.append((provider, workspace_id))
        return "failed" if provider == "openrouter" else "completed"

    monkeypatch.setattr(catalog_refresh, "refresh_catalog", _refresh)

    outcomes = catalog_refresh.refresh_install_catalogs()

    expected = {provider: "completed" for provider in SYNCABLE_PROVIDERS}
    assert outcomes == {**expected, "openrouter": "failed", "nvidia": catalog_refresh.SKIPPED}
    # never with a workspace's key
    assert refreshed == [(provider, None) for provider in SYNCABLE_PROVIDERS if provider != "nvidia"]


def test_the_install_can_refresh_only_with_a_key_of_its_own(monkeypatch):
    from core.llm import key_resolver

    asked = []

    def _resolve(db, provider, workspace_id=None, agent_name="", own_keys_only=False):
        asked.append(workspace_id)
        return key_resolver.ResolvedKey(api_key="install-key", source="env", is_byok=False, provider=provider) \
            if provider == "openrouter" else None

    monkeypatch.setattr(key_resolver, "resolve_provider_key", _resolve)
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: SimpleNamespace(close=lambda: None))
    assert [catalog_refresh.install_can_refresh(p) for p in SYNCABLE_PROVIDERS] == [
        p == "openrouter" for p in SYNCABLE_PROVIDERS]
    assert asked == [None] * len(SYNCABLE_PROVIDERS)


def test_the_daily_job_is_a_latest_kind_that_refreshes_the_lists_then_checks_the_keys(monkeypatch):
    from core.jobs import worker
    from core.jobs.registry import CATCH_UP_LATEST, kind_of
    from core.llm import key_daily_check
    from services import model_catalog_scheduler as job
    from services import scheduler_boot

    ran = []
    monkeypatch.setattr(catalog_refresh, "refresh_install_catalogs", lambda: ran.append("lists") or {})
    monkeypatch.setattr(key_daily_check, "check_workspace_keys", lambda: ran.append("keys") or {})

    spec = kind_of(job.MODEL_CATALOG_KIND)
    assert (spec.catch_up, spec.concurrency, spec.workspace_concurrency) == (CATCH_UP_LATEST, 1, 1)
    asyncio.run(job.run_model_catalog_refresh(object()))
    assert ran == ["lists", "keys"]
    assert "services.model_catalog_scheduler" in worker.HANDLER_MODULES
    assert ("MODEL_CATALOG_REFRESH_ENABLED", "ModelCatalogScheduler", "services.model_catalog_scheduler",
            "get_model_catalog_scheduler") in scheduler_boot._BEFORE_SCHEDULED_TASKS


def test_the_daily_job_is_scheduled_at_its_hour(monkeypatch):
    from config import config
    from core.jobs import schedules
    from services import model_catalog_scheduler as job

    declared = []
    monkeypatch.setattr(config, "MODEL_CATALOG_REFRESH_HOUR_UTC", 7)
    monkeypatch.setattr(schedules, "schedule", lambda scheduler, kind, sid, trigger: declared.append((kind, sid, trigger)))

    asyncio.run(job.ModelCatalogScheduler().start(scheduler=object()))

    (kind, sid, trigger), = declared
    assert (kind, sid) == (job.MODEL_CATALOG_KIND, schedules.PLATFORM)
    assert str(trigger.fields[trigger.FIELD_NAMES.index("hour")]) == "7"


def test_the_settings_are_named_in_the_config_surface():
    from pathlib import Path

    from config import config

    surface = json.loads((Path(__file__).resolve().parents[1] / "reports" / "config-surface.json").read_text())
    for name in ("MODEL_CATALOG_REFRESH_ENABLED", "MODEL_CATALOG_REFRESH_HOUR_UTC", "MODEL_KEY_RECHECK_AFTER_HOURS"):
        assert name in surface["settings"] and hasattr(config, name)


# ── the daily check of workspaces' keys, on Postgres (CI) ───────────────────


class _Borrowed:
    """Each check opens its own session; here they borrow the test's, which rolls back."""

    def __init__(self, session):
        self._session = session

    def __getattr__(self, name):
        return getattr(self._session, name)

    def commit(self):
        self._session.flush()

    def rollback(self):
        pass

    def close(self):
        pass


class _SdkError(Exception):
    def __init__(self, status: int):
        super().__init__(f"Error code: {status}")
        self.status_code = status


def _switch(db, workspace_id, on: bool) -> None:
    """The workspace's "use my key" switch for OpenAI (``byok_overrides``), as the settings routes write it."""
    db.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:id AS uuid)"),
               {"s": json.dumps({"byok_overrides": {"openai": on}}), "id": workspace_id})


@pytest.fixture
def keys(db_session, seed_workspace, monkeypatch):
    """Four workspaces' keys, each switched on for its provider, one checked an hour ago; the check this
    test's to give."""
    from config import config
    from core.database import database
    from core.llm import model_policy_install

    db_session.execute(text("UPDATE user_api_keys SET checked_at = now() AT TIME ZONE 'utc' WHERE is_active IS TRUE"))
    monkeypatch.setattr(database, "SessionLocal", lambda: _Borrowed(db_session))
    monkeypatch.setattr(model_policy_install, "current_install_policy", lambda: None)
    monkeypatch.setattr(config, "MODEL_KEY_RECHECK_AFTER_HOURS", 20)
    monkeypatch.setattr("core.credentials.encryption.get_encryption_service",
                        lambda: SimpleNamespace(decrypt=lambda stored: stored))
    now = datetime.utcnow()
    rows, workspaces = {}, {}
    for name, checked_at, active in (("due", None, True), ("stale", now - timedelta(days=2), True),
                                     ("recent", now - timedelta(hours=1), True), ("off", None, False)):
        workspaces[name] = seed_workspace()
        _switch(db_session, workspaces[name], True)
        rows[name] = db_session.execute(text(
            "INSERT INTO user_api_keys (workspace_id, provider, encrypted_key, is_active, check_status, checked_at) "
            "VALUES (CAST(:ws AS uuid), 'openai', :k, :active, 'works', :checked_at) RETURNING id"),
            {"ws": workspaces[name], "k": RAW_KEY, "active": active, "checked_at": checked_at}).scalar_one()
    return SimpleNamespace(db=db_session, rows=rows, workspaces=workspaces, now=now)


def _status(db, key_id) -> str:
    return db.execute(text("SELECT check_status FROM user_api_keys WHERE id = :id"), {"id": key_id}).scalar_one()


def _answering(monkeypatch, check) -> list:
    asked = []

    def _counted(*args):
        asked.append(args[1])
        return check(*args)

    monkeypatch.setattr(key_check, "live_check_for", lambda _provider: _counted)
    return asked


def test_the_daily_check_asks_only_the_keys_that_are_due_and_writes_a_refusal(keys, monkeypatch):
    from core.llm.key_daily_check import check_workspace_keys

    def _refused(*_args):
        raise _SdkError(401)

    asked = _answering(monkeypatch, _refused)

    outcomes = check_workspace_keys(now=keys.now)

    assert outcomes == {"refused": 2} and asked == [RAW_KEY, RAW_KEY]
    assert [_status(keys.db, keys.rows[name]) for name in ("due", "stale", "recent", "off")] == [
        "refused", "refused", "works", "works"]


def test_an_unreachable_provider_marks_no_key(keys, monkeypatch):
    from core.llm.key_daily_check import check_workspace_keys

    def _unreachable(*_args):
        raise ConnectionError("unreachable")

    _answering(monkeypatch, _unreachable)

    assert check_workspace_keys(now=keys.now) == {"unchanged": 2}
    assert _status(keys.db, keys.rows["due"]) == "works"


def test_under_an_install_lock_the_daily_check_reads_no_key(keys, monkeypatch):
    from core.llm import model_policy_install
    from core.llm.key_daily_check import check_workspace_keys

    asked = _answering(monkeypatch, lambda *_a: key_check.KEY_VALID)
    monkeypatch.setattr(model_policy_install, "current_install_policy", lambda: SimpleNamespace())

    assert check_workspace_keys(now=keys.now) == {} and asked == []


def _checked_in_order(monkeypatch) -> list:
    """The key ids the daily check asks about, in its order; each is still checked."""
    from core.llm import key_daily_check

    order, real = [], key_daily_check._check_one
    monkeypatch.setattr(key_daily_check, "_check_one", lambda key_id, ws: order.append(key_id) or real(key_id, ws))
    return order


def test_a_key_whose_switch_is_off_is_never_sent_anywhere(keys, monkeypatch):
    from core.llm.key_daily_check import check_workspace_keys

    asked = _answering(monkeypatch, lambda *_a: key_check.KEY_VALID)
    order = _checked_in_order(monkeypatch)
    _switch(keys.db, keys.workspaces["due"], False)

    assert check_workspace_keys(now=keys.now) == {"works": 1}
    assert order == [keys.rows["stale"]] and asked == [RAW_KEY]


@pytest.mark.parametrize("due_checked_days_ago, stale_checked_days_ago", [
    (3, None),   # never checked comes before checked long ago
    (2, 3),      # checked longer ago comes first
], ids=["never-checked-first", "oldest-first"])
def test_the_keys_checked_longest_ago_go_first(keys, monkeypatch, due_checked_days_ago, stale_checked_days_ago):
    from core.llm.key_daily_check import check_workspace_keys

    for name, days in (("due", due_checked_days_ago), ("stale", stale_checked_days_ago)):
        keys.db.execute(text("UPDATE user_api_keys SET checked_at = :at WHERE id = :id"),
                        {"at": None if days is None else keys.now - timedelta(days=days), "id": keys.rows[name]})
    _answering(monkeypatch, lambda *_a: key_check.KEY_VALID)
    order = _checked_in_order(monkeypatch)

    check_workspace_keys(now=keys.now)

    assert order == [keys.rows["stale"], keys.rows["due"]]


def test_one_run_checks_at_most_its_cap(keys, monkeypatch):
    from core.llm import key_daily_check

    asked = _answering(monkeypatch, lambda *_a: key_check.KEY_VALID)
    monkeypatch.setattr(key_daily_check, "MAX_KEYS_PER_RUN", 1)

    assert key_daily_check.check_workspace_keys(now=keys.now) == {"works": 1}
    assert asked == [RAW_KEY]
    # The never-checked key went first; the stale one was not checked: it waits for the next run.
    assert keys.db.execute(text("SELECT checked_at FROM user_api_keys WHERE id = :id"),
                           {"id": keys.rows["stale"]}).scalar_one() < keys.now - timedelta(days=1)


def test_no_check_starts_after_the_runs_deadline_and_the_rest_are_counted(monkeypatch, caplog):
    import logging

    from core.llm import key_daily_check, key_resolver

    ticks = iter([0.0, 0.0, key_daily_check.RUN_DEADLINE_SECONDS + 1.0])  # the start, key 1, key 2
    checked = []
    monkeypatch.setattr(key_daily_check, "_clock", lambda: next(ticks))
    monkeypatch.setattr(key_resolver, "own_keys_readable", lambda: True)
    monkeypatch.setattr(key_daily_check, "_due_keys", lambda _cutoff: [(1, "ws-a"), (2, "ws-b"), (3, "ws-c")])
    monkeypatch.setattr(key_daily_check, "_check_one", lambda key_id, _ws: checked.append(key_id) or "works")
    caplog.set_level(logging.INFO, logger=key_daily_check.__name__)

    assert key_daily_check.check_workspace_keys() == {"works": 1}
    assert checked == [1]
    assert "2 keys left for the next run" in caplog.text


def test_with_keys_kept_to_the_install_the_daily_check_reads_no_key(keys, monkeypatch):
    from config import config
    from core.llm.key_daily_check import check_workspace_keys

    asked = _answering(monkeypatch, lambda *_a: key_check.KEY_VALID)
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", False)

    assert check_workspace_keys(now=keys.now) == {} and asked == []
    assert _status(keys.db, keys.rows["due"]) == "works"


# ── an unreachable, failing or empty answer changes no model's state ────────


@pytest.mark.parametrize("fetched", [
    {"status": "failed", "models_synced": 0},       # OpenRouter unreachable: the cache is as it was
    {"status": "completed", "models_synced": 0},    # an empty answer
    {"status": "skipped", "models_synced": 0},      # an install lock
])
def test_openrouter_projects_nothing_from_a_failed_or_empty_fetch(monkeypatch, fetched):
    from core.services import provider_catalog_sync as pcs

    monkeypatch.setattr(pcs.OpenRouterSyncService, "run_full_sync", lambda self: dict(fetched))
    sync = ProviderCatalogSync(db=None)
    monkeypatch.setattr(sync, "project_openrouter_cache", lambda: pytest.fail("the projection ran"))

    assert "projection" not in sync.sync_openrouter()


def test_openrouter_projects_a_fetch_that_brought_models(monkeypatch):
    from core.services import provider_catalog_sync as pcs

    monkeypatch.setattr(pcs.OpenRouterSyncService, "run_full_sync",
                        lambda self: {"status": "completed", "models_synced": 3})
    sync = ProviderCatalogSync(db=None)
    monkeypatch.setattr(sync, "project_openrouter_cache", lambda: {"rows": 3})

    assert sync.sync_openrouter()["projection"] == {"rows": 3}


class _NoCatalogue:
    """A session that records the job and refuses any catalogue query."""

    def __init__(self):
        self.added = []

    def add(self, row):
        self.added.append(row)

    def commit(self):
        pass

    def rollback(self):
        pass

    def query(self, *_args):
        raise AssertionError("no model's state may be read or changed")


@pytest.mark.parametrize("listed", [[], ["nvidia/nemotron-3-embed-1b", "nvidia/nvclip"]])
def test_an_empty_nvidia_answer_or_one_with_no_chat_model_deprecates_nothing(monkeypatch, listed):
    from core.services import provider_catalog_sync as pcs

    monkeypatch.setattr(pcs.ProviderCatalogSync, "_fetch_nvidia_ids", staticmethod(lambda api_key=None: listed))
    db = _NoCatalogue()

    result = pcs.ProviderCatalogSync(db).sync_nvidia()

    assert (result["status"], result["models_synced"], result["deprecated"]) == ("completed", 0, 0)


def test_an_unreachable_nvidia_changes_no_model_and_records_a_failed_job(monkeypatch):
    from core.services import provider_catalog_sync as pcs

    def _unreachable(api_key=None):
        raise ConnectionError("unreachable")

    monkeypatch.setattr(pcs.ProviderCatalogSync, "_fetch_nvidia_ids", staticmethod(_unreachable))
    db = _NoCatalogue()

    with pytest.raises(ConnectionError):
        pcs.ProviderCatalogSync(db).sync_nvidia()
    assert db.added[-1].status == "failed"


# ── the sync routes are install-wide ────────────────────────────────────────


def _db_where_the_caller_owns_the_workspace() -> MagicMock:
    db = MagicMock()

    def execute(stmt, params=None):
        result = MagicMock()
        result.fetchone.return_value = ("owner",) if "SELECT wm.role" in str(stmt) else None
        return result

    db.execute.side_effect = execute
    return db


def _client(system_role: str, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from api import llm_marketplace, openrouter_marketplace
    from core.auth.dependencies import RequestContext, UserContext
    from core.auth.hybrid import get_request_context_hybrid
    from core.database.database import get_db
    from core.services import openrouter_sync_service

    monkeypatch.setattr(ProviderCatalogSync, "sync", lambda self, slug, **_k: {"provider": slug, "status": "completed"})
    monkeypatch.setattr(openrouter_sync_service.OpenRouterSyncService, "run_full_sync",
                        lambda self: {"status": "completed"})
    monkeypatch.setattr(openrouter_sync_service.OpenRouterSyncService, "get_sync_history", lambda self, limit: [])
    app = FastAPI()
    app.include_router(llm_marketplace.router)
    app.include_router(openrouter_marketplace.router)
    user = UserContext(id=f"u-{system_role}", email=f"{system_role}@example.test", system_role=system_role,
                       clerk_user_id=f"clerk_{system_role}")
    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        workspace_id=uuid.uuid4(), user=user, auth_type="clerk")
    db = _db_where_the_caller_owns_the_workspace()

    def session():
        yield db

    app.dependency_overrides[get_db] = session
    return TestClient(app, raise_server_exceptions=False)


SYNC_ROUTES = (("POST", "/api/marketplace/llm/sync/nvidia"), ("POST", "/api/openrouter/sync"),
               ("GET", "/api/openrouter/sync/history"))


def test_a_workspace_owner_who_is_not_a_system_admin_is_refused_on_every_sync_route(monkeypatch):
    client = _client("user", monkeypatch)
    for method, path in SYNC_ROUTES:
        answer = client.request(method, path)
        assert answer.status_code == 403, (method, path, answer.text)


@pytest.mark.parametrize("system_role", ["admin", "super_admin"])
def test_a_system_admin_may_sync(monkeypatch, system_role):
    client = _client(system_role, monkeypatch)
    for method, path in SYNC_ROUTES:
        answer = client.request(method, path)
        assert answer.status_code == 200, (method, path, answer.text)
