"""PRD-293 US-213 and US-208: ``GET /api/settings/edition`` and ``GET /api/settings/attention``.

* Both routes carry ``members:read`` (the marker the authorization sweep reads), are plain ``def``
  routes and are mounted by ``RouterSpec``. A caller with no membership and a server key are refused.
* The edition read gives ``editions.current()``'s answers for each edition the code has.
* The attention read marks Models "No key" while Auto's model has no key, and not once it has one;
  Channels "Not connected" while a channel set up in the workspace is not connected, and not once it
  is (by its row, or by a polling adapter that runs it).
* A viewer or an editor gets no Credentials, Billing or Developer entry; nobody but the operator gets
  a Platform entry; the edition decides Billing, the Developer group and Session mode.
* Nothing comes from another workspace.
* The readiness findings come from the held check while it is held, else from one check of every item,
  run under the workspace's lock and held, so a second read reuses it. An item that timed out or could not
  be read marks nothing and logs one warning naming it.
* When the channel manager cannot be read there is no channel mark, and a warning; a channel whose
  adapter could not be asked about is never marked "Not connected".

Through the router with the fake-db pattern of ``tests/test_prd288_w1_menu_route.py``: the gate's
membership lookup and the channels read are answered, nothing else.
"""
from __future__ import annotations

import inspect
import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from api import settings_overview as overview  # noqa: E402
from config import config  # noqa: E402
from core.auth.dependencies import RequestContext, UserContext  # noqa: E402
from core.auth.hybrid import get_request_context_hybrid  # noqa: E402
from core.auth.workspace_permission import PERMISSION_MARKER_ATTR  # noqa: E402
from core.database.database import get_db  # noqa: E402
from services.readiness import items as readiness  # noqa: E402
from services.readiness import probes as readiness_probes  # noqa: E402
from services.readiness import service as readiness_service  # noqa: E402

EDITION_URL = "/api/settings/edition"
ATTENTION_URL = "/api/settings/attention"
WS = uuid.uuid4()
OTHER_WS = uuid.uuid4()

YOU = {"profile", "notifications", "phones-devices", "appearance"}
READ_BY_EVERYONE = YOU | {"auto", "models", "modules", "workspace-appearance", "limits", "channels", "voice", "socials"}
MANAGERS_ONLY = {"credentials", "billing"}
DEVELOPER = {"api-keys", "webhooks", "widget"}
EDITION_DEVELOPER = DEVELOPER - {"api-keys"}
PLATFORM = {"prompts", "logging", "blocked-actions", "icons", "session-mode", "cloud-sync", "about"}

NO_KEY = readiness.Finding(readiness.NEEDS_SETUP, readiness.MODEL_NO_KEY, fix=readiness.ADD_KEY)
MODEL_READY = readiness.Finding(readiness.READY, readiness.MODEL_READY)


@pytest.fixture(autouse=True)
def hosted(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")


@pytest.fixture
def findings(monkeypatch):
    """What readiness found, by workspace; each workspace asked is recorded."""
    found = {"asked": [], "findings": ()}

    def read(workspace_id):
        found["asked"].append(workspace_id)
        return found["findings"]

    monkeypatch.setattr(overview, "readiness_findings", read)
    return found


@pytest.fixture
def no_adapter_runs(monkeypatch):
    monkeypatch.setattr(overview, "_channel_running", lambda: (lambda _channel_id: False))


def _db(role=None, channels=()) -> MagicMock:
    """A session that answers the gate's membership lookup with ``role`` and the channels read.

    ``channels`` holds ``(workspace_id, platform, status)``; the read answers only the workspace it names.
    """
    def execute(stmt, params=None):
        res = MagicMock()
        sql = str(stmt)
        res.fetchone.return_value = (role,) if role and "SELECT wm.role" in sql else None
        rows = [SimpleNamespace(id=uuid.uuid4(), platform=platform, status=status)
                for ws, platform, status in channels if "channel_connections" in sql and str(ws) == params["ws_id"]]
        res.fetchall.return_value = rows
        return res

    db = MagicMock()
    db.execute.side_effect = execute
    return db


def _get(url: str, user: UserContext, db: MagicMock, auth_type: str = "clerk", workspace_id: uuid.UUID = WS):
    app = FastAPI()
    app.include_router(overview.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        workspace_id=workspace_id, user=user, auth_type=auth_type)
    app.dependency_overrides[get_db] = lambda: db
    return TestClient(app, raise_server_exceptions=False).get(url)


def _member(name: str, system_role: str = "user") -> UserContext:
    return UserContext(id=f"u-{name}", email=f"{name}@example.test", system_role=system_role,
                       clerk_user_id=f"clerk_{name}")


def _sections(resp) -> dict:
    assert resp.status_code == 200, resp.text
    return {entry["section"]: entry for entry in resp.json()["sections"]}


# --------------------------------------------------------------------------- the routes


@pytest.mark.parametrize("url", [EDITION_URL, ATTENTION_URL])
def test_each_route_carries_the_members_read_gate(url):
    [route] = [r for r in overview.router.routes if r.path == url]
    gates = {getattr(dep.call, PERMISSION_MARKER_ATTR) for dep in route.dependant.dependencies
             if hasattr(dep.call, PERMISSION_MARKER_ATTR)}
    assert gates == {"members:read"}
    assert route.methods == {"GET"}


def test_the_routes_are_plain_defs_and_registered():
    from router_manifest import MANIFEST_ROUTERS, RouterSpec

    assert not inspect.iscoroutinefunction(overview.get_edition)
    assert not inspect.iscoroutinefunction(overview.get_attention)
    assert RouterSpec("api.settings_overview") in MANIFEST_ROUTERS


@pytest.mark.parametrize("url", [EDITION_URL, ATTENTION_URL])
def test_a_caller_with_no_membership_is_refused(findings, url):
    resp = _get(url, _member("stranger"), _db(role=None))
    assert resp.status_code == 403, resp.text
    assert resp.json() == {"detail": "Permission denied: members:read"}
    assert findings["asked"] == []


@pytest.mark.parametrize("url", [EDITION_URL, ATTENTION_URL])
def test_a_server_key_is_refused(findings, url):
    resp = _get(url, UserContext(id="sdk:7", system_role="service"), _db(role="owner"), auth_type="sdk_key")
    assert resp.status_code == 403, resp.text
    assert findings["asked"] == []


# --------------------------------------------------------------------------- US-213 the edition

EXPECTED_EDITIONS = {
    "local": {"edition": "local", "sign_in": "none", "billing": False, "session_mode": True, "cloud_sync": True,
              "profile_editable": True, "multi_person": False, "developer": False, "image_profile": "full"},
    "saas": {"edition": "saas", "sign_in": "clerk", "billing": True, "session_mode": False, "cloud_sync": False,
             "profile_editable": False, "multi_person": True, "developer": True, "image_profile": "full"},
    "enterprise": {"edition": "enterprise", "sign_in": "oidc", "billing": False, "session_mode": False,
                   "cloud_sync": False, "profile_editable": False, "multi_person": True, "developer": True,
                   "image_profile": "full"},
}


@pytest.mark.parametrize("edition", sorted(EXPECTED_EDITIONS))
@pytest.mark.parametrize("role", ["owner", "viewer"])
def test_the_edition_read_answers_for_each_edition(monkeypatch, edition, role):
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    monkeypatch.setattr(config, "ENTERPRISE_CALLS_CLOUD_SYNC", "", raising=False)

    resp = _get(EDITION_URL, _member(role), _db(role=role))

    assert resp.status_code == 200, resp.text
    assert resp.json() == EXPECTED_EDITIONS[edition]


def test_enterprise_cloud_sync_follows_the_operators_setting(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_CALLS_CLOUD_SYNC", "true", raising=False)

    assert _get(EDITION_URL, _member("viewer"), _db(role="viewer")).json()["cloud_sync"] is True


# --------------------------------------------------------------------------- US-208 the two named cases


def test_models_says_no_key_while_autos_model_has_none(findings, no_adapter_runs):
    findings["findings"] = (NO_KEY,)

    entry = _sections(_get(ATTENTION_URL, _member("viewer"), _db(role="viewer")))["models"]

    assert entry["word"] == "No key"
    assert entry["detail"].startswith("Auto's model has no key to run with.")


def test_models_has_no_mark_once_autos_model_has_a_key(findings, no_adapter_runs):
    findings["findings"] = (MODEL_READY,)

    assert _sections(_get(ATTENTION_URL, _member("viewer"), _db(role="viewer"))) == {}


@pytest.mark.parametrize("status", ["inactive", "error"])
def test_channels_says_not_connected_while_a_channel_is_not(findings, no_adapter_runs, status):
    db = _db(role="editor", channels=[(WS, "telegram", status), (WS, "slack", "active")])

    entry = _sections(_get(ATTENTION_URL, _member("editor"), db))["channels"]

    assert entry == {"section": "channels", "word": "Not connected",
                     "detail": "Set up and not connected: telegram."}


def test_channels_has_no_mark_once_every_channel_is_connected(findings, no_adapter_runs):
    db = _db(role="editor", channels=[(WS, "telegram", "active")])

    assert "channels" not in _sections(_get(ATTENTION_URL, _member("editor"), db))


def test_a_channel_its_polling_adapter_runs_is_connected(findings, monkeypatch):
    monkeypatch.setattr(overview, "_channel_running", lambda: (lambda _channel_id: True))
    db = _db(role="editor", channels=[(WS, "telegram", "inactive")])

    assert "channels" not in _sections(_get(ATTENTION_URL, _member("editor"), db))


def test_channels_says_not_connected_while_the_channel_for_autos_questions_is_not(findings, no_adapter_runs):
    findings["findings"] = (readiness.Finding(readiness.NEEDS_SETUP, readiness.QUESTIONS_NOT_CONNECTED,
                                              fix=readiness.CONNECT_CHANNEL, where="slack"),)

    entry = _sections(_get(ATTENTION_URL, _member("viewer"), _db(role="viewer")))["channels"]

    assert entry["word"] == "Not connected"
    assert entry["detail"].startswith("The channel chosen for Auto's questions isn't connected")


def test_no_channel_chosen_for_autos_questions_marks_nothing(findings, no_adapter_runs):
    findings["findings"] = (readiness.Finding(readiness.READY, readiness.QUESTIONS_IN_APP),)

    assert _sections(_get(ATTENTION_URL, _member("viewer"), _db(role="viewer"))) == {}


def test_the_questions_channel_item_is_among_the_checked_items():
    assert readiness.QUESTIONS_CHANNEL in overview.ATTENTION_ITEMS
    assert overview.READINESS_MARKS[readiness.QUESTIONS_NOT_CONNECTED] == ("channels", "Not connected")


def test_a_finding_that_could_not_be_checked_marks_nothing(findings, no_adapter_runs):
    findings["findings"] = (readiness.Finding(readiness.NOT_CHECKED, readiness.NOT_ANSWERED),)

    assert _sections(_get(ATTENTION_URL, _member("owner"), _db(role="owner"))) == {}


def test_one_mark_per_section_the_first_found():
    first = overview.Mark("models", "No key", "first")
    marks = overview.first_per_section([first, overview.Mark("models", "No key", "second"),
                                        overview.Mark("auto", "No model", "third")])
    assert [mark.detail for mark in marks] == ["first", "third"]


# --------------------------------------------------------------------------- who sees which section


@pytest.fixture
def every_section_marked(monkeypatch):
    marks = tuple(overview.Mark(section, "Word", "Detail") for section in overview.SECTION_RULES)
    monkeypatch.setattr(overview, "attention_marks", lambda db, workspace_id, locale: marks)


@pytest.mark.parametrize("role", ["editor", "viewer"])
def test_an_editor_or_viewer_gets_no_credentials_billing_developer_or_platform_entry(every_section_marked, role):
    seen = set(_sections(_get(ATTENTION_URL, _member(role), _db(role=role))))

    assert seen == READ_BY_EVERYONE
    assert not seen & (MANAGERS_ONLY | DEVELOPER | PLATFORM)


@pytest.mark.parametrize("role", ["owner", "admin"])
def test_a_hosted_manager_gets_billing_credentials_and_developer_but_no_platform(every_section_marked, role):
    seen = set(_sections(_get(ATTENTION_URL, _member(role), _db(role=role))))

    assert seen == READ_BY_EVERYONE | MANAGERS_ONLY | DEVELOPER


def test_only_the_operator_gets_platform_entries(every_section_marked, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    operator = UserContext(email="operator@example.test", system_role="super_admin")

    seen = set(_sections(_get(ATTENTION_URL, operator, _db(), auth_type="anonymous")))

    # The local edition has no billing, and of the Developer group only API keys; its operator has every Platform
    # section.
    assert seen == READ_BY_EVERYONE | {"credentials", "api-keys"} | PLATFORM


def test_the_edition_decides_billing_developer_and_session_mode():
    facts = overview.edition_facts()  # hosted (the autouse fixture)
    manager = overview.sections_for(facts, manager=True, operator=False)
    assert {"billing"} | DEVELOPER <= manager and not manager & PLATFORM

    local = dict(EXPECTED_EDITIONS["local"])
    operator = overview.sections_for(local, manager=True, operator=True)
    assert "session-mode" in operator and "billing" not in operator and operator & DEVELOPER == {"api-keys"}
    assert not operator & EDITION_DEVELOPER

    enterprise = dict(EXPECTED_EDITIONS["enterprise"])
    assert DEVELOPER <= overview.sections_for(enterprise, manager=True, operator=False)


# --------------------------------------------------------------------------- the caller's own workspace


def test_nothing_comes_from_another_workspace(findings, no_adapter_runs):
    db = _db(role="owner", channels=[(OTHER_WS, "telegram", "error")])

    assert _sections(_get(ATTENTION_URL, _member("owner"), db)) == {}
    assert findings["asked"] == [WS]
    channel_reads = [call for call in db.execute.call_args_list if "channel_connections" in str(call.args[0])]
    assert [call.args[1] for call in channel_reads] == [{"ws_id": str(WS)}]


# --------------------------------------------------------------------------- readiness, reused


def _checked(*findings_by_item):
    results = tuple(readiness_service.Result(item, finding) for item, finding in findings_by_item)
    return readiness_service.Checked(datetime.now(timezone.utc), results)


def _item(item_id: str):
    return next(item for item in readiness_probes.ITEMS if item.id == item_id)


def _always_held(check) -> SimpleNamespace:
    """Held checks that answer this one, whatever is forgotten (a saved setting drops the held checks)."""
    return SimpleNamespace(get=lambda workspace_id: check, forget=lambda workspace_id: None)


def test_the_held_check_is_read_while_it_is_held(monkeypatch):
    held = _checked((_item(readiness.CORE), MODEL_READY), (_item(readiness.MODEL_ROUTE), NO_KEY))
    monkeypatch.setattr(readiness_service, "held", _always_held(held))
    monkeypatch.setattr(readiness_service, "check", lambda *a, **k: pytest.fail("a held check is not run again"))

    assert overview.readiness_findings(WS) == (NO_KEY,)


class _RecordingLock:
    """A workspace's check lock that records each time it is taken."""

    def __init__(self, taken):
        self._lock, self._taken = threading.Lock(), taken

    def __enter__(self):
        self._taken.append(True)
        return self._lock.__enter__()

    def __exit__(self, *exc):
        return self._lock.__exit__(*exc)


def test_without_a_held_check_one_check_of_every_item_runs_under_the_lock_and_is_reused(monkeypatch):
    checks, taken = [], []
    held = readiness_service.HeldChecks(60)
    lock = _RecordingLock(taken)
    monkeypatch.setattr(held, "checking", lambda workspace_id: lock)

    def check(workspace_id, items=None):
        checks.append(items)
        return _checked((_item(readiness.MODEL_ROUTE), NO_KEY))

    monkeypatch.setattr(readiness_service, "held", held)
    monkeypatch.setattr(readiness_service, "check", check)

    assert overview.readiness_findings(WS) == (NO_KEY,)
    assert overview.readiness_findings(WS) == (NO_KEY,)
    assert checks == [None], "one check of every item, reused by the second read"
    assert taken == [True], "the check ran under the workspace's lock"
    assert held.get(WS) is not None


def test_reads_at_the_same_time_start_one_check(monkeypatch):
    checks = []
    started, release = threading.Event(), threading.Event()
    monkeypatch.setattr(readiness_service, "held", readiness_service.HeldChecks(60))

    def check(workspace_id, items=None):
        checks.append(workspace_id)
        started.set()
        release.wait(5)
        return _checked((_item(readiness.MODEL_ROUTE), NO_KEY))

    monkeypatch.setattr(readiness_service, "check", check)
    answers = []
    readers = [threading.Thread(target=lambda: answers.append(overview.readiness_findings(WS))) for _ in range(3)]
    readers[0].start()
    assert started.wait(5)
    for reader in readers[1:]:
        reader.start()
    release.set()
    for reader in readers:
        reader.join(5)

    assert checks == [WS] and answers == [(NO_KEY,)] * 3


@pytest.mark.parametrize("finding", [readiness.Finding(readiness.NOT_CHECKED, readiness.NOT_ANSWERED),
                                     readiness.Finding(readiness.NEEDS_SETUP, readiness.UNREADABLE)],
                         ids=["timed-out", "unreadable"])
def test_an_item_that_could_not_be_checked_marks_nothing_and_logs_its_name(monkeypatch, caplog, finding):
    held = _checked((_item(readiness.WEB_SEARCH), finding), (_item(readiness.MODEL_ROUTE), NO_KEY))
    monkeypatch.setattr(readiness_service, "held", _always_held(held))

    with caplog.at_level(logging.WARNING, logger=overview.logger.name):
        assert overview.readiness_findings(WS) == (NO_KEY,)

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and readiness.WEB_SEARCH in warnings[0]


# --------------------------------------------------------------------------- a channel check that could not run


def test_an_unreadable_channel_manager_gives_no_channel_mark_and_a_warning(findings, monkeypatch, caplog):
    import channels.manager as manager_module

    def unreadable():
        raise RuntimeError("manager unavailable")

    monkeypatch.setattr(manager_module, "get_channel_manager", unreadable)
    db = _db(role="editor", channels=[(WS, "telegram", "inactive")])

    with caplog.at_level(logging.WARNING, logger=overview.logger.name):
        seen = _sections(_get(ATTENTION_URL, _member("editor"), db))

    assert "channels" not in seen
    assert any("channel manager could not be read" in r.getMessage() for r in caplog.records)


def test_a_channel_whose_adapter_could_not_be_asked_about_is_not_marked(findings, monkeypatch):
    import channels.manager as manager_module

    def is_running(_channel_id):
        raise RuntimeError("redis unavailable")

    monkeypatch.setattr(manager_module, "get_channel_manager", lambda: SimpleNamespace(is_running=is_running))
    db = _db(role="editor", channels=[(WS, "telegram", "inactive")])

    assert "channels" not in _sections(_get(ATTENTION_URL, _member("editor"), db))
