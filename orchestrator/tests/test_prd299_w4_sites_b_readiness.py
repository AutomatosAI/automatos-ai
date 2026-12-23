"""PRD-299 Wave 4 (workspace): a server key reads the readiness report, and checks again within the workspace's
one allowance.

Through POST /api/v1/mcp with real keys and stand-in probes, and the handler entered directly for other turns:

- workspace:read: platform_get_readiness answers Readiness@1 (its version, when it was checked, and per item its
  id, label, sentence, state, fix and what needs it), in the language asked for. On a server key's turn no
  sentence says where a probe reached or how long it took, even on the local edition; off a key's turn the local
  edition reads both, as the route does;
- by default the held check is answered; check_now runs every probe again and spends the workspace's one
  allowance, the one Studio's "Check again" spends (``services.readiness.limit``): once spent, a key's check is
  refused in the route's sentence and nothing is probed, and the route's own check is refused too;
- a check_now that is not a flag and a language the report is not written in are refused in their sentences;
- a key without the scope is refused.
"""
from __future__ import annotations

import asyncio
import re
from types import SimpleNamespace as NS
from uuid import UUID

import pytest

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.readiness_key_view import CHECK_NOW_NOT_A_FLAG, ITEM_FIELDS, LANGUAGE_UNKNOWN
from services.readiness import limit, probes, service
from services.readiness.items import Finding, Item
from services.readiness.strings import CHECKED_RECENTLY, STRINGS
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, \
    tool_text
from tests.helpers_prd299_w2_playbooks import no_redis

READ = ("mcp:connect", "workspace:read")
OTHER = ("mcp:connect", "analytics:read")
ACTION = "platform_get_readiness"
WHERE = "db.internal.example:5432"
ITEM_IDS = ["core", "model_route", "web_search", "push", "embeddings", "questions_channel"]
FINDINGS = {"core": Finding("ready", "core_ready", where=WHERE), "model_route": Finding("ready", "model_ready"),
            "web_search": Finding("needs_setup", "search_none", fix="fix_add_key"),
            "push": Finding("ready", "push_ready"), "embeddings": Finding("ready", "embeddings_ready"),
            "questions_channel": Finding("ready", "questions_ready")}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


class _Window:
    """Stands in for the shared Redis window: counts each name's checks, allowing ``allowed`` of them."""

    def __init__(self, allowed):
        self.allowed, self.spent = allowed, {}

    def check(self, key_id, limit_, window, **_):
        self.spent[key_id] = self.spent.get(key_id, 0) + 1
        allowed = self.spent[key_id] <= self.allowed
        return allowed, limit_, max(limit_ - self.spent[key_id], 0), 0 if allowed else 42


@pytest.fixture
def ready(new_session, monkeypatch):
    """A workspace, the local edition, stand-in probes that record each run, nothing held, and a window of one
    check shared by the route and the action."""
    from config import config

    import api.readiness as readiness_api

    no_redis(monkeypatch)
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(service, "held", service.HeldChecks(60))
    monkeypatch.setattr(service, "_open_session", lambda: NS(close=lambda: None))
    probed = []

    def probe(item_id):
        def run(db, workspace_id):
            probed.append(item_id)
            return FINDINGS[item_id]
        return run

    monkeypatch.setattr(probes, "ITEMS", tuple(Item(item.id, item.needed_by, probe(item.id)) for item in probes.ITEMS))
    window = _Window(allowed=1)
    monkeypatch.setattr(limit, "store", window)
    monkeypatch.setattr(readiness_api, "_rate_store", window)
    ws = make_workspace(new_session, "prd299-readiness")
    yield NS(ws=ws, probed=probed, window=window, client=route_client(monkeypatch), new_session=new_session)
    drop_workspace(new_session, ws)


def _run(ready, key, params):
    return call_tool(ready.client, key, "run_action", {"action": ACTION, "params": params})


def test_a_key_reads_the_report_with_no_place_or_time_on_the_local_edition(ready):
    reply = _run(ready, mint_server_key(ready.new_session, ready.ws, READ)["key"], {})
    assert reply["isError"] is False, tool_text(reply)
    report = tool_json(reply)
    assert report["v"] == 1 and report["checked_at"] and [item["id"] for item in report["items"]] == ITEM_IDS
    for item in report["items"]:
        assert set(item) <= set(ITEM_FIELDS)
    search = next(item for item in report["items"] if item["id"] == "web_search")
    assert search["state"] == "needs_setup" and search["fix"] == {"label": "Add a key", "href": "/settings/models"}
    assert WHERE not in tool_text(reply) and not re.search(r"\d+ ms", tool_text(reply))


def test_off_a_keys_turn_the_local_edition_reads_where_each_probe_reached(ready):
    from modules.tools.discovery.handlers_readiness import get_readiness

    s = ready.new_session()
    try:
        report = asyncio.run(get_readiness(s, UUID(ready.ws), {}))
    finally:
        s.close()
    core = next(item for item in report["items"] if item["id"] == "core")
    assert report["success"] is True and f" · {WHERE} · " in core["detail"]


def test_the_report_is_written_in_the_language_asked_for(ready):
    reply = _run(ready, mint_server_key(ready.new_session, ready.ws, READ)["key"], {"language": "pt-BR"})
    assert reply["isError"] is False, tool_text(reply)
    labels = [item["label"] for item in tool_json(reply)["items"]]
    assert labels == [STRINGS["pt-BR"][item_id] for item_id in ITEM_IDS]


def test_by_default_the_held_check_is_answered(ready):
    key = mint_server_key(ready.new_session, ready.ws, READ)["key"]
    first, second = tool_json(_run(ready, key, {})), tool_json(_run(ready, key, {}))
    assert first == second and len(ready.probed) == len(ITEM_IDS)
    assert ready.window.spent == {}


def test_check_now_spends_the_workspaces_one_allowance_shared_with_the_route(ready):
    import api.readiness as readiness_api

    key = mint_server_key(ready.new_session, ready.ws, READ)["key"]
    assert _run(ready, key, {"check_now": True})["isError"] is False
    assert len(ready.probed) == len(ITEM_IDS)
    refused = _run(ready, key, {"check_now": True})
    assert (refused["isError"], tool_text(refused)) == (True, STRINGS["en"][CHECKED_RECENTLY])
    assert len(ready.probed) == len(ITEM_IDS)  # nothing probed once refused
    assert readiness_api._checked_recently(UUID(ready.ws), "en").status_code == 429  # Studio's button too
    assert set(ready.window.spent) == {f"readiness_check:{ready.ws}"}


def test_a_bad_flag_or_language_is_refused_in_its_sentence(ready):
    key = mint_server_key(ready.new_session, ready.ws, READ)["key"]
    for params, sentence in (({"check_now": "yes"}, CHECK_NOW_NOT_A_FLAG), ({"language": "fr"}, LANGUAGE_UNKNOWN)):
        reply = _run(ready, key, params)
        assert (reply["isError"], tool_text(reply)) == (True, sentence), params
    assert ready.probed == []


def test_a_key_without_the_scope_is_refused(ready):
    reply = _run(ready, mint_server_key(ready.new_session, ready.ws, OTHER)["key"], {})
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)
    assert ready.probed == []
