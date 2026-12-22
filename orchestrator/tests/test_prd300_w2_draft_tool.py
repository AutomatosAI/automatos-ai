"""PRD-300 Wave 2 (US-206): ``platform_draft_dashboard``, Auto's draft handed to the person's screen.

* The handler checks the draft as the person the call is made for and answers one sentence with
  ``frontend_data: {"dashboard_draft": {title, described_as, document, dashboard_id}}`` (and ``base_version`` for a
  draft of an existing dashboard: the version read, else the one shown now); a refused title or a refusal
  of the service comes back as its sentence, with nothing handed over.
* The formatter puts the draft on the chat's ``tool-data`` frame (``format_for_frontend``) and keeps it from the
  model (``format_for_llm``); a failed answer, or one of a tool that is not a platform tool, carries no draft. The
  tile tool's card (13 Dec 2026) is kept from the model too, and never rides the frame.
* With Postgres: a draft stores nothing (no dashboard, version, feed row or audit row); a viewer is refused, and
  another workspace's dashboard is not found.

The registration, the switch, the question-turn and room refusals and the driver are in
``test_prd300_w1_auto_dashboard_tools.py``, beside the other four tools.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace

import pytest

from config import config
from core.models.dashboards import DASHBOARD_TITLE_MAX
from modules.tools.discovery import dashboard_guide
from modules.tools.discovery import handlers_dashboards as handlers
from modules.tools.formatting.result_formatter import ToolResultFormatter
from services.dashboards.access import NO_DASHBOARD, NOT_A_MANAGER
from services.dashboards.records import BAD_TITLE
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_w2_server as s

TOOL = "platform_draft_dashboard"
WORKSPACE = uuid.UUID(int=12)
DASHBOARD_ID = "0d9a3c4e-5b6f-4a7b-8c9d-0e1f2a3b4c5d"
DOCUMENT = dashboard_guide.worked_example()
CHECKED = {"version": "v1.0", "createSurface": {"surfaceId": "dashboard_draft"}}
DRAFT = {"title": "Orders", "described_as": "Orders this week.", "document": CHECKED, "dashboard_id": None}
HANDED = {"success": True, "message": handlers.HANDED_OVER, "frontend_data": {"dashboard_draft": DRAFT}}
# A document a workspace with nothing connected may have: its one feed reads core's board numbers, no app.
BOARD_ONLY = d.document({"board": d.board_feed()})


def _run(coro):
    return asyncio.run(coro)


def _params(**extra):
    return {"document": DOCUMENT, "title": " Orders ", "described_as": "Orders this week.",
            "_driving_user_id": 3, **extra}


@pytest.fixture
def switched_on(monkeypatch):
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)


@pytest.fixture
def checks(monkeypatch):
    """The service's draft check replaced: it records what it was given and answers CHECKED."""
    seen = []

    def check_draft(db, caller, document, dashboard_id=None):
        seen.append((caller.user_id, caller.role, document, dashboard_id))
        return SimpleNamespace(document=CHECKED)

    monkeypatch.setattr(handlers, "role_of_user", lambda db, ws, user_id, super_admin: "owner")
    monkeypatch.setattr(handlers, "check_draft", check_draft)
    monkeypatch.setattr(handlers, "draft_base_version", lambda db, caller, dashboard_id: "v-3")
    return seen


# ── the handler, with the service replaced ────────────────────────────────────

def test_the_draft_is_handed_over_on_the_frontend_data(switched_on, checks):
    answer = _run(handlers.draft_dashboard_tool(None, WORKSPACE, _params()))

    assert answer == HANDED
    assert checks == [(3, "owner", DOCUMENT, None)]


def test_a_draft_of_a_dashboard_names_it(switched_on, checks):
    answer = _run(handlers.draft_dashboard_tool(None, WORKSPACE, _params(dashboard_id=DASHBOARD_ID.upper())))

    assert answer["frontend_data"]["dashboard_draft"]["dashboard_id"] == DASHBOARD_ID
    assert answer["frontend_data"]["dashboard_draft"]["base_version"] == "v-3"
    assert checks[0][3] == DASHBOARD_ID.upper()


def test_a_draft_with_no_sentence_hands_over_none(switched_on, checks):
    params = {key: value for key, value in _params().items() if key != "described_as"}

    answer = _run(handlers.draft_dashboard_tool(None, WORKSPACE, params))

    assert answer["frontend_data"]["dashboard_draft"]["described_as"] is None


@pytest.mark.parametrize("title", [None, "", "   ", "x" * (DASHBOARD_TITLE_MAX + 1)])
def test_a_refused_title_is_its_sentence_and_nothing_is_checked(switched_on, checks, title):
    answer = _run(handlers.draft_dashboard_tool(None, WORKSPACE, _params(title=title)))

    assert answer == {"success": False, "error": BAD_TITLE}
    assert checks == []


def test_a_refusal_of_the_service_is_its_sentence(switched_on, monkeypatch):
    def refused(*_args, **_kwargs):
        raise handlers.PageProblem(422, "the document: no component is the root.")

    monkeypatch.setattr(handlers, "role_of_user", lambda *a: "owner")
    monkeypatch.setattr(handlers, "check_draft", refused)

    answer = _run(handlers.draft_dashboard_tool(None, WORKSPACE, _params()))

    assert answer == {"success": False, "error": "the document: no component is the root."}


def test_a_failure_is_a_plain_sentence(switched_on, monkeypatch):
    monkeypatch.setattr(handlers, "role_of_user", lambda *a: "owner")
    monkeypatch.setattr(handlers, "check_draft", lambda *a: 1 / 0)

    answer = _run(handlers.draft_dashboard_tool(None, WORKSPACE, _params()))

    assert answer == {"success": False, "error": handlers.NOT_DRAFTED}


# ── the formatter: the screen gets the draft, the model does not ──────────────

def test_the_tool_data_frame_carries_the_draft():
    data = ToolResultFormatter.format_for_frontend(HANDED, TOOL)

    assert data["dashboard_draft"] == DRAFT


def test_the_model_reads_the_sentence_without_the_draft():
    text = ToolResultFormatter.format_for_llm(HANDED, TOOL)

    assert handlers.HANDED_OVER[:40] in text
    assert "frontend_data" not in text and "dashboard_draft" not in text and "createSurface" not in text


@pytest.mark.parametrize("answer, tool", [
    ({**HANDED, "success": False, "error": "no"}, TOOL),
    (HANDED, "workspace_list_files"),
    ({"success": True, "frontend_data": {"dashboard_draft": "not a draft"}}, TOOL)])
def test_no_draft_rides_a_failed_or_foreign_answer(answer, tool):
    data = ToolResultFormatter.format_for_frontend(answer, tool)

    assert not (isinstance(data, dict) and "dashboard_draft" in data)


def test_a_foreign_answer_reaches_the_model_as_it_was():
    answer = {"success": True, "frontend_data": {"chart": 1}}

    text = ToolResultFormatter.format_for_llm(answer, "platform_list_agents")

    assert '"frontend_data"' in text and '"chart": 1' in text


def test_a_card_for_the_reply_is_kept_from_the_model_and_off_the_frame():
    """13 Dec 2026: the tile tool's card is the reply's part, not the frame's, and the model never reads it."""
    card = {"title": "Orders", "described_as": None, "document": CHECKED}
    answer = {"success": True, "message": "The tile is drawn.", "frontend_data": {"dashboard_card": card}}

    text = ToolResultFormatter.format_for_llm(answer, "platform_show_dashboard_tile")
    data = ToolResultFormatter.format_for_frontend(answer, "platform_show_dashboard_tile")

    assert "The tile is drawn." in text and "dashboard_card" not in text and "createSurface" not in text
    assert not (isinstance(data, dict) and {"dashboard_card", "dashboard_draft"} & set(data))


# ── with Postgres: nothing stored, a viewer refused, another workspace not found ──

@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


def test_a_draft_stores_nothing(db, ws):
    _ctx, owner = h.member(db, ws, "owner")
    made_one = d.make_one(d.client_factory(db)(_ctx))
    made = made_one["dashboard"]["id"]
    before, audited = s.stored_counts(db, ws), d.audit_rows(db, ws)

    params = _params(_driving_user_id=owner, dashboard_id=made, document=BOARD_ONLY)
    answer = _run(handlers.draft_dashboard_tool(db, ws, params))

    assert answer["success"] is True, answer
    assert answer["frontend_data"]["dashboard_draft"]["dashboard_id"] == made
    assert answer["frontend_data"]["dashboard_draft"]["base_version"] == made_one["shown_version"]
    assert s.stored_counts(db, ws) == before
    assert d.audit_rows(db, ws) == audited


def test_a_viewer_is_refused(db, ws):
    _ctx, viewer = h.member(db, ws, "viewer")

    answer = _run(handlers.draft_dashboard_tool(db, ws, _params(_driving_user_id=viewer)))

    assert answer == {"success": False, "error": NOT_A_MANAGER}


def test_another_workspaces_dashboard_is_not_found(db, ws):
    other = h.workspace(db)
    other_ctx, _pk = h.member(db, other, "owner")
    theirs = d.make_one(d.client_factory(db)(other_ctx))["dashboard"]["id"]
    _ctx, owner = h.member(db, ws, "owner")
    before = s.stored_counts(db, ws)

    answer = _run(handlers.draft_dashboard_tool(db, ws, _params(_driving_user_id=owner, dashboard_id=theirs)))

    assert answer == {"success": False, "error": NO_DASHBOARD}
    assert s.stored_counts(db, ws) == before
