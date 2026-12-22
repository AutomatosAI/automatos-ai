"""PRD-300 (12 Dec 2026): Auto sees the change waiting unsaved on the dashboard, in the turn the page sends it.

On a real model the owner said "change to pie chart" in the Tell Auto bar; the draft waited on the page. On the next
sentence Auto's ``platform_read_dashboard`` answered the SAVED version (a bar chart), and Auto said its pie draft
"never reached your screen". Pinned here, with no database, model or network:

* ``POST /api/chat`` takes ``heldDashboard: {"id", "document"}``: read at the boundary (a dashboard id, an object,
  at most ``HELD_DOCUMENT_MAX_BYTES`` of compact JSON); anything else is dropped with a logged warning and the turn
  goes on; the route hands it to the streaming service, never in the page context or the saved message;
* ``build_tool_caller_context`` carries it under ``held_dashboard``; its ``repr`` never shows the document;
* the executor gives it to ``platform_read_dashboard`` (and, since 13 Dec, ``platform_change_dashboard``:
  ``test_prd300_change_tool.py``) and to no other tool, and strips a copy any call sent (``SERVER_PARAMS``);
* the read of THAT dashboard answers the waiting document as the draft's checks give it, in the saved read's form
  and paging, with ``unsaved: true`` and the sentence; a refused one answers the saved version with
  ``unsaved: false`` and the sentence that it could not be read; the saved read's own refusal (a dashboard the
  person may not open) stands, and the draft checks are never reached; another dashboard reads as before;
* the read, draft and save descriptions say to build on a read marked unsaved.
"""
from __future__ import annotations

import asyncio
import copy
import json
import logging
from unittest.mock import MagicMock

import pytest

from api import chat
from api.chat_models import ChatRequest
from config import config
from modules.tools.discovery import dashboard_guide, dashboard_reads
from modules.tools.discovery import dashboard_held_read as held_read
from modules.tools.discovery import handlers_dashboards as handlers
from modules.tools.discovery.dashboard_held_read import (
    ABOUT_UNSAVED_KEY, HELD_NOT_READ, HELD_PARAM, READ_ACTION, UNSAVED_KEY, UNSAVED_SAYS, held_for_the_call,
)
from modules.tools.execution.server_params import SERVER_PARAMS
from services.dashboards import tool_parameters
from services.dashboards.checks import CheckedVersion
from services.dashboards.held import (
    HELD_DASHBOARD_KEY, HELD_DOCUMENT_MAX_BYTES, HeldDashboard, clean_held_dashboard, held_dashboard_of,
)
from services.module_host.module_pages import PageProblem
from tests import test_prd266_chat_spoken_mode as spoken

route = spoken.route   # POST /api/chat with its collaborators patched (the spoken-mode test's fixture)

WORKSPACE = "6a0f3c1e-2b4d-4e8f-9a1b-300007a00001"
DASHBOARD_ID = "6f1c0d2a-b4e8-4c57-a0d3-9b2f5e7a1c44"
OTHER_ID = "0b8f5a8e-6d2a-4c3e-9f1a-2b7c4d5e6f70"
CHECKED_SURFACE = "dashboard_6f1c0d2ab4e84c57a0d39b2f5e7a1c44"
REFUSED = "The document: the component pie_chart is a Pie, which the catalogue does not list."
EXTRA_TEXTS = 30
WORDS = "A paragraph of the workspace's own words. "
MOST_CALLS = 12


def saved_document():
    return dashboard_guide.worked_example()


def waiting_document():
    """The saved document with its chart turned into the parts of a whole: the change the owner asked for."""
    document = saved_document()
    for component in document["createSurface"]["components"]:
        if component["component"] == "Chart":
            component["kind"] = "parts"
    return document


def _held(document=None, dashboard_id=DASHBOARD_ID):
    return HeldDashboard(id=dashboard_id, document=document if document is not None else waiting_document())


@pytest.fixture
def switched_on(monkeypatch):
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)


@pytest.fixture
def saved(monkeypatch):
    """The saved read of ``DASHBOARD_ID``: the saved document (a bar chart); the ids it was asked for are kept."""
    asked = []

    def read_dashboard(db, caller, dashboard_id):
        asked.append(dashboard_id)
        return {"dashboard": {"id": DASHBOARD_ID, "title": "Shop"}, "document": saved_document(),
                "can_change": True, "needs_approval": False, "waiting": None}

    monkeypatch.setattr(handlers, "read_dashboard", read_dashboard)
    return asked


def _checks(monkeypatch, refused=None):
    """The draft's checks, patched: each call kept; the document comes back with core's surface id (as the real
    checks set it), or the check refuses with ``refused``."""
    seen = []

    def check_draft(db, caller, document, dashboard_id):
        seen.append((copy.deepcopy(document), dashboard_id))
        if refused is not None:
            raise PageProblem(422, refused)
        checked = copy.deepcopy(dict(document))
        checked["createSurface"]["surfaceId"] = CHECKED_SURFACE
        return CheckedVersion(document=checked, feeds=())

    monkeypatch.setattr(held_read, "check_draft", check_draft)
    return seen


def _read(**params):
    return asyncio.run(handlers.read_dashboard_tool(MagicMock(), WORKSPACE, params))


def _checked(document):
    checked = copy.deepcopy(document)
    checked["createSurface"]["surfaceId"] = CHECKED_SURFACE
    return checked


# ── the request ───────────────────────────────────────────────────────────────

def _body(**over):
    return {"message": {"role": "user", "parts": [{"type": "text", "text": "make it a bar chart"}]}, **over}


def test_a_waiting_dashboard_is_read_as_its_id_and_a_copy_of_its_document():
    sent = {"id": DASHBOARD_ID.upper(), "document": waiting_document()}

    request = ChatRequest(**_body(heldDashboard=sent))

    assert request.heldDashboard == {"id": DASHBOARD_ID, "document": waiting_document()}
    sent["document"]["createSurface"]["components"].clear()
    assert request.heldDashboard["document"] == waiting_document()      # a copy, never the sender's
    assert ChatRequest(**_body()).heldDashboard is None


@pytest.mark.parametrize("sent", [
    "not an object",
    {"id": "dashboard-1", "document": {"version": "1.0"}},
    {"id": 7, "document": {"version": "1.0"}},
    {"id": DASHBOARD_ID, "document": "{\"version\": \"1.0\"}"},
    {"id": DASHBOARD_ID, "document": ["version"]},
    {"id": DASHBOARD_ID},
    {"id": DASHBOARD_ID, "document": {"text": "x" * HELD_DOCUMENT_MAX_BYTES}},
])
def test_anything_else_is_dropped_with_a_warning_and_the_turn_goes_on(sent, caplog):
    with caplog.at_level(logging.WARNING, logger="services.dashboards.held"):
        request = ChatRequest(**_body(heldDashboard=sent))

    assert request.heldDashboard is None and request.message.parts[0].text == "make it a bar chart"
    assert "waiting dashboard sent with the turn was dropped" in caplog.text


def test_the_cap_is_the_documents_compact_json():
    room = HELD_DOCUMENT_MAX_BYTES - len(json.dumps({"text": ""}, separators=(",", ":")).encode("utf-8"))
    assert clean_held_dashboard({"id": DASHBOARD_ID, "document": {"text": "x" * room}}) is not None
    assert clean_held_dashboard({"id": DASHBOARD_ID, "document": {"text": "x" * (room + 1)}}) is None


def test_the_held_dashboard_never_shows_its_document_in_a_log_line():
    held = held_dashboard_of({"id": DASHBOARD_ID, "document": waiting_document()})

    assert held == _held() and DASHBOARD_ID in repr(held)
    assert "createSurface" not in repr(held) and "createSurface" not in repr({HELD_DASHBOARD_KEY: held})
    assert held_dashboard_of(None) is None


def test_the_route_hands_it_to_the_turn_and_nowhere_else(route, monkeypatch):
    saved_parts = []

    class _Saving(chat.ChatService):
        def save_message(self, **kwargs):
            saved_parts.append(kwargs["parts"])

    monkeypatch.setattr(chat, "ChatService", _Saving)
    spoken._ask(_body(heldDashboard={"id": DASHBOARD_ID, "document": waiting_document()}, context={"page": "x"}))

    (kwargs,) = route
    assert kwargs["held_dashboard"] == _held()
    assert "createSurface" not in json.dumps(kwargs.get("page_context"), default=str)
    assert "createSurface" not in json.dumps(saved_parts, default=str)


def test_a_turn_without_it_hands_none(route):
    spoken._ask(_body())

    (kwargs,) = route
    assert kwargs["held_dashboard"] is None


# ── the turn's tool caller context and the executor ───────────────────────────

def test_the_turns_caller_context_carries_it_under_its_key():
    from consumers.chatbot.service import build_tool_caller_context

    common = dict(user_query="make it a bar chart", conversation_id="c1", turn_id="t1", driving_clerk=None,
                  prior_action=None)
    held = _held()

    assert build_tool_caller_context(**common, held_dashboard=held)[HELD_DASHBOARD_KEY] is held
    assert HELD_DASHBOARD_KEY not in build_tool_caller_context(**common)


def test_the_executor_hands_it_to_the_read_alone_and_strips_any_copy_a_call_sent():
    held = _held()
    context = {"turn_id": "t1", HELD_DASHBOARD_KEY: held}
    sent = {"dashboard_id": DASHBOARD_ID, HELD_PARAM: "made up"}

    assert held_for_the_call(READ_ACTION, sent, context) == {"dashboard_id": DASHBOARD_ID, HELD_PARAM: held}
    assert sent == {"dashboard_id": DASHBOARD_ID, HELD_PARAM: "made up"}              # the caller's are not changed
    assert held_for_the_call("platform_draft_dashboard", sent, context) == {"dashboard_id": DASHBOARD_ID}
    assert held_for_the_call(READ_ACTION, sent, {"turn_id": "t1"}) == {"dashboard_id": DASHBOARD_ID}
    assert held_for_the_call(READ_ACTION, sent, {HELD_DASHBOARD_KEY: {"id": DASHBOARD_ID}}) == {
        "dashboard_id": DASHBOARD_ID}                                                 # only the turn's own object
    assert HELD_PARAM in SERVER_PARAMS


def test_the_executors_server_params_run_it():
    from modules.tools.discovery.platform_executor import PlatformActionExecutor

    executor = PlatformActionExecutor(MagicMock(), WORKSPACE)
    held = _held()

    read = executor._server_params(READ_ACTION, {"dashboard_id": DASHBOARD_ID, HELD_PARAM: "made up"},
                                   {HELD_DASHBOARD_KEY: held}, False)
    draft = executor._server_params("platform_draft_dashboard", {"dashboard_id": DASHBOARD_ID, HELD_PARAM: "made up"},
                                    {HELD_DASHBOARD_KEY: held}, False)

    assert read[HELD_PARAM] is held and HELD_PARAM not in draft


# ── the read ──────────────────────────────────────────────────────────────────

def test_the_read_of_that_dashboard_answers_the_waiting_change_checked_and_marked_unsaved(
        switched_on, saved, monkeypatch):
    seen = _checks(monkeypatch)

    answer = _read(dashboard_id=DASHBOARD_ID, **{HELD_PARAM: _held()})

    assert saved == [DASHBOARD_ID]                                              # the saved read ran first
    assert seen == [(waiting_document(), DASHBOARD_ID)]                         # the draft's checks, on that id
    assert answer["success"] is True and answer["document_data"] == _checked(waiting_document())
    assert answer[UNSAVED_KEY] is True and answer[ABOUT_UNSAVED_KEY] == UNSAVED_SAYS
    assert answer["dashboard"]["id"] == DASHBOARD_ID and answer["can_change"] is True


def test_the_id_is_compared_as_an_id(switched_on, saved, monkeypatch):
    _checks(monkeypatch)

    answer = _read(dashboard_id=DASHBOARD_ID.upper(), **{HELD_PARAM: _held()})

    assert answer[UNSAVED_KEY] is True


def test_a_waiting_change_the_checks_refuse_answers_the_saved_version_and_says_so(
        switched_on, saved, monkeypatch, caplog):
    _checks(monkeypatch, refused=REFUSED)

    with caplog.at_level(logging.WARNING, logger=held_read.__name__):
        answer = _read(dashboard_id=DASHBOARD_ID, **{HELD_PARAM: _held()})

    assert answer["success"] is True and answer["document_data"] == saved_document()
    assert answer[UNSAVED_KEY] is False and answer[ABOUT_UNSAVED_KEY] == HELD_NOT_READ
    assert REFUSED in caplog.text and "createSurface" not in caplog.text


def test_a_dashboard_the_person_may_not_open_is_refused_before_the_waiting_change_is_read(
        switched_on, monkeypatch):
    seen = _checks(monkeypatch)

    def read_dashboard(db, caller, dashboard_id):
        raise PageProblem(404, "There is no dashboard with that id in this workspace that you may open.")

    monkeypatch.setattr(handlers, "read_dashboard", read_dashboard)

    answer = _read(dashboard_id=DASHBOARD_ID, **{HELD_PARAM: _held()})

    assert answer == {"success": False,
                      "error": "There is no dashboard with that id in this workspace that you may open."}
    assert seen == []


def test_another_dashboard_and_a_turn_with_nothing_waiting_read_as_before(switched_on, saved, monkeypatch):
    seen = _checks(monkeypatch)

    other = _read(dashboard_id=OTHER_ID, **{HELD_PARAM: _held()})
    plain = _read(dashboard_id=DASHBOARD_ID)

    for answer in (other, plain):
        assert answer["document_data"] == saved_document() and UNSAVED_KEY not in answer
        assert ABOUT_UNSAVED_KEY not in answer
    assert seen == []


def _long_waiting_document():
    document = waiting_document()
    surface = document["createSurface"]
    texts = [{"id": f"text_{n}", "component": "Text", "text": WORDS * 20, "width": "half"} for n in range(EXTRA_TEXTS)]
    surface["components"][0]["children"] += [text["id"] for text in texts]
    surface["components"] += texts
    return document


def test_a_long_waiting_change_is_paged_as_a_saved_one_and_each_page_says_unsaved(switched_on, saved, monkeypatch):
    from tests.test_prd300_auto_reads_the_whole_guide import _put_together, _reaches_whole

    _checks(monkeypatch)
    held = _held(_long_waiting_document())
    pieces, offset, calls = [], 0, 0
    while offset is not None and calls < MOST_CALLS:
        answer = _read(dashboard_id=DASHBOARD_ID, offset=offset, **{HELD_PARAM: held})
        assert answer[UNSAVED_KEY] is True and answer[ABOUT_UNSAVED_KEY] == UNSAVED_SAYS
        assert "document_data" not in answer and _reaches_whole(answer)
        pieces += answer["document_pieces"]
        calls += 1
        offset = answer["page"]["next_offset"] if "page" in answer else None

    assert calls > 1 and _put_together(pieces) == _checked(_long_waiting_document())


def test_the_answer_counts_what_it_says_in_what_fits():
    read = {"dashboard": {"id": DASHBOARD_ID}, "document": saved_document(), "can_change": True,
            "needs_approval": False, "waiting": None}

    answer = dashboard_reads.dashboard_answer(read, 0, {UNSAVED_KEY: True, ABOUT_UNSAVED_KEY: UNSAVED_SAYS})

    assert answer[UNSAVED_KEY] is True and dashboard_reads.dashboard_answer(read, 0) == {
        key: value for key, value in answer.items() if key not in (UNSAVED_KEY, ABOUT_UNSAVED_KEY)}


# ── what the tools say ────────────────────────────────────────────────────────

def _definition(name):
    from modules.tools.discovery import get_action_registry

    return get_action_registry().get(name)


@pytest.mark.parametrize("name", ["platform_draft_dashboard", "platform_save_dashboard"])
def test_a_draft_and_a_save_start_from_a_read_marked_unsaved(name):
    said = _definition(name).parameters["properties"]["document"]["description"]

    assert tool_parameters.FROM_THE_READ in said and "unsaved" in said


def test_the_read_says_what_unsaved_means():
    said = _definition(READ_ACTION).description

    assert "unsaved: true" in said and "build on it" in said
