"""PRD-300 (13 Dec 2026): ``platform_change_dashboard``, a small change without writing the page again. No database.

On the VPS, on a small model, "change the chart to a line chart" made Auto write the whole document again; the text
was not valid JSON and nothing reached the page. Pinned here, with the saved read and the draft's checks replaced:

* the exact failing request, ``kind: "line"`` on "Tasks done by each agent", is one call that hands the saved
  document over with that one word changed, in the draft tool's frame; the model reads what changed, never the
  document;
* the document it starts from: the saved version; the change the page sent for that dashboard (another dashboard's
  ignored); a draft handed over earlier in the turn (before the page's change); two changes in one turn stack
  through the turn's drafts and the executor; a read in the same turn answers the latest draft, unsaved;
* a viewer, a call made for nobody and another workspace's dashboard are refused, the draft's checks run on every
  change, and a refusal or a failure is a sentence with nothing handed over;
* the tool is registered, listed and counted as the other dashboard tools are (driver-aware, refused on a how-to
  question and in a room, never offered to a server key, on the dashboards page), with flat parameters only;
* the guide and the draft tool say when to use which tool, and the guide's rules still reach the model whole.
"""
from __future__ import annotations

import asyncio
import copy
import logging
import uuid
from types import MappingProxyType
from unittest.mock import MagicMock

import pytest

from config import config
from modules.tools.discovery import actions_dashboards, dashboard_change, dashboard_guide
from modules.tools.discovery import dashboard_held_read as held_read
from modules.tools.discovery import handlers_dashboards as handlers
from modules.tools.discovery.dashboard_guide_parts import GUIDE_INDEX, part_lines
from modules.tools.discovery.dashboard_held_read import (
    CHANGE_ACTION, HELD_PARAM, TURN_DRAFTS_PARAM, UNSAVED_KEY, held_for_the_call,
)
from modules.tools.execution.server_params import SERVER_PARAMS
from modules.tools.formatting.result_formatter import ToolResultFormatter
from services.a2ui_pages.catalogue import CHART_KINDS, PART_WIDTHS
from services.dashboards.access import NO_DASHBOARD, NOT_A_MANAGER
from services.dashboards.checks import CheckedVersion
from services.dashboards.held import HELD_DASHBOARD_KEY, HeldDashboard
from services.dashboards.starters import agents_week_document
from services.dashboards.turn_drafts import NO_DRAFTS, TURN_DRAFTS_KEY, TurnDraft, drafts_after
from services.module_host.module_pages import PageProblem

TOOL = CHANGE_ACTION
WORKSPACE = uuid.UUID(int=13)
DASHBOARD_ID = "6f1c0d2a-b4e8-4c57-a0d3-9b2f5e7a1c44"
OTHER_ID = "0b8f5a8e-6d2a-4c3e-9f1a-2b7c4d5e6f70"
CHECKED_SURFACE = "dashboard_6f1c0d2ab4e84c57a0d39b2f5e7a1c44"
TITLE, SAID = "Your agents, the last 7 days", "What my agents got done in the last seven days."
CHART_ID, CHART_LABEL = "by_agent", "Tasks done by each agent"
DRAFT_KEYS = {"title", "described_as", "document", "dashboard_id", "base_version"}
SHOWN_VERSION = "b0c1d2e3-0000-4000-8000-000000000003"


def _run(coro):
    return asyncio.run(coro)


def _parts(document):
    return {part["id"]: part for part in document["createSurface"]["components"]}


def _with_chart(document, **chart):
    """A copy of ``document`` with the chart's properties set."""
    changed = copy.deepcopy(document)
    _parts(changed)[CHART_ID].update(chart)
    return changed


def _checked(document):
    checked = copy.deepcopy(dict(document))
    checked["createSurface"]["surfaceId"] = CHECKED_SURFACE
    return checked


@pytest.fixture
def switched_on(monkeypatch):
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)


@pytest.fixture
def owner(monkeypatch):
    monkeypatch.setattr(handlers, "role_of_user", lambda db, ws, user_id, super_admin: "owner")


@pytest.fixture
def saved(monkeypatch):
    """The saved read: the agents' week, a bar chart. The ids asked for are kept."""
    asked = []

    def read_dashboard(db, caller, dashboard_id):
        asked.append(dashboard_id)
        return {"dashboard": {"id": DASHBOARD_ID, "title": TITLE, "described_as": SAID},
                "document": agents_week_document(), "can_change": True, "needs_approval": False, "waiting": None}

    monkeypatch.setattr(dashboard_change, "read_dashboard", read_dashboard)
    return asked


@pytest.fixture
def checks(monkeypatch):
    """The draft's checks, replaced: each document kept; it comes back with core's surface id."""
    seen = []

    def check_draft(db, caller, document, dashboard_id=None):
        seen.append((copy.deepcopy(document), dashboard_id, caller.role))
        return CheckedVersion(document=_checked(document), feeds=())

    monkeypatch.setattr(dashboard_change, "check_draft", check_draft)
    monkeypatch.setattr(handlers, "draft_base_version", lambda db, caller, dashboard_id: SHOWN_VERSION)
    return seen


def _change(**params):
    return _run(handlers.change_dashboard_tool(MagicMock(), WORKSPACE,
                                               {"dashboard_id": DASHBOARD_ID, "_driving_user_id": 3, **params}))


def _handed(answer):
    return answer["frontend_data"]["dashboard_draft"]


# ── the exact failing request ─────────────────────────────────────────────────

def test_the_failing_request_hands_over_the_saved_document_with_one_word_changed(switched_on, owner, saved, checks):
    answer = _change(tile=CHART_LABEL, kind="line")

    assert answer["success"] is True, answer
    assert _handed(answer) == {"title": TITLE, "described_as": SAID, "dashboard_id": DASHBOARD_ID,
                               "base_version": SHOWN_VERSION,
                               "document": _checked(_with_chart(agents_week_document(), kind="line"))}
    assert checks == [(_with_chart(agents_week_document(), kind="line"), DASHBOARD_ID, "owner")]
    assert saved == [DASHBOARD_ID]
    assert "line" in answer["message"] and CHART_LABEL in answer["message"] and "unsaved" in answer["message"]
    assert answer["changed"] == ["its kind is now line (it was bar)"]


def test_the_model_reads_what_changed_and_never_the_document(switched_on, owner, saved, checks):
    answer = _change(tile=CHART_LABEL, kind="line")

    text = ToolResultFormatter.format_for_llm(answer, TOOL)

    assert "its kind is now line" in text
    assert "createSurface" not in text and "dashboard_draft" not in text and "frontend_data" not in text


def test_the_frame_is_the_draft_tools_frame(switched_on, owner, saved, checks, monkeypatch):
    monkeypatch.setattr(handlers, "check_draft", lambda db, caller, document, dashboard_id=None:
                        CheckedVersion(document=_checked(document), feeds=()))
    drafted = _run(handlers.draft_dashboard_tool(MagicMock(), WORKSPACE, {
        "document": agents_week_document(), "title": TITLE, "dashboard_id": DASHBOARD_ID, "_driving_user_id": 3}))
    changed = _change(tile=CHART_ID, width="full")

    assert set(_handed(drafted)) == set(_handed(changed)) == DRAFT_KEYS
    assert ToolResultFormatter.format_for_frontend(changed, TOOL)["dashboard_draft"] == _handed(changed)


# ── where it starts from ──────────────────────────────────────────────────────

def test_with_nothing_waiting_it_starts_from_the_saved_version(switched_on, owner, saved, checks):
    _change(tile=CHART_ID, width="third")

    assert checks[0][0] == _with_chart(agents_week_document(), width="third")


def test_it_starts_from_the_change_the_page_sent_for_that_dashboard(switched_on, owner, saved, checks):
    waiting = _with_chart(agents_week_document(), kind="parts")

    answer = _change(tile=CHART_ID, width="full", **{HELD_PARAM: HeldDashboard(id=DASHBOARD_ID, document=waiting)})

    handed = _parts(_handed(answer)["document"])[CHART_ID]
    assert handed["kind"] == "parts" and "width" not in handed


def test_another_dashboards_waiting_change_is_ignored(switched_on, owner, saved, checks):
    waiting = _with_chart(agents_week_document(), kind="parts")

    answer = _change(tile=CHART_ID, width="full", **{HELD_PARAM: HeldDashboard(id=OTHER_ID, document=waiting)})

    assert _parts(_handed(answer)["document"])[CHART_ID]["kind"] == "bar"


def test_a_draft_earlier_in_the_turn_comes_before_the_page_change(switched_on, owner, saved, checks):
    page = HeldDashboard(id=DASHBOARD_ID, document=_with_chart(agents_week_document(), kind="parts"))
    drafted = TurnDraft(id=DASHBOARD_ID, document=_with_chart(agents_week_document(), kind="area"),
                        title="Agents", described_as=None)

    answer = _change(tile=CHART_ID, colour_each_bar=True,
                     **{HELD_PARAM: page, TURN_DRAFTS_PARAM: MappingProxyType({DASHBOARD_ID: drafted})})

    handed = _handed(answer)
    assert _parts(handed["document"])[CHART_ID]["kind"] == "area"
    assert _parts(handed["document"])[CHART_ID]["colourEachBar"] is True
    assert (handed["title"], handed["described_as"]) == ("Agents", SAID)


def test_two_changes_in_one_turn_stack(switched_on, owner, saved, checks):
    first = _change(tile=CHART_LABEL, kind="line")
    turn = {"turn_id": "t1", TURN_DRAFTS_KEY: drafts_after(NO_DRAFTS, first["frontend_data"], first["success"])}
    params = held_for_the_call(TOOL, {"dashboard_id": DASHBOARD_ID, "tile": CHART_ID, "width": "full",
                                      "_driving_user_id": 3}, turn)

    second = _run(handlers.change_dashboard_tool(MagicMock(), WORKSPACE, params))

    chart = _parts(_handed(second)["document"])[CHART_ID]
    assert chart["kind"] == "line" and "width" not in chart
    assert saved == [DASHBOARD_ID, DASHBOARD_ID]          # the saved read runs each time: the dashboard is theirs


def test_the_read_in_the_same_turn_answers_the_latest_draft_unsaved(switched_on, owner, checks, monkeypatch):
    example = dashboard_guide.worked_example()
    read_back = {"dashboard": {"id": DASHBOARD_ID, "title": TITLE}, "document": example, "can_change": True,
                 "needs_approval": False, "waiting": None}
    monkeypatch.setattr(dashboard_change, "read_dashboard", lambda db, caller, dashboard_id: read_back)
    monkeypatch.setattr(handlers, "read_dashboard", lambda db, caller, dashboard_id: read_back)
    monkeypatch.setattr(held_read, "check_draft", lambda db, caller, document, dashboard_id:
                        CheckedVersion(document=_checked(document), feeds=()))
    first = _change(tile="Tasks by status", kind="line")
    drafts = drafts_after(NO_DRAFTS, first["frontend_data"], True)

    read = _run(handlers.read_dashboard_tool(MagicMock(), WORKSPACE, held_for_the_call(
        held_read.READ_ACTION, {"dashboard_id": DASHBOARD_ID, "_driving_user_id": 3}, {TURN_DRAFTS_KEY: drafts})))

    assert read[UNSAVED_KEY] is True
    assert _parts(read["document_data"])["tasks_chart"]["kind"] == "line"


def test_a_dashboard_with_nothing_shown_and_nothing_waiting_has_nothing_to_change(switched_on, owner, checks,
                                                                                  monkeypatch):
    monkeypatch.setattr(dashboard_change, "read_dashboard", lambda db, caller, dashboard_id: {
        "dashboard": {"id": DASHBOARD_ID, "title": TITLE}, "document": None})

    assert _change(tile=CHART_ID, kind="line") == {"success": False, "error": dashboard_change.NOTHING_TO_CHANGE}
    assert checks == []


# ── who, and refusals ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("role", ["viewer", "editor", None])
def test_anyone_but_a_manager_is_refused_before_anything_is_read(switched_on, saved, checks, monkeypatch, role):
    monkeypatch.setattr(handlers, "role_of_user", lambda db, ws, user_id, super_admin: role)

    assert _change(tile=CHART_ID, kind="line") == {"success": False, "error": NOT_A_MANAGER}
    assert saved == [] and checks == []


def test_another_workspaces_dashboard_is_refused_as_not_found(switched_on, owner, checks, monkeypatch):
    def read_dashboard(db, caller, dashboard_id):
        raise PageProblem(404, NO_DASHBOARD)

    monkeypatch.setattr(dashboard_change, "read_dashboard", read_dashboard)

    assert _change(tile=CHART_ID, kind="line") == {"success": False, "error": NO_DASHBOARD}
    assert checks == []


def test_the_draft_checks_refusal_is_its_sentence(switched_on, owner, saved, monkeypatch):
    def check_draft(db, caller, document, dashboard_id=None):
        raise PageProblem(422, "the document: a feed this workspace may not read.")

    monkeypatch.setattr(dashboard_change, "check_draft", check_draft)

    assert _change(tile=CHART_ID, kind="line") == {"success": False,
                                                    "error": "the document: a feed this workspace may not read."}


@pytest.mark.parametrize("params, starts", [
    ({"tile": "Tasks done", "kind": "line"}, '"Tasks done" (done) is a Stat'),
    ({"tile": "Revenue", "kind": "line"}, 'The dashboard has no tile "Revenue"'),
    ({"tile": CHART_ID}, "Say what to change"),
    ({"tile": CHART_ID, "dashboard_id": None, "kind": "line"}, dashboard_change.NO_DASHBOARD_NAMED)])
def test_a_refused_change_is_a_sentence_and_nothing_is_handed_over(switched_on, owner, saved, checks, params, starts):
    answer = _change(**params)

    assert answer["success"] is False and answer["error"].startswith(starts) and "frontend_data" not in answer
    assert checks == []


def test_a_failure_is_logged_and_a_plain_sentence(switched_on, owner, saved, monkeypatch, caplog):
    monkeypatch.setattr(dashboard_change, "check_draft", lambda *a: 1 / 0)

    with caplog.at_level(logging.ERROR):
        answer = _change(tile=CHART_ID, kind="line")

    assert answer == {"success": False, "error": handlers.NOT_CHANGED}
    assert "dashboard tool failed" in caplog.text


def test_while_dashboards_are_off_it_is_refused(monkeypatch):
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", False)

    assert _change(tile=CHART_ID, kind="line") == {"success": False, "error": handlers.SWITCHED_OFF}


# ── the turn's drafts and the executor ────────────────────────────────────────

def test_the_turn_keeps_the_latest_draft_of_each_dashboard_and_nothing_else():
    document = agents_week_document()
    handed = {"dashboard_draft": {"title": TITLE, "described_as": None, "document": document,
                                  "dashboard_id": DASHBOARD_ID.upper()}}

    kept = drafts_after(NO_DRAFTS, handed, True)

    assert kept[DASHBOARD_ID] == TurnDraft(id=DASHBOARD_ID, document=document, title=TITLE)
    assert dict(NO_DRAFTS) == {} and "createSurface" not in repr(kept)
    assert drafts_after(kept, handed, False) is kept                               # a failed call keeps them
    new_dashboard = {"dashboard_draft": {**handed["dashboard_draft"], "dashboard_id": None}}
    assert drafts_after(kept, new_dashboard, True) is kept                         # nothing to change by id yet
    assert drafts_after(kept, {"chart": 1}, True) is kept


def test_the_turns_caller_context_carries_the_drafts_when_there_are_any():
    from consumers.chatbot.service import build_tool_caller_context

    common = dict(user_query="make it a line chart", conversation_id="c1", turn_id="t1", driving_clerk=None,
                  prior_action=None)
    drafts = MappingProxyType({DASHBOARD_ID: TurnDraft(id=DASHBOARD_ID, document={})})

    assert build_tool_caller_context(**common, turn_drafts=drafts)[TURN_DRAFTS_KEY] is drafts
    assert TURN_DRAFTS_KEY not in build_tool_caller_context(**common, turn_drafts=NO_DRAFTS)


def test_the_executor_hands_the_waiting_change_and_the_drafts_to_the_change_tool_and_strips_copies():
    held = HeldDashboard(id=DASHBOARD_ID, document={})
    drafts = MappingProxyType({DASHBOARD_ID: TurnDraft(id=DASHBOARD_ID, document={})})
    context = {HELD_DASHBOARD_KEY: held, TURN_DRAFTS_KEY: drafts}
    sent = {"dashboard_id": DASHBOARD_ID, HELD_PARAM: "made up", TURN_DRAFTS_PARAM: {"made": "up"}}

    assert held_for_the_call(TOOL, sent, context) == {"dashboard_id": DASHBOARD_ID, HELD_PARAM: held,
                                                     TURN_DRAFTS_PARAM: drafts}
    assert held_for_the_call("platform_draft_dashboard", sent, context) == {"dashboard_id": DASHBOARD_ID}
    assert held_for_the_call(TOOL, sent, {TURN_DRAFTS_KEY: {"made": "up"}}) == {"dashboard_id": DASHBOARD_ID}
    assert {HELD_PARAM, TURN_DRAFTS_PARAM} <= SERVER_PARAMS


def test_the_executors_server_params_run_it():
    from modules.tools.discovery.platform_executor import PlatformActionExecutor

    executor = PlatformActionExecutor(MagicMock(), WORKSPACE)
    drafts = MappingProxyType({DASHBOARD_ID: TurnDraft(id=DASHBOARD_ID, document={})})

    params = executor._server_params(TOOL, {"dashboard_id": DASHBOARD_ID}, {TURN_DRAFTS_KEY: drafts}, False)

    assert params[TURN_DRAFTS_PARAM] is drafts


# ── registered, listed and counted as the other dashboard tools ───────────────

def _definition(name=TOOL):
    from modules.tools.discovery import get_action_registry

    return get_action_registry().get(name)


def test_the_tool_is_registered_with_flat_parameters_only():
    definition = _definition()
    properties = definition.parameters["properties"]

    assert definition.parameters["required"] == ["dashboard_id", "tile"]
    assert set(properties) == {"dashboard_id", "tile", "kind", "width", "label", "colour_each_bar", "ring", "trend",
                               "remove", "move_to", "base_version"}
    assert all(prop["type"] not in ("object", "array") for prop in properties.values())
    assert properties["kind"]["enum"] == list(CHART_KINDS) and properties["width"]["enum"] == list(PART_WIDTHS)
    assert definition.permission_level == "write" and not definition.admin_only
    assert definition.promoted == _definition("platform_draft_dashboard").promoted


def test_it_is_offered_only_while_dashboards_are_on(monkeypatch):
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", False)
    assert not _definition().is_available()
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    assert _definition().is_available()


def test_it_is_wired_listed_and_refused_where_the_draft_is():
    from core.page_manifest import get_page
    from core.security.server_key_actions import SCOPE_OF
    from core.security.server_key_excluded import EXCLUDED
    from modules.tools.discovery.platform_executor import PLATFORM_HANDLERS, _DRIVER_AWARE_ACTIONS
    from modules.tools.discovery.question_turns import REFUSED_ON_A_QUESTION
    from modules.tools.discovery.room_reads import KEPT_FOR_LATER_RUNS, ROOM_CLASSES

    assert PLATFORM_HANDLERS[TOOL] is handlers.change_dashboard_tool
    assert TOOL in _DRIVER_AWARE_ACTIONS and TOOL in REFUSED_ON_A_QUESTION and TOOL in KEPT_FOR_LATER_RUNS
    assert [label for label, members in ROOM_CLASSES.items() if TOOL in members] == [
        label for label, members in ROOM_CLASSES.items() if "platform_draft_dashboard" in members]
    assert SCOPE_OF[TOOL] == SCOPE_OF["platform_draft_dashboard"] == "dashboards:write" and TOOL not in EXCLUDED
    assert TOOL in get_page("dashboards").actions


# ── what the guide and the tools say ──────────────────────────────────────────

def test_the_draft_tool_and_the_guide_say_when_to_use_which_tool():
    assert actions_dashboards.USE_THE_CHANGE_TOOL in _definition("platform_draft_dashboard").description
    assert dashboard_guide.CHANGE_RULE in part_lines("rules")
    assert TOOL in GUIDE_INDEX[0] and TOOL in _definition("platform_read_dashboard").description
    said = _definition().description
    assert "never a document" in said and "platform_draft_dashboard" in said and "add" in said


def test_the_rules_part_still_reaches_the_model_whole(switched_on):
    from tests.test_prd300_auto_reads_the_whole_guide import _reaches_whole

    answer = _run(handlers.read_dashboard_tool(MagicMock(), WORKSPACE, {"part": "rules"}))

    assert answer["success"] is True and dashboard_guide.CHANGE_RULE in answer["lines"]
    assert _reaches_whole(answer) and _reaches_whole(answer, held_read.READ_ACTION)
