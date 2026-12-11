"""PRD-299 wave 4 (missions-a): a server key holding missions:read reads its workspace's archived Missions.

Through POST /api/v1/mcp, with real keys:

- platform_list_archived_missions lists the workspace's archived Missions, newest first, with a search over the
  goal and a final-state filter; another workspace's archive is never listed; a key never reads who started a
  Mission (``created_by``);
- platform_get_archived_mission gives one archived Mission: its row, the plan's steps and order, each step as a
  live one reads, and its events; never the owner's settings (``run.config``), a plan's notes, a step's
  ``input_context``, a person's actor id or what a cancel said; a failed step's error reads as one fixed
  sentence, never what its failure said; another workspace's archive answers not found;
- a key without missions:read is refused both, and a public widget's turn reads neither.

Off a key's turn an archived Mission is its whole snapshot, as REST gives it, with each step's output cut.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.handlers_mission_reads import AGENT_TEXT_CHARS, NOT_FOR_A_VISITOR, SEARCH_TOO_LONG
from modules.tools.discovery.mission_reads_key_view import STEP_FAILED, STOPPED
from services.mission_archive_reads import INVALID_STATE, MAX_SEARCH_CHARS, NOT_FOUND
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w2_missions import OWNER, READS, TABLES

LIST, GET = "platform_list_archived_missions", "platform_get_archived_mission"
ALL_TABLES = ("orchestration_archive", *TABLES)
NO_SCOPE = ("mcp:connect", "agents:read")
CHAT_SAID = "Cancelled by the owner: the budget is spent on the launch"
LONG_OUTPUT = "o" * (AGENT_TEXT_CHARS + 500)
STEP_SAID = f"Cancelled by user {OWNER}: the supplier changed, stop the order"
STEP_CHAT = "the owner said to keep the price under ten euros"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def desk(new_session, monkeypatch):
    ws, other = make_workspace(new_session, "prd299-w4-archive"), make_workspace(new_session, "prd299-w4-o")
    key = mint_server_key(new_session, ws, READS)
    yield NS(ws=ws, other=other, key=key["key"], client=route_client(monkeypatch), new_session=new_session)
    drop_workspace(new_session, ws, ALL_TABLES)
    drop_workspace(new_session, other, ALL_TABLES)


def _snapshot(goal):
    """An archived Mission's snapshot: the run (with the owner's settings), one step and two events."""
    return {
        "run": {"goal": goal, "created_by": OWNER, "tokens_used": 120,
                "config": {"chat_id": "chat-1", "budget": {"max_cost": 5}},
                "plan": {"tasks": [{"temp_id": "t1", "title": "Draft the menu"}], "dependencies": [],
                         "user_notes": "Keep it to the owner's taste"}},
        "tasks": [{"id": str(uuid.uuid4()), "title": "Draft the menu", "state": "verified",
                   "sequence_number": 1, "agent_role": "writer", "output": LONG_OUTPUT, "tokens_used": 120,
                   "input_context": {"chat_context": "what the owner said"}, "output_metadata": {"x": 1}}],
        "events": [{"event_type": "run_created", "actor_type": "coordinator", "actor_id": "coordinator"},
                   {"event_type": "run_cancelled", "actor_type": "user", "actor_id": OWNER,
                    "payload": {"stop_detail": CHAT_SAID}}],
    }


def _archived(desk, goal, state="completed", ws=None, days_ago=1, snapshot=None):
    """An archived Mission of ``ws`` (archived ``days_ago`` days ago; ``snapshot``, else ``_snapshot``'s): its
    archive id."""
    archive_id = str(uuid.uuid4())
    s = desk.new_session()
    s.execute(text(
        "INSERT INTO orchestration_archive (id, original_run_id, goal, state, workspace_id, created_by, created_at, "
        "completed_at, archive_data, archived_at) VALUES (CAST(:id AS uuid), CAST(:run AS uuid), :goal, :state, "
        "CAST(:w AS uuid), :by, now() - interval '10 days', now() - interval '9 days', CAST(:data AS jsonb), "
        "now() - make_interval(days => :days))"),
        {"id": archive_id, "run": str(uuid.uuid4()), "goal": goal, "state": state, "w": ws or desk.ws, "by": OWNER,
         "data": json.dumps(snapshot or _snapshot(goal)), "days": days_ago})
    s.commit()
    s.close()
    return archive_id


def _call(desk, name, arguments, key=None):
    return call_tool(desk.client, key or desk.key, name, arguments)


def _read(desk, name, arguments):
    reply = _call(desk, name, arguments)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _refused(desk, name, arguments):
    reply = _call(desk, name, arguments)
    assert reply["isError"] is True, tool_text(reply)
    return tool_text(reply)


def _handler_on(desk, handler, params, surface=None):
    from core.security.surface import turn_surface

    s = desk.new_session()
    try:
        with turn_surface(surface, ()):
            return asyncio.run(handler(s, UUID(desk.ws), params))
    finally:
        s.close()


# ── platform_list_archived_missions ──────────────────────────────────────────────────────────────────────────


def test_a_key_lists_its_workspaces_archive_newest_first_without_who_started_it(desk):
    older = _archived(desk, "Open the bakery in Cascais", days_ago=3)
    newer = _archived(desk, "Hire the head chef", state="failed", days_ago=1)
    _archived(desk, "Their own Mission", ws=desk.other)
    answer = _read(desk, LIST, {})
    assert [row["id"] for row in answer["archives"]] == [newer, older] and answer["total"] == 2
    assert all("created_by" not in row for row in answer["archives"])
    assert answer["archives"][1]["task_count"] == 1 and answer["archives"][1]["tokens_used"] == 120


def test_the_search_and_the_state_filter_narrow_the_list(desk):
    bakery = _archived(desk, "Open the bakery in Cascais")
    chef = _archived(desk, "Hire the head chef", state="cancelled")
    assert [row["id"] for row in _read(desk, LIST, {"search": "bakery"})["archives"]] == [bakery]
    assert [row["id"] for row in _read(desk, LIST, {"state": "cancelled"})["archives"]] == [chef]
    assert _read(desk, LIST, {"search": "bakery", "state": "cancelled"})["archives"] == []


def test_paging_reads_one_page_at_a_time(desk):
    ids = [_archived(desk, f"Mission {n}", days_ago=n + 1) for n in range(3)]
    page = _read(desk, LIST, {"limit": 2, "offset": 1})
    assert [row["id"] for row in page["archives"]] == ids[1:] and page["total"] == 3


def test_a_state_that_is_not_final_and_a_search_too_long_are_refused(desk):
    assert _refused(desk, LIST, {"state": "running"}) == INVALID_STATE.format(state="running")
    assert _refused(desk, LIST, {"search": "x" * (MAX_SEARCH_CHARS + 1)}) == \
        SEARCH_TOO_LONG.format(chars=MAX_SEARCH_CHARS)


# ── platform_get_archived_mission ────────────────────────────────────────────────────────────────────────────


def test_a_key_reads_an_archived_mission_without_what_a_person_keeps(desk):
    archive_id = _archived(desk, "Open the bakery in Cascais", state="cancelled")
    archive = _read(desk, GET, {"archive_id": archive_id})["archive"]
    assert (archive["id"], archive["goal"], archive["state"]) == (archive_id, "Open the bakery in Cascais",
                                                                   "cancelled")
    assert "created_by" not in archive and "archive_data" not in archive
    assert archive["plan"] == {"tasks": [{"temp_id": "t1", "title": "Draft the menu"}], "dependencies": []}
    step = archive["tasks"][0]
    assert (step["title"], step["sequence"], step["tokens_used"]) == ("Draft the menu", 1, 120)
    assert "input_context" not in step and "output_metadata" not in step and len(step["result_summary"]) == 500
    assert step["error"] is None
    created, cancelled = archive["events"]
    assert created["actor_id"] == "coordinator" and cancelled["actor_id"] is None
    assert cancelled["stop_detail"] == STOPPED and "payload" not in cancelled
    flat = json.dumps(archive)
    assert OWNER not in flat and CHAT_SAID not in flat and "chat-1" not in flat and "user_notes" not in flat


def test_a_failed_steps_error_reads_as_one_fixed_sentence(desk):
    snapshot = _snapshot("Order the flour")
    failed = {**snapshot["tasks"][0], "state": "failed", "failure_reason_code": "cancelled",
              "failure_detail": STEP_SAID, "input_context": {"chat_context": STEP_CHAT}}
    archive_id = _archived(desk, "Order the flour", state="cancelled", snapshot={**snapshot, "tasks": [failed]})
    archive = _read(desk, GET, {"archive_id": archive_id})["archive"]
    assert (archive["tasks"][0]["state"], archive["tasks"][0]["error"]) == ("failed", STEP_FAILED)
    flat = json.dumps(archive)
    assert STEP_SAID not in flat and STEP_CHAT not in flat and OWNER not in flat and "supplier" not in flat


def test_another_workspaces_archive_and_a_malformed_id_are_not_found(desk):
    theirs = _archived(desk, "Their own Mission", ws=desk.other)
    assert _refused(desk, GET, {"archive_id": theirs}) == NOT_FOUND
    assert _refused(desk, GET, {"archive_id": "not-an-id"}) == NOT_FOUND


def test_off_a_keys_turn_the_whole_snapshot_is_read_with_each_output_cut(desk):
    from modules.tools.discovery.handlers_mission_reads import get_archived_mission

    archive_id = _archived(desk, "Open the bakery in Cascais")
    out = _handler_on(desk, get_archived_mission, {"archive_id": archive_id})
    assert out["success"] is True and out["archive"]["created_by"] == OWNER
    data = out["archive"]["archive_data"]
    assert data["run"]["config"]["chat_id"] == "chat-1"
    assert len(data["tasks"][0]["output"]) == AGENT_TEXT_CHARS


# ── who reads them ───────────────────────────────────────────────────────────────────────────────────────────


def test_a_key_without_missions_read_is_refused_both(desk):
    key = mint_server_key(desk.new_session, desk.ws, NO_SCOPE)["key"]
    archive_id = _archived(desk, "Open the bakery in Cascais")
    for name, params in ((LIST, {}), (GET, {"archive_id": archive_id})):
        reply = _call(desk, "run_action", {"action": name, "params": params}, key=key)
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), name


def test_a_public_widgets_turn_reads_neither(desk):
    from core.security.surface import WIDGET
    from modules.tools.discovery.handlers_mission_reads import get_archived_mission, list_archived_missions

    archive_id = _archived(desk, "Open the bakery in Cascais")
    refused = {"success": False, "error": NOT_FOR_A_VISITOR}
    assert _handler_on(desk, list_archived_missions, {}, surface=WIDGET) == refused
    assert _handler_on(desk, get_archived_mission, {"archive_id": archive_id}, surface=WIDGET) == refused
