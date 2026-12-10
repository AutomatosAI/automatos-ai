"""Room tool gate & workspace permissions for ``platform_create_task`` and ``platform_update_task`` (#1830).

* Both actions are classified in ``ALLOWED_IN_A_ROOM`` (and not in ``READ_IN_A_LATER_RUN``), so a room's live turn
  permits them while a room's later run (scheduled task / Watch) still refuses them with ``LATER_READS_ONLY``.
* Non-allowed task/work actions (``platform_assign_task``, ``platform_update_task_status``,
  ``platform_create_mission``) remain in ``STARTS_WORK_ELSEWHERE`` and are refused with ``NOT_STARTED_HERE``.
* Inside a room, ``PlatformActionExecutor.clear`` enforces the mark's asker's workspace permissions
  (``missions:create`` / ``missions:update``): owner, admin, editor and super_admin pass; viewer, non-members,
  missing askers and lookup errors are denied fail-closed even under full autonomy, before any approval card or
  handler runs.
* ``auto_approve`` on ``platform_create_task`` is held inside a room (no instruction is approval in a room).
* ``room_ticket_rule``: a room changes a ticket's content (``title``, ``description``, ``note``, ``review_mode``,
  ``tags``) only on a ticket it filed, while that is in the Inbox with no agent assigned, and the ticket is read
  again, locked, before any part of the edit is written; ``priority`` changes on any ticket. A room files a
  plain ticket: no approval to run, no planning data, no status but the Inbox, and under no ticket but one of
  its own. A room's tags are plain words. A
  parameter is given when its key is present and its value is not None. A ticket not found in the workspace,
  and one whose lookup fails, are refused. A ticket filed in a room has the room as its source, and one turn
  files at most ``ROOM_TICKETS_PER_TURN``.

No database, model or network.
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import pytest

from config import config
from core.security.room_turn import RoomTurn, room_turn
from modules.tools.discovery import handlers_module_pages, platform_executor
from modules.tools.discovery.handlers_board_tasks import update_board_task
from modules.tools.discovery.board_task_filing import auto_approve_on_create, new_chat_ticket
from modules.tools.discovery.platform_executor import PlatformActionExecutor
from modules.tools.discovery.room_reads import (
    ALLOWED_IN_A_ROOM,
    LATER_READS_ONLY,
    NOT_IN_A_ROOM_REASON,
    NOT_STARTED_HERE,
    READ_IN_A_LATER_RUN,
    ROOM_CLASSES,
    ROOM_WORKSPACE_PERMISSIONS,
    STARTS_WORK_ELSEWHERE,
    room_permission_denial,
    room_refusal,
    room_task_work_refusal,
)
from modules.tools.discovery.room_ticket_rule import (
    ROOM_TICKET_LIMIT,
    ROOM_TICKET_SOURCE,
    filed_within_the_turns_limit,
    read_again_as_a_room_writes,
)
from services.task_reconciler import ORPHANED_BOARD_SQL

WS = UUID("00000000-0000-4000-8000-000000001830")
ROOM_ID = "5d1c2f9e-0000-4000-8000-000000001830"
LIVE = RoomTurn(room_id=ROOM_ID, workspace_id=str(WS), asker_id=11, agent_id=42)
LATER = RoomTurn(room_id=ROOM_ID, workspace_id=str(WS), asker_id=11, agent_id=42, later=True)
NO_ASKER = RoomTurn(room_id=ROOM_ID, workspace_id=str(WS), asker_id=0, agent_id=42)

CREATE = "platform_create_task"
UPDATE = "platform_update_task"
TASK_WRITE_TOOLS = (CREATE, UPDATE)


def _fake_db():
    db = MagicMock()
    db.begin_nested.return_value = nullcontext()
    return db


def _executor(monkeypatch, *, full_autonomy: bool = False):
    """PlatformActionExecutor with mock DB, quiet rate-limiter/hierarchy/follows-owner seams."""
    executor = PlatformActionExecutor(_fake_db(), WS)
    executor._full_autonomy = lambda: full_autonomy
    # Isolate the executor gate & permission path from DB-backed side helpers.
    monkeypatch.setattr(
        "modules.tools.discovery.follows_the_owner.refusal_for",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(executor, "_hierarchy_denial", lambda *args, **kwargs: None)
    monkeypatch.setattr(executor, "_rate_limited", AsyncMock(return_value=None))
    monkeypatch.setattr(
        "modules.tools.execution.tool_grants.give_back_unused",
        lambda *args, **kwargs: None,
    )
    return executor


def _context(asker_id: int, *, system_role=None):
    ctx = {"conversation_id": ROOM_ID, "driving_user_id": str(asker_id)}
    if system_role is not None:
        ctx["system_role"] = system_role
    return ctx


@pytest.fixture
def ids_as_given(monkeypatch):
    """Tickets named by their platform id (``ticket_id_named``'s reading of numbers has its own tests)."""
    monkeypatch.setattr("services.ticket_refs.ticket_id_named", lambda db, workspace_id, ref: (int(ref), None))


class _Rows:
    """``query(...).filter(*criteria).first()`` over plain rows, each criterion a ``column == value``.
    ``with_for_update()`` is noted in ``locks``."""

    def __init__(self, rows, locks):
        self._rows = tuple(rows)
        self._locks = locks

    def filter(self, *criteria):
        return _Rows((row for row in self._rows
                      if all(getattr(row, c.left.key) == c.right.value for c in criteria)), self._locks)

    def with_for_update(self):
        self._locks.append(True)
        return self

    def first(self):
        return self._rows[0] if self._rows else None


class _Board:
    """The board the room's ticket rule reads: its tickets as rows, or a lookup that raises ``error``. It notes
    each read that locked a row (``locks``) and each commit (``commits``)."""

    def __init__(self, *rows, error=None):
        self.rows = rows
        self.error = error
        self.locks = []
        self.commits = 0

    def begin_nested(self):
        return nullcontext()

    def query(self, *columns):
        if self.error is not None:
            raise self.error
        return _Rows(self.rows, self.locks)

    def commit(self):
        self.commits += 1


OTHER_ROOM = "7a2b3c4d-0000-4000-8000-000000001830"


def _ticket(status="inbox", agent=None, *, task_id=42, workspace_id=WS, source=ROOM_TICKET_SOURCE, room=ROOM_ID):
    """A ticket's row: by default one this room filed. ``source`` and ``room`` make it somebody else's."""
    return SimpleNamespace(id=task_id, workspace_id=workspace_id, status=status, assigned_agent_id=agent,
                           source_type=source, source_id=room, description="Original brief")


def _judged(action, params, board):
    """``room_task_work_refusal`` in the room's live turn, on ``board``."""
    executor = SimpleNamespace(db=board, workspace_id=WS)
    with room_turn(LIVE):
        return asyncio.run(room_task_work_refusal(executor, action, dict(params)))


def _is_the_rooms_refusal(answer):
    return (answer is not None and answer["success"] is False and answer["error"] == NOT_STARTED_HERE
            and answer["owner_reason"] == NOT_IN_A_ROOM_REASON)


# ── room classification & later runs ──────────────────────────────────────────

@pytest.mark.parametrize("action", TASK_WRITE_TOOLS)
def test_task_create_and_update_are_allowed_in_live_room_and_refused_in_later_run(action):
    classes = [label for label, members in ROOM_CLASSES.items() if action in members]
    assert classes == ["allowed"]
    assert action in ALLOWED_IN_A_ROOM
    assert action not in STARTS_WORK_ELSEWHERE
    assert action not in READ_IN_A_LATER_RUN

    with room_turn(LIVE):
        assert room_refusal(action, {"title": "Incident follow-up"}) is None
    with room_turn(LATER):
        refused = room_refusal(action, {"title": "Incident follow-up"})
    assert refused is not None and refused["success"] is False
    assert refused["error"] == LATER_READS_ONLY
    assert refused["owner_reason"] == NOT_IN_A_ROOM_REASON


@pytest.mark.parametrize("action", [
    "platform_assign_task",
    "platform_update_task_status",
    "platform_create_mission",
    "platform_execute_playbook",
])
def test_non_allowed_task_and_work_tools_remain_refused_in_a_room(monkeypatch, action):
    executor = _executor(monkeypatch)
    handler = AsyncMock(return_value={"success": True})
    executor._handlers[action] = handler

    with room_turn(LIVE):
        answer = asyncio.run(executor.execute(action, {"task_id": 1}, _context(LIVE.asker_id)))

    assert answer["success"] is False
    assert answer["error"] == NOT_STARTED_HERE
    assert answer["owner_reason"] == NOT_IN_A_ROOM_REASON
    handler.assert_not_called()


# ── authorized callers succeed in a room ──────────────────────────────────────

@pytest.mark.parametrize("action, params", [
    (CREATE, {"title": "Checkout 500s", "description": "Linked to INC-42"}),
    (UPDATE, {"task_id": 42, "priority": "urgent"}),
])
@pytest.mark.parametrize("role", ["owner", "admin", "editor"])
def test_authorized_workspace_roles_can_create_and_update_tasks_in_a_room(monkeypatch, action, params, role):
    seen_users = []

    def fake_role(db, workspace_id, user_id, super_admin):
        seen_users.append((workspace_id, user_id, super_admin))
        return role

    monkeypatch.setattr(handlers_module_pages, "role_of_user", fake_role)
    executor = _executor(monkeypatch)
    handler = AsyncMock(return_value={"success": True, "task_id": 42})
    executor._handlers[action] = handler

    with room_turn(LIVE):
        answer = asyncio.run(executor.execute(action, dict(params), _context(LIVE.asker_id)))

    assert answer == {"success": True, "task_id": 42}
    assert seen_users == [(WS, LIVE.asker_id, False)]
    handler.assert_awaited_once()


@pytest.mark.parametrize("action, params", [
    (CREATE, {"title": "Checkout 500s", "description": "Linked to INC-42"}),
    (UPDATE, {"task_id": 42, "title": "Updated title"}),
])
def test_super_admin_asker_can_create_and_update_tasks_in_a_room(monkeypatch, ids_as_given, action, params):
    executor = _executor(monkeypatch)
    # A title changes in a room only on a ticket the room filed, unassigned in the Inbox: ticket 42 is one.
    executor.db.query.return_value.filter.return_value.first.return_value = MagicMock(
        status="inbox", assigned_agent_id=None, source_type=ROOM_TICKET_SOURCE, source_id=ROOM_ID)
    handler = AsyncMock(return_value={"success": True, "task_id": 42})
    executor._handlers[action] = handler

    with room_turn(LIVE):
        answer = asyncio.run(
            executor.execute(action, dict(params), _context(LIVE.asker_id, system_role="super_admin"))
        )

    assert answer == {"success": True, "task_id": 42}
    handler.assert_awaited_once()


# ── unauthorized callers are blocked in a room ────────────────────────────────

@pytest.mark.parametrize("action, params", [
    (CREATE, {"title": "Checkout 500s", "description": "Linked to INC-42"}),
    (UPDATE, {"task_id": 42, "priority": "high"}),
])
@pytest.mark.parametrize("role", ["viewer", None], ids=["viewer", "non-member"])
def test_unauthorized_workspace_roles_are_denied_even_with_full_autonomy(monkeypatch, action, params, role):
    monkeypatch.setattr(handlers_module_pages, "role_of_user", lambda db, ws, uid, su: role)
    executor = _executor(monkeypatch, full_autonomy=True)
    handler = AsyncMock(return_value={"success": True})
    executor._handlers[action] = handler

    with room_turn(LIVE):
        answer = asyncio.run(executor.execute(action, dict(params), _context(LIVE.asker_id)))

    expected_perm = ROOM_WORKSPACE_PERMISSIONS[action]
    assert answer == {
        "success": False,
        "permission_denied": True,
        "required_permission": expected_perm,
        "error": f"Action '{action}' requires workspace permission '{expected_perm}'.",
    }
    handler.assert_not_called()


def test_room_permission_checks_the_marks_asker_not_spoofed_params_or_context(monkeypatch):
    """The permission check reads ``turn.asker_id`` from the server mark, never a spoofed user id."""
    looked_up = []

    def fake_role(db, workspace_id, user_id, super_admin):
        looked_up.append((user_id, super_admin))
        return "owner" if user_id == 999 else "viewer"

    monkeypatch.setattr(handlers_module_pages, "role_of_user", fake_role)
    executor = _executor(monkeypatch)
    handler = AsyncMock(return_value={"success": True})
    executor._handlers[CREATE] = handler

    spoofed_params = {
        "title": "Spoofed",
        "description": "Trying to escalate",
        "_driving_user_id": 999,
        "_driving_super_admin": True,
    }
    spoofed_ctx = {"conversation_id": ROOM_ID, "driving_user_id": "999"}

    with room_turn(LIVE):
        answer = asyncio.run(executor.execute(CREATE, spoofed_params, spoofed_ctx))

    assert answer["success"] is False and answer["permission_denied"] is True
    assert looked_up == [(LIVE.asker_id, False)]
    handler.assert_not_called()


@pytest.mark.parametrize("action", TASK_WRITE_TOOLS)
def test_missing_asker_or_role_lookup_error_fails_closed_in_a_room(monkeypatch, action):
    executor = _executor(monkeypatch)
    handler = AsyncMock(return_value={"success": True})
    executor._handlers[action] = handler

    with room_turn(NO_ASKER):
        no_asker = asyncio.run(executor.execute(action, {"task_id": 1}, _context(0, system_role="super_admin")))
    assert no_asker["success"] is False and no_asker["permission_denied"] is True

    def broken_role(db, ws, uid, su):
        raise RuntimeError("db unavailable")

    monkeypatch.setattr(handlers_module_pages, "role_of_user", broken_role)
    with room_turn(LIVE):
        errored = asyncio.run(executor.execute(action, {"task_id": 1}, _context(LIVE.asker_id)))
    assert errored["success"] is False and errored["permission_denied"] is True
    handler.assert_not_called()


def test_update_with_status_is_refused_as_not_started_here_before_card_or_handler(monkeypatch):
    """``platform_update_task`` with ``status`` is refused in a room before any gate, approval card, or handler."""
    monkeypatch.setattr(handlers_module_pages, "role_of_user", lambda db, ws, uid, su: "owner")
    ask_spy = MagicMock(side_effect=AssertionError("approval card must not be raised for refused room param"))
    monkeypatch.setattr("modules.tools.discovery.owner_only.platform_ask", ask_spy)

    executor = _executor(monkeypatch)
    handler = AsyncMock(return_value={"success": True})
    executor._handlers[UPDATE] = handler

    with room_turn(LIVE):
        answer = asyncio.run(
            executor.execute(UPDATE, {"task_id": 42, "status": "done"}, _context(LIVE.asker_id))
        )

    assert answer["success"] is False
    assert answer["error"] == NOT_STARTED_HERE
    assert answer["owner_reason"] == NOT_IN_A_ROOM_REASON
    handler.assert_not_called()


@pytest.mark.parametrize("action, params", [
    # PRD-297 Wave 4: platform_create_task with a valid room-member agent now goes through room_ticket_asks
    # (tested in test_prd297_w4_room_tickets.py); UPDATE assign/move/status/send_back stay refused whole.
    (UPDATE, {"task_id": 42, "agent_id": 7}),
    (UPDATE, {"task_id": 42, "agent_name": "Scout"}),
    (UPDATE, {"task_id": 42, "status": "in_progress"}),
    (UPDATE, {"task_id": 42, "status": "assigned"}),
    (UPDATE, {"task_id": 42, "send_back": True, "note": "Redo this"}),
])
def test_room_refuses_task_params_that_start_or_move_agent_work(monkeypatch, action, params):
    """Every create/update parameter that assigns, moves, or rejects a ticket is refused with ``NOT_STARTED_HERE``."""
    monkeypatch.setattr(handlers_module_pages, "role_of_user", lambda db, ws, uid, su: "owner")
    executor = _executor(monkeypatch)
    handler = AsyncMock(return_value={"success": True})
    executor._handlers[action] = handler

    with room_turn(LIVE):
        answer = asyncio.run(executor.execute(action, dict(params), _context(LIVE.asker_id)))

    assert answer["success"] is False
    assert answer["error"] == NOT_STARTED_HERE
    assert answer["owner_reason"] == NOT_IN_A_ROOM_REASON
    handler.assert_not_called()


def test_outside_a_room_room_permission_denial_does_not_apply():
    assert room_permission_denial(None, WS, CREATE, None) is None
    assert room_permission_denial(None, WS, UPDATE, None) is None
    assert platform_executor.room_permission_denial is room_permission_denial


# ── auto_approve held in a room ───────────────────────────────────────────────

def test_auto_approve_on_create_is_held_inside_a_room():
    task = SimpleNamespace(id=7, title="Post", status="review")
    planning_data = {"approval_action": {"type": "publish_blog", "post_id": str(WS)}}
    notify = MagicMock()

    with room_turn(LIVE):
        approved, held_reason = auto_approve_on_create(
            _fake_db(), WS, task, planning_data, {"auto_approve": True}, notify,
        )

    assert approved is None
    assert held_reason == "not applied: a call in a room is no approval"
    assert task.status == "review"
    notify.assert_not_called()


# ── a room changes the content of a ticket it filed, while that waits unassigned in the Inbox ─────────────

WORDING_EDITS = [
    {"title": "Compare three suppliers"},
    {"description": "Compare three suppliers on price"},
    {"note": "The supplier replied"},
    {"review_mode": "human"},
    {"tags": ["incident"]},
]
SAFE_EDITS = [{"priority": "high"}]
NOT_THIS_ROOMS = [
    _ticket("inbox", source="user", room=None),
    _ticket("inbox", source="signal", room="a-source"),
    _ticket("inbox", room=OTHER_ROOM),
]
PAST_THE_INBOX = ("assigned", "in_progress", "review", "blocked", "done", "failed")
AGENT = 7


@pytest.mark.parametrize("edit", WORDING_EDITS)
def test_wording_and_review_change_on_an_unassigned_inbox_ticket(ids_as_given, edit):
    assert _judged(UPDATE, {"task_id": 42, **edit}, _Board(_ticket("inbox"))) is None


@pytest.mark.parametrize("edit", WORDING_EDITS)
def test_wording_and_review_are_refused_on_an_inbox_ticket_with_an_agent(ids_as_given, edit):
    assert _is_the_rooms_refusal(_judged(UPDATE, {"task_id": 42, **edit}, _Board(_ticket("inbox", AGENT))))


@pytest.mark.parametrize("status", PAST_THE_INBOX)
@pytest.mark.parametrize("edit", WORDING_EDITS)
def test_wording_and_review_are_refused_on_a_ticket_past_the_inbox(ids_as_given, edit, status):
    """Refused by its state alone: the ticket has no agent."""
    assert _is_the_rooms_refusal(_judged(UPDATE, {"task_id": 42, **edit}, _Board(_ticket(status))))


@pytest.mark.parametrize("status", ("inbox",) + PAST_THE_INBOX)
@pytest.mark.parametrize("edit", SAFE_EDITS)
def test_a_safe_detail_changes_on_a_ticket_in_any_state(ids_as_given, edit, status):
    assert _judged(UPDATE, {"task_id": 42, **edit}, _Board(_ticket(status, AGENT))) is None


@pytest.mark.parametrize("ticket", NOT_THIS_ROOMS, ids=["a-person-s", "a-source-s", "another-room-s"])
@pytest.mark.parametrize("edit", WORDING_EDITS)
def test_content_changes_only_on_a_ticket_this_room_filed(ids_as_given, edit, ticket):
    """Each is unassigned in the Inbox: it is refused for whose it is."""
    assert _is_the_rooms_refusal(_judged(UPDATE, {"task_id": 42, **edit}, _Board(ticket)))


@pytest.mark.parametrize("ticket", NOT_THIS_ROOMS, ids=["a-person-s", "a-source-s", "another-room-s"])
def test_priority_changes_on_a_ticket_this_room_did_not_file(ids_as_given, ticket):
    assert _judged(UPDATE, {"task_id": 42, "priority": "high"}, _Board(ticket)) is None


@pytest.mark.parametrize("said", ["", "  ", False])
def test_a_description_of_any_value_is_refused_on_a_ticket_in_review(monkeypatch, ids_as_given, said):
    board = _Board(_ticket("review", AGENT))
    executor = _executor(monkeypatch)
    executor.db = board
    handler = AsyncMock(return_value={"success": True})
    executor._handlers[UPDATE] = handler

    with room_turn(LIVE):
        answer = asyncio.run(executor.execute(UPDATE, {"task_id": 42, "description": said}, _context(LIVE.asker_id)))

    assert _is_the_rooms_refusal(answer)
    handler.assert_not_called()
    assert board.rows[0].description == "Original brief"


@pytest.mark.parametrize("action, params", [
    (CREATE, {"title": "Run this", "description": "Now", "agent_id": ""}),
    (CREATE, {"title": "Run this", "description": "Now", "agent_id": 0}),
    (CREATE, {"title": "Run this", "description": "Now", "agent_id": False}),
    (CREATE, {"title": "Run this", "description": "Now", "assigned_agent_name": ""}),
    (CREATE, {"title": "Run this", "description": "Now", "assigned_agent_name": "  "}),
    (UPDATE, {"task_id": 42, "agent_id": ""}),
    (UPDATE, {"task_id": 42, "agent_id": 0}),
    (UPDATE, {"task_id": 42, "agent_name": "  "}),
    (UPDATE, {"task_id": 42, "status": ""}),
    (UPDATE, {"task_id": 42, "status": "  "}),
    (UPDATE, {"task_id": 42, "send_back": False}),
])
def test_an_assign_or_move_parameter_of_any_value_is_refused(ids_as_given, action, params):
    """Refused for the parameter alone: ticket 42 is this room's, unassigned in the Inbox."""
    assert _is_the_rooms_refusal(_judged(action, params, _Board(_ticket("inbox"))))


@pytest.mark.parametrize("edit", WORDING_EDITS)
@pytest.mark.parametrize("board", [
    _Board(),
    _Board(_ticket("inbox", workspace_id=UUID("00000000-0000-4000-8000-000000009999"))),
], ids=["no-such-ticket", "another-workspace"])
def test_wording_is_refused_for_a_ticket_this_workspace_does_not_hold(ids_as_given, board, edit):
    assert _is_the_rooms_refusal(_judged(UPDATE, {"task_id": 42, **edit}, board))


def test_wording_is_refused_when_the_ticket_cannot_be_read_and_the_failure_is_logged(ids_as_given, caplog):
    board = _Board(error=RuntimeError("db unavailable"))

    with caplog.at_level(logging.ERROR, logger="modules.tools.discovery.room_ticket_rule"):
        answer = _judged(UPDATE, {"task_id": 42, "description": "A new brief"}, board)

    assert _is_the_rooms_refusal(answer)
    logged = [r for r in caplog.records if r.name == "modules.tools.discovery.room_ticket_rule"]
    assert logged and logged[0].levelno == logging.ERROR and logged[0].exc_info is not None


# ── a room files a plain ticket ───────────────────────────────────────────────

PLAIN = {"title": "Checkout 500s", "description": "Linked to INC-42"}


def test_a_plain_ticket_is_filed_in_a_room(ids_as_given):
    assert _judged(CREATE, {**PLAIN, "priority": "high", "status": "inbox", "tags": ["incident", "payments"],
                            "review_mode": "human"}, _Board()) is None


@pytest.mark.parametrize("extra", [
    {"approval_action": {"type": "create_blog", "topic": "x"}},
    {"approval_action": {}},
    {"planning_data": {"approval_action": {"type": "create_blog", "topic": "x"}}},
    {"planning_data": {"kind": "approval"}},
    {"planning_data": {}},
    {"status": "review"},
    {"status": "assigned"},
    {"status": "done"},
    {"status": ""},
])
def test_a_room_files_nothing_that_waits_for_an_approval_or_starts_past_the_inbox(ids_as_given, extra):
    assert _is_the_rooms_refusal(_judged(CREATE, {**PLAIN, **extra}, _Board()))


@pytest.mark.parametrize("status", ("inbox",) + PAST_THE_INBOX)
def test_a_ticket_is_filed_under_one_this_room_filed_whatever_its_state(ids_as_given, status):
    assert _judged(CREATE, {**PLAIN, "parent_task_id": 42}, _Board(_ticket(status, AGENT))) is None


@pytest.mark.parametrize("board", [
    _Board(),
    _Board(_ticket("inbox", workspace_id=UUID("00000000-0000-4000-8000-000000009999"))),
    *(_Board(ticket) for ticket in NOT_THIS_ROOMS),
], ids=["no-such-ticket", "another-workspace", "a-person-s", "a-source-s", "another-room-s"])
def test_a_ticket_is_not_filed_under_one_this_room_did_not_file(ids_as_given, board):
    assert _is_the_rooms_refusal(_judged(CREATE, {**PLAIN, "parent_task_id": 42}, board))


def test_a_parent_that_cannot_be_read_is_refused_and_the_failure_is_logged(ids_as_given, caplog):
    with caplog.at_level(logging.ERROR, logger="modules.tools.discovery.room_ticket_rule"):
        answer = _judged(CREATE, {**PLAIN, "parent_task_id": 42}, _Board(error=RuntimeError("db unavailable")))
    assert _is_the_rooms_refusal(answer)
    assert [r for r in caplog.records if r.name == "modules.tools.discovery.room_ticket_rule" and r.exc_info]


# ── a room's tags are plain words ─────────────────────────────────────────────

MARKED_TAGS = [
    ["escalation"], ["Escalation "], ["incident", "blocked:17"], ["watch:3"], ["stalled:9"], ["harness"],
    ["module:acme.orders"], ["module-install"], ["a:b"],
]


@pytest.mark.parametrize("tags", MARKED_TAGS)
def test_a_tag_the_platform_reads_as_its_own_is_refused_on_a_new_ticket_and_on_an_edit(ids_as_given, tags):
    assert _is_the_rooms_refusal(_judged(CREATE, {**PLAIN, "tags": tags}, _Board()))
    assert _is_the_rooms_refusal(_judged(UPDATE, {"task_id": 42, "tags": tags}, _Board(_ticket("inbox"))))


def test_plain_tags_are_set_on_a_ticket_this_room_filed(ids_as_given):
    assert _judged(UPDATE, {"task_id": 42, "tags": ["incident", "payments"]}, _Board(_ticket("inbox"))) is None


# ── the ticket is read again before a room's edit writes anything ─────────────

NO_LONGER_WAITING = [
    _ticket("inbox", AGENT),
    *(_ticket(status) for status in PAST_THE_INBOX),
    *NOT_THIS_ROOMS,
]


def _edited(params, board, turn=LIVE):
    """``read_again_as_a_room_writes`` around a handler that only notes its call, on ``board``: the answer and
    the handler. ``turn=None`` is a call outside a room."""
    handler = AsyncMock(return_value={"success": True})
    wrapped = read_again_as_a_room_writes(handler)
    with room_turn(turn) if turn is not None else nullcontext():
        return asyncio.run(wrapped(board, WS, dict(params))), handler


@pytest.mark.parametrize("edit", WORDING_EDITS)
def test_a_content_edit_runs_on_a_ticket_that_still_waits_and_its_row_is_locked(edit):
    board, params = _Board(_ticket("inbox")), {"task_id": 42, **edit}

    answer, handler = _edited(params, board)

    assert answer == {"success": True}
    handler.assert_awaited_once_with(board, WS, params)
    assert board.locks == [True]  # read again, and locked until the edit commits


@pytest.mark.parametrize("ticket", NO_LONGER_WAITING)
@pytest.mark.parametrize("edit", WORDING_EDITS)
def test_a_content_edit_reaches_no_writer_on_a_ticket_that_no_longer_waits(edit, ticket):
    answer, handler = _edited({"task_id": 42, **edit}, _Board(ticket))

    assert _is_the_rooms_refusal(answer)
    handler.assert_not_called()


@pytest.mark.parametrize("board", [
    _Board(),
    _Board(_ticket("inbox", workspace_id=UUID("00000000-0000-4000-8000-000000009999"))),
], ids=["no-such-ticket", "another-workspace"])
def test_a_content_edit_reaches_no_writer_for_a_ticket_this_workspace_does_not_hold(board):
    answer, handler = _edited({"task_id": 42, "description": "A new brief"}, board)

    assert _is_the_rooms_refusal(answer)
    handler.assert_not_called()


@pytest.mark.parametrize("named", [{}, {"task_id": None}, {"task_id": ""}, {"task_id": "soon"}, {"task_id": True}])
def test_a_content_edit_that_names_no_ticket_reaches_no_writer(named):
    board = _Board(_ticket("inbox", task_id=1))

    answer, handler = _edited({**named, "description": "A new brief"}, board)

    assert _is_the_rooms_refusal(answer)
    handler.assert_not_called()
    assert board.locks == []  # nothing was read for it


def test_a_content_edit_is_refused_when_the_ticket_cannot_be_read_again_and_the_failure_is_logged(caplog):
    with caplog.at_level(logging.ERROR, logger="modules.tools.discovery.room_ticket_rule"):
        answer, handler = _edited({"task_id": 42, "note": "The supplier replied"},
                                  _Board(error=RuntimeError("db unavailable")))

    assert _is_the_rooms_refusal(answer)
    handler.assert_not_called()
    assert [r for r in caplog.records if r.name == "modules.tools.discovery.room_ticket_rule" and r.exc_info]


def test_an_edit_with_no_content_and_an_edit_outside_a_room_are_not_read_again():
    board = _Board(_ticket("review", AGENT, source="user", room=None))

    in_the_room, safe = _edited({"task_id": 42, "priority": "high"}, board)
    outside, worded = _edited({"task_id": 42, "description": "A new brief"}, board, turn=None)

    assert in_the_room == outside == {"success": True}
    safe.assert_awaited_once()
    worded.assert_awaited_once()
    assert board.locks == []


@pytest.mark.parametrize("ticket", NO_LONGER_WAITING)
@pytest.mark.parametrize("edit", WORDING_EDITS)
def test_the_edit_tool_writes_no_part_of_an_edit_to_a_ticket_that_no_longer_waits(monkeypatch, edit, ticket):
    """The tool itself, with each of its wrappers, in a call a person drives: a note is theirs to write there
    and a new description is a brief, and neither is written."""
    monkeypatch.setattr("services.ticket_refs._resolve_refs", lambda db, workspace_id, params: (dict(params), None))
    note_written = MagicMock()
    monkeypatch.setattr("modules.tools.discovery.ticket_edits._write_note", note_written)
    board, before = _Board(ticket), dict(vars(ticket))

    with room_turn(LIVE):
        answer = asyncio.run(update_board_task(board, WS, {"task_id": 42, "_user_id": LIVE.asker_id, **edit}))

    assert _is_the_rooms_refusal(answer)
    note_written.assert_not_called()
    assert vars(ticket) == before and board.commits == 0


# ── a ticket filed in a room says so ──────────────────────────────────────────

def _filed(params):
    return new_chat_ticket(WS, params, title="Checkout 500s", description="Linked to INC-42", assigned_agent_id=None,
                           initial_status="inbox", planning_data=None, review_mode="auto", sla_deadline=None)


def test_a_ticket_filed_in_a_room_has_the_room_as_its_source():
    with room_turn(LIVE):
        task = _filed({"source_type": "user", "source_id": "elsewhere"})  # the source is the room's mark alone
    assert (task.source_type, task.source_id) == (ROOM_TICKET_SOURCE, ROOM_ID)


def test_a_ticket_filed_outside_a_room_keeps_the_default_source():
    task = _filed({})
    assert task.source_type is None and task.source_id is None  # the columns' defaults apply on insert


def test_a_room_ticket_whose_run_is_lost_is_swept_like_any_other_ticket():
    assert f"'{ROOM_TICKET_SOURCE}'" in ORPHANED_BOARD_SQL


# ── a room turn files a bounded number of tickets ─────────────────────────────

def test_a_room_turn_files_at_most_the_limit_and_a_new_turn_counts_again(monkeypatch):
    monkeypatch.setattr(config, "ROOM_TICKETS_PER_TURN", 5)
    filing = AsyncMock(return_value={"success": True})
    handler = filed_within_the_turns_limit(filing)
    this_turn, next_turn = f"t-{uuid4().hex}", f"t-{uuid4().hex}"

    with room_turn(LIVE):
        answers = [asyncio.run(handler(None, WS, {"title": "x", "_turn_id": this_turn})) for _ in range(6)]
        fresh = asyncio.run(handler(None, WS, {"title": "x", "_turn_id": next_turn}))

    assert answers[:5] == [{"success": True}] * 5
    assert answers[5]["success"] is False
    assert answers[5]["error"] == ROOM_TICKET_LIMIT.format(limit=5) and "5 tickets" in answers[5]["error"]
    assert fresh == {"success": True}
    assert filing.await_count == 6


def test_a_room_call_with_no_turn_id_is_counted_by_its_room_and_asker(monkeypatch):
    monkeypatch.setattr(config, "ROOM_TICKETS_PER_TURN", 5)
    filing = AsyncMock(return_value={"success": True})
    handler = filed_within_the_turns_limit(filing)
    mark = RoomTurn(room_id=str(uuid4()), workspace_id=str(WS), asker_id=11, agent_id=42)

    with room_turn(mark):
        answers = [asyncio.run(handler(None, WS, {"title": "x"})) for _ in range(6)]

    assert [a["success"] for a in answers] == [True] * 5 + [False]
    assert filing.await_count == 5


def test_outside_a_room_filing_is_not_counted(monkeypatch):
    monkeypatch.setattr(config, "ROOM_TICKETS_PER_TURN", 1)
    filing = AsyncMock(return_value={"success": True})
    handler = filed_within_the_turns_limit(filing)
    turn = f"t-{uuid4().hex}"

    answers = [asyncio.run(handler(None, WS, {"title": "x", "_turn_id": turn})) for _ in range(3)]

    assert answers == [{"success": True}] * 3
