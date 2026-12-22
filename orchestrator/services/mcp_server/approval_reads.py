"""PRD-299 US-202: the two approval reads a server key holding ``approvals:read`` is given.

``list_approvals`` and ``get_approval`` are the route's own tools (``route_tools``), not platform actions.
They read the workspace's tool-call approvals (``approval_grants`` rows of subject ``tool_call`` and kind
``approval``): the cards a confirmation, or a wait for a person, raised. They also read the questions this
key itself asked a person (``platform_ask_human``), so the key can read the answer; anyone else's question
is not here (it holds a person's or an agent's words), and neither is a Mission's plan, which is approved
on the Mission and not through this table.

What a key reads of an approval (``key_view``):

- always its id, the action's name and permission level, its status, the kind of its asker (``api_key``,
  ``agent`` or ``person``: a kind only, never who; never who decided), whether this key asked it
  (``yours``), and when it was asked, decided and expires;
- the words of what was asked (its subject line and parameters) and the outcome (whether it ran, the
  failure's plain words or what it made) only for an approval this key asked. Another caller's card can
  name a record the key may not read (a person's own document, a memory a team limits), so no scope of
  the key's opens its words;
- an approval raised in a room only as the room shows it to anyone but its asker (``SHOWN_TO_OTHERS``):
  never the room's words, its asker or its outcome.
- a question this key asked: its own words and the choices it gave and, once a person answered, the
  answer's words and when; never who answered. It reads ``pending`` while open, ``approved`` once
  answered and ``denied`` when dismissed.

Both are reads: each runs on a session of its own, closed off the loop, under the read-only mark
(``core.read_only_call``), and no tool of the route grants, denies, answers or revokes anything (D3).
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from core.auth.scopes import APPROVALS_READ
from services.mcp_server.approval_views import PENDING, STATUSES
from services.mcp_server.route_tools import RouteTool

LIST_APPROVALS = "list_approvals"
GET_APPROVAL = "get_approval"
DEFAULT_LIMIT, MAX_LIMIT = 20, 50
LIST_ARGUMENTS = frozenset({"status", "limit", "mine"})
BAD_STATUS = f"status must be one of: {', '.join(STATUSES)}."
BAD_LIMIT = f"limit must be a whole number from 1 to {MAX_LIMIT}."
BAD_MINE = "mine must be true or false."
BAD_LIST_ARGUMENT = "list_approvals takes only status, limit and mine."
BAD_ID = "approval_id must be an approval's id, a whole number."
NOT_FOUND = "There is no approval with that id in this key's workspace."

LIST_DESCRIPTION = (
    "List this workspace's approvals: the actions waiting for, or decided by, a person in Studio, and the "
    "questions this key asked a person (answered reads as approved). Newest first. status: pending (the "
    "default), approved, denied, expired, revoked or all; limit: 1 to 50 (20); mine: only what this key "
    "asked. Reading is all this does: a person decides each one."
)
GET_DESCRIPTION = (
    "Read one approval by its approval_id: its state and, for one this key asked, its outcome once a person "
    "has approved it. A question this key asked reads the same way, with the person's answer once given. "
    "Reading is all this does: a person decides it in Studio."
)


def _refused(error: str, tool: str) -> Dict[str, Any]:
    return {"success": False, "error": error, "tool": tool}


async def list_approvals(arguments: Dict[str, Any], caller: Any) -> Dict[str, Any]:
    """list_approvals: the workspace's approvals as the key may read them, newest first."""
    asked = _list_arguments(arguments)
    if isinstance(asked, str):
        return _refused(asked, LIST_APPROVALS)
    rows = await _read(lambda db: _listed(db, caller, *asked))
    return {"success": True, "result": {"approvals": rows, "count": len(rows), "status": asked[0]}}


async def get_approval(arguments: Dict[str, Any], caller: Any) -> Dict[str, Any]:
    """get_approval: one approval of the key's workspace, as the key may read it."""
    approval_id = _an_id((arguments or {}).get("approval_id"))
    if approval_id is None:
        return _refused(BAD_ID, GET_APPROVAL)
    row = await _read(lambda db: _one(db, caller, approval_id))
    return _refused(NOT_FOUND, GET_APPROVAL) if row is None else {"success": True, "result": {"approval": row}}


def _list_arguments(arguments: Optional[Dict[str, Any]]) -> Any:
    """``(status, limit, mine)`` from the call's arguments, or the sentence that refuses them."""
    given = dict(arguments or {})
    if set(given) - LIST_ARGUMENTS:
        return BAD_LIST_ARGUMENT
    status, limit, mine = given.get("status", PENDING), given.get("limit", DEFAULT_LIMIT), given.get("mine", False)
    if status not in STATUSES:
        return BAD_STATUS
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= MAX_LIMIT:
        return BAD_LIMIT
    if not isinstance(mine, bool):
        return BAD_MINE
    return status, limit, mine


def _an_id(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    text = str(value or "").strip()
    return int(text) if text.isdigit() and int(text) > 0 else None


async def _read(read: Callable[[Any], Any]) -> Any:
    """``read(db)`` on a session of its own, in a thread, under the read-only mark; the session is closed
    off the loop, shielded so a cancelled request still gives its connection back."""
    from core.database.database import SessionLocal
    from core.read_only_call import reading_only

    db = SessionLocal()
    try:
        with reading_only():
            return await asyncio.to_thread(read, db)
    finally:
        await asyncio.shield(asyncio.to_thread(db.close))


def _approvals(db: Any, caller: Any) -> Any:
    """The workspace's tool-call approvals and the questions ``caller`` itself asked a person, as a query."""
    from sqlalchemy import and_, or_

    from core.models.approval_grants import KIND_APPROVAL, KIND_QUESTION, SUBJECT_TOOL_CALL, ApprovalGrant as G
    from modules.tools.execution.key_asks import ASKED_BY

    a_card = and_(G.subject_type == SUBJECT_TOOL_CALL, G.kind == KIND_APPROVAL)
    its_own_question = and_(G.kind == KIND_QUESTION, G.details[ASKED_BY]["key"].astext == caller.principal)
    return db.query(G).filter(G.workspace_id == caller.workspace_id, or_(a_card, its_own_question))


def _listed(db: Any, caller: Any, status: str, limit: int, mine: bool) -> List[Dict[str, Any]]:
    from core.models.approval_grants import ApprovalGrant
    from modules.tools.execution.key_asks import ASKED_BY
    from services.mcp_server.approval_views import fit_list_budget, with_status

    query = with_status(_approvals(db, caller), status, datetime.now(timezone.utc))
    if mine:
        query = query.filter(ApprovalGrant.details[ASKED_BY]["key"].astext == caller.principal)
    grants = query.order_by(ApprovalGrant.requested_at.desc(), ApprovalGrant.id.desc()).limit(limit).all()
    return fit_list_budget(_as_the_key_reads_them(db, caller, grants))


def _one(db: Any, caller: Any, approval_id: int) -> Optional[Dict[str, Any]]:
    from core.models.approval_grants import ApprovalGrant

    grant = _approvals(db, caller).filter(ApprovalGrant.id == approval_id).first()
    return None if grant is None else _as_the_key_reads_them(db, caller, [grant])[0]


def _as_the_key_reads_them(db: Any, caller: Any, grants: List[Any]) -> List[Dict[str, Any]]:
    """Each grant in the key's view; the rooms the cards were raised in read in one query."""
    from services.mcp_server.approval_views import key_view
    from services.rooms.approvals import rooms_of

    rooms = rooms_of(db, grants)
    now = datetime.now(timezone.utc)
    return [key_view(grant, caller, in_a_room=grant.id in rooms, now=now) for grant in grants]


APPROVAL_TOOLS = (
    RouteTool(name=LIST_APPROVALS, scope=APPROVALS_READ, description=LIST_DESCRIPTION, run=list_approvals,
              properties={
                  "status": {"type": "string", "enum": list(STATUSES),
                             "description": "Which approvals: pending (the default) or another state, or all."},
                  "limit": {"type": "integer", "minimum": 1, "maximum": MAX_LIMIT,
                            "description": f"How many, newest first ({DEFAULT_LIMIT} when left out)."},
                  "mine": {"type": "boolean", "description": "Only the approvals this key asked for."},
              }),
    RouteTool(name=GET_APPROVAL, scope=APPROVALS_READ, description=GET_DESCRIPTION, run=get_approval,
              properties={"approval_id": {"type": "integer", "minimum": 1,
                                          "description": "The approval's id, as a waiting answer names it."}},
              required=("approval_id",)),
)

__all__ = ["APPROVAL_TOOLS", "GET_APPROVAL", "LIST_APPROVALS", "NOT_FOUND", "get_approval", "list_approvals"]
