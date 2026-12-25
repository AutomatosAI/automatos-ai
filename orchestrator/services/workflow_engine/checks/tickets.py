"""Read, file and move a ticket of this workspace's board. None of them changes anything outside it, so no approval is needed.

A ticket is moved the way Auto moves one, with every refusal the board has. Filing twice for the same step files one ticket."""
from __future__ import annotations

import asyncio
from typing import Optional

from sqlalchemy.orm import Session

from core.database.database import get_db_session
from core.models.core import BoardTask
from services.ticket_numbers import TicketId, resolve_ticket_ref, ticket_number
from services.workflow_engine.checks.base import Answer, Call, Check, CheckFailed
from services.workflow_engine.format.spec import CheckSpec
from services.workflow_engine.marks import FILED_BY

STATUSES = ("inbox", "assigned", "in_progress", "review", "blocked", "done", "failed", "cancelled", "closed")
# Not "assigned" or "in_progress": either would start an agent's work, which only an agent step may do.
MOVES_TO = ("inbox", "review", "done", "closed")
TITLE_CHARS = 500


async def read(call: Call) -> Answer:
    return await asyncio.to_thread(_read, call)


def _read(call: Call) -> Answer:
    with get_db_session() as db:
        ticket = _ticket(db, call)
        return {"title": ticket.title, "status": ticket.status}


async def file(call: Call) -> Answer:
    return await asyncio.to_thread(_file, call)


def _file(call: Call) -> Answer:
    key = f"{call.run_id}:{call.step}"
    with get_db_session() as db:
        ticket = db.query(BoardTask).filter(BoardTask.workspace_id == call.workspace_id, BoardTask.source_type == FILED_BY,
                                            BoardTask.source_id == key).first()
        if ticket is None:
            ticket = BoardTask(workspace_id=call.workspace_id, title=call.inputs["title"][:TITLE_CHARS], description=call.inputs["about"],
                               status="inbox", source_type=FILED_BY, source_id=key, created_by_type="system", review_mode="human")
            db.add(ticket)
            db.flush()
        return {"ticket": ticket_number(db, ticket)}


async def move(call: Call) -> Answer:
    """Runs on the event loop, as Auto's own tool does: moving a ticket can start work that belongs to the loop."""
    from modules.tools.discovery.handlers_board_tasks import update_board_task_status

    to = call.inputs["to"]
    with get_db_session() as db:
        ticket = _ticket(db, call)
        if ticket.status != to:
            said = await update_board_task_status(db, call.workspace_id, {"task_id": TicketId(ticket.id), "status": to})
            if not said.get("success"):
                raise CheckFailed(str(said.get("error") or "The board refused the move"))
        return {"status": to}


def _ticket(db: Session, call: Call) -> BoardTask:
    said = call.inputs["ticket"].strip()
    found: Optional[int] = resolve_ticket_ref(db, call.workspace_id, said if said.startswith("#") else f"#{said}")
    if found is None:
        raise CheckFailed(f"There is no ticket {said} on the board")
    return db.get(BoardTask, found)


READ = Check(spec=CheckSpec(takes={"ticket": "text"}, gives={"title": "text", "status": {"one_of": list(STATUSES)}}),
             title="Read a ticket", says="Read ticket {ticket}", do=read, looks=True)
FILE = Check(spec=CheckSpec(takes={"title": "text", "about": "text"}, gives={"ticket": "text"}),
             title="File a ticket", says="File a ticket: {title}", do=file)
MOVE = Check(spec=CheckSpec(takes={"ticket": "text", "to": {"one_of": list(MOVES_TO)}}, gives={"status": {"one_of": list(MOVES_TO)}}),
             title="Move a ticket", says="Move ticket {ticket} to {to}", do=move)
