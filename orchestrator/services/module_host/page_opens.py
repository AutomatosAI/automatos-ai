"""PRD-290 §5.6 (US-203) — what a described page's room and ticket buttons open, for one viewer and one record.

A ``Button``'s ``action`` may be the A2UI event ``open_room`` or ``open_ticket`` with ``{"field": f}`` in its context
(``services.a2ui_pages.actions``; in ``automatos-page/v1`` it was ``"open": {"room": {"field": f}}``): it opens the
room, or the board ticket, whose id the field ``f`` of the record the page shows holds. The page names a field, never an address, and the browser is not trusted to decide who sees the
button: ``page_opens`` answers, for the record the address names, each such button the viewer may open, with the
id it opens, and leaves out every other one.

1. **The page**, as this viewer sees it (``module_pages.read_page``: 404 when they may not use the module or it has no
   such page; its document is A2UI). Only its Button components whose event is ``open_room`` or ``open_ticket`` are
   read.
2. **The record**, of a type the page's Record or RecordForm shows, read as the records routes read it for this
   viewer (``records.reach``: the type's read key; a sensitive field only for those who may see it). A record they
   may not read, or none, opens nothing.
3. **The viewer may open it.** A room: rooms are on, and the viewer is a person with an active membership of that
   room of their workspace, still active in it (``rooms.access.room_open_to``, the room routes' own rule). A ticket:
   the viewer holds ``missions:read`` in their workspace, and the ticket is that workspace's.

Nothing here writes.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from sqlalchemy.orm import Session

from config import config
from core.auth.principal import resolve_user_pk
from core.auth.workspace_permission import workspace_permission_granted
from core.models.core import BoardTask
from services.a2ui_pages.actions import FIELD_KEY, OPEN_ROOM, OPEN_TICKET
from services.a2ui_pages.catalogue import COMPONENT_KEY, ID_KEY
from services.a2ui_pages.document import components_of
from services.module_host.module_pages import PageCaller, read_page
from services.module_host.page_meaning import RECORD_VIEWS, button_event
from services.module_host.records import reach
from services.module_host.records.access import Caller
from services.module_host.visible import caller_role

logger = logging.getLogger(__name__)

BUTTON = "Button"
# The event a room or ticket Button sends, and the word that names what it opens in the answer.
OPENED_KIND = {OPEN_ROOM: "room", OPEN_TICKET: "ticket"}
TYPE_KEY = "type"
DATA_KEY = "data"
READ_TICKETS = "missions:read"
TICKET_ID_MAX = 2**31 - 1  # board_tasks.id: an integer column


def page_opens(db: Session, ctx: Any, module_id: str, page_id: str, record_id: str) -> Dict[str, Dict[str, Any]]:
    """For the record ``record_id``: each of the page's room and ticket buttons this viewer may open, by the
    button's id, as ``{"room": <room id>}`` or ``{"ticket": <ticket id>}`` (module docstring). ``PageProblem`` (404)
    when the viewer may not use the module or it has no such page."""
    role = caller_role(db, ctx)
    caller = PageCaller(workspace_id=ctx.workspace_id, user_id=resolve_user_pk(db, ctx), role=role)
    components = components_of(read_page(db, caller, module_id, page_id)["document"])
    targets = _targets(components)
    if not targets:
        return {}
    data = _record_data(db, ctx.workspace_id, Caller(role=role), module_id, _record_types(components), record_id)
    if data is None:
        return {}
    opens: Dict[str, Dict[str, Any]] = {}
    for button_id, (kind, field_name) in targets.items():
        opened = _opened(db, ctx, kind, data.get(field_name))
        if opened is not None:
            opens[button_id] = {kind: opened}
    return opens


def _targets(components: Sequence[Mapping[str, Any]]) -> Dict[str, Tuple[str, Any]]:
    """Each room or ticket Button of the page, by its id: what it opens ("room" or "ticket") and the field it reads."""
    targets: Dict[str, Tuple[str, Any]] = {}
    for item in components:
        name, context = button_event(item) if item.get(COMPONENT_KEY) == BUTTON else (None, {})
        if name in OPENED_KIND:
            targets[item[ID_KEY]] = (OPENED_KIND[name], context.get(FIELD_KEY))
    return targets


def _record_types(components: Sequence[Mapping[str, Any]]) -> Tuple[str, ...]:
    """The types the page's Record and RecordForm show, each once, in order."""
    return tuple(dict.fromkeys(item[TYPE_KEY] for item in components if item.get(COMPONENT_KEY) in RECORD_VIEWS))


def _record_data(db: Session, workspace_id: Any, caller: Caller, module_id: str, type_names: Sequence[str],
                 record_id: str) -> Optional[Mapping[str, Any]]:
    """The record's fields as this viewer may see them, from the first of ``type_names`` that holds it and they may
    read; None when none does."""
    for name in type_names:
        try:
            target, record_type = reach.readable(db, workspace_id, caller, module_id, name)
            record = reach.record_of(db, target, record_type, record_id)
        except reach.RecordsProblem:
            continue
        return reach.shown_record(target, record_type, record).get(DATA_KEY) or {}
    return None


def _opened(db: Session, ctx: Any, kind: str, value: Any) -> Any:
    """The id the button opens, when this viewer may open it; None otherwise."""
    if kind == OPENED_KIND[OPEN_ROOM]:
        return _room_opened(db, ctx, value)
    return _ticket_opened(db, ctx, value)


def _room_opened(db: Session, ctx: Any, value: Any) -> Optional[str]:
    from services.rooms.access import room_open_to

    if not config.ROOMS_ENABLED or not isinstance(value, str):
        return None
    opened = room_open_to(db, ctx, value.strip())
    return str(opened.room.id) if opened is not None else None


def _ticket_opened(db: Session, ctx: Any, value: Any) -> Optional[int]:
    ticket_id = _ticket_id(value)
    if ticket_id is None or not workspace_permission_granted(db, ctx, READ_TICKETS):
        return None
    found = (db.query(BoardTask.id)
             .filter(BoardTask.id == ticket_id, BoardTask.workspace_id == ctx.workspace_id).first())
    return ticket_id if found is not None else None


def _ticket_id(value: Any) -> Optional[int]:
    """A ticket's id from a number or a text field: a positive integer an ``integer`` column holds; else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, str) and value.strip().isascii() and value.strip().isdigit():
        value = int(value.strip())
    if isinstance(value, int) and 0 < value <= TICKET_ID_MAX:
        return value
    return None


__all__ = ["page_opens"]
