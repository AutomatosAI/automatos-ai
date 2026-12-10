"""``platform_get_module_record``: read one record, and wait for a field to leave a value (PRD-290 §5.3, US-104).

The read is ``GET /records/{type}/{record_id}`` as the person who asked (``reach.readable``, ``reach.record_of``,
``reach.shown_one``), while the module is on in the workspace. With ``wait_seconds`` and ``field`` it reads the
record again every ``POLL_SECONDS`` until that field leaves ``while_value`` (by default the value it held on the
first read), or until the wait, cut to ``config.MODULE_RECORD_WAIT_MAX_SECONDS``, runs out; the answer says which
happened, in a sentence.

**The wait holds no database transaction.** Each read opens a session of its own on the turn's database, reads, and
closes it (``_own_session``); before the first pause the turn's own session ends the transaction it holds
(``_release``), so no snapshot or row lock is kept while it waits. The pauses are ``asyncio.sleep``: the event loop
runs other work meanwhile, and each read runs in the threadpool. Every read applies the access again, so a module
switched off, a role changed or a record deleted mid-wait ends the wait with the route's sentence.

A field the asker may not see (a sensitive one withheld from them, or every field of a type they may change and not
read) cannot be waited on: the wait would tell them when its value changes.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional
from uuid import UUID

from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from config import config
from modules.tools.discovery.handlers_module_records import (
    NEEDS_ADDRESS, NEEDS_RECORD_ID, NOT_READ, address_of, answered, as_data, asker_or_problem, coerce_whole_number,
    refusal, require_on, text_param,
)
from services.module_host.records import reach
from services.module_host.records.reach import RecordsProblem

POLL_SECONDS = 2.0
UNPROCESSABLE = 422
BAD_WAIT = "wait_seconds must be a whole number of seconds, 0 or more."
NEEDS_FIELD = "To wait, name the field to watch in field."
UNKNOWN_FIELD = "The {type} type has no field named {field}."
UNSEEN_FIELD = "You can't wait on {field}: it is withheld from you, so its changes are not shown either."
CHANGED = "{field} changed after {seconds} seconds: it no longer holds {value}."
NOT_HELD = "{field} does not hold {value}, so there was nothing to wait for."
TIMED_OUT = "The wait ran out after {seconds} seconds and {field} still holds {value}. Nothing changed it yet."


@dataclass(frozen=True)
class Wait:
    """What a call waits for: the field, the value it waits to leave (None: the first read's), and for how long."""

    field: str
    while_value: Any
    seconds: int


def text_of(value: Any) -> str:
    """A field's value as one comparable text: JSON for a boolean, a number or none, the text itself otherwise."""
    return value if isinstance(value, str) else json.dumps(value)


def _wait_of(params: Mapping[str, Any]) -> Optional[Wait]:
    """The wait the call asks for, cut to the install's most, or None for a single read; ``RecordsProblem`` for a
    wait that cannot be read."""
    raw = params.get("wait_seconds")
    if raw is None:
        return None
    seconds = coerce_whole_number(raw)
    if seconds is None or seconds < 0:
        raise RecordsProblem(UNPROCESSABLE, BAD_WAIT)
    if seconds == 0:
        return None
    field = text_param(params, "field")
    if field is None:
        raise RecordsProblem(UNPROCESSABLE, NEEDS_FIELD)
    return Wait(field=field, while_value=params.get("while_value"),
                seconds=min(seconds, max(int(config.MODULE_RECORD_WAIT_MAX_SECONDS), 0)))


def _own_session(bind: Any) -> Session:
    """A session of its own on the turn's database, for one read."""
    return Session(bind=bind)


async def _pause(seconds: float) -> None:
    """Wait ``seconds`` without holding the event loop."""
    await asyncio.sleep(seconds)


def _release(db: Session) -> None:
    """End the transaction the turn's session holds, so nothing is held while the call waits."""
    if db.in_transaction():
        db.commit()


def _seen_field(target: Any, record_type: Any, shown: Mapping[str, Any], field: str) -> None:
    """``RecordsProblem`` unless ``field`` is the type's and shown to this caller."""
    if record_type.field(field) is None:
        raise RecordsProblem(UNPROCESSABLE, UNKNOWN_FIELD.format(type=record_type.label, field=field))
    if field in (shown.get("withheld") or ()):
        raise RecordsProblem(UNPROCESSABLE, UNSEEN_FIELD.format(field=field))


def _read_once(bind: Any, workspace_id: Any, params: Mapping[str, Any], address: tuple,
               wait: Optional[Wait]) -> Dict[str, Any]:
    """One read, on a session of its own, closed before it returns: the record as the asker may see it."""
    session = _own_session(bind)
    try:
        caller = asker_or_problem(session, workspace_id, params)
        target, record_type = reach.readable(session, workspace_id, caller, address[0], address[1])
        require_on(target)
        record = reach.record_of(session, target, record_type, params.get("record_id"))
        raw_user = params.get("_driving_user_id")
        viewer = int(raw_user) if isinstance(raw_user, int) and not isinstance(raw_user, bool) else None
        shown = reach.shown_one(session, target, record_type, record, viewer_user_id=viewer)
        if wait is not None:
            _seen_field(target, record_type, shown, wait.field)
        return shown
    finally:
        session.close()


def _answer(shown: Dict[str, Any], **said: Any) -> Dict[str, Any]:
    return as_data({"success": True, **said}, shown)


async def _waited(bind: Any, workspace_id: Any, params: Mapping[str, Any], address: tuple, wait: Wait,
                  first: Dict[str, Any]) -> Dict[str, Any]:
    """Read again every ``POLL_SECONDS`` until the field leaves the value, or the wait runs out."""
    leave = text_of(first["data"].get(wait.field)) if wait.while_value is None else text_of(wait.while_value)
    started = time.monotonic()
    shown = first
    while text_of(shown["data"].get(wait.field)) == leave:
        left = wait.seconds - (time.monotonic() - started)
        if left <= 0:
            return _answer(shown, changed=False, timed_out=True, waited_seconds=wait.seconds, message=TIMED_OUT.format(
                seconds=wait.seconds, field=wait.field, value=leave))
        await _pause(min(POLL_SECONDS, left))
        shown = await run_in_threadpool(_read_once, bind, workspace_id, params, address, wait)
    waited = int(time.monotonic() - started)
    sentence = (NOT_HELD if shown is first else CHANGED).format(field=wait.field, seconds=waited, value=leave)
    return _answer(shown, changed=shown is not first, timed_out=False, waited_seconds=waited, message=sentence)


async def _get(db: Session, workspace_id: Any, params: Mapping[str, Any], address: tuple) -> Dict[str, Any]:
    wait = _wait_of(params)
    bind = db.get_bind()
    first = await run_in_threadpool(_read_once, bind, workspace_id, params, address, wait)
    if wait is None:
        return _answer(first)
    await run_in_threadpool(_release, db)
    return await _waited(bind, workspace_id, params, address, wait, first)


async def get_module_record(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """One record as the person the call is made for may see it; with a wait, once its field leaves a value or the
    time runs out."""
    address = address_of(params)
    if address is None:
        return refusal(NEEDS_ADDRESS)
    if text_param(params, "record_id") is None:
        return refusal(NEEDS_RECORD_ID)
    return await answered(_get(db, workspace_id, params, address), NOT_READ)
