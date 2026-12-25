"""PRD-320 US-403: a signed call from another system starts a run.

It is signed as the open Standard Webhooks scheme says: HMAC-SHA256 with the secret, over ``<webhook-id>.<webhook-timestamp>.<body>``. The id
is what is signed, so nobody can send the same call again under another one, and the same id never starts a second run. A caller that is not
known and one whose signature is wrong hear the same thing."""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core.credentials.encryption import get_encryption_service
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun, WorkflowStart
from services.workflow_engine import by_itself, due
from services.workflow_engine.format import starting
from services.workflow_engine.start import CannotStart

OLDEST_SECONDS = 300
MAX_ID = 200
VERSION = "v1"
_SECONDS = re.compile(r"[0-9]{1,12}")


class NotSigned(PermissionError):
    """Nobody here is waiting for this call, or its signature is wrong, or it is too old."""


class NotNow(RuntimeError):
    """It was signed, and starts nothing now. Sending it again later can."""


class NotAccepted(ValueError):
    """It was signed, and cannot start a run as it is."""


@dataclass(frozen=True)
class Call:
    id: str
    timestamp: str
    signatures: str
    body: bytes


def receive(db: Session, start_id: UUID, call: Call, now: Optional[datetime] = None) -> Tuple[WorkflowRun, bool]:
    """The run, and whether this call started it. A second call with the same id gets the run of the first."""
    now = now or datetime.now(timezone.utc)
    row = db.query(WorkflowStart).filter(WorkflowStart.id == start_id, WorkflowStart.sort == starting.WEBHOOK,
                                         WorkflowStart.turned_off_at.is_(None)).with_for_update().first()
    if row is None or not is_signed(get_encryption_service().decrypt(row.secret_encrypted), call, now):
        raise NotSigned("This call is not signed for anything here.")
    if by_itself.forbidden(row.sort):
        raise NotNow(by_itself.NOT_IN_THIS_EDITION)
    if (before := due.with_key(db, row.definition_id, key := f"webhook:{call.id}")) is not None:
        return before, False
    found, problems = db.get(WorkflowDefinition, row.definition_id), []  # type: ignore[var-annotated]
    try:
        run = _start(db, row, found, _body(call), key, now, problems)
    except CannotStart as problem:
        due.say(db, row, found, [str(problem)], [], now)
        db.commit()
        raise NotAccepted("It could not start a run. The workflow's page says why.") from problem
    if run is None:
        due.say(db, row, found, problems, [], now)
        db.commit()
        raise NotNow(problems[0])
    due.say(db, row, found, [], [run.id], now)
    return run, True


def _start(db: Session, row: WorkflowStart, found: WorkflowDefinition, body: Dict[str, Any], key: str, now: datetime, problems: List[str]) -> Optional[WorkflowRun]:
    starts = by_itself.starts_of(db, found)[1]
    if (why := by_itself.what_stops_it(db, row, starts)) is not None:
        problems.append(why)
        return None
    if not due.room(db, row, now, problems):
        return None
    return due.begin(db, row, starts, {"body": body}, key, {"call": key.partition(":")[2]})


def _body(call: Call) -> Dict[str, Any]:
    try:
        said = json.loads(call.body or b"{}")
    except ValueError as problem:
        raise NotAccepted("The body has to be JSON.") from problem
    if not isinstance(said, dict):
        raise NotAccepted("The body has to be a JSON object.")
    return said


def is_signed(secret: str, call: Call, now: datetime) -> bool:
    if not 0 < len(call.id) <= MAX_ID or not _SECONDS.fullmatch(call.timestamp):
        return False
    if abs(now.timestamp() - int(call.timestamp)) > OLDEST_SECONDS:
        return False
    wanted = sign(secret, call.id, call.timestamp, call.body)
    given = [one.partition(",")[2] for one in call.signatures.split() if one.startswith(f"{VERSION},")]
    return any(hmac.compare_digest(wanted.encode(), one.encode()) for one in given)


def sign(secret: str, call_id: str, timestamp: str, body: bytes) -> str:
    try:
        key = base64.b64decode(secret.removeprefix(by_itself.SECRET_PREFIX), validate=True)
    except binascii.Error as problem:
        raise ValueError("The secret is not one of ours") from problem
    return base64.b64encode(hmac.new(key, f"{call_id}.{timestamp}.".encode() + body, hashlib.sha256).digest()).decode()
