"""Read something in another system again, because a change rests on it now.

Each reading is kept with the step that it belongs to. It is claimed and saved like any other outside call, so two workers never
make one twice. A reading that is older than whoever needs it allows is made again."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Mapping, Optional
from uuid import uuid4

from services.workflow_engine import journal
from services.workflow_engine.calls import ANSWERED, NO_ANSWER, Outcome
from services.workflow_engine.checks import Call, Check
from services.workflow_engine.moving import LATE, Claim, Moving

logger = logging.getLogger(__name__)

READS = "reads"


@dataclass(frozen=True)
class Reading:
    """What was read, and when. ``gave`` is there only when it was answered."""

    at: datetime
    how: str
    gave: Mapping[str, Any]
    error: str

    @property
    def answered(self) -> bool:
        return self.how == ANSWERED

    @property
    def says_nothing(self) -> bool:
        """The other system could not be reached, so nothing is known that was not known before."""
        return self.how == NO_ANSWER


@dataclass(frozen=True)
class Source:
    """One thing to read: the step it is kept with, its name there, and the call."""

    step: str
    key: str
    check: Check
    inputs: Mapping[str, Any]
    # What a ticket has to name. None when this is no ticket that approves something.
    must_name: Optional[Mapping[str, Any]] = None


def last(moving: Moving, step: str, key: str) -> Optional[Reading]:
    kept = _kept(moving, step, key).get("last")
    return Reading(datetime.fromisoformat(kept["at"]), kept["how"], kept.get("gave") or {}, kept.get("error") or "") if kept else None


def fresh(moving: Moving, source: Source, seconds: float) -> Optional[Reading]:
    """The last reading, when it is no older than this. Otherwise None, and a new one is on its way."""
    found, limit = last(moving, source.step, source.key), timedelta(seconds=seconds)
    if found is not None and moving.now < found.at + limit:
        moving.looks.append(found.at + limit)
        return found
    call = _kept(moving, source.step, source.key).get("call")
    until = journal.moment(call["until"]) if call else None
    if until is None or moving.now >= until:
        until = _claim(moving, source)
    moving.looks.append(until)
    return None


def _claim(moving: Moving, source: Source) -> datetime:
    token, until = uuid4().hex, moving.now + timedelta(seconds=source.check.timeout_seconds) + LATE
    _keep(moving, source.step, source.key, call={"token": token, "until": until.isoformat(), "started": moving.now.isoformat()})
    moving.claims.append(Claim(moving.run.id, source.check, token, Call(moving.run.workspace_id, moving.run.id, source.step, source.inputs),
                               read=source.key, must_name=source.must_name))
    return until


def record(moving: Moving, claim: Claim, outcome: Outcome) -> bool:
    """Save a reading. It is as old as its call, so nothing that changed since counts as seen. False when it came too late."""
    step, key = claim.call.step, str(claim.read)
    call = _kept(moving, step, key).get("call") or {}
    if call.get("token") != claim.token:
        logger.warning("[workflows] a late reading for step %s of run %s was dropped", step, claim.run_id)
        return False
    _keep(moving, step, key, call=None, last={"at": call["started"], "how": outcome.how, "gave": outcome.gave, "error": outcome.error})
    return True


def _kept(moving: Moving, step: str, key: str) -> Mapping[str, Any]:
    return moving.entry(step).get(READS, {}).get(key, {})


def _keep(moving: Moving, step: str, key: str, **changes: Any) -> None:
    moving.write(step, reads={**moving.entry(step).get(READS, {}), key: {**_kept(moving, step, key), **changes}})
