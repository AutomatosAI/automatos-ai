"""Read something in another system again, because a change rests on it now.

Each reading is kept with the step that it belongs to. It is claimed and saved like any other outside call, so two workers never
make one twice. A reading that is older than whoever needs it allows is made again."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import ceil
from typing import Any, List, Mapping, Optional, Sequence
from uuid import uuid4

from config import config
from services.workflow_engine import journal
from services.workflow_engine.calls import ANSWERED, NO_ANSWER, Outcome
from services.workflow_engine.checks import Call, Check
from services.workflow_engine.format.spec import MOST_AT_ONCE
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
    # When the answer was here.
    back: datetime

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
    return Reading(datetime.fromisoformat(kept["at"]), kept["how"], kept.get("gave") or {}, kept.get("error") or "",
                   datetime.fromisoformat(kept["back"])) if kept else None


def fresh(moving: Moving, source: Source, seconds: float) -> Optional[Reading]:
    """The last reading, when it is no older than this. Otherwise None, and a new one is on its way."""
    found = _young(moving, source, seconds)
    if found is None:
        moving.looks.append(_under_way(moving, source) or _claim(moving, source))
    return found


def fresh_list(moving: Moving, parts: Sequence[Source], seconds: float) -> Optional[List[Reading]]:
    """A reading of each thing in a list, or None while some are on their way, at most ``MOST_AT_ONCE`` together. A long list takes a while
    to go through, so an answer may be ``WORKFLOW_FRESH_SECONDS`` old for every ``MOST_AT_ONCE`` of them, if that is more than ``seconds``.
    One that gave no answer is asked again sooner."""
    allowed = max(seconds, config.WORKFLOW_FRESH_SECONDS * ceil(len(parts) / MOST_AT_ONCE))
    found = [_young(moving, one, allowed) for one in parts]
    found = [_young(moving, part, seconds) if one is not None and one.says_nothing else one for part, one in zip(parts, found)]
    wanted = [part for part, one in zip(parts, found) if one is None]
    asked = {part.step: _under_way(moving, part) for part in wanted}
    under_way = [until for until in asked.values() if until is not None]
    idle = [part for part in wanted if asked[part.step] is None][:MOST_AT_ONCE - len(under_way)]
    moving.looks.extend([*under_way, *(_claim(moving, part) for part in idle)])
    return None if wanted else [one for one in found if one is not None]


def _young(moving: Moving, source: Source, seconds: float) -> Optional[Reading]:
    """One that has only just come back counts too: a slow system would never give one that is young enough, and would be asked again and
    again with no pause."""
    found = last(moving, source.step, source.key)
    if found is None:
        return None
    good_until = max(found.at + timedelta(seconds=seconds), found.back + timedelta(seconds=config.WORKFLOW_ASK_AGAIN_SECONDS))
    if moving.now >= good_until:
        return None
    moving.looks.append(good_until)
    return found


def _under_way(moving: Moving, source: Source) -> Optional[datetime]:
    """Until when an answer to the last call can still come."""
    call = _kept(moving, source.step, source.key).get("call")
    until = journal.moment(call["until"]) if call else None
    return until if until is not None and moving.now < until else None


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
    _keep(moving, step, key, call=None, last={"at": call["started"], "back": moving.now.isoformat(), "how": outcome.how, "gave": outcome.gave, "error": outcome.error})
    return True


def _kept(moving: Moving, step: str, key: str) -> Mapping[str, Any]:
    return moving.entry(step).get(READS, {}).get(key, {})


def _keep(moving: Moving, step: str, key: str, **changes: Any) -> None:
    moving.write(step, reads={**moving.entry(step).get(READS, {}), key: {**_kept(moving, step, key), **changes}})
