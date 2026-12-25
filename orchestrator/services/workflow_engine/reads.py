"""Read something in another system again, because a change rests on it now.

Each reading is kept with the step that it belongs to. It is claimed and saved like any other outside call, so two workers never
make one twice. A reading that is older than whoever needs it allows is made again."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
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
    """The last reading, when it is no older than this. Otherwise None, and a new one is on its way. One that has only just come back
    counts too: a slow system would never give one that is young enough, and would be asked again and again with no pause."""
    found = last(moving, source.step, source.key)
    if found is not None:
        good_until = max(found.at + timedelta(seconds=seconds), found.back + timedelta(seconds=config.WORKFLOW_ASK_AGAIN_SECONDS))
        if moving.now < good_until:
            moving.looks.append(good_until)
            return found
    call = _kept(moving, source.step, source.key).get("call")
    until = journal.moment(call["until"]) if call else None
    if until is None or moving.now >= until:
        until = _claim(moving, source)
    moving.looks.append(until)
    return None


def fresh_list(moving: Moving, whole: Source, parts: Sequence[Source], seconds: float) -> Optional[List[Reading]]:
    """The same for a step that is done once for each thing in a list: a reading of each, all made in one round, some at a time. The
    round is as old as its oldest reading. ``whole`` keeps when it began."""
    found = [last(moving, one.step, one.key) for one in parts]
    since = journal.moment(_kept(moving, whole.step, whole.key).get("since"))
    if since is not None and all(one is not None and one.at >= since for one in found):
        done = [one for one in found if one is not None]
        good_until = max(min(one.at for one in done) + timedelta(seconds=seconds),
                         max(one.back for one in done) + timedelta(seconds=config.WORKFLOW_ASK_AGAIN_SECONDS))
        if moving.now < good_until:
            moving.looks.append(good_until)
            return done
        since = None
    if since is None:
        since = moving.now
        _keep(moving, whole.step, whole.key, since=since.isoformat())
    _ask_some(moving, [part for part, one in zip(parts, found) if one is None or one.at < since])
    return None


def _ask_some(moving: Moving, wanted: Sequence[Source]) -> None:
    until = {one.step: journal.moment((_kept(moving, one.step, one.key).get("call") or {}).get("until")) for one in wanted}
    under_way = [at for at in until.values() if at is not None and moving.now < at]
    moving.looks.extend(under_way)
    idle = [one for one in wanted if until[one.step] is None or moving.now >= until[one.step]]
    moving.looks.extend(_claim(moving, one) for one in idle[:max(0, MOST_AT_ONCE - len(under_way))])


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
