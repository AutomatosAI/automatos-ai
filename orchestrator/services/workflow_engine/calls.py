"""Make one claimed call. No lock is held and no database transaction is open meanwhile, and what came of it is an ``Outcome``."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

from services.workflow_engine.checks.base import CannotTell, Check, CheckFailed, NoAnswer, NotMade, NotYet
from services.workflow_engine.format.kinds import fit
from services.workflow_engine.moving import Claim
from services.workflow_engine.naming import not_named

logger = logging.getLogger(__name__)

ANSWERED, FAILED, NO_ANSWER, CANNOT_TELL, NOT_THERE, NOT_YET = "answered", "failed", "no answer", "cannot tell", "not there", "not yet"


@dataclass(frozen=True)
class Outcome:
    how: str
    gave: Optional[Mapping[str, Any]] = None
    error: Optional[str] = None


async def make(claim: Claim) -> Outcome:
    check = claim.check
    try:
        check.has_what_it_needs(claim.call.inputs)
        async with asyncio.timeout(check.timeout_seconds):
            gave = await (_ticket(check, claim) if claim.must_name is not None else _answer(check, claim))
        return Outcome(NOT_THERE) if gave is None else Outcome(ANSWERED, gave)
    except CheckFailed as problem:
        # That it cannot even be asked says nothing about a change that was sent before.
        return Outcome(CANNOT_TELL if claim.only_ask else FAILED, error=str(problem))
    except NotMade as problem:
        return Outcome(FAILED, error=str(problem))
    except NotYet as problem:
        return Outcome(NOT_YET, error=str(problem))
    except CannotTell as problem:
        return Outcome(CANNOT_TELL, error=str(problem))
    except NoAnswer as problem:
        return Outcome(NO_ANSWER, error=str(problem))
    except TimeoutError:
        return Outcome(NO_ANSWER, error=f"No answer in {check.timeout_seconds:g} seconds")
    except Exception:  # noqa: BLE001 -- a fault in one check is that step's error, with its trace in the log
        logger.exception("[workflows] %s broke in step %s of run %s", check.title, claim.call.step, claim.run_id)
        return Outcome(NO_ANSWER, error=f"{check.title} broke. The server's log says why")


async def _answer(check: Check, claim: Claim) -> Optional[Mapping[str, Any]]:
    """What the call gave. None when it only asked, and the change is not there."""
    if claim.take_back and check.take_back is not None:
        await check.take_back(claim.call)
    gave = await _already(check, claim) if check.already is not None else None
    if gave is None and claim.only_ask:
        return None
    raw = gave if gave is not None else await check.do(claim.call)
    return _typed(check, raw, extra=claim.call.declared_gives)


async def _already(check: Check, claim: Claim) -> Optional[Mapping[str, Any]]:
    try:
        return await check.already(claim.call)
    except (NoAnswer, CannotTell):
        if claim.said_not:
            return None
        raise


async def _ticket(check: Check, claim: Claim) -> Mapping[str, Any]:
    """What a ticket says, as far as an approval asks. Its own words are read here and not kept."""
    if check.ticket is None:
        raise CheckFailed(f"{check.title}: this cannot be an approval any more")
    found = await check.ticket(claim.call)
    return {"gave": _typed(check, found.gave), "set_by": list(found.set_by), "ours": found.ours in found.set_by,
            "not_named": not_named(claim.must_name or {}, found.says)}


def _typed(check: Check, gave: Mapping[str, Any], *, extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    out = {name: fit(gave[name], kind, name) for name, kind in check.spec.gives.items()}
    if extra:
        for name, kind in extra.items():
            if name not in out:
                out[name] = fit(gave[name], kind, name)
    return out
