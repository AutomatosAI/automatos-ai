"""An approval by a ticket: the status of a record in another system says yes, and no person here does.

It counts only while that record is about this change, says what the file asks for, and was not set by this workspace itself. All
that is short of that is no yes, and the run waits. Just before the change it is read again."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional

from config import config
from services.workflow_engine import journal, reads, words
from services.workflow_engine.format import rules
from services.workflow_engine.format.asks import TICKET, TicketAsk, tickets_of
from services.workflow_engine.format.spec import Step
from services.workflow_engine.format.values import in_text, look_up
from services.workflow_engine.moving import Moving, Refused

# While a run waits for a ticket, the longer it has waited the less often it asks.
ASK_AFTER_A_PART = 20
OURS = "Automatos set that status itself, so it does not count"
NOT_YET = "It has not been read yet"
NOBODY = "It does not say who set that status, so it does not count"


@dataclass(frozen=True)
class Said:
    """What one ticket says now. ``why``: what it is short of, and None when it says yes. ``pending``: it is being read."""

    ask: TicketAsk
    says: str
    reading: Optional[reads.Reading] = None
    why: Optional[str] = None
    pending: bool = False
    # Nobody can end the wait as things are.
    stuck: bool = False

    @property
    def waiting(self) -> str:
        return f"Waiting for a ticket. {self.says}: {self.why}"


def said(moving: Moving, step: Step, covers: List[Dict[str, Any]], *, seconds: Optional[float] = None) -> List[Said]:
    """Every ticket of this approval, each read again if the last reading is older than ``seconds``. With none given, a ticket that
    said yes is not asked again. Raises ``Refused`` when one says no."""
    return [_said(moving, step, ask, covers, seconds) for ask in tickets_of(step["approval"])]


def last_said(moving: Moving, step: Step) -> List[Said]:
    """By the last readings, with nothing asked."""
    found = [(ask, reads.last(moving, step["id"], ask.part)) for ask in tickets_of(step["approval"])]
    return [Said(ask, in_words(moving, ask), reading, NOT_YET if reading is None else _short_of(ask, reading)) for ask, reading in found]


def _said(moving: Moving, step: Step, ask: TicketAsk, covers: List[Dict[str, Any]], seconds: Optional[float]) -> Said:
    source = reads.Source(step["id"], ask.part, moving.checks[ask.check], moving.filled(dict(ask.given)), _to_name(covers))
    before, says = reads.last(moving, step["id"], ask.part), in_words(moving, ask)
    if seconds is None and before is not None and _short_of(ask, before) is None:
        return Said(ask, says, before)
    reading = reads.fresh(moving, source, _patience(moving, step) if seconds is None else seconds)
    if reading is None:
        return Said(ask, says, before, NOT_YET if before is None else _short_of(ask, before), pending=True)
    if reading.answered and ask.refused_when is not None and not reading.gave["not_named"] and rules.holds(ask.refused_when, _in(reading)):
        raise Refused(f"{says}: it says no. {'; '.join(rules.seen(ask.refused_when, _in(reading)))}")
    return Said(ask, says, reading, _short_of(ask, reading), stuck=source.check.gone)


def _short_of(ask: TicketAsk, reading: reads.Reading) -> Optional[str]:
    if not reading.answered:
        return reading.error
    if missing := reading.gave["not_named"]:
        return f"It does not name {words.listed(missing)}"
    if not rules.holds(ask.approved_when, _in(reading)):
        return "; ".join(rules.seen(ask.approved_when, _in(reading)))
    return OURS if reading.gave["ours"] else None if reading.gave["set_by"] else NOBODY


def _in(reading: reads.Reading) -> Any:
    return lambda path: look_up(path, reading.gave["gave"])


def _to_name(covers: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Every input of every change that rests on this approval, by what it is called."""
    found: Dict[str, Any] = {}
    for change in covers:
        for name, value in change["inputs"].items():
            found[f"{words.path_in_words(name)} {in_text(value)}"] = value
    return found


def _patience(moving: Moving, step: Step) -> float:
    since = journal.moment(moving.entry(step["id"]).get("since")) or moving.now
    waited = (moving.now - since).total_seconds() / ASK_AFTER_A_PART
    return min(max(waited, config.WORKFLOW_ASK_AGAIN_SECONDS), config.WORKFLOW_LOOK_AGAIN_SECONDS)


def in_words(moving: Moving, ask: TicketAsk) -> str:
    given = moving.filled(dict(ask.given))
    return moving.checks[ask.check].in_words({name: in_text(value) for name, value in given.items()})


def kept(moving: Moving, step: Step) -> Iterator[Mapping[str, Any]]:
    """What each ticket said, for the record of a change that is made on it."""
    for one in last_said(moving, step):
        if one.reading is not None and one.why is None:
            yield {"approval": step["id"], TICKET: one.ask.check, "says": one.says, "with": moving.filled(dict(one.ask.given)),
                   "gave": dict(one.reading.gave["gave"]), "set_by": one.reading.gave["set_by"], "at": one.reading.at.isoformat()}
