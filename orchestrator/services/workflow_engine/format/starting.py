"""What starts a run: a person, a time, a ticket that comes into a column, or a signed call from outside. Beside a person's start, the
file says with which facts, and a person turns it on (``by_itself``). A person can start any workflow by hand as well."""
from __future__ import annotations

from datetime import timedelta
import re
from typing import Any, Dict, Mapping
from zoneinfo import ZoneInfo

from services.workflow_engine import webhook_profiles, words
from services.workflow_engine.format import kinds, times
from services.workflow_engine.format.errors import Fault, Path, WrongType
from services.workflow_engine.format.meaning import references
from services.workflow_engine.format.spec import REF, Body

HAND, SCHEDULE, TICKET, WEBHOOK = "hand", "schedule", "ticket", "webhook"
FIELDS: Mapping[str, tuple] = {HAND: (), SCHEDULE: ("at", "zone"), TICKET: ("column",), WEBHOOK: ()}
OPTIONAL_FIELDS: Mapping[str, tuple] = {WEBHOOK: ("profile", "redact_fields")}
OUTSIDE = (TICKET, WEBHOOK)  # what an edition can forbid: work that starts because something came in
COLUMNS = {"inbox": "Inbox", "assigned": "Assigned", "in_progress": "In progress", "review": "Review", "blocked": "Blocked", "done": "Done",
           "failed": "Failed"}
# What ``with`` can name in each, and its kind. What a call from outside brings is known only when it comes.
KNOWS: Mapping[str, Mapping[str, Any]] = {
    SCHEDULE: {"schedule": {"time": kinds.TIME}}, TICKET: {"ticket": {"id": kinds.TEXT, "title": kinds.TEXT}}, WEBHOOK: {"body": None}}
LEAST_APART = timedelta(minutes=5)
MAX_REDACT_FIELDS = 50
_REDACT_PATH = re.compile(r"^[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*$")
_AT = ("starts",)


def check_starts(body: Body) -> None:
    """Raise a ``Fault`` at the first thing in ``starts`` that could never start a run."""
    starts = body["starts"]
    if not isinstance(starts, dict) or starts.get("by") not in FIELDS:
        raise Fault(f"starts says what starts a run. Use {{by: {HAND}}}, or by {SCHEDULE}, {TICKET} or {WEBHOOK}", _AT)
    by, fields = starts["by"], FIELDS[starts["by"]]
    allowed = ("by", *fields, *OPTIONAL_FIELDS.get(by, ()), *(("with",) if by != HAND else ()))
    if unknown := [one for one in starts if one not in allowed]:
        raise Fault(f"starts by {by} has no {unknown[0]}", (*_AT, unknown[0]))
    if missing := [one for one in fields if one not in starts]:
        raise Fault(f"starts by {by} needs {', '.join(missing)}", _AT)
    if by == SCHEDULE:
        _schedule(starts)
    if by == TICKET and starts["column"] not in COLUMNS:
        raise Fault(f"starts: there is no column {starts['column']}. Use {', '.join(COLUMNS)}", (*_AT, "column"))
    if by == WEBHOOK:
        _webhook(starts)
    if by != HAND:
        _facts(body, starts)


def _webhook(starts: Mapping[str, Any]) -> None:
    if "profile" in starts and starts["profile"] not in webhook_profiles.ALL_PROFILES:
        opts = ", ".join(webhook_profiles.ALL_PROFILES)
        raise Fault(f"starts: unknown webhook profile {starts['profile']!r}. Use {opts}", (*_AT, "profile"))
    if "redact_fields" not in starts:
        return
    redact = starts["redact_fields"]
    if not isinstance(redact, list) or len(redact) > MAX_REDACT_FIELDS:
        raise Fault(f"starts: redact_fields must be a list of up to {MAX_REDACT_FIELDS} dotted paths", (*_AT, "redact_fields"))
    for entry in redact:
        if not isinstance(entry, str) or not _REDACT_PATH.fullmatch(entry):
            raise Fault(f"starts: redact_fields entry {entry!r} is not a valid dotted path", (*_AT, "redact_fields"))


def _schedule(starts: Mapping[str, Any]) -> None:
    try:
        ZoneInfo(str(starts["zone"]))
    except (ValueError, OSError, LookupError) as problem:
        raise Fault(f"starts: {starts['zone']} is not a time zone, such as Europe/London", (*_AT, "zone")) from problem
    try:
        gap = times.shortest_gap(starts["at"])
    except ValueError as problem:
        raise Fault(f"starts: at is five fields, as cron writes them, such as \"0 9 * * 1\" for Mondays at 09:00. {problem}", (*_AT, "at")) from problem
    if gap < LEAST_APART:
        raise Fault(f"starts: at most once in {int(LEAST_APART.total_seconds() // 60)} minutes", (*_AT, "at"))


def _facts(body: Body, starts: Mapping[str, Any]) -> None:
    """Nobody is there to fill anything in, so every fact has to come from somewhere."""
    given, facts, path = starts.get("with", {}), body["facts"], (*_AT, "with")
    if not isinstance(given, dict):
        raise Fault("starts: with names each fact and its value", path)
    if missing := [name for name in facts if name not in given]:
        raise Fault(f"starts: a run needs {', '.join(missing)}, and with does not give it", path if "with" in starts else _AT)
    for name, value in given.items():
        if name not in facts:
            raise Fault(f"starts: this workflow has no fact {name}", (*path, name))
        _fits(value, facts[name], starts["by"], name, (*path, name))


def _fits(value: Any, wanted: Any, by: str, name: str, path: Path) -> None:
    kinds_of = {reference: _kind_of(reference, by, path, allow_whole_body=(wanted == kinds.JSON)) for _, reference in references(value)}
    if not kinds_of:
        kinds.fit(value, wanted, f"starts: {name}", path)
        return
    alone = isinstance(value, str) and REF.fullmatch(value)
    given = next(iter(kinds_of.values())) if alone else kinds.TEXT
    if given is not None and not kinds.accepts(wanted, given):
        raise WrongType(f"starts: {name} should be {kinds.said(wanted)}, and {value} is {kinds.said(given)}", path)


def _kind_of(reference: str, by: str, path: Path, *, allow_whole_body: bool = False) -> Any:
    """None: nobody knows before it comes."""
    first, *rest = reference.split(".")
    if by == WEBHOOK and first == "body" and not rest and allow_whole_body:
        return None
    if first not in KNOWS[by] or not rest:
        known = [f"${{{one}.{part}}}" for one, parts in KNOWS[by].items() for part in (parts or ("name-of-a-part",))]
        raise Fault(f"starts uses {reference}. Started by {by}, it can use {', '.join(known)}", path)
    kind = KNOWS[by][first]
    return None if kind is None else kinds.part_of(kind, rest, "starts", path)


_CALLED = {"schedule.time": "the time it was for", "ticket.id": "the ticket's number", "ticket.title": "the ticket's title"}


def called(reference: str) -> str:
    """What ``with`` names, as people call it."""
    return _CALLED.get(reference) or f"the call's {words.path_in_words(reference.partition('.')[2])}"


def in_words(starts: Dict[str, Any]) -> str:
    by = starts["by"]
    if by == SCHEDULE:
        return times.in_words(starts["at"], starts["zone"])
    if by == TICKET:
        return f"A ticket that comes into {COLUMNS[starts['column']]}"
    return {WEBHOOK: "A signed call from another system", HAND: "A person starts it"}[by]
