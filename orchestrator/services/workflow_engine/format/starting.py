"""What starts a run: a person, a time, a ticket, a signed webhook, a connected-app event, or an infrastructure alert.

Beside a person's start, the file says with which facts, and a person turns it on (``by_itself``). A person can start any workflow
by hand as well."""
from __future__ import annotations

from datetime import timedelta
import re
from typing import Any, Dict, Mapping
from zoneinfo import ZoneInfo

from services.workflow_engine import webhook_profiles, words
from services.workflow_engine.format import kinds, rules, times
from services.workflow_engine.format.errors import Fault, Path, WrongType
from services.workflow_engine.format.meaning import references
from services.workflow_engine.format.spec import REF, Body

HAND, SCHEDULE, TICKET, WEBHOOK, EVENT, ALERT = "hand", "schedule", "ticket", "webhook", "event", "alert"
FIELDS: Mapping[str, tuple] = {
    HAND: (),
    SCHEDULE: ("at", "zone"),
    TICKET: ("column",),
    WEBHOOK: (),
    EVENT: ("connection", "event"),
    ALERT: ("severity",),
}
OPTIONAL_FIELDS: Mapping[str, tuple] = {
    WEBHOOK: ("profile", "redact_fields"),
    EVENT: ("filter",),
    ALERT: ("alertname",),
}
OUTSIDE = (TICKET, WEBHOOK, EVENT)  # blocked when allows_autonomous_webhook_triggers is False (Enterprise)
INTERNAL_ALERT = (ALERT,)  # controlled by allows_internal_alert_triggers (default True on Enterprise)
ALERT_SEVERITIES = ("critical", "high", "warning", "info")
COLUMNS = {
    "inbox": "Inbox", "assigned": "Assigned", "in_progress": "In progress", "review": "Review",
    "blocked": "Blocked", "done": "Done", "failed": "Failed",
}
KNOWS: Mapping[str, Mapping[str, Any]] = {
    SCHEDULE: {"schedule": {"time": kinds.TIME}},
    TICKET: {"ticket": {"id": kinds.TEXT, "title": kinds.TEXT}},
    WEBHOOK: {"body": None},
    EVENT: {"event": None},
    ALERT: {"alert": None},
}
LEAST_APART = timedelta(minutes=5)
MAX_REDACT_FIELDS = 50
_REDACT_PATH = re.compile(r"^[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*$")
_AT = ("starts",)


def check_starts(body: Body) -> None:
    """Raise a ``Fault`` at the first thing in ``starts`` that could never start a run."""
    starts = body["starts"]
    if not isinstance(starts, dict) or starts.get("by") not in FIELDS:
        opts = ", ".join((HAND, SCHEDULE, TICKET, WEBHOOK, EVENT, ALERT))
        raise Fault(f"starts says what starts a run. Use {{by: {opts}}}", _AT)
    by, fields = starts["by"], FIELDS[starts["by"]]
    allowed = ("by", *fields, *OPTIONAL_FIELDS.get(by, ()), *(("with",) if by != HAND else ()))
    if unknown := [one for one in starts if one not in allowed]:
        raise Fault(f"starts by {by} has no {unknown[0]}", (*_AT, unknown[0]))
    if missing := [one for one in fields if one not in starts]:
        raise Fault(f"starts by {by} needs {', '.join(missing)}", _AT)
    if by == TICKET and starts["column"] not in COLUMNS:
        raise Fault(f"starts: there is no column {starts['column']}. Use {', '.join(COLUMNS)}", (*_AT, "column"))
    checker = {SCHEDULE: _schedule, WEBHOOK: _webhook, EVENT: _event, ALERT: _alert}.get(by)
    if checker is not None:
        checker(starts)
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


def _validate_filter_operands(rule: Mapping[str, Any]) -> None:
    from services.workflow_engine.format.safe_regex import UnsafePatternError, compile_pattern

    for here, one in rules.comparisons(rule, "starts filter", (*_AT, "filter")):
        word = rules.word_of(one)
        val = one[word]
        if word in rules.LISTED and (not isinstance(val, list) or not val):
            raise Fault(f"starts filter: {word} requires a non-empty list", (*here, word))
        if word == "empty" and not isinstance(val, bool):
            raise Fault("starts filter: empty must be true or false", (*here, word))
        if word in rules.SIZED and (isinstance(val, bool) or not isinstance(val, (int, float, str))):
            raise Fault(f"starts filter: {word} requires a number or time string", (*here, word))
        if word in rules.TEXT_OPS and not isinstance(val, str):
            raise Fault(f"starts filter: {word} requires a text value", (*here, word))
        if word == "matches":
            try:
                compile_pattern(val)
            except UnsafePatternError as problem:
                raise Fault(f"starts filter: {problem}", (*here, word)) from problem
        if word == "is_type" and val not in rules._VALID_TYPES:
            raise Fault(f"starts filter: is_type expects one of {', '.join(sorted(rules._VALID_TYPES))}", (*here, word))


def _event(starts: Mapping[str, Any]) -> None:
    for key in ("connection", "event"):
        if not isinstance(starts[key], str) or not starts[key].strip():
            raise Fault(f"starts: {key} must be a non-empty string", (*_AT, key))
    if "filter" in starts:
        _validate_filter_operands(starts["filter"])


def _alert(starts: Mapping[str, Any]) -> None:
    sev = starts["severity"]
    if not isinstance(sev, list) or not sev or any(s not in ALERT_SEVERITIES for s in sev):
        raise Fault(f"starts: severity must be a non-empty list from {', '.join(ALERT_SEVERITIES)}", (*_AT, "severity"))
    if "alertname" in starts:
        names = starts["alertname"]
        if not isinstance(names, list) or not names or any(not isinstance(n, str) or not n.strip() for n in names):
            raise Fault("starts: alertname must be a non-empty list of alert names", (*_AT, "alertname"))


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
    if by in (WEBHOOK, EVENT, ALERT) and first in KNOWS[by] and not rest and allow_whole_body:
        return None
    if first not in KNOWS[by] or not rest:
        known = [f"${{{one}.{part}}}" for one, parts in KNOWS[by].items() for part in (parts or ("name-of-a-part",))]
        raise Fault(f"starts uses {reference}. Started by {by}, it can use {', '.join(known)}", path)
    kind = KNOWS[by][first]
    return None if kind is None else kinds.part_of(kind, rest, "starts", path)


_CALLED = {"schedule.time": "the time it was for", "ticket.id": "the ticket's number", "ticket.title": "the ticket's title"}


def called(reference: str) -> str:
    """What ``with`` names, as people call it."""
    if reference in _CALLED:
        return _CALLED[reference]
    head, _, tail = reference.partition(".")
    label = {"event": "event", "alert": "alert"}.get(head, "call")
    return f"the {label}'s {words.path_in_words(tail)}"


def in_words(starts: Dict[str, Any]) -> str:
    by = starts["by"]
    if by == SCHEDULE:
        return times.in_words(starts["at"], starts["zone"])
    if by == TICKET:
        return f"A ticket that comes into {COLUMNS[starts['column']]}"
    if by == EVENT:
        return f"Event {starts['event']} from {starts['connection']}"
    if by == ALERT:
        return f"Alert ({', '.join(starts['severity'])})"
    if by == WEBHOOK:
        base = "A signed call from another system"
        extras = []
        if starts.get("profile") and starts["profile"] != webhook_profiles.STANDARD_WEBHOOKS:
            extras.append(f"profile: {starts['profile']}")
        if starts.get("redact_fields"):
            extras.append(f"redacts: {', '.join(starts['redact_fields'])}")
        return f"{base} ({'; '.join(extras)})" if extras else base
    return {HAND: "A person starts it"}[by]
