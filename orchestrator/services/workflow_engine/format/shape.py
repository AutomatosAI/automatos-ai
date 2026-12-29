"""Whether each field is there, belongs there, and is of the right sort. What the fields mean together is ``meaning``'s."""
from __future__ import annotations

import re
from typing import Any, Collection, Dict, List

from services.workflow_engine.format import kinds, rules, transform
from services.workflow_engine.format.asks import STANDING_RULE, TICKET, asks, rules_of, tickets_of
from services.workflow_engine.format.errors import Fault, Path
from services.workflow_engine.format.spec import (
    COMMON, FIELD_NAME, FLAGS, GOES_WITH, KINDS, LENGTH, MAX_GROUP, MAX_ITEMS, MAX_NAME, MAX_PEOPLE, MAX_STEPS, MAX_TEXT, MAX_TICKETS, MAX_YESES, MOST_AT_ONCE, NAME, NEEDS, REF,
    REPEAT_MAX_ATTEMPTS as MAX_ATTEMPTS,
    REPEAT_MAX_BODY_STEPS as MAX_BODY_STEPS,
    REPEAT_MIN_ATTEMPTS as MIN_ATTEMPTS,
    REPEAT_ON_EXHAUSTED as ON_EXHAUSTED,
    RESERVED, ROLES, SANDBOX, SECONDS, SOURCES, TOP, WAIT, Body, Step, is_composio_check_name,
)

_EMAIL = re.compile(r"[^\s@:]{1,64}@[^\s@:]{1,190}")


def check_shape(body: Any) -> None:
    """Raise a ``Fault`` at the first thing that is missing, unknown or of the wrong sort."""
    if not isinstance(body, dict):
        raise Fault("a workflow file is a list of fields, starting with name")
    _only(body, TOP, "the workflow", ())
    if missing := [one for one in TOP if one not in body]:
        raise Fault(f"the workflow has no {', '.join(missing)}")
    _name(body["name"], "name", ("name",))
    _text(body["title"], "title", ("title",))
    _text(body["about"], "about", ("about",))
    _facts(body["facts"])
    _steps(body)


def _facts(facts: Any) -> None:
    if not isinstance(facts, dict):
        raise Fault("facts names each thing a run must be given, and its kind", ("facts",))
    for name, kind in facts.items():
        _field_name(name, "a fact's name", ("facts", name))
        kinds.check_kind(kind, f"fact {name}", ("facts", name))


def _steps(body: Body) -> None:
    steps = body["steps"]
    if not isinstance(steps, list) or not steps or len(steps) > MAX_STEPS:
        raise Fault(f"steps is a list of 1 to {MAX_STEPS} steps", ("steps",))
    seen: set = set()
    for number, step in enumerate(steps):
        path: Path = ("steps", number)
        if not isinstance(step, dict):
            raise Fault("a step is a list of fields, starting with id", path)
        _name(step.get("id"), "a step's id", (*path, "id"))
        if step["id"] in seen:
            raise Fault(f"two steps are called {step['id']}", (*path, "id"))
        if step["id"] in RESERVED or step["id"] in body["facts"]:
            raise Fault(f"step {step['id']} has the same name as a fact", (*path, "id"))
        seen.add(step["id"])
        _step(step, path)


def _step(step: Step, path: Path) -> None:
    where = f"step {step['id']}"
    found = [kind for kind in KINDS if kind in step]
    if len(found) != 1:
        raise Fault(f"{where} needs exactly one of {', '.join(KINDS)}", path)
    kind = found[0]
    _only(step, (*COMMON, kind, *GOES_WITH[kind]), f"{where}, a step of the kind {kind},", path)
    _text(step.get("title"), f"{where}: title", (*path, "title"))
    for field in NEEDS[kind]:
        _text(step.get(field), f"{where}: {field}", (*path, field))
    _after(step, where, path)
    if "when" in step:
        list(rules.comparisons(step["when"], f"{where} when", (*path, "when")))
    if "gives" in step:
        _gives(step["gives"], where, (*path, "gives"), allow_default=(kind == "wait_for_signal"))
    for field in FLAGS:
        if field in step and step[field] is not True:
            raise Fault(f"{where}: {field} is true, or is left out", (*path, field))
    _each(step, where, path)
    _KIND_CHECKS[kind](step, where, path)


def _each(step: Step, where: str, path: Path) -> None:
    if "for_each" in step:
        given = step["for_each"]
        written = isinstance(given, list) and given and all(isinstance(one, (str, int, float)) and not isinstance(one, bool) for one in given)
        if not (written or isinstance(given, str) and REF.fullmatch(given)):
            raise Fault(f"{where}: for_each is a list that the run knows, such as ${{build.files}}, or a list of words or numbers", (*path, "for_each"))
        if len(given) > MAX_ITEMS and written:
            raise Fault(f"{where}: for_each has at most {MAX_ITEMS} in its list", (*path, "for_each"))
    for word in ("at_once", *(("may_fail",) if "agent" in step else ())):
        if word in step and "for_each" not in step:
            raise Fault(f"{where}: {word} goes with for_each", (*path, word))
    at_once = step.get("at_once", 1)
    if type(at_once) is not int or not 1 <= at_once <= MOST_AT_ONCE:
        raise Fault(f"{where}: at_once is a number from 1 to {MOST_AT_ONCE}", (*path, "at_once"))


def _after(step: Step, where: str, path: Path) -> None:
    after = step.get("after", [])
    if not isinstance(after, list) or not all(isinstance(one, str) for one in after) or len(set(after)) != len(after):
        raise Fault(f"{where}: after is a list of different step ids", (*path, "after"))


def _gives(gives: Any, where: str, path: Path, *, allow_default: bool = False) -> None:
    if not isinstance(gives, dict) or not gives or {kinds.ONE_OF, kinds.LIST_OF} & set(gives):
        raise Fault(f"{where}: gives names each part of the answer, and its kind", path)
    for name, kind in gives.items():
        _field_name(name, f"{where}: a part's name", (*path, name))
        if allow_default and isinstance(kind, dict) and "kind" in kind:
            _only(kind, ("kind", "default"), f"{where} gives {name}", (*path, name))
            kinds.check_kind(kind["kind"], f"{where} gives {name}", (*path, name, "kind"))
            if "default" in kind:
                kinds.fit(kind["default"], kind["kind"], f"{where} gives {name} default", (*path, name, "default"))
            continue
        kinds.check_kind(kind, f"{where} gives {name}", (*path, name))


def _agent(step: Step, where: str, path: Path) -> None:
    _text(step["agent"], f"{where}: agent", (*path, "agent"))
    if REF.search(step["agent"]):
        raise Fault(f"{where}: name the agent. It cannot be filled in during a run", (*path, "agent"))
    if "sandbox" in step:
        _sandbox(step["sandbox"], where, (*path, "sandbox"))


def _sandbox(sandbox: Any, where: str, path: Path) -> None:
    if not isinstance(sandbox, dict):
        raise Fault(f"{where}: sandbox names an app, and optionally branch and write", path)
    _only(sandbox, SANDBOX, f"{where} sandbox", path)
    _text(sandbox.get("app"), f"{where}: sandbox app", (*path, "app"))
    if "branch" in sandbox:
        _text(sandbox["branch"], f"{where}: sandbox branch", (*path, "branch"))
    if "write" in sandbox and not isinstance(sandbox["write"], bool):
        raise Fault(f"{where}: sandbox write is true or false", (*path, "write"))


def _people(step: Step, where: str, path: Path) -> None:
    _from(step["people"], f"{where}: people", (*path, "people"))


def _check(step: Step, where: str, path: Path) -> None:
    if not isinstance(step["check"], str):
        raise Fault(f"{where}: check is the name of one", (*path, "check"))
    is_composio = is_composio_check_name(step["check"])
    if "account" in step:
        if not is_composio:
            raise Fault(f"{where}: account is only allowed on composio.* checks", (*path, "account"))
        _text(step["account"], f"{where}: account", (*path, "account"))
    if "gives" in step and not is_composio:
        raise Fault(f"{where}: custom gives is only allowed on composio.* checks", (*path, "gives"))
    if not isinstance(step.get("with", {}), dict):
        raise Fault(f"{where}: with gives the check what it takes, by name", (*path, "with"))
    for word in ("until", "expect"):
        if word in step:
            list(rules.comparisons(step[word], f"{where} {word}", (*path, word)))
    if "give_up_after" in step:
        _length(step["give_up_after"], f"{where}: give_up_after", (*path, "give_up_after"))
        if "until" not in step:
            raise Fault(f"{where}: give_up_after goes with until", (*path, "give_up_after"))
    if not isinstance(step.get("undoes", ""), str):
        raise Fault(f"{where}: undoes is the id of the step it puts back", (*path, "undoes"))


_SENSITIVITIES = ("standard", "sensitive", "production", "destructive")


def _approval(step: Step, where: str, path: Path) -> None:
    sources = step["approval"]
    if not isinstance(sources, list) or not sources:
        raise Fault(f"{where}: approval is a list of who has to say yes", (*path, "approval"))
    if "valid_for" in step:
        _length(step["valid_for"], f"{where}: valid_for", (*path, "valid_for"))
    if "sensitivity" in step and step["sensitivity"] not in _SENSITIVITIES:
        raise Fault(f"{where}: sensitivity is one of {', '.join(_SENSITIVITIES)}", (*path, "sensitivity"))
    for number, source in enumerate(sources):
        here = (*path, "approval", number)
        _source(source, f"{where} approval", here)
    if len(tickets_of(sources)) + len(rules_of(sources)) > MAX_TICKETS:
        raise Fault(f"{where}: an approval asks at most {MAX_TICKETS} tickets and standing rules", (*path, "approval"))
    if sum(ask.count for ask in asks(sources)) > MAX_YESES:
        raise Fault(f"{where}: an approval asks for at most {MAX_YESES} yeses", (*path, "approval"))


def _source(source: Any, where: str, path: Path) -> None:
    """One line of an approval."""
    sorts = [one for one in SOURCES if one in source] if isinstance(source, dict) else []
    if len(sorts) != 1:
        raise Fault(f"{where}: each line says where the yes comes from, in one of {', '.join(SOURCES)}", path)
    sort = sorts[0]
    _only(source, (sort, *SOURCES[sort]), where, path)
    if sort == TICKET:
        _ticket(source, where, path)
    elif sort == STANDING_RULE:
        _name(source[sort], f"{where}: standing_rule", (*path, sort))
    else:
        _people_who_say_yes(source, sort, where, path)


def _ticket(source: Dict[str, Any], where: str, path: Path) -> None:
    if not isinstance(source[TICKET], str):
        raise Fault(f"{where}: ticket is the name of a check", (*path, TICKET))
    if not isinstance(source.get("with", {}), dict):
        raise Fault(f"{where}: with gives the check what it takes, by name", (*path, "with"))
    if "approved_when" not in source:
        raise Fault(f"{where}: approved_when is the rule that says when the ticket says yes", path)
    for word in ("approved_when", "refused_when"):
        if word in source:
            list(rules.comparisons(source[word], f"{where} {word}", (*path, word)))


def _people_who_say_yes(source: Dict[str, Any], sort: str, where: str, path: Path) -> None:
    _from(source[sort], f"{where}: {sort}", (*path, sort))
    if sort == "one_from_each" and len(source[sort]) < 2:
        raise Fault(f"{where}: one_from_each lists two or more. For one, use from", (*path, sort))
    count = source.get("count", 1)
    if type(count) is not int or not 1 <= count <= MAX_PEOPLE:
        raise Fault(f"{where}: count is a number of people, from 1 to {MAX_PEOPLE}", (*path, "count"))
    if not isinstance(source.get("requester_may_approve", False), bool):
        raise Fault(f"{where}: requester_may_approve is true or false", (*path, "requester_may_approve"))


def _wait(step: Step, where: str, path: Path) -> None:
    wait, here = step["wait"], (*path, "wait")
    if not isinstance(wait, dict):
        raise Fault(f"{where}: a wait has for or until", here)
    _only(wait, WAIT, f"{where} wait", here)
    if len({"for", "until"} & set(wait)) != 1:
        raise Fault(f"{where} waits for a length of time or until a moment, one of the two", here)
    if "for" in wait and not (isinstance(wait["for"], str) and REF.fullmatch(wait["for"])):
        _length(wait["for"], f"{where}: for", (*here, "for"))


def _tell(step: Step, where: str, path: Path) -> None:
    _from(step["tell"], f"{where}: tell", (*path, "tell"))


def _transform(step: Step, where: str, path: Path) -> None:
    block, here = step["transform"], (*path, "transform")
    if not isinstance(block, dict):
        raise Fault(f"{where}: transform needs sets mapping output names to expressions", here)
    _only(block, ("sets",), f"{where} transform", here)
    sets = block.get("sets")
    if not isinstance(sets, dict) or not sets:
        raise Fault(f"{where}: transform sets is a non-empty map of output names to expressions", (*here, "sets"))
    gives = step.get("gives")
    if not isinstance(gives, dict) or not gives:
        raise Fault(f"{where}: transform needs gives naming each output and its kind", path)
    if set(sets) != set(gives):
        raise Fault(f"{where}: transform sets and gives must name the exact same outputs", (*here, "sets"))
    for name, expr in sets.items():
        _field_name(name, f"{where}: transform output name", (*here, "sets", name))
        if not isinstance(expr, str) or not expr.strip():
            raise Fault(f"{where}: transform {name} must be a non-empty expression string", (*here, "sets", name))
        if len(expr) > transform.MAX_SOURCE_CHARS:
            raise Fault(f"{where}: transform {name} exceeds {transform.MAX_SOURCE_CHARS} characters", (*here, "sets", name))


def _repeat(step: Step, where: str, path: Path) -> None:
    block, here = step["repeat"], (*path, "repeat")
    if not isinstance(block, dict):
        raise Fault(f"{where}: repeat needs max_attempts and body", here)
    _only(block, ("max_attempts", "until", "on_exhausted", "body", "export"), f"{where} repeat", here)
    max_attempts = block.get("max_attempts")
    if type(max_attempts) is not int or not MIN_ATTEMPTS <= max_attempts <= MAX_ATTEMPTS:
        raise Fault(f"{where}: max_attempts is a whole number from {MIN_ATTEMPTS} to {MAX_ATTEMPTS}", (*here, "max_attempts"))
    if "on_exhausted" in block and block["on_exhausted"] not in ON_EXHAUSTED:
        raise Fault(f"{where}: on_exhausted is one of {', '.join(ON_EXHAUSTED)}", (*here, "on_exhausted"))
    if "until" in block:
        list(rules.comparisons(block["until"], f"{where} until", (*here, "until")))
    if "export" in block:
        _repeat_export(block["export"], where, (*here, "export"))
    _repeat_body(block.get("body"), where, (*here, "body"))


def _repeat_export(exports: Any, where: str, path: Path) -> None:
    if not isinstance(exports, dict) or not exports:
        raise Fault(f"{where}: export maps output names to inner step references", path)
    for name, spec in exports.items():
        _field_name(name, f"{where}: export name", (*path, name))
        if isinstance(spec, str) and spec.strip():
            continue
        if isinstance(spec, dict) and isinstance(spec.get("from"), str) and spec["from"].strip():
            _only(spec, ("from", "default"), f"{where} export {name}", (*path, name))
            continue
        raise Fault(f"{where}: export {name} must be an inner reference or {{from, default}}", (*path, name))


def _repeat_body(body: Any, where: str, path: Path) -> None:
    if not isinstance(body, list) or not 1 <= len(body) <= MAX_BODY_STEPS:
        raise Fault(f"{where}: repeat body is a list of 1 to {MAX_BODY_STEPS} steps", path)
    seen: set = set()
    for number, inner in enumerate(body):
        inner_path: Path = (*path, number)
        if not isinstance(inner, dict):
            raise Fault(f"{where}: each step in repeat body starts with id", inner_path)
        _name(inner.get("id"), f"{where}: inner step id", (*inner_path, "id"))
        if inner["id"] in seen:
            raise Fault(f"{where}: two inner steps are called {inner['id']}", (*inner_path, "id"))
        if "repeat" in inner:
            raise Fault(f"{where}: nested repeat loops are not allowed", (*inner_path, "repeat"))
        if "approval" in inner:
            raise Fault(f"{where}: approval steps are not allowed inside repeat body", (*inner_path, "approval"))
        seen.add(inner["id"])
        _step(inner, inner_path)


_SIGNAL_SOURCES = ("composio", "connector", "webhook_signal")
_SIGNAL_TIMEOUT_MODES = ("fail", "continue")
_SIGNAL_MIN_SECONDS = 60
_SIGNAL_MAX_SECONDS = 30 * 86400


def _wait_for_signal(step: Step, where: str, path: Path) -> None:
    sig, here = step["wait_for_signal"], (*path, "wait_for_signal")
    if not isinstance(sig, dict):
        raise Fault(f"{where}: wait_for_signal needs source, event, correlation_key, and timeout", here)
    _only(sig, ("source", "event", "correlation_key", "timeout", "on_timeout"), f"{where} wait_for_signal", here)
    for required in ("source", "event", "correlation_key", "timeout"):
        if required not in sig:
            raise Fault(f"{where}: wait_for_signal needs {required}", here)
    if sig["source"] not in _SIGNAL_SOURCES:
        raise Fault(f"{where}: source must be one of {', '.join(_SIGNAL_SOURCES)}", (*here, "source"))
    _text(sig["event"], f"{where}: event", (*here, "event"))
    if len(sig["event"]) > 255:
        raise Fault(f"{where}: event exceeds 255 characters", (*here, "event"))
    _text(sig["correlation_key"], f"{where}: correlation_key", (*here, "correlation_key"))
    _length(sig["timeout"], f"{where}: timeout", (*here, "timeout"))
    match = LENGTH.fullmatch(sig["timeout"])
    total = int(match.group(1)) * SECONDS[match.group(2)] if match else 0
    if not _SIGNAL_MIN_SECONDS <= total <= _SIGNAL_MAX_SECONDS:
        raise Fault(f"{where}: timeout must be between 1m and 30d", (*here, "timeout"))
    if "on_timeout" in sig and sig["on_timeout"] not in _SIGNAL_TIMEOUT_MODES:
        raise Fault(f"{where}: on_timeout must be fail or continue", (*here, "on_timeout"))


_KIND_CHECKS = {
    "agent": _agent, "people": _people, "check": _check, "approval": _approval,
    "wait": _wait, "wait_for_signal": _wait_for_signal, "tell": _tell, "transform": _transform, "repeat": _repeat,
}


def _from(people: Any, where: str, path: Path) -> None:
    if not isinstance(people, list) or not people or not all(isinstance(one, str) for one in people):
        raise Fault(f"{where} is a list, such as [role:admin]", path)
    if len(set(people)) != len(people):
        raise Fault(f"{where} names the same people twice", path)
    for number, one in enumerate(people):
        sort, _, name = one.partition(":")
        if not (sort == "role" and name in ROLES or sort == "person" and _EMAIL.fullmatch(name) or sort == "group" and _is_a_group(name)):
            raise Fault(f"{where}: {one!r} is not role: and one of {', '.join(ROLES)}, or person: and an email, or group: and its name",
                        (*path, number))


def _is_a_group(name: str) -> bool:
    """As ``core.auth.person_groups`` keeps one. A name with a sign that fills in a value, or that a card marks, is none."""
    return 0 < len(name) <= MAX_GROUP and name == name.strip() and name.isprintable() and "${" not in name


def _length(value: Any, where: str, path: Path) -> None:
    if not isinstance(value, str) or not LENGTH.fullmatch(value):
        raise Fault(f"{where} is a length of time, such as 30m, 4h or 2d", path)


def _name(value: Any, where: str, path: Path) -> None:
    if not isinstance(value, str) or not NAME.fullmatch(value):
        raise Fault(f"{where} is small letters, numbers and dashes, at most {MAX_NAME}, and starts with a letter", path)


def _field_name(value: Any, where: str, path: Path) -> None:
    if not isinstance(value, str) or not FIELD_NAME.fullmatch(value):
        raise Fault(f"{where} is small letters, numbers, underscores and dashes, at most {MAX_NAME}, and starts with a letter", path)


def _text(value: Any, where: str, path: Path) -> None:
    if not isinstance(value, str) or not value.strip():
        raise Fault(f"{where} is missing, or is not text", path)
    if len(value) > MAX_TEXT:
        raise Fault(f"{where} is over {MAX_TEXT} characters", path)


def _only(value: Dict[str, Any], allowed: Collection[str], where: str, path: Path) -> None:
    unknown: List[Any] = [one for one in value if one not in allowed]
    if unknown:
        raise Fault(f"{where} has no field called {unknown[0]}", (*path, unknown[0]))
