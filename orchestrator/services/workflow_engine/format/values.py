"""Fill in ``${...}`` from what a run knows."""
from __future__ import annotations

from typing import Any, Mapping

from services.workflow_engine.format.errors import MissingFact
from services.workflow_engine.format.spec import LENGTH, REF, SECONDS


def look_up(path: str, facts: Mapping[str, Any]) -> Any:
    value: Any = facts
    for part in path.split("."):
        if not isinstance(value, Mapping) or part not in value:
            raise MissingFact(f"this run does not know {path}")
        value = value[part]
    return value


def fill(value: Any, facts: Mapping[str, Any]) -> Any:
    """``value`` with each ``${...}`` replaced, once: what a fact holds is never read as a reference itself. A lone
    ``${...}`` keeps its type, so a list stays a list."""
    if isinstance(value, Mapping):
        return {key: fill(one, facts) for key, one in value.items()}
    if isinstance(value, list):
        return [fill(one, facts) for one in value]
    if not isinstance(value, str):
        return value
    if alone := REF.fullmatch(value):
        return look_up(alone.group(1), facts)
    return REF.sub(lambda found: in_text(look_up(found.group(1), facts)), value)


def in_text(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, Mapping):
        return ", ".join(f"{name}: {in_text(one)}" for name, one in value.items())
    if isinstance(value, list):
        return ("\n" if any(isinstance(one, Mapping) for one in value) else ", ").join(in_text(one) for one in value)
    return str(value)


def seconds(text: str) -> int:
    """``90m`` as seconds."""
    found = LENGTH.fullmatch(text)
    if found is None:
        raise ValueError(f"{text!r} is not a length of time")
    return int(found.group(1)) * SECONDS[found.group(2)]
