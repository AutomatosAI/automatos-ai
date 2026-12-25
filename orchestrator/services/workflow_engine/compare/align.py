"""Which step of an old version is which step of the new one. A step's id is only its name in the file, so a step that got another
id is still the same step, and what it needs is still compared."""
from __future__ import annotations

from typing import Any, Callable, Dict, List

from services.workflow_engine.format.graph import by_id
from services.workflow_engine.format.spec import REF, Body, Step, kind_of

# The first that finds one wins: the same words on the same kind of step, then the same check.
_ALIKE: List[Callable[[Step], Any]] = [lambda step: (kind_of(step), step["title"]), lambda step: step.get("check", step["id"])]


def with_the_new_ids(old: Body, new: Body) -> Body:
    """``old``, with each step under the id that it has in ``new``."""
    was, now = by_id(old), by_id(new)
    names: Dict[str, str] = {}
    for alike in _ALIKE:
        for one in [one for one in was if one not in now and one not in names]:
            found = [other for other in now if other not in was and other not in names.values() and alike(now[other]) == alike(was[one])]
            if len(found) == 1:
                names[one] = found[0]
    return {**old, "steps": [_renamed(step, names) for step in old["steps"]]} if names else old


def _renamed(step: Step, names: Dict[str, str]) -> Step:
    def path(text: str) -> str:
        first, dot, rest = text.partition(".")
        return names.get(first, first) + dot + rest

    def value(one: Any) -> Any:
        if isinstance(one, dict):
            return {key: path(each) if key == "fact" else value(each) for key, each in one.items()}
        if isinstance(one, list):
            return [value(each) for each in one]
        return REF.sub(lambda found: f"${{{path(found.group(1))}}}", one) if isinstance(one, str) else one
    own = {key: value(each) for key, each in step.items()}
    own.update({key: names.get(step[key], step[key]) for key in ("id", "undoes") if key in step})
    if "after" in step:
        own["after"] = [names.get(one, one) for one in step["after"]]
    return own
