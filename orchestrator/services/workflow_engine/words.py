"""The engine's sentences about who and how long. Drawn from the file by code, never by a model."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Collection, Dict, Iterable, List

from services.workflow_engine.format.asks import asks

_ROLE = {"owner": "an owner", "admin": "an owner or admin", "editor": "anyone who can edit", "viewer": "anyone here"}
_ROLES = {"owner": "owners", "admin": "owners or admins", "editor": "people who can edit", "viewer": "people here"}
_ALL = {"owner": "all owners", "admin": "all owners and admins", "editor": "everyone who can edit", "viewer": "everyone here"}
_UNITS = {"s": "second", "m": "minute", "h": "hour", "d": "day"}


def listed(words: Collection[str], last: str = "and") -> str:
    """``a, b and c``."""
    *most, end = list(words) or [""]
    return f"{', '.join(most)} {last} {end}" if most else end


def someone(source: str) -> str:
    sort, _, name = source.partition(":")
    return _ROLE[name] if sort == "role" else f"someone in the group {name}" if sort == "group" else name


def some(sources: Iterable[str], count: int = 1) -> str:
    """Who ``from`` means, in words: ``an owner or admin``, ``2 different owners or admins``."""
    sources = list(sources)
    if count == 1:
        return listed([someone(one) for one in sources], "or")
    if all(one.startswith("person:") for one in sources):
        return f"{count} of {listed([someone(one) for one in sources], 'and')}"
    return f"{count} different {listed([_people_of(one) for one in sources], 'or')}"


def _people_of(source: str) -> str:
    sort, _, name = source.partition(":")
    return _ROLES[name] if sort == "role" else f"people in the group {name}" if sort == "group" else name


def all_of(source: str) -> str:
    """Who a message goes to: all of them, where ``someone`` is one of them."""
    sort, _, name = source.partition(":")
    return _ALL[name] if sort == "role" else f"everyone in the group {name}" if sort == "group" else name


def everyone(approval: List[Dict[str, Any]]) -> str:
    """All that an approval asks for."""
    return listed([some(ask.who, ask.count) for ask in asks(approval)])


def moment(when: datetime) -> str:
    """``4 Jan 2027, 09:00 UTC``, in the zone it was given in."""
    ahead = when.strftime("%z")
    return f"{when.day} {when:%b %Y, %H:%M} UTC{f'{ahead[:3]}:{ahead[3:5]}' if when.utcoffset() else ''}"


def length(text: str) -> str:
    """``4h`` as ``4 hours``."""
    number, unit = int(text[:-1]), _UNITS[text[-1]]
    return f"{number} {unit}" if number == 1 else f"{number} {unit}s"


def plain(name: str) -> str:
    return name.replace("-", " ").replace("_", " ")


def path_in_words(path: str) -> str:
    """``build.version`` as ``build: version``, so it is never taken for the version that another step gave."""
    return ": ".join(plain(part) for part in path.split("."))
