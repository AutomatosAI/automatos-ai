"""Each yes that an approval asks people for. The engine, the picture and the comparison all read an approval through here."""
from __future__ import annotations

from typing import Any, List, Mapping, NamedTuple, Sequence, Tuple


class Ask(NamedTuple):
    """``count`` yeses, each from another person that ``who`` means. ``part`` names it among the parts of its approval."""

    part: str
    who: Tuple[str, ...]
    count: int
    asker_may: bool


def asks(approval: Sequence[Mapping[str, Any]]) -> List[Ask]:
    """``one_from_each`` is one yes for each that it lists. All the yeses of an approval are from different people."""
    found: List[Ask] = []
    for number, source in enumerate(approval):
        asker_may = bool(source.get("requester_may_approve"))
        if "from" in source:
            found.append(Ask(str(number), tuple(source["from"]), source.get("count", 1), asker_may))
        found += [Ask(f"{number}.{spot}", (who,), 1, asker_may) for spot, who in enumerate(source.get("one_from_each", ()))]
    return found
