"""Whether what has to be approved is still as strict: the same people or fewer who may say yes, as many of them, and as many times."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from services.workflow_engine.format.asks import asks, rules_of, tickets_of
from services.workflow_engine.format.spec import ROLES

# After this many ways to pair the steps, the best one so far is the answer. It can only say too much was lost, never too little.
MOST_TRIES = 500
_TICKET, _RULE = "ticket ", "standing rule "


class Yes(NamedTuple):
    """One yes from one person: who may give it, and whether the person who started the run may."""

    who: Tuple[str, ...]
    asker_may: bool


Needs = List[Yes]


def needs(approval: Sequence[Mapping[str, Any]]) -> Needs:
    """Each yes that an approval step asks for, all from different people, each ticket, and each standing rule. Only the
    same ticket, asked the same, does for a ticket: no person does, and it does for no person. A rule neither."""
    return [*(Yes(ask.who, ask.asker_may) for ask in asks(approval) for _ in range(ask.count)),
            *(Yes((_RULE + name,), False) for name in rules_of(approval)),
            *(Yes((_TICKET + json.dumps([ask.check, ask.given, ask.approved_when], sort_keys=True),), False) for ask in tickets_of(approval))]


def rule_in(yes: Yes) -> Optional[str]:
    """The name of the standing rule, when this yes is one's."""
    return yes.who[0][len(_RULE):] if yes.who[0].startswith(_RULE) else None


def ticket_in(yes: Yes) -> Optional[List[Any]]:
    """The check, its inputs and its rule, when this yes is a ticket's."""
    return json.loads(yes.who[0][len(_TICKET):]) if yes.who[0].startswith(_TICKET) else None


def covers(wide: str, narrow: str) -> bool:
    """Whether everyone in ``narrow`` is in ``wide``. ``role:editor`` is an editor or higher, so it covers ``role:admin``. The lowest
    role is everyone here, and nobody else can answer. Who is in a group is not in the file, so no other role covers one."""
    if narrow.startswith((_TICKET, _RULE)):
        return wide == narrow
    if wide in (narrow, f"role:{ROLES[-1]}"):
        return True
    sort, _, role = wide.partition(":")
    other, _, higher = narrow.partition(":")
    return sort == other == "role" and ROLES.index(higher) <= ROLES.index(role)


def all_covered(wide: Sequence[str], narrow: Sequence[str]) -> bool:
    return all(any(covers(one, other) for one in wide) for other in narrow)


def does_for(new: Yes, old: Yes) -> bool:
    """Whether a yes that is good enough for ``new`` was good enough for ``old``."""
    return all_covered(old.who, new.who) and (old.asker_may or not new.asker_may)


class Match(NamedTuple):
    lost: List[Yes]              # what was asked for, and is not any more
    pairs: Dict[str, str]        # each old approval step, and the new one that does its work


def match(old: Mapping[str, Needs], new: Mapping[str, Needs]) -> Match:
    """Give each old approval step to one new step, whose yeses are from different people as the old one's were. No new yes does
    the work of two old ones. The way that loses the least is the answer."""
    steps = list(old)
    best: Optional[Match] = None
    tries = 0

    def go(number: int, left: Mapping[str, Needs], lost: List[Yes], pairs: Dict[str, str]) -> None:
        nonlocal best, tries
        tries += 1
        if best is not None and (len(lost) >= len(best.lost) or tries > MOST_TRIES):
            return
        if number == len(steps):
            best = Match(lost, pairs)
            return
        one = steps[number]
        for other in sorted(left, key=lambda name: name != one):
            missing, rest = _take(old[one], left[other])
            if len(missing) < len(old[one]):
                go(number + 1, {**left, other: rest}, [*lost, *missing], {**pairs, one: other})
        go(number + 1, left, [*lost, *old[one]], pairs)
    go(0, new, [], {})
    assert best is not None  # the last line of go() always reaches the end once
    return best


def _take(old: Needs, new: Needs) -> Tuple[Needs, Needs]:
    """The old yeses that nothing in ``new`` does the work of, and the new ones that are left."""
    given: Dict[int, int] = {}

    def find(one: int, seen: set) -> bool:
        for number, yes in enumerate(new):
            if number not in seen and does_for(yes, old[one]):
                seen.add(number)
                if number not in given or find(given[number], seen):
                    given[number] = one
                    return True
        return False
    lost = [yes for one, yes in enumerate(old) if not find(one, set())]
    return lost, [yes for number, yes in enumerate(new) if number not in given]
