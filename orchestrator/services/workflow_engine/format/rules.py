"""When a step runs. A rule is one fact and one comparison, or ``all`` / ``any`` of a list of rules."""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, List, Tuple

from services.workflow_engine.format import kinds
from services.workflow_engine.format.errors import Path, WrongType
from services.workflow_engine.format.values import in_text

Rule = Dict[str, Any]
COMPARE: Dict[str, Callable[[Any, Any], bool]] = {
    "in": lambda a, b: any(type(a) is type(one) and a == one or _same_number(a, one) for one in b),
    "not_in": lambda a, b: not COMPARE["in"](a, b),
    "over": lambda a, b: a > b, "under": lambda a, b: a < b,
    "at_least": lambda a, b: a >= b, "at_most": lambda a, b: a <= b,
    "empty": lambda a, b: (len(a) == 0) is b,
}
LISTED, SIZED = ("in", "not_in"), ("over", "under", "at_least", "at_most")
GROUPS = ("all", "any")
HELP = f"A rule is one fact and one of {', '.join(COMPARE)}, or all / any of a list of rules"


def _same_number(a: Any, b: Any) -> bool:
    return not isinstance(a, bool) and not isinstance(b, bool) and isinstance(a, (int, float)) and a == b


def comparisons(rule: Any, where: str = "when", path: Path = ("when",)) -> Iterator[Tuple[Path, Rule]]:
    """Each single comparison in ``rule``, with its place. Refuses a rule that is neither one nor a list of them."""
    if not isinstance(rule, dict):
        raise WrongType(f"{where}: {HELP}", path)
    word = next(iter(rule), None)
    if len(rule) == 1 and word in GROUPS:
        if not isinstance(rule[word], list) or not rule[word]:
            raise WrongType(f"{where}: {word} needs a list of rules", (*path, word))
        for number, one in enumerate(rule[word]):
            yield from comparisons(one, where, (*path, word, number))
    elif len(rule) == 2 and isinstance(rule.get("fact"), str) and set(rule) & set(COMPARE):
        yield path, rule
    else:
        raise WrongType(f"{where}: {HELP}. This one has {', '.join(map(str, rule)) or 'nothing'}", path)


def word_of(rule: Rule) -> str:
    return next(word for word in rule if word != "fact")


def check(rule: Rule, kind_at: Callable[[str, Path], Any], where: str, path: Path) -> None:
    """Refuse, before anything runs, a comparison that could never be right."""
    for here, one in comparisons(rule, where, path):
        word = word_of(one)
        _check_one(word, one[word], kind_at(one["fact"], here), f"{where}: {one['fact']} {word}", (*here, word))


def _check_one(word: str, value: Any, kind: Any, where: str, path: Path) -> None:
    if word in LISTED:
        if not isinstance(value, list) or not value:
            raise WrongType(f"{where} needs a list", path)
        for each in value:
            kinds.fit(each, kind, where, path)
    elif word in SIZED:
        if kind not in kinds.ORDERED:
            raise WrongType(f"{where}: only a number or a time can be compared this way, and it is {kinds.said(kind)}", path)
        kinds.fit(value, kind, where, path)
    elif not (isinstance(kind, dict) and kinds.LIST_OF in kind and isinstance(value, bool)):
        raise WrongType(f"{where} is true or false, for a list, and it is {kinds.said(kind)}", path)


def holds(rule: Rule, look_up: Callable[[str], Any]) -> bool:
    # Every fact is looked up, also when the answer is already known: a missing one must not hide.
    if "all" in rule:
        return all([holds(one, look_up) for one in rule["all"]])
    if "any" in rule:
        return any([holds(one, look_up) for one in rule["any"]])
    word = word_of(rule)
    have, want = look_up(rule["fact"]), rule[word]
    if word in SIZED and isinstance(want, str):
        have, want = kinds.as_time(have), kinds.as_time(want)
    return COMPARE[word](have, want)


def seen(rule: Rule, look_up: Callable[[str], Any]) -> List[str]:
    """What each fact in the rule was, for people to read: ``tests: running``."""
    return [f"{one['fact'].split('.')[-1].replace('-', ' ').replace('_', ' ')}: {in_text(look_up(one['fact']))}"
            for _, one in comparisons(rule)]
