"""When a step runs. A rule is one fact and one comparison, or ``all`` / ``any`` of a list of rules."""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, List, Tuple

from services.workflow_engine.format import kinds
from services.workflow_engine.format.errors import Path, WrongType
from services.workflow_engine.format.safe_regex import UnsafePatternError, compile_pattern, matches as safe_matches
from services.workflow_engine.format.values import in_text

Rule = Dict[str, Any]
_VALID_TYPES = frozenset({"text", "number", "yes/no", "time", "list", "object", "null"})


def _strict_eq(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if _same_number(a, b):
        return True
    return type(a) is type(b) and a == b


def _contains(a: Any, b: Any) -> bool:
    if isinstance(a, str) and isinstance(b, str):
        return b in a
    if isinstance(a, list):
        return any(_strict_eq(one, b) for one in a)
    return False


def _is_type(value: Any, name: str) -> bool:
    if name == "null":
        return value is None
    if name == "yes/no":
        return isinstance(value, bool)
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if name == "text":
        return isinstance(value, str)
    if name == "time":
        if not isinstance(value, str):
            return False
        try:
            kinds.as_time(value)
            return True
        except ValueError:
            return False
    if name == "list":
        return isinstance(value, list)
    if name == "object":
        return isinstance(value, dict)
    return False


COMPARE: Dict[str, Callable[[Any, Any], bool]] = {
    "in": lambda a, b: any(type(a) is type(one) and a == one or _same_number(a, one) for one in b),
    "not_in": lambda a, b: not COMPARE["in"](a, b),
    "eq": _strict_eq,
    "neq": lambda a, b: not _strict_eq(a, b),
    "over": lambda a, b: a > b, "under": lambda a, b: a < b,
    "at_least": lambda a, b: a >= b, "at_most": lambda a, b: a <= b,
    "empty": lambda a, b: (len(a) == 0) is b,
    "contains": _contains,
    "not_contains": lambda a, b: not _contains(a, b),
    "starts_with": lambda a, b: isinstance(a, str) and isinstance(b, str) and a.startswith(b),
    "ends_with": lambda a, b: isinstance(a, str) and isinstance(b, str) and a.endswith(b),
    "matches": lambda a, b: safe_matches(b, a),
    "is_type": _is_type,
}
LISTED, SIZED = ("in", "not_in"), ("over", "under", "at_least", "at_most")
EQUALITY = ("eq", "neq")
CONTAINMENT = ("contains", "not_contains")
TEXT_OPS = ("starts_with", "ends_with", "matches")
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


def _is_text_like(kind: Any) -> bool:
    if kind == kinds.TEXT:
        return True
    return isinstance(kind, dict) and kinds.ONE_OF in kind and all(isinstance(v, str) for v in kind[kinds.ONE_OF])


def _check_listed(value: Any, kind: Any, where: str, path: Path) -> None:
    if not isinstance(value, list) or not value:
        raise WrongType(f"{where} needs a list", path)
    for each in value:
        kinds.fit(each, kind, where, path)


def _check_sized(value: Any, kind: Any, where: str, path: Path) -> None:
    if kind not in kinds.ORDERED:
        raise WrongType(f"{where}: only a number or a time can be compared this way, and it is {kinds.said(kind)}", path)
    kinds.fit(value, kind, where, path)


def _check_equality(word: str, value: Any, kind: Any, where: str, path: Path) -> None:
    if (isinstance(kind, dict) and kinds.LIST_OF in kind) or kind == kinds.JSON:
        raise WrongType(f"{where}: {word} needs a plain value, and it is {kinds.said(kind)}", path)
    kinds.fit(value, kind, where, path)


def _check_containment(word: str, value: Any, kind: Any, where: str, path: Path) -> None:
    if _is_text_like(kind):
        kinds.fit(value, kinds.TEXT, where, path)
    elif isinstance(kind, dict) and kinds.LIST_OF in kind:
        kinds.fit(value, kind[kinds.LIST_OF], where, path)
    else:
        raise WrongType(f"{where}: {word} needs text or a list, and it is {kinds.said(kind)}", path)


def _check_text_op(word: str, value: Any, kind: Any, where: str, path: Path) -> None:
    if not _is_text_like(kind):
        raise WrongType(f"{where}: {word} needs text, and it is {kinds.said(kind)}", path)
    kinds.fit(value, kinds.TEXT, where, path)
    if word == "matches":
        try:
            compile_pattern(value)
        except UnsafePatternError as problem:
            raise WrongType(f"{where}: {problem}", path) from problem


def _check_one(word: str, value: Any, kind: Any, where: str, path: Path) -> None:
    if word in LISTED:
        _check_listed(value, kind, where, path)
        return
    if word in SIZED:
        _check_sized(value, kind, where, path)
        return
    if word in EQUALITY:
        _check_equality(word, value, kind, where, path)
        return
    if word in CONTAINMENT:
        _check_containment(word, value, kind, where, path)
        return
    if word in TEXT_OPS:
        _check_text_op(word, value, kind, where, path)
        return
    if word == "is_type":
        if value not in _VALID_TYPES:
            raise WrongType(f"{where}: is_type expects one of {', '.join(sorted(_VALID_TYPES))}", path)
        return
    if not (isinstance(kind, dict) and kinds.LIST_OF in kind and isinstance(value, bool)):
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
