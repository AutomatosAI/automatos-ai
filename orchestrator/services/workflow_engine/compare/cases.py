"""Follow a workflow for a made-up case: which steps run when its rules see these values. Nothing is started and no model is asked."""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import cached_property
from typing import Any, Callable, Collection, Dict, Iterator, List, Mapping, Optional, Set, Tuple

from services.workflow_engine.format import Graph, kinds, rules
from services.workflow_engine.format.meaning import kind_at
from services.workflow_engine.format.spec import Body, Catalogue

# One value for each question, by its key.
Case = Dict[str, Any]
SOMETHING_ELSE = "something else"
_SORTS = {kinds.YES_NO: "yes/no", kinds.NUMBER: "number", kinds.TIME: "time"}


@dataclass
class Question:
    """Something that a rule looks at, and the values that are worth trying: one on each side of every line a rule draws.
    They are worked out once, so every rule has to be read before."""

    path: str
    kind: Any
    named: List[Any] = field(default_factory=list)

    @property
    def key(self) -> str:
        return key_of(self.path, self.kind)

    @cached_property
    def values(self) -> List[Any]:
        if self.kind == kinds.YES_NO:
            return [True, False]
        if isinstance(self.kind, Mapping) and kinds.ONE_OF in self.kind:
            return _different([*self.kind[kinds.ONE_OF], *self.named])
        if isinstance(self.kind, Mapping):
            return [[], [SOMETHING_ELSE]]
        if self.kind in kinds.ORDERED:
            return _around(self.named, timed=self.kind == kinds.TIME)
        return _different([*self.named, SOMETHING_ELSE])


def key_of(path: str, kind: Any) -> str:
    """A fact whose kind was changed is another question: nothing says that its old values go with its new ones."""
    return f"{path} {'words' if isinstance(kind, Mapping) and kinds.ONE_OF in kind else _SORTS.get(str(kind), 'words')}"


def _different(values: List[Any]) -> List[Any]:
    return list({(type(one), one): one for one in values}.values())


def _around(named: List[Any], *, timed: bool) -> List[Any]:
    """Each value that a rule names, one between each two of them, and one on either side of them all."""
    if not named:
        return ["2026-01-01T00:00:00+00:00", "2026-01-02T00:00:00+00:00"] if timed else [0, 1]
    found = sorted({kinds.as_time(one) for one in named} if timed else set(named))
    aside: Any = timedelta(hours=1) if timed else 1
    between = [one + (other - one) / 2 for one, other in zip(found, found[1:])]
    values = sorted([found[0] - aside, *found, *between, found[-1] + aside])
    return [one.isoformat() if isinstance(one, datetime) else one for one in values]


class Paths:
    """One workflow, and the way that a case takes through it."""

    def __init__(self, body: Body, catalogue: Catalogue) -> None:
        self.body, self.catalogue, self.graph = body, catalogue, Graph(body)
        self._keys: Dict[str, str] = {}

    def key(self, path: str) -> str:
        if path not in self._keys:
            self._keys[path] = key_of(path, kind_at(self.body, self.graph, self.catalogue, path))
        return self._keys[path]

    def questions(self, steps: Optional[Collection[str]] = None) -> Dict[str, Question]:
        """What the rules of these steps look at, by key."""
        found: Dict[str, Question] = {}
        for one in self.graph.order:
            step = self.graph.steps[one]
            if "when" not in step or steps is not None and one not in steps:
                continue
            for _, rule in rules.comparisons(step["when"]):
                word = rules.word_of(rule)
                asked = Question(rule["fact"], kind_at(self.body, self.graph, self.catalogue, rule["fact"]))
                want = rule[word]
                entry = found.setdefault(asked.key, asked)
                if word in ("empty", "is_type", "matches"):
                    continue
                entry.named.extend(want if isinstance(want, list) else [want])
        return found

    def ran(self, look_up: Callable[[str], Any], steps: Optional[Collection[str]] = None) -> Set[str]:
        """The steps that run, as the engine decides it (``move._is_off``). ``steps``: follow only these."""
        found: Set[str] = set()
        for one in self.graph.order:
            step = self.graph.steps[one]
            after = step.get("after", [])
            if steps is not None and one not in steps or after and not any(other in found for other in after):
                continue
            if "when" not in step or rules.holds(step["when"], look_up):
                found.add(one)
        return found

    def ran_in(self, case: Case, steps: Optional[Collection[str]] = None) -> Set[str]:
        return self.ran(lambda path: case[self.key(path)], steps)


def every(questions: Mapping[str, Question], most: int) -> Optional[Iterator[Case]]:
    """Each case that these questions can make, or None when there are more than ``most``."""
    values = [one.values for one in questions.values()]
    count = 1
    for some in values:
        count *= len(some)
    if count > most:
        return None
    return (dict(zip(questions, some)) for some in itertools.product(*values))


def together(one: Mapping[str, Question], other: Mapping[str, Question]) -> Dict[str, Question]:
    """The questions of two versions. Where both ask the same, the values of both are worth trying."""
    return {key: Question(asked.path, _both(asked.kind, other[key].kind) if key in other and key in one else asked.kind,
                          [*asked.named, *(other[key].named if key in other and key in one else [])])
            for key, asked in {**other, **one}.items()}


def _both(kind: Any, other: Any) -> Any:
    if isinstance(kind, Mapping) and isinstance(other, Mapping) and kinds.ONE_OF in kind and kinds.ONE_OF in other:
        return {kinds.ONE_OF: _different([*kind[kinds.ONE_OF], *other[kinds.ONE_OF]])}
    return kind


def follow(body: Body, catalogue: Catalogue, given: Mapping[str, Any]) -> Tuple[List[Question], Case, Set[str]]:
    """What if: the questions that matter on the way that ``given`` takes, each one's value (the first that is worth trying
    when it is not given), and the steps that run."""
    paths = Paths(body, catalogue)
    asked: Dict[str, Question] = {}
    questions = paths.questions()
    case: Case = {}

    def look_up(path: str) -> Any:
        question = questions[paths.key(path)]
        asked.setdefault(path, question)
        case[path] = kinds.fit(given[path], question.kind, path) if path in given else question.values[0]
        return case[path]
    ran = paths.ran(look_up)
    return list(asked.values()), case, ran
