"""In which cases something is so, in words: ``, when amount is over 100 and at most 5000 and kind is normal``."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Collection, Dict, List, Mapping, Optional, Set

from services.workflow_engine import words
from services.workflow_engine.compare.cases import SOMETHING_ELSE, Case, Question
from services.workflow_engine.format import kinds
from services.workflow_engine.format.values import in_text


def in_which(found: Set[int], cases: List[Case], questions: Mapping[str, Question]) -> str:
    """Nothing when it is all of them. Else what is true of these cases and of no other, or each fact that has a part in it."""
    if len(found) == len(cases):
        return ""
    told = {key: {str(cases[number][key]) for number in found} for key in questions}
    if found == {number for number, case in enumerate(cases) if all(str(case[key]) in told[key] for key in told)}:
        said = {key: _values_in_words(questions[key], told[key]) for key in told if _tells(told[key], key, cases)}
        if said and all(said.values()):
            return f", when {words.listed([f'{words.path_in_words(questions[key].path)} is {values}' for key, values in said.items()])}"
    parts = [words.path_in_words(question.path) for key, question in questions.items() if _matters(key, found, cases)]
    return f", depending on {words.listed(parts)}" if parts else ", in some cases"


def _tells(told: Set[str], key: str, cases: List[Case]) -> bool:
    """Whether some case has another value for it."""
    return any(str(case[key]) not in told for case in cases)


def _values_in_words(question: Question, told: Collection[str]) -> Optional[str]:
    values = question.values
    if question.kind in kinds.ORDERED:
        return _range(question, [number for number, one in enumerate(values) if str(one) in told])
    if SOMETHING_ELSE in told:
        others = [in_text(one) for one in values if str(one) not in told]
        return f"not {words.listed(others, 'or')}" if others else None
    return words.listed([in_text(one) for one in values if str(one) in told], "or")


def _range(question: Question, at: List[int]) -> Optional[str]:
    """The values worth trying are, in order, one below, each line that a rule draws with one between, and one above. So those with
    an odd number are the lines themselves."""
    values, (first, last) = question.values, (at[0], at[-1])
    if last - first + 1 != len(at):
        return None
    if first == last and first % 2:
        return _said(question, values[first])
    low = [] if first == 0 else [f"{'at least' if first % 2 else 'over'} {_said(question, values[first if first % 2 else first - 1])}"]
    high = [] if last == len(values) - 1 else [f"{'at most' if last % 2 else 'under'} {_said(question, values[last if last % 2 else last + 1])}"]
    return " and ".join([*low, *high]) or None


def _said(question: Question, value: Any) -> str:
    return words.moment(kinds.as_time(value)) if question.kind == kinds.TIME else in_text(value)


def _matters(key: str, found: Set[int], cases: List[Case]) -> bool:
    """Whether two cases that differ in nothing else are told apart by it."""
    seen: Dict[Any, Set[bool]] = defaultdict(set)
    for number, case in enumerate(cases):
        seen[tuple(str(value) for other, value in case.items() if other != key)].add(number in found)
    return any(len(both) == 2 for both in seen.values())
