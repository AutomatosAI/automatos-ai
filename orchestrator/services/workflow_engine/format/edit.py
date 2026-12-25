"""PRD-320 US-206: change one value of a file, and leave every other letter as it was, comments and spacing included.

Only the values that ``editable`` lists: a title, a number, a time, how long, and who. Anything else is asked of Auto."""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterator, List, Tuple

import yaml

from services.workflow_engine.format import kinds, rules
from services.workflow_engine.format.errors import BadWorkflow, Path
from services.workflow_engine.format.reader import node_at, read
from services.workflow_engine.format.spec import REF, Body, Step

TITLE, NUMBER, LENGTH, TIME, WHO = "title", "number", "length", "time", "who"
_WORDS = {"over": "More than", "under": "Less than", "at_least": "At least", "at_most": "At most"}


@dataclass(frozen=True)
class Editable:
    """One value that a person can change on the picture: where it is, what it is called there, and how it is asked for."""

    path: Tuple[Any, ...]
    label: str
    kind: str
    value: Any


class CannotEdit(ValueError):
    """This value cannot be changed on its own."""


def editable(body: Body) -> Dict[str, List[Dict[str, Any]]]:
    """What can be changed on each step, by its id, and on the workflow itself, under an empty id."""
    found = {"": [Editable(("title",), "Title", TITLE, body["title"])]}
    for number, step in enumerate(body["steps"]):
        found[step["id"]] = list(_of(step, ("steps", number)))
    return {one: [{**asdict(each), "path": list(each.path)} for each in some] for one, some in found.items()}


def _of(step: Step, path: Path) -> Iterator[Editable]:
    yield Editable((*path, "title"), "Title", TITLE, step["title"])
    yield from _of_approval(step.get("approval", []), (*path, "approval"))
    for field, label in (("people", "Who may do it"), ("tell", "Who is told")):
        yield from (Editable((*path, field, spot), label, WHO, who) for spot, who in enumerate(step.get(field, [])))
    for field, label in (("valid_for", "How long a yes counts"), ("give_up_after", "Gives up after")):
        if field in step:
            yield Editable((*path, field), label, LENGTH, step[field])
    for field, label, kind in (("for", "How long", LENGTH), ("until", "Until", TIME), ("no_later_than", "No later than", TIME)):
        if field in step.get("wait", {}) and not REF.search(step["wait"][field]):
            yield Editable((*path, "wait", field), label, kind, step["wait"][field])
    for field in ("when", "until", "expect"):
        if field in step:
            yield from _of_rule(step[field], (*path, field))


def _of_approval(approval: List[Dict[str, Any]], path: Path) -> Iterator[Editable]:
    for number, source in enumerate(approval):
        here = (*path, number)
        if "count" in source:
            yield Editable((*here, "count"), "How many people", NUMBER, source["count"])
        yield from (Editable((*here, sort, spot), "Who may say yes", WHO, who)
                    for sort in ("from", "one_from_each") for spot, who in enumerate(source.get(sort, ())))
        for field in ("approved_when", "refused_when"):
            if field in source:
                yield from _of_rule(source[field], (*here, field))


def _of_rule(rule: Any, path: Path) -> Iterator[Editable]:
    for here, one in rules.comparisons(rule, path=path):
        word = rules.word_of(one)
        if word in rules.SIZED:
            fact = one["fact"].replace(".", ": ").replace("-", " ")
            yield Editable((*here, word), f"{_WORDS[word]} ({fact})", TIME if isinstance(one[word], str) else NUMBER, one[word])


def change(text: str, path: Path, value: Any) -> str:
    """``text`` with the one value at ``path`` replaced. The caller parses what comes back, as it does any other file."""
    body = read(text)[0]
    allowed = {tuple(one["path"]): one for some in editable(body).values() for one in some}
    if tuple(path) not in allowed:
        raise CannotEdit("This cannot be changed on the picture. Ask Auto, or change the file.")
    _fits(allowed[tuple(path)], value)
    node = node_at(text, path)
    if node.style in ("|", ">"):
        raise CannotEdit("This is written over more than one line. Change it in the file.")
    wanted = copy.deepcopy(body)
    at = wanted
    for key in path[:-1]:
        at = at[key]
    at[path[-1]] = value
    for written in _ways_to_write(value, node.style):
        new = text[:node.start_mark.index] + written + text[node.end_mark.index:]
        if _says(new, wanted):
            return new
    raise CannotEdit("This cannot be written here. Change it in the file.")


def _fits(one: Dict[str, Any], value: Any) -> None:
    wanted = kinds.NUMBER if one["kind"] == NUMBER else kinds.TEXT
    kinds.fit(value, wanted, one["label"])


def _ways_to_write(value: Any, style: Any) -> List[str]:
    """As it was written before if that says the same, and else in quotes."""
    if not isinstance(value, str):
        return [json.dumps(value)]
    quoted = json.dumps(value, ensure_ascii=False)
    return [quoted] if style == '"' else ["'" + value.replace("'", "''") + "'", quoted] if style == "'" else [value, quoted]


def _says(text: str, wanted: Body) -> bool:
    try:
        return read(text)[0] == wanted
    except (BadWorkflow, yaml.YAMLError):
        return False
