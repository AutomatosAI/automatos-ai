"""PRD-320 US-206: change one value of a file, and leave every other letter as it was, comments and spacing included.

Only the values that ``editable`` lists: a title, a number, a time, how long, and who. Anything else is asked of Auto."""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple

import yaml

from services.workflow_engine.approval_independence import (
    classify_step_sensitivity,
    is_org_locked,
    org_lock_reason,
    resolve_slot_independence,
)
from services.workflow_engine.format import kinds, rules
from services.workflow_engine.format.errors import BadWorkflow, Path
from services.workflow_engine.format.reader import node_at, read
from services.workflow_engine.format.spec import REF, Body, Catalogue, Step

TITLE, NUMBER, LENGTH, TIME, WHO, BOOLEAN = "title", "number", "length", "time", "who", "boolean"
_WORDS = {"over": "More than", "under": "Less than", "at_least": "At least", "at_most": "At most"}
INDEPENDENT_APPROVER_LABEL = "Require independent approver (different person from requester)"


@dataclass(frozen=True)
class Editable:
    """One value that a person can change on the picture: where it is, what it is called there, and how it is asked for."""

    path: Tuple[Any, ...]
    label: str
    kind: str
    value: Any
    invert: bool = False
    locked: bool = False
    lock_reason: Optional[str] = None


class CannotEdit(ValueError):
    """This value cannot be changed on its own."""


def _serialize_editable(each: Editable) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "path": list(each.path),
        "label": each.label,
        "kind": each.kind,
        "value": each.value,
    }
    if each.invert:
        out["invert"] = True
    if each.locked:
        out["locked"] = True
    if each.lock_reason:
        out["lock_reason"] = each.lock_reason
    return out


def editable(
    body: Body,
    *,
    checks: Optional[Catalogue] = None,
    org_lock: Optional[str] = None,
    workspace_policy: str = "separate",
    has_explicit_policy: bool = False,
) -> Dict[str, List[Dict[str, Any]]]:
    """What can be changed on each step, by its id, and on the workflow itself, under an empty id."""
    found = {"": [Editable(("title",), "Title", TITLE, body["title"])]}
    for number, step in enumerate(body["steps"]):
        found[step["id"]] = list(_of(
            body, step, ("steps", number), checks=checks, org_lock=org_lock,
            workspace_policy=workspace_policy, has_explicit_policy=has_explicit_policy,
        ))
    return {one: [_serialize_editable(each) for each in some] for one, some in found.items()}


def _of(
    body: Body,
    step: Step,
    path: Path,
    *,
    checks: Optional[Catalogue] = None,
    org_lock: Optional[str] = None,
    workspace_policy: str = "separate",
    has_explicit_policy: bool = False,
) -> Iterator[Editable]:
    yield Editable((*path, "title"), "Title", TITLE, step["title"])
    yield from _of_approval(
        body, step, step.get("approval", []), (*path, "approval"), checks=checks, org_lock=org_lock,
        workspace_policy=workspace_policy, has_explicit_policy=has_explicit_policy,
    )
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


def _of_approval(
    body: Body,
    step: Step,
    approval: List[Dict[str, Any]],
    path: Path,
    *,
    checks: Optional[Catalogue] = None,
    org_lock: Optional[str] = None,
    workspace_policy: str = "separate",
    has_explicit_policy: bool = False,
) -> Iterator[Editable]:
    sensitivity = classify_step_sensitivity(body, step, checks) if approval else "standard"
    locked = is_org_locked(sensitivity, org_lock) if approval else False
    reason = org_lock_reason(sensitivity, org_lock) if locked else None
    for number, source in enumerate(approval):
        here = (*path, number)
        if "count" in source:
            yield Editable((*here, "count"), "How many people", NUMBER, source["count"])
        yield from (Editable((*here, sort, spot), "Who may say yes", WHO, who)
                    for sort in ("from", "one_from_each") for spot, who in enumerate(source.get(sort, ())))
        if "from" in source or "one_from_each" in source:
            explicit_val = source["requester_may_approve"] if "requester_may_approve" in source else None
            decision = resolve_slot_independence(
                body,
                step,
                explicit_asker_may=explicit_val,
                workspace_policy=workspace_policy,
                has_explicit_policy=has_explicit_policy,
                checks=checks,
                org_lock=org_lock,
            )
            yield Editable(
                (*here, "requester_may_approve"),
                INDEPENDENT_APPROVER_LABEL,
                BOOLEAN,
                decision.asker_may,
                invert=True,
                locked=locked,
                lock_reason=reason,
            )
        for field in ("approved_when", "refused_when"):
            if field in source:
                yield from _of_rule(source[field], (*here, field))


def _of_rule(rule: Any, path: Path) -> Iterator[Editable]:
    for here, one in rules.comparisons(rule, path=path):
        word = rules.word_of(one)
        if word in rules.SIZED:
            fact = one["fact"].replace(".", ": ").replace("-", " ")
            yield Editable((*here, word), f"{_WORDS[word]} ({fact})", TIME if isinstance(one[word], str) else NUMBER, one[word])


def change(
    text: str,
    path: Path,
    value: Any,
    *,
    checks: Optional[Catalogue] = None,
    org_lock: Optional[str] = None,
    workspace_policy: str = "separate",
    has_explicit_policy: bool = False,
) -> str:
    """``text`` with the one value at ``path`` replaced (or inserted if omitted). The caller parses what comes back."""
    body = read(text)[0]
    allowed = {
        tuple(one["path"]): one
        for some in editable(
            body, checks=checks, org_lock=org_lock,
            workspace_policy=workspace_policy, has_explicit_policy=has_explicit_policy,
        ).values()
        for one in some
    }
    if tuple(path) not in allowed:
        raise CannotEdit("This cannot be changed on the picture. Ask Auto, or change the file.")
    meta = allowed[tuple(path)]
    _fits(meta, value)
    if meta.get("locked") and value is True:
        raise CannotEdit(meta.get("lock_reason") or "Locked by organisation policy.")
    wanted = copy.deepcopy(body)
    at = wanted
    for key in path[:-1]:
        at = at[key]
    at[path[-1]] = value
    try:
        node = node_at(text, path)
    except StopIteration:
        return _insert_key(text, path, value, wanted)
    if node.style in ("|", ">"):
        raise CannotEdit("This is written over more than one line. Change it in the file.")
    for written in _ways_to_write(value, node.style):
        new = text[:node.start_mark.index] + written + text[node.end_mark.index:]
        if _says(new, wanted):
            return new
    raise CannotEdit("This cannot be written here. Change it in the file.")


def _last_leaf(node: yaml.Node) -> yaml.Node:
    while isinstance(node, yaml.CollectionNode) and not node.flow_style and node.value:
        node = node.value[-1][1] if isinstance(node, yaml.MappingNode) else node.value[-1]
    return node


def _insert_key(text: str, path: Path, value: Any, wanted: Body) -> str:
    """Insert an omitted mapping key cleanly without disturbing any other lines or comments."""
    parent = node_at(text, path[:-1])
    if not isinstance(parent, yaml.MappingNode) or not parent.value:
        raise CannotEdit("This cannot be written here. Change it in the file.")
    key_name = str(path[-1])
    written = json.dumps(value)
    if parent.flow_style:
        close_at = text.rfind("}", parent.start_mark.index, parent.end_mark.index)
        if close_at != -1:
            last_end = parent.value[-1][1].end_mark.index
            head = text[last_end:close_at].split("#", 1)[0]
            if "," in head:
                insert_at = last_end + head.find(",") + 1
                candidate = f"{text[:insert_at]} {key_name}: {written}{text[insert_at:]}"
            else:
                candidate = f"{text[:last_end]}, {key_name}: {written}{text[last_end:]}"
            if _says(candidate, wanted):
                return candidate
    else:
        last_key, last_val = parent.value[-1]
        indent = " " * last_key.start_mark.column
        insert_at = _last_leaf(last_val).end_mark.index
        nl = text.find("\n", insert_at)
        eol = "\r\n" if "\r\n" in text else "\n"
        if nl == -1:
            candidate = f"{text}{eol}{indent}{key_name}: {written}{eol}"
        else:
            line_end = nl - 1 if nl > 0 and text[nl - 1] == "\r" else nl
            candidate = f"{text[:line_end]}{eol}{indent}{key_name}: {written}{text[line_end:]}"
        if _says(candidate, wanted):
            return candidate
    raise CannotEdit("This cannot be written here. Change it in the file.")


def _fits(one: Dict[str, Any], value: Any) -> None:
    if one["kind"] == BOOLEAN:
        wanted = kinds.YES_NO
    elif one["kind"] == NUMBER:
        wanted = kinds.NUMBER
    else:
        wanted = kinds.TEXT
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
