"""Whether the fields make sense together: names that exist, values of the right kind, and an approval before a change."""
from __future__ import annotations

from functools import partial
from typing import Any, Dict, Iterator, List, Mapping, Tuple

from services.workflow_engine.format import kinds, rules
from services.workflow_engine.format.asks import STANDING_RULE, TICKET, tickets_of
from services.workflow_engine.format.errors import Fault, Path, WrongType
from services.workflow_engine.format.graph import Graph, changes, signed
from services.workflow_engine.format.spec import ITEM, REF, RESERVED, Body, Catalogue, Step


def references(value: Any, path: Path = ()) -> Iterator[Tuple[Path, str]]:
    """Each ``${...}`` in ``value``, and where it is."""
    if isinstance(value, dict):
        for key, one in value.items():
            yield from references(one, (*path, key))
    elif isinstance(value, list):
        for number, one in enumerate(value):
            yield from references(one, (*path, number))
    elif isinstance(value, str):
        for name in REF.findall(value):
            yield path, name


def used_by(step: Step) -> List[Tuple[Path, str]]:
    """Each fact or earlier answer a step uses, in its words, its inputs and its rule."""
    found = list(references(step))
    if "when" in step:
        found += [((*path, "fact"), one["fact"]) for path, one in rules.comparisons(step["when"])]
    return found


FAILED = {"failed": kinds.YES_NO, "error": kinds.TEXT}


def gives(step: Step, catalogue: Catalogue) -> Dict[str, Any]:
    """What a step leaves for the steps after it, and the kind of each part. After a check that may fail, the only thing
    that is sure to be there is whether it did. One that is done for each thing in a list gives the answers of all that were done."""
    if "for_each" in step:
        one = {word: value for word, value in step.items() if word not in ("for_each", "may_fail")}
        return {"answers": {kinds.LIST_OF: {ITEM: kinds.TEXT, **gives(one, catalogue)}}, "done": kinds.NUMBER, "not-done": kinds.NUMBER, **FAILED}
    if step.get("may_fail"):
        return dict(FAILED)
    if "check" in step:
        return dict(catalogue[step["check"]].gives)
    if "agent" in step:
        return step.get("gives", {"text": kinds.TEXT})
    if "people" in step:
        return {**step.get("gives", {}), "by": kinds.TEXT}
    if "tell" in step:
        return {"told": kinds.NUMBER}
    return {"at": kinds.TIME}


def kind_at(body: Body, graph: Graph, catalogue: Catalogue, name: str, where: str = "", path: Path = ()) -> Any:
    """The kind of value that a fact, or a part of an earlier answer, has."""
    first, *rest = name.split(".")
    if first in graph.steps:
        kind: Any = gives(graph.steps[first], catalogue)
        if not rest:
            raise WrongType(f"{where}: say which part of {first} you mean: {', '.join(kind)}", path)
    else:
        kind = kinds.TEXT if first == "about" else body["facts"][first]
    return kinds.part_of(kind, rest, where, path)


def kind_of_item(body: Body, graph: Graph, catalogue: Catalogue, step: Step, where: str = "", path: Path = ()) -> Any:
    """What each thing is that a step is done for."""
    given = step["for_each"]
    if isinstance(given, list):
        kind = kinds.NUMBER if isinstance(given[0], (int, float)) else kinds.TEXT
        kinds.fit(given, {kinds.LIST_OF: kind}, f"{where}: for_each", path)
        return kind
    kind = kind_at(body, graph, catalogue, given[2:-1], where, path)
    if not isinstance(kind, dict) or kinds.LIST_OF not in kind:
        raise WrongType(f"{where}: for_each needs a list, and {given} is {kinds.said(kind)}", path)
    return kind[kinds.LIST_OF]


def check_meaning(body: Body, catalogue: Catalogue) -> None:
    """Raise a ``Fault`` at the first thing that could never be right in a run."""
    ids = {step["id"] for step in body["steps"]}
    for number, step in enumerate(body["steps"]):
        for spot, one in enumerate(step.get("after", [])):
            if one not in ids:
                raise Fault(f"step {step['id']} comes after {one}, and there is no such step", ("steps", number, "after", spot))
        if "check" in step and step["check"] not in catalogue:
            raise Fault(f"step {step['id']}: there is no check called {step['check']}", ("steps", number, "check"))
    graph = Graph(body)
    for path, name in references(body["about"], ("about",)):
        if name not in body["facts"]:
            raise Fault(f"about uses {name}. It can only use facts, because a run has to say what it is about when it starts", path)
    for number, step in enumerate(body["steps"]):
        _Step(body, graph, catalogue, step, ("steps", number)).check()


class _Step:
    """The checks on one step, with what is known when it runs."""

    def __init__(self, body: Body, graph: Graph, catalogue: Catalogue, step: Step, path: Path) -> None:
        self.body, self.graph, self.catalogue, self.step, self.path = body, graph, catalogue, step, path
        self.where = f"step {step['id']}"

    def check(self) -> None:
        for path, name in used_by(self.step):
            self._known(name, (*self.path, *path))
        if "for_each" in self.step:
            self._each()
        if "when" in self.step:
            rules.check(self.step["when"], lambda name, _path: self._kind_at(name, _path), self.where, (*self.path, "when"))
        if "agent" in self.step and "sandbox" in self.step:
            self._sandbox()
        if "check" in self.step:
            self._inputs(self.step, self.path)
            self._own_answer()
            self._undoes()
        if "wait" in self.step:
            self._wait()
        if "approval" in self.step:
            self._tickets()
            self._for_changes()
        self._approved_first()

    def _known(self, name: str, path: Path) -> None:
        first = name.split(".")[0]
        if first == ITEM and "for_each" not in self.step:
            raise Fault(f"{self.where} uses {name}, and only a step with for_each has one", path)
        if first in self.graph.steps:
            if first not in self.graph.before(self.step["id"]):
                raise Fault(f"{self.where} uses {name}, and {first} does not come before it", path)
            if not self.graph.surely_ran(self.step["id"], first):
                raise Fault(f"{self.where} uses {name}, and {first} may have been skipped", path)
        elif first not in RESERVED and first not in self.body["facts"]:
            raise Fault(f"{self.where} uses {name}, and nothing gives it", path)
        self._kind_at(name, path)

    def _kind_at(self, name: str, path: Path) -> Any:
        first, *rest = name.split(".")
        if first == ITEM:
            return kinds.part_of(self._item(), rest, self.where, path)
        return kind_at(self.body, self.graph, self.catalogue, name, self.where, path)

    def _item(self) -> Any:
        return kind_of_item(self.body, self.graph, self.catalogue, self.step, self.where, (*self.path, "for_each"))

    def _sandbox(self) -> None:
        sbx, path = self.step["sandbox"], (*self.path, "sandbox")
        self._goes_in(sbx["app"], kinds.TEXT, f"{self.where}: sandbox app", (*path, "app"))
        if "branch" in sbx:
            self._goes_in(sbx["branch"], kinds.TEXT, f"{self.where}: sandbox branch", (*path, "branch"))

    def _each(self) -> None:
        """It is done many times with nobody asked in between, so it changes nothing outside."""
        self._item()
        if changes(self.step, self.catalogue):
            what = self.step.get("check") or self.step["id"]
            raise Fault(f"{self.where}: {what} changes something outside, so it cannot be done for_each. People have to see each "
                        "change that they approve", (*self.path, "for_each"))
        for path, name in used_by({word: self.step[word] for word in ("for_each", "when") if word in self.step}):
            if name.split(".")[0] == ITEM:
                raise Fault(f"{self.where}: {path[0]} cannot use {ITEM}, which is one thing of the list", (*self.path, *path))

    def _tickets(self) -> None:
        for ask in tickets_of(self.step["approval"]):
            path = (*self.path, "approval", int(ask.part))
            check = self.catalogue.get(ask.check)
            if check is None or not check.ticket:
                why = "there is no check called" if check is None else "an approval cannot be read from"
                raise Fault(f"{self.where}: {why} {ask.check}", (*path, TICKET))
            self._inputs(self.step["approval"][int(ask.part)], path, TICKET)
            for word, rule in (("approved_when", ask.approved_when), ("refused_when", ask.refused_when)):
                if rule is not None:
                    rules.check(rule, partial(self._part_of, check.gives), f"{self.where} {word}", (*path, word))

    def _for_changes(self) -> None:
        """A ticket and a standing rule say yes to a change that they are about. With no such change after them, or one with nothing in it
        that a ticket could name, any ticket would do."""
        approval, one = self.step["approval"], self.step["id"]
        rest = [step for step in self.graph.steps.values() if one in self.graph.before(step["id"]) and changes(step, self.catalogue) and "undoes" not in step]
        for number, source in enumerate(approval):
            word = next((word for word in (TICKET, STANDING_RULE) if word in source), None)
            if word is None:
                continue
            path, what = (*self.path, "approval", number, word), "a ticket" if word == TICKET else "a standing rule"
            if not rest:
                raise Fault(f"{self.where}: no step after it changes something outside, so there is nothing for {what} to be about", path)
            for step in rest:
                has_named_ref = bool(
                    step.get("with")
                    or [name for _, name in references(step.get("does", ""))]
                    or [name for _, name in references(step.get("sandbox", {}))]
                )
                if word == TICKET and not has_named_ref:
                    raise Fault(f"{self.where}: {step['id']} uses nothing that a ticket could name, so any ticket would do. Put what it is "
                                "about in it, such as ${about}", path)
                if word == STANDING_RULE and ("check" not in step or signed(step, self.catalogue)):
                    raise Fault(f"{self.where}: a standing rule says yes to a check, and {step['id']} is not one that it can cover", path)

    def _part_of(self, answer: Mapping[str, Any], name: str, path: Path) -> Any:
        return kinds.part_of(answer, name.split("."), self.where, path)

    def _inputs(self, asked: Mapping[str, Any], at: Path, named_in: str = "check") -> None:
        """What a check is given, by a step or by a line of an approval."""
        takes, given = self.catalogue[asked[named_in]].takes, asked.get("with", {})
        path = (*at, "with")
        if set(given) != set(takes):
            raise WrongType(f"{self.where}: {asked[named_in]} takes {', '.join(takes) or 'nothing'}, and was given "
                            f"{', '.join(given) or 'nothing'}", path if "with" in asked else at)
        for name, value in given.items():
            self._goes_in(value, takes[name], f"{self.where}: {name}", (*path, name))

    def _own_answer(self) -> None:
        """``until`` and ``expect`` are rules over the check's own answer. A check that changes something can neither be asked
        again and again, nor be called failed for what it answered after it made the change."""
        check = self.catalogue[self.step["check"]]
        for word in (one for one in ("until", "expect") if one in self.step):
            path = (*self.path, word)
            if check.changes:
                raise Fault(f"{self.where}: {self.step['check']} changes something, so it cannot have {word}", path)
            rules.check(self.step[word], partial(self._part_of, check.gives), f"{self.where} {word}", path)

    def _undoes(self) -> None:
        """It is the reverse of a change made before it, on the same things. Nothing holds a reverse up, so a file cannot
        simply call some other change one."""
        other = self.step.get("undoes")
        if other is None:
            return
        path = (*self.path, "undoes")
        if other not in self.graph.before(self.step["id"]):
            raise Fault(f"{self.where} undoes {other}, and {other} does not come before it", path)
        first, given = self.graph.steps[other], self.step.get("with", {})
        if first.get("check") not in self.catalogue[self.step["check"]].reverses:
            raise Fault(f"{self.where}: {self.step['check']} is not the reverse of what {other} does", path)
        if different := [name for name, value in first.get("with", {}).items() if name in given and given[name] != value]:
            raise Fault(f"{self.where} undoes {other}, and its {different[0]} is not the same", (*self.path, "with", different[0]))

    def _wait(self) -> None:
        wait, path = self.step["wait"], (*self.path, "wait")
        for word in ("until", "no_later_than"):
            if word in wait:
                self._goes_in(wait[word], kinds.TIME, f"{self.where}: {word}", (*path, word))
        if "for" in wait and REF.fullmatch(wait["for"]):
            self._goes_in(wait["for"], kinds.TEXT, f"{self.where}: for", (*path, "for"))

    def _goes_in(self, value: Any, wanted: Any, where: str, path: Path) -> None:
        """A value written out has to fit. A lone reference has to be of a kind that always fits."""
        alone = REF.fullmatch(value) if isinstance(value, str) else None
        if alone:
            given = self._kind_at(alone.group(1), path)
            if not kinds.accepts(wanted, given):
                raise WrongType(f"{where} should be {kinds.said(wanted)}, and {value} is {kinds.said(given)}", path)
        elif isinstance(value, str) and REF.search(value):
            if wanted != kinds.TEXT:
                raise WrongType(f"{where} should be {kinds.said(wanted)}, and this is text", path)
        else:
            kinds.fit(value, wanted, where, path)

    def _approved_first(self) -> None:
        """A change has an approval on every way to it, and does what was on the card when people said yes."""
        if not changes(self.step, self.catalogue) or "undoes" in self.step:
            return
        people_sign = signed(self.step, self.catalogue)
        if people_sign and self.step.get("without_approval"):
            raise Fault(f"{self.where}: people sign this change itself, so without_approval says nothing here. Take it away", self.path)
        if not self.graph.approved()[self.step["id"]]:
            if not people_sign and not self.step.get("without_approval"):
                raise Fault(f"{self.where} changes something, and a run can reach it with no approval. Put an approval before it, or "
                            "say without_approval: true", self.path)
            return
        behind = self.graph.before(self.step["id"])
        for approval in (one for one in behind if "approval" in self.graph.steps[one]):
            for path, name in used_by(self.step):
                first = name.split(".")[0]
                if first in self.graph.steps and first not in self.graph.before(approval):
                    raise Fault(f"{self.where} uses {name}, which is not known yet when {approval} is asked. People have to see "
                                "what they approve", (*self.path, *path))
