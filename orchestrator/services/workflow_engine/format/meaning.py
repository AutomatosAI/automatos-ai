"""Whether the fields make sense together: names that exist, values of the right kind, and an approval before a change."""
from __future__ import annotations

from functools import partial
from typing import Any, Dict, FrozenSet, Iterator, List, Mapping, Optional, Tuple

from services.workflow_engine.format import kinds, rules, transform
from services.workflow_engine.format.asks import STANDING_RULE, TICKET, tickets_of
from services.workflow_engine.format.errors import Fault, Path, WrongType
from services.workflow_engine.format.graph import Graph, changes, signed
from services.workflow_engine.format.spec import (
    ITEM,
    REF,
    REPEAT_BUILTIN_GIVES as BUILTIN_GIVES,
    REPEAT_LOOP_CONTEXT as LOOP_CONTEXT,
    REPEAT_ON_EXHAUSTED_CONTINUE as ON_EXHAUSTED_CONTINUE,
    REPEAT_ON_EXHAUSTED_FAIL as ON_EXHAUSTED_FAIL,
    RESERVED,
    Body,
    Catalogue,
    Step,
)

_LOOP_KINDS: Mapping[str, Any] = {
    "attempt": kinds.NUMBER,
    "max_attempts": kinds.NUMBER,
    "previous_error": kinds.TEXT,
}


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


def used_by(step: Step, known_names: FrozenSet[str] = frozenset()) -> List[Tuple[Path, str]]:
    """Each fact or earlier answer a step uses, in its words, its inputs and its rule."""
    if "transform" in step:
        found = list(transform.references(step["transform"], known_names))
    elif "repeat" in step:
        found = []
        for idx, inner in enumerate(step["repeat"].get("body", ())):
            found += [((*path_prefix, *p), name) for path_prefix in (("repeat", "body", idx),) for p, name in used_by(inner, known_names)]
    else:
        found = list(references(step))
    if "when" in step:
        found += [((*path, "fact"), one["fact"]) for path, one in rules.comparisons(step["when"])]
    return found


FAILED = {"failed": kinds.YES_NO, "error": kinds.TEXT}


def _repeat_export_kinds(step: Step, catalogue: Catalogue) -> Dict[str, Any]:
    exports = step["repeat"].get("export") or {}
    if not exports:
        return {}
    inner_by_id = {one["id"]: one for one in step["repeat"].get("body", ())}
    out: Dict[str, Any] = {}
    for name, spec in exports.items():
        ref = spec["from"] if isinstance(spec, Mapping) else spec
        first, *rest = ref.split(".")
        if first in inner_by_id:
            out[name] = kinds.part_of(gives(inner_by_id[first], catalogue), rest, f"step {step['id']} export {name}")
    return out


def _signal_gives(step: Step) -> Dict[str, Any]:
    out: Dict[str, Any] = {"timed_out": kinds.YES_NO}
    for name, spec in (step.get("gives") or {}).items():
        if name == "timed_out":
            continue
        out[name] = spec["kind"] if isinstance(spec, Mapping) and "kind" in spec else spec
    return out


def gives(step: Step, catalogue: Catalogue) -> Dict[str, Any]:
    """What a step leaves for the steps after it, and the kind of each part. After a check that may fail, the only thing
    that is sure to be there is whether it did. One that is done for each thing in a list gives the answers of all that were done."""
    if "for_each" in step:
        one = {word: value for word, value in step.items() if word not in ("for_each", "may_fail")}
        return {"answers": {kinds.LIST_OF: {ITEM: kinds.TEXT, **gives(one, catalogue)}}, "done": kinds.NUMBER, "not-done": kinds.NUMBER, **FAILED}
    if "repeat" in step:
        base = {**BUILTIN_GIVES, **_repeat_export_kinds(step, catalogue)}
        return {**base, **FAILED} if step.get("may_fail") else base
    if "transform" in step:
        return dict(step["gives"])
    if "wait_for_signal" in step:
        return dict(FAILED) if step.get("may_fail") else _signal_gives(step)
    if step.get("may_fail"):
        return dict(FAILED)
    if "check" in step:
        base = dict(catalogue[step["check"]].gives)
        return {**step["gives"], **base} if "gives" in step else base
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
    seen_inner: set = set()
    for number, step in enumerate(body["steps"]):
        for spot, one in enumerate(step.get("after", [])):
            if one not in ids:
                raise Fault(f"step {step['id']} comes after {one}, and there is no such step", ("steps", number, "after", spot))
        if "check" in step and step["check"] not in catalogue:
            raise Fault(f"step {step['id']}: there is no check called {step['check']}", ("steps", number, "check"))
        if "repeat" in step:
            _check_repeat_ids(body, step, ids, seen_inner, catalogue, ("steps", number, "repeat"))
    graph = Graph(body)
    for path, name in references(body["about"], ("about",)):
        if name not in body["facts"]:
            raise Fault(f"about uses {name}. It can only use facts, because a run has to say what it is about when it starts", path)
    for number, step in enumerate(body["steps"]):
        _Step(body, graph, catalogue, step, ("steps", number)).check()


def _check_repeat_ids(body: Body, step: Step, outer_ids: set, seen_inner: set, catalogue: Catalogue, path: Path) -> None:
    inner_body = step["repeat"]["body"]
    inner_ids = {one["id"] for one in inner_body}
    for idx, inner in enumerate(inner_body):
        iid = inner["id"]
        ipath = (*path, "body", idx)
        if iid in body["facts"] or iid in RESERVED or iid in LOOP_CONTEXT or iid in outer_ids or iid in seen_inner:
            raise Fault(f"step {step['id']}: inner step id {iid} collides with an existing name", (*ipath, "id"))
        seen_inner.add(iid)
        for spot, dep in enumerate(inner.get("after", [])):
            if dep not in inner_ids:
                raise Fault(f"step {iid} comes after {dep}, and there is no such step in repeat body", (*ipath, "after", spot))
        if "check" in inner and inner["check"] not in catalogue:
            raise Fault(f"step {iid}: there is no check called {inner['check']}", (*ipath, "check"))
    Graph({"steps": inner_body})


class _Step:
    """The checks on one step, with what is known when it runs."""

    def __init__(
        self,
        body: Body,
        graph: Graph,
        catalogue: Catalogue,
        step: Step,
        path: Path,
        *,
        outer_step: Optional[Step] = None,
        inner_graph: Optional[Graph] = None,
    ) -> None:
        self.body, self.graph, self.catalogue, self.step, self.path = body, graph, catalogue, step, path
        self.outer_step = outer_step
        self.inner_graph = inner_graph
        self.where = f"step {step['id']}"
        self._known_names: FrozenSet[str] = frozenset(
            {*body["facts"], *graph.steps, *(inner_graph.steps if inner_graph else ()), *RESERVED, *LOOP_CONTEXT}
        )

    def check(self) -> None:
        if "repeat" in self.step:
            self._check_repeat()
            return
        if "transform" in self.step:
            self._check_transform()
            return
        for path, name in used_by(self.step, self._known_names):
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
        if "wait_for_signal" in self.step:
            self._wait_for_signal()
        if "approval" in self.step:
            self._tickets()
            self._for_changes()
        self._approved_first()

    def _check_transform_ref(self, name: str, path: Path) -> None:
        parts = name.split(".")
        first = parts[0]
        if first in self.body["facts"] or first in self.graph.steps or (self.inner_graph is not None and first in self.inner_graph.steps):
            for idx in range(1, len(parts)):
                prefix = ".".join(parts[:idx])
                try:
                    pk = self._kind_at(prefix, path)
                except WrongType:
                    continue
                if pk == kinds.JSON:
                    self._known(prefix, path)
                    return
        self._known(name, path)

    def _check_transform(self) -> None:
        self._check_when()
        for path, name in transform.references(self.step["transform"], self._known_names):
            self._check_transform_ref(name, (*self.path, *path))
        transform.check_step(
            self.step["transform"],
            self.step["gives"],
            lambda name, p: self._kind_at(name, p),
            self.where,
            (*self.path, "transform"),
            self._known_names,
        )

    def _check_repeat(self) -> None:
        rep, rep_path = self.step["repeat"], (*self.path, "repeat")
        self._check_when()
        ig = Graph({"steps": rep["body"]})
        for idx, inner in enumerate(rep["body"]):
            _Step(self.body, self.graph, self.catalogue, inner, (*rep_path, "body", idx),
                  outer_step=self.step, inner_graph=ig).check()
        if "until" in rep:
            self._check_repeat_until(rep["until"], ig, (*rep_path, "until"))
        if "export" in rep:
            self._check_repeat_export(rep, ig, (*rep_path, "export"))
        if "gives" in self.step:
            self._check_repeat_gives()

    def _check_when(self) -> None:
        if "when" not in self.step:
            return
        for path, one in rules.comparisons(self.step["when"], f"{self.where} when", (*self.path, "when")):
            self._known(one["fact"], path)
        rules.check(self.step["when"], lambda name, _path: self._kind_at(name, _path), self.where, (*self.path, "when"))

    def _check_repeat_gives(self) -> None:
        expected = {**BUILTIN_GIVES, **_repeat_export_kinds(self.step, self.catalogue)}
        if self.step.get("may_fail"):
            expected = {**expected, **FAILED}
        if set(self.step["gives"]) != set(expected):
            raise Fault(f"{self.where}: gives must match {', '.join(expected)}", (*self.path, "gives"))
        for k, v in self.step["gives"].items():
            if v != expected[k]:
                raise WrongType(f"{self.where}: gives {k} should be {kinds.said(expected[k])}, not {kinds.said(v)}", (*self.path, "gives", k))

    def _check_repeat_until(self, rule: Dict[str, Any], ig: Graph, path: Path) -> None:
        def lookup(name: str, p: Path) -> Any:
            first, *rest = name.split(".")
            if first in _LOOP_KINDS:
                return kinds.part_of(_LOOP_KINDS[first], rest, f"{self.where} until", p)
            if first in ig.steps:
                if not rest:
                    raise WrongType(f"{self.where} until: say which part of {first} you mean", p)
                if ig.may_be_skipped(first):
                    raise Fault(f"{self.where} until uses {name}, and {first} may have been skipped", p)
                return kinds.part_of(gives(ig.steps[first], self.catalogue), rest, f"{self.where} until", p)
            self._known(name, p)
            return self._kind_at(name, p)

        rules.check(rule, lookup, f"{self.where} until", path)

    def _check_repeat_export(self, rep: Mapping[str, Any], ig: Graph, path: Path) -> None:
        needs_default = rep.get("on_exhausted", ON_EXHAUSTED_FAIL) == ON_EXHAUSTED_CONTINUE or bool(self.step.get("may_fail"))
        for name, spec in rep["export"].items():
            ref = spec["from"] if isinstance(spec, Mapping) else spec
            has_default = isinstance(spec, Mapping) and "default" in spec
            first, *rest = ref.split(".")
            if first not in ig.steps or not rest:
                raise Fault(f"{self.where}: export {name} must reference an inner step output", (*path, name))
            if ig.may_be_skipped(first):
                raise Fault(f"{self.where}: export {name} uses {ref}, and {first} may have been skipped", (*path, name))
            kind = kinds.part_of(gives(ig.steps[first], self.catalogue), rest, f"{self.where} export {name}", (*path, name))
            if needs_default and not has_default:
                raise Fault(f"{self.where}: export {name} requires default when on_exhausted is continue or may_fail is true", (*path, name))
            if has_default:
                kinds.fit(spec["default"], kind, f"{self.where}: export {name} default", (*path, name, "default"))

    def _known_step_ref(self, graph: Graph, owner_id: str, first: str, name: str, path: Path) -> None:
        if first not in graph.before(owner_id):
            raise Fault(f"{self.where} uses {name}, and {first} does not come before it", path)
        if not graph.surely_ran(owner_id, first):
            raise Fault(f"{self.where} uses {name}, and {first} may have been skipped", path)

    def _known(self, name: str, path: Path) -> None:
        first = name.split(".")[0]
        if first == ITEM and "for_each" not in self.step:
            raise Fault(f"{self.where} uses {name}, and only a step with for_each has one", path)
        if first in _LOOP_KINDS:
            if self.outer_step is None:
                raise Fault(f"{self.where} uses {name}, which is only available inside repeat", path)
        elif self.inner_graph is not None and first in self.inner_graph.steps:
            self._known_step_ref(self.inner_graph, self.step["id"], first, name, path)
        elif first in self.graph.steps:
            owner_id = self.outer_step["id"] if self.outer_step is not None else self.step["id"]
            self._known_step_ref(self.graph, owner_id, first, name, path)
        elif first not in RESERVED and first not in self.body["facts"]:
            raise Fault(f"{self.where} uses {name}, and nothing gives it", path)
        self._kind_at(name, path)

    def _kind_at(self, name: str, path: Path) -> Any:
        first, *rest = name.split(".")
        if first == ITEM:
            return kinds.part_of(self._item(), rest, self.where, path)
        if self.inner_graph is not None and first in _LOOP_KINDS:
            return kinds.part_of(_LOOP_KINDS[first], rest, self.where, path)
        if self.inner_graph is not None and first in self.inner_graph.steps:
            kind: Any = gives(self.inner_graph.steps[first], self.catalogue)
            if not rest:
                raise WrongType(f"{self.where}: say which part of {first} you mean: {', '.join(kind)}", path)
            return kinds.part_of(kind, rest, self.where, path)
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
        spec = self.catalogue[asked[named_in]]
        takes, opt_takes = spec.takes, getattr(spec, "optional_takes", {}) or {}
        given = asked.get("with", {})
        path = (*at, "with")
        missing = [name for name in takes if name not in given]
        extra = [name for name in given if name not in takes and name not in opt_takes]
        if missing or extra:
            raise WrongType(f"{self.where}: {asked[named_in]} takes {', '.join(takes) or 'nothing'}, and was given "
                            f"{', '.join(given) or 'nothing'}", path if "with" in asked else at)
        all_takes = {**opt_takes, **takes}
        for name, value in given.items():
            self._goes_in(value, all_takes[name], f"{self.where}: {name}", (*path, name))

    def _own_answer(self) -> None:
        """``until`` and ``expect`` are rules over the check's own answer. A check that changes something can neither be asked
        again and again, nor be called failed for what it answered after it made the change."""
        check = self.catalogue[self.step["check"]]
        effective_gives = dict(check.gives)
        if "gives" in self.step:
            for name, kind in self.step["gives"].items():
                if name in effective_gives and kind != effective_gives[name]:
                    raise WrongType(
                        f"{self.where}: gives {name} must stay {kinds.said(effective_gives[name])}",
                        (*self.path, "gives", name),
                    )
            effective_gives = {**self.step["gives"], **effective_gives}
        for word in (one for one in ("until", "expect") if one in self.step):
            path = (*self.path, word)
            if check.changes:
                raise Fault(f"{self.where}: {self.step['check']} changes something, so it cannot have {word}", path)
            rules.check(self.step[word], partial(self._part_of, effective_gives), f"{self.where} {word}", path)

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

    def _wait_for_signal(self) -> None:
        sig, path = self.step["wait_for_signal"], (*self.path, "wait_for_signal")
        self._goes_in(sig["correlation_key"], kinds.TEXT, f"{self.where}: correlation_key", (*path, "correlation_key"))
        if sig.get("on_timeout", "fail") != "continue":
            return
        for name, spec in (self.step.get("gives") or {}).items():
            if name == "timed_out":
                continue
            has_default = isinstance(spec, Mapping) and "kind" in spec and "default" in spec
            if not has_default:
                raise Fault(
                    f"{self.where}: gives {name} requires a typed default when on_timeout is continue",
                    (*self.path, "gives", name),
                )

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
        owner_id = self.outer_step["id"] if self.outer_step is not None else self.step["id"]
        if not self.graph.approved()[owner_id]:
            if not people_sign and not self.step.get("without_approval"):
                raise Fault(f"{self.where} changes something, and a run can reach it with no approval. Put an approval before it, or "
                            "say without_approval: true", self.path)
            return
        behind = self.graph.before(owner_id)
        for approval in (one for one in behind if "approval" in self.graph.steps[one]):
            for path, name in used_by(self.step, self._known_names):
                first = name.split(".")[0]
                if self.inner_graph is not None and first in self.inner_graph.steps:
                    raise Fault(f"{self.where} uses {name}, which is not known yet when {approval} is asked. People have to see "
                                "what they approve", (*self.path, *path))
                if first in self.graph.steps and first not in self.graph.before(approval):
                    raise Fault(f"{self.where} uses {name}, which is not known yet when {approval} is asked. People have to see "
                                "what they approve", (*self.path, *path))
