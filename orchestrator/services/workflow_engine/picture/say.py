"""What each step does, in words. A line is a sort and its parts: plain text, and the name of each fact it uses."""
from __future__ import annotations

import re
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

from config import config
from services.workflow_engine import words
from services.workflow_engine.approvals import VALID_FOR
from services.workflow_engine.format import Graph, rules, starting
from services.workflow_engine.format.asks import asks, rules_of, tickets_of
from services.workflow_engine.format.graph import changes, signed
from services.workflow_engine.format.kinds import LIST_OF, ONE_OF
from services.workflow_engine.format.meaning import used_by
from services.workflow_engine.format.spec import AT_ONCE, ITEM, LENGTH, REF, RESERVED, Body, Catalogue, Step
from services.workflow_engine.format.values import in_text

WHO, DOES, WITH, GIVES, WHEN, YES, RULE, ACTS, DANGER = "who", "does", "with", "gives", "when", "yes", "rule", "acts", "danger"
_COMPARED = {"over": "more than", "under": "less than", "at_least": "at least", "at_most": "at most"}
# Around the name of a fact, inside a sentence. Neither can be in a file's text by then: ``_clean`` takes them out.
ONE_OF_THEM = "each one"
_OPEN, _CLOSE = "\x02", "\x03"
_NAMED = re.compile(f"{_OPEN}([^{_CLOSE}]*){_CLOSE}")

Line = Dict[str, Any]


def kind_in_words(kind: Any) -> str:
    if isinstance(kind, Mapping):
        if ONE_OF in kind:
            return words.listed([_said(one) for one in kind[ONE_OF]], "or")
        if LIST_OF in kind:
            return f"a list, each one {kind_in_words(kind[LIST_OF])}"
        return ", ".join(f"{words.plain(part)} ({kind_in_words(inner)})" for part, inner in kind.items())
    return {"yes/no": "yes or no", "time": "a time", "number": "a number"}.get(str(kind), str(kind))


def _said(value: Any) -> str:
    return ("yes" if value else "no") if isinstance(value, bool) else _clean(str(value))


def _clean(text: str) -> str:
    return text.replace(_OPEN, "").replace(_CLOSE, "")


def _plain(sentence: str) -> str:
    return "".join(part.get("text") or part["fact"] for part in _parts(sentence))


def in_words(line: Line) -> str:
    """A line of a card as one sentence."""
    return "".join(part["text"] if "text" in part else f"[{part['fact']}]" for part in line["parts"])


def _parts(sentence: str) -> List[Dict[str, str]]:
    found, at = [], 0
    for named in _NAMED.finditer(sentence):
        if named.start() > at:
            found.append({"text": sentence[at:named.start()]})
        found.append({"fact": named.group(1)})
        at = named.end()
    return found + ([{"text": sentence[at:]}] if at < len(sentence) else [])


class Say:
    def __init__(self, body: Body, catalogue: Catalogue) -> None:
        self.body, self.catalogue, self.graph = body, catalogue, Graph(body)
        all_steps = [
            step
            for outer in body["steps"]
            for step in (outer, *((outer.get("repeat") or {}).get("body") or ()))
        ]
        titles = [step["title"] for step in all_steps]
        self._titles = {step["id"]: step["title"] if titles.count(step["title"]) == 1 else f"{step['title']} (step {number})"
                        for number, step in enumerate(all_steps, 1)}
        self._alike = self._said_alike()

    def head(self) -> Dict[str, Any]:
        facts = self.body["facts"]
        return {
            "title": self.body["title"], "name": self.body["name"], "about": _parts(self._fill(self.body["about"])),
            "starts": starting.in_words(self.body["starts"]),
            "given": [{"label": words.plain(name), "parts": _parts(REF.sub(lambda one: f"{_OPEN}{starting.called(one.group(1))}{_CLOSE}", _said(value)))}
                      for name, value in self.body["starts"].get("with", {}).items()],
            "facts": [{"name": name, "label": words.plain(name), "kind": kind, "says": kind_in_words(kind)} for name, kind in facts.items()],
        }

    def changes(self, step: Step) -> bool:
        return changes(step, self.catalogue)

    def unapproved(self, step: Step) -> bool:
        """It changes something outside, and a run can reach it with no approval."""
        return self.changes(step) and "undoes" not in step and not signed(step, self.catalogue) and not self.graph.approved()[step["id"]]

    def lines(self, step: Step) -> List[Line]:
        kinds = (("agent", self._agent), ("people", self._people), ("check", self._check), ("approval", self._approval),
                 ("wait", self._wait), ("wait_for_signal", self._wait_for_signal), ("tell", self._tell),
                 ("transform", self._transform), ("repeat", self._repeat))
        said = [*self._when(step), *self._each(step), *(line for kind, lines in kinds if kind in step for line in lines(step)), *self._acts(step)]
        return [{"sort": sort, "parts": _parts(sentence)} for sort, sentence in said]

    # --- names

    def _said_alike(self) -> set[str]:
        """The facts and answers that would have the same name on a card. Each says which step it is from."""
        by_label: Dict[str, set[str]] = {words.plain(name): {name} for name in self.body["facts"]}
        for step in self.body["steps"]:
            for _, path in used_by(step):
                by_label.setdefault(self._label(path), set()).add(path)
        return {path for paths in by_label.values() if len(paths) > 1 for path in paths if "." in path}

    @staticmethod
    def _label(path: str) -> str:
        first, *rest = path.split(".")
        return words.plain(" ".join(rest) or first)

    def _fact(self, path: str) -> str:
        if path == RESERVED[0]:
            return "what this run is about"
        if path.split(".")[0] == ITEM:
            return self._label(path) if "." in path else ONE_OF_THEM
        source = f" (from “{self._titles[path.split('.')[0]]}”)" if path in self._alike else ""
        return self._label(path) + source

    def _name(self, path: str) -> str:
        return f"{_OPEN}{self._fact(path)}{_CLOSE}"

    def _fill(self, value: Any) -> str:
        return REF.sub(lambda found: self._name(found.group(1)), _said(value))

    def _things(self, listed: Any) -> str:
        """The list that a step goes through: the one it names, or each thing that is written in the file."""
        return self._fill(listed) if isinstance(listed, str) else words.listed([f"“{self._fill(in_text(one))}”" for one in listed])

    def _title(self, one: str) -> str:
        return f"“{_clean(self._titles[one])}”"

    def _length(self, text: str) -> str:
        return words.length(text) if LENGTH.fullmatch(text) else self._fill(text)

    # --- for a sentence that is not on a card: plain text, with no name of a fact marked in it

    def title(self, one: str) -> str:
        return _plain(self._title(one))

    def rule(self, rule: Mapping[str, Any]) -> str:
        """A rule over a check's own answer."""
        return _plain(self._answers(rule))

    def ticket(self, name: str, given: Mapping[str, Any], rule: Mapping[str, Any]) -> str:
        return _plain(self._ticket(name, given, rule))

    def name(self, path: str) -> str:
        return _clean(self._fact(path))

    def length(self, text: str) -> str:
        return _plain(self._length(text))

    # --- lines

    def _when(self, step: Step) -> Iterator[Tuple[str, str]]:
        after = step.get("after", [])
        if "when" in step:
            yield WHEN, f"Only if {self._rule(step['when'], self._name)}"
        may_not_come = [one for one in after if self.graph.may_be_skipped(one)]
        if len(after) == 1 and may_not_come:
            yield WHEN, f"Only if {self._title(after[0])} was not skipped"
        elif may_not_come:
            skipped = " It is skipped only if all of them are." if len(may_not_come) == len(after) else ""
            yield WHEN, f"Waits for {words.listed([self._title(one) for one in after])}, but not for one that is skipped.{skipped}"

    def _rule(self, rule: Mapping[str, Any], name: Any, inside: bool = False) -> str:
        for group, join in (("all", " and "), ("any", " or ")):
            if group in rule:
                said = join.join(self._rule(one, name, True) for one in rule[group])
                return f"({said})" if inside and len(rule[group]) > 1 else said
        word, fact = rules.word_of(rule), name(rule["fact"])
        return self._rule_leaf(word, fact, rule[word])

    @staticmethod
    def _rule_leaf(word: str, fact: str, want: Any) -> str:
        if word == "empty":
            return f"{fact} is {'' if want else 'not '}empty"
        if word in rules.LISTED:
            return f"{fact} is {'not ' if word == 'not_in' else ''}{words.listed([_said(one) for one in want], 'or')}"
        if word in rules.EQUALITY:
            return f"{fact} is {'not ' if word == 'neq' else ''}{_said(want)}"
        if word in rules.CONTAINMENT:
            return f"{fact} {'does not contain' if word == 'not_contains' else 'contains'} {_said(want)}"
        phrases = {
            "starts_with": f"{fact} starts with {_said(want)}",
            "ends_with": f"{fact} ends with {_said(want)}",
            "matches": f"{fact} matches pattern {_said(want)}",
            "is_type": f"{fact} is of type {_said(want)}",
        }
        return phrases.get(word) or f"{fact} is {_COMPARED[word]} {_said(want)}"

    def _each(self, step: Step) -> Iterator[Tuple[str, str]]:
        if "for_each" in step:
            yield RULE, f"Done once for each of {self._things(step['for_each'])}, at most {step.get('at_once', AT_ONCE)} at a time"
            yield RULE, "One that fails does not hold up the others. " + (
                "The run goes on, and says which failed" if step.get("may_fail") else "If any fails, the step fails at the end, and says which")

    def _agent(self, step: Step) -> Iterator[Tuple[str, str]]:
        yield WHO, f"AI agent: {_clean(step['agent'])}"
        if isinstance(step.get("sandbox"), Mapping):
            sbx = step["sandbox"]
            app = self._fill(sbx["app"])
            where = f" on branch {self._fill(sbx['branch'])}" if sbx.get("branch") else ""
            mode = "can push" if sbx.get("write") is True else "read-only"
            yield WITH, f"Works in a sandbox for {app}{where} ({mode})"
        yield DOES, self._fill(step["does"])
        yield from self._gives(step, "Answers with")

    def _people(self, step: Step) -> Iterator[Tuple[str, str]]:
        yield WHO, f"Done by {words.some(step['people'])}"
        yield DOES, self._fill(step["does"])
        yield from self._gives(step, "Has to enter")

    @staticmethod
    def _gives(step: Step, how: str) -> Iterator[Tuple[str, str]]:
        for part, kind in step.get("gives", {}).items():
            yield GIVES, f"{how} {words.plain(part)}: {kind_in_words(kind)}"

    def _check(self, step: Step) -> Iterator[Tuple[str, str]]:
        check, given = self.catalogue[step["check"]], step.get("with", {})
        yield WHO, "Automatic, with no AI"
        yield DOES, check.in_words({name: self._fill(value) for name, value in given.items()})
        for name, value in given.items():
            if f"{{{name}}}" not in check.says:
                yield WITH, f"{words.plain(name).capitalize()}: {self._fill(value)}"
        if "until" in step:
            patience = self._length(step.get("give_up_after", config.WORKFLOW_GIVE_UP_AFTER))
            yield RULE, f"Asks again until {self._answers(step['until'])}. Gives up after {patience}"
        if "expect" in step:
            yield RULE, f"Fails unless {self._answers(step['expect'])}"
        if step.get("may_fail") and "for_each" not in step:
            yield RULE, "If it fails, the run goes on"
        if step.get("account"):
            yield WITH, f"Account: {_clean(step['account'])}"

    def _approval(self, step: Step) -> Iterator[Tuple[str, str]]:
        needed, tickets = asks(step["approval"]), tickets_of(step["approval"])
        for ask in needed:
            yield YES, f"Needs a yes from {words.some(ask.who, ask.count)}"
            yield RULE, "Whoever started the run may be one of them" if ask.asker_may else "Whoever started the run does not count"
        for ask in tickets:
            yield YES, f"Needs a ticket that says yes. {self._ticket(ask.check, ask.given, ask.approved_when)}"
            if ask.refused_when is not None:
                yield RULE, f"The run ends if {self._answers(ask.refused_when)}"
        if tickets:
            yield RULE, "A ticket has to name everything that will be changed. A status that Automatos set does not count"
        for name in rules_of(step["approval"]):
            yield YES, f"Needs the standing rule {name}, which an admin turns on. It has to be on, and to cover everything that will be changed"
        if len(step["approval"]) > 1 or len(needed) > 1:
            yield RULE, "All of these are needed" + (", each from a different person" if len(needed) > 1 else "")
        if needed:
            yield RULE, f"A yes counts for {self._length(step.get('valid_for', VALID_FOR))}"
        if "sensitivity" in step:
            yield RULE, f"Sensitivity: {step['sensitivity']}"

    def _ticket(self, name: str, given: Mapping[str, Any], rule: Mapping[str, Any]) -> str:
        does = self.catalogue[name].in_words({one: self._fill(value) for one, value in given.items()})
        return f"{does}. It says yes when {self._answers(rule)}"

    def _answers(self, rule: Mapping[str, Any]) -> str:
        """A rule over what a check answers."""
        return self._rule(rule, lambda path: words.plain(self._label(path)))

    def _wait(self, step: Step) -> Iterator[Tuple[str, str]]:
        wait = step["wait"]
        yield WHO, f"Waits {self._length(wait['for'])}" if "for" in wait else f"Waits until {self._fill(wait['until'])}"
        if "no_later_than" in wait:
            yield RULE, f"The run fails if it is later than {self._fill(wait['no_later_than'])}"

    def _wait_for_signal(self, step: Step) -> Iterator[Tuple[str, str]]:
        sig = step["wait_for_signal"]
        yield WHO, f"Waits for signal {_clean(sig['event'])}"
        yield WITH, f"Matching {self._fill(sig['correlation_key'])} (from {_clean(sig['source'])})"
        on_to = "continues with defaults" if sig.get("on_timeout") == "continue" else "fails"
        yield RULE, f"Times out after {self._length(sig['timeout'])} and {on_to}"
        if step.get("may_fail") and "for_each" not in step:
            yield RULE, "If it fails, the run goes on"
        for part, spec in step.get("gives", {}).items():
            kind = spec["kind"] if isinstance(spec, Mapping) and "kind" in spec else spec
            default = f" (default: {_said(spec['default'])})" if isinstance(spec, Mapping) and "default" in spec else ""
            yield GIVES, f"Gives {words.plain(part)}: {kind_in_words(kind)}{default}"

    def _tell(self, step: Step) -> Iterator[Tuple[str, str]]:
        yield WHO, f"Tells {words.listed([words.all_of(one) for one in step['tell']])}"
        yield DOES, self._fill(step["says"])
        yield RULE, "A message in the app. The run does not wait for anyone to read it"

    def _transform(self, step: Step) -> Iterator[Tuple[str, str]]:
        yield WHO, "Automatic, with no AI"
        sets = step["transform"].get("sets", {})
        parts = ", ".join(f"{words.plain(name)} = {expr}" for name, expr in sets.items())
        yield DOES, f"Computes {parts}"
        yield from self._gives(step, "Sets")

    def _repeat(self, step: Step) -> Iterator[Tuple[str, str]]:
        rep = step["repeat"]
        max_n = rep["max_attempts"]
        yield WHO, f"Repeats up to {max_n} {'time' if max_n == 1 else 'times'}"
        inner_titles = [f"“{_clean(one['title'])}”" for one in rep["body"]]
        yield DOES, f"Runs {words.listed(inner_titles)}"
        for inner in rep["body"]:
            yield from self._repeat_inner(inner)
        if "until" in rep:
            yield RULE, f"Stops early when {self._rule(rep['until'], lambda path: words.plain(self._label(path)))}"
        on_ex = rep.get("on_exhausted", "fail")
        yield RULE, "If all attempts fail, the run continues" if on_ex == "continue" else "If all attempts fail, the step fails"
        if step.get("may_fail"):
            yield RULE, "If it fails, the run goes on"

    def _repeat_inner(self, inner: Step) -> Iterator[Tuple[str, str]]:
        if "agent" in inner:
            yield DOES, f"{_clean(inner['title'])} ({_clean(inner['agent'])}): {self._fill(inner['does'])}"
            yield from self._gives(inner, "Answers with")
        elif "check" in inner:
            check = self.catalogue[inner["check"]]
            given = inner.get("with", {})
            yield DOES, check.in_words({name: self._fill(value) for name, value in given.items()})
        elif "transform" in inner:
            yield from self._transform(inner)
        elif "tell" in inner:
            yield DOES, self._fill(inner["says"])

    # --- what it does to the world

    def _acts(self, step: Step) -> Iterator[Tuple[str, str]]:
        if "people" in step and not self.changes(step):
            yield ACTS, "Changes nothing outside this workspace"
        if not self.changes(step):
            return
        if self.unapproved(step):
            some = bool(self._approvals(step["id"]))
            yield DANGER, f"Changes something outside, and {'in some cases ' if some else ''}nobody has to approve it" + (
                f". {self._checked_again(step['id'])}" if some else "")
        elif "undoes" in step:
            yield ACTS, f"Puts back what {self._title(step['undoes'])} changed. Nothing can hold this up"
        elif signed(step, self.catalogue):
            yield YES, "People sign the exact change on its own card, and that is its approval. The Executor says how many have to"
            yield ACTS, "Changes something outside" + (f". {self._checked_again(step['id'])}" if self._approvals(step["id"]) else "")
        else:
            yield ACTS, f"Changes something outside. {self._checked_again(step['id'])}"

    def _approvals(self, one: str) -> List[str]:
        return [other for other in self.graph.order if other in self.graph.before(one) and "approval" in self.graph.steps[other]]

    def _checked_again(self, one: str) -> str:
        behind = [other for other in self.graph.order if other in self.graph.before(one)]
        approvals = self._approvals(one)
        windows = [other for other in behind if "no_later_than" in self.graph.steps[other].get("wait", {})]
        said = f"Just before, {words.listed([self._title(other) for other in approvals])} must still hold"
        if not all(self.graph.surely_ran(one, other) for other in approvals):
            said += ", unless skipped"
        late: Optional[str] = f", and it must not be too late for {words.listed([self._title(other) for other in windows])}" if windows else ""
        return said + (late or "")
