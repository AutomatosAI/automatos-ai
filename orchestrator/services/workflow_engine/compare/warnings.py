"""Every way in which a new version asks for less than the old one did, in words, each said once.

It is worked out from the two files by code. The model that wrote the change has no say in it. Each change that a workflow makes
outside is compared in every case that its rules can tell apart: who has to approve it, what it waits for, and whether it
happens where it did not before."""
from __future__ import annotations

from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Set

from config import config
from services.workflow_engine import words
from services.workflow_engine.approvals import VALID_FOR
from services.workflow_engine.compare import strict
from services.workflow_engine.compare.cases import Case, Paths, Question, every, together
from services.workflow_engine.compare.strict import Needs, Yes
from services.workflow_engine.format import kinds, rules
from services.workflow_engine.format.graph import changes
from services.workflow_engine.format.meaning import gives
from services.workflow_engine.format.spec import LENGTH, REF, Step
from services.workflow_engine.format.values import in_text, seconds
from services.workflow_engine.picture.say import Say

GATES = ("wait", "check", "people")


class Two(NamedTuple):
    """The old version and the new one, with the same id for the same step."""

    old: Paths
    new: Paths
    say_old: Say
    say_new: Say


def warnings(old: Paths, new: Paths) -> List[str]:
    two = Two(old, new, Say(old.body, old.catalogue), Say(new.body, new.catalogue))
    made = [one for one in new.graph.order if changes(new.graph.steps[one], new.catalogue)]
    said = [warning for one in made for warning in _of_change(two, one, config.WORKFLOW_COMPARE_CASES // len(made))]
    behind = {before for one in made for before in new.graph.before(one)}
    said += [warning for one in new.graph.order if one in behind or one in made for warning in _of_step(two, one)]
    said += _no_longer_a_change(two)
    return list(dict.fromkeys(said))


# --- what has to come before a change -----------------------------------------------------------------------------------------

class Less:
    """What a change no longer needs, and in which cases."""

    def __init__(self) -> None:
        self.cases: List[Case] = []  # each case in which the change is made
        self.missing: Dict[str, Set[int]] = {}  # what is missing, and the numbers of its cases

    def add(self, what: str) -> None:
        """In the case that was looked at last."""
        self.missing.setdefault(what, set()).add(len(self.cases) - 1)


def _of_change(two: Two, one: str, most: int) -> Iterator[str]:
    step, title = two.new.graph.steps[one], two.say_new.title(one)
    twin = _twin(two, one)
    was = two.old.graph.steps.get(twin or "", {})
    if step.get("without_approval") and not was.get("without_approval"):
        yield f"{title} changes something outside, and nobody has to approve it"
        return
    if "undoes" in step and "undoes" not in was and twin == one:
        yield f"{title} counts as putting something back now, so no approval holds it up"
        return
    if twin is None or "undoes" in step or "undoes" in was:
        return
    questions = together(two.new.questions({one, *two.new.graph.before(one)}), two.old.questions({twin, *two.old.graph.before(twin)}))
    cases = every(questions, most)
    if cases is None:
        yield f"{title} can be reached in too many ways to compare them all. Read what comes before it yourself"
        return
    less = Less()
    for case in cases:
        _compare(two, one, twin, case, less)
    lead = title if twin == one else f"{title}, which does the same as {two.say_old.title(twin)},"
    yield from (what.format(lead) + _when(found, less.cases, questions) for what, found in less.missing.items())


def _twin(two: Two, one: str) -> Optional[str]:
    """The step that made this change before: the same step, or else one that did the same thing."""
    old, step = two.old.graph.steps, two.new.graph.steps[one]
    if one in old:
        return one if changes(old[one], two.old.catalogue) else None
    return next((other for other in two.old.graph.order if "check" in step and old[other].get("check") == step["check"]), None)


def _compare(two: Two, one: str, twin: str, case: Case, less: Less) -> None:
    ran = two.new.ran_in(case, {one, *two.new.graph.before(one)})
    if one not in ran:
        return
    less.cases.append(case)
    ran_before = two.old.ran_in(case, {twin, *two.old.graph.before(twin)})
    if twin not in ran_before:
        less.add("{} now happens where it did not before")
        return
    now, was = _approvals(two.new, one, ran), _approvals(two.old, twin, ran_before)
    matched = strict.match(was, now)
    for yes in dict.fromkeys(matched.lost):
        less.add(_no_yes(yes, matched.lost.count(yes)))
    for approval, other in matched.pairs.items():
        if (longer := _counts_longer(two, approval, other)) is not None:
            less.add(longer)
    still = {other for other in two.new.graph.before(one) if other in ran}
    for gate in two.old.graph.order:
        if gate in ran_before and gate in two.old.graph.before(twin) and gate not in still and _is_a_gate(two.old, gate):
            less.add(f"{{}} no longer waits for {_plain(two.say_old.title(gate))}")


def _approvals(paths: Paths, one: str, ran: Set[str]) -> Dict[str, Needs]:
    made = [other for other in ran if other != one and changes(paths.graph.steps[other], paths.catalogue)]
    return {other: strict.needs(paths.graph.steps[other]["approval"]) for other in paths.graph.resting_on(one, "approval", ran, made)}


def _is_a_gate(paths: Paths, one: str) -> bool:
    """Whether the run stops, or stands still, until this step has gone well."""
    step = paths.graph.steps[one]
    return any(kind in step for kind in GATES) and not step.get("may_fail") and not changes(step, paths.catalogue)


def _no_yes(yes: Yes, count: int) -> str:
    who = _plain(words.some(yes.who, count))
    return f"{{}} needs no yes from {who}" + ("" if yes.asker_may else ", other than the person who started the run")


def _counts_longer(two: Two, approval: str, other: str) -> Optional[str]:
    was, now = (paths.graph.steps[one].get("valid_for", VALID_FOR) for paths, one in ((two.old, approval), (two.new, other)))
    if seconds(now) <= seconds(was):
        return None
    return f"A yes in {_plain(two.say_new.title(other))} counts for {words.length(now)}, and it was {words.length(was)}"


def _plain(text: str) -> str:
    """So that a brace in a title is not taken for the place of another."""
    return text.replace("{", "(").replace("}", ")")


def _when(found: Set[int], cases: List[Case], questions: Dict[str, Question]) -> str:
    """In which cases, when it is not all of them: the one fact that tells them apart, if there is one."""
    if len(found) == len(cases):
        return ""
    for key, question in questions.items():
        if not (question.kind == kinds.YES_NO or isinstance(question.kind, dict) and kinds.ONE_OF in question.kind):
            continue
        told = {str(cases[number][key]) for number in found}
        if all(number in found for number, case in enumerate(cases) if str(case[key]) in told):
            said = words.listed([in_text(one) for one in question.values if str(one) in told], "or")
            return f", when {words.path_in_words(question.path)} is {said}"
    return ", in some cases"


# --- what a step itself asks for ----------------------------------------------------------------------------------------------

def _of_step(two: Two, one: str) -> Iterator[str]:
    """A step that is in both versions, and that a change waits for or is."""
    was, now = two.old.graph.steps.get(one), two.new.graph.steps[one]
    if was is None:
        return
    title = two.say_new.title(one)
    if now.get("may_fail") and not was.get("may_fail"):
        yield f"{title} may fail now, and the run goes on"
    if "people" in now and "people" in was and not strict.all_covered(was["people"], now["people"]):
        yield f"{title} can be done by {words.some(now['people'])}, and it was {words.some(was['people'])}"
    for word, how in (("expect", "goes on"), ("until", "stops waiting")):
        if word in was and now.get("check") == was.get("check"):
            yield from _looser(two, one, word, how)
    if "wait" in was and "wait" in now:
        yield from _shorter(title, was["wait"], now["wait"], two)


def _looser(two: Two, one: str, word: str, how: str) -> Iterator[str]:
    """A rule over a check's own answer that lets more through."""
    was, now, title = two.old.graph.steps[one][word], two.new.graph.steps[one].get(word), two.say_new.title(one)
    if now is None:
        yield f"{title} no longer looks whether {two.say_old.rule(was)}"
        return
    answer = gives({"check": two.new.graph.steps[one]["check"]}, two.new.catalogue)
    questions: Dict[str, Question] = {}
    for rule in (was, now):
        for _, each in rules.comparisons(rule):
            want = each[rules.word_of(each)]
            asked = questions.setdefault(each["fact"], Question(each["fact"], kinds.part_of(answer, each["fact"].split("."), "")))
            asked.named.extend([] if isinstance(want, bool) else want if isinstance(want, list) else [want])
    cases = every(questions, config.WORKFLOW_COMPARE_CASES)
    if cases is None or any(rules.holds(now, case.__getitem__) and not rules.holds(was, case.__getitem__) for case in cases):
        yield f"{title} {how} when {two.say_new.rule(now)}, and it was when {two.say_old.rule(was)}"


def _shorter(title: str, was: Dict[str, Any], now: Dict[str, Any], two: Two) -> Iterator[str]:
    if "for" in was and "for" not in now or "until" in was and "until" not in now:
        yield f"{title} waits for something else than before"
    for word, less, said in (("for", _less_time, "waits"), ("until", _earlier, "waits until")):
        if word in was and word in now and was[word] != now[word] and less(was[word], now[word]):
            yield f"{title} {said} {two.say_new.length(now[word])}, and it was {two.say_old.length(was[word])}"
    late, before = now.get("no_later_than"), was.get("no_later_than")
    if before is not None and late is None:
        yield f"{title} no longer has a time after which it is too late"
    elif before is not None and late != before and not _earlier(before, late):
        yield f"{title} is too late only after {two.say_new.length(late)}, and it was after {two.say_old.length(before)}"


def _less_time(was: str, now: str) -> bool:
    """Also when it cannot be told, because a run fills one of them in."""
    return not (LENGTH.fullmatch(was) and LENGTH.fullmatch(now)) or seconds(now) < seconds(was)


def _earlier(was: str, now: str) -> bool:
    return bool(REF.search(was) or REF.search(now)) or kinds.as_time(now) < kinds.as_time(was)


def _no_longer_a_change(two: Two) -> Iterator[str]:
    """What a person does, that counted as a change outside and does not now. Nothing has to approve it any more."""
    for one, step in two.new.graph.steps.items():
        was: Step = two.old.graph.steps.get(one, {})
        if was.get("changes") and not changes(step, two.new.catalogue):
            yield f"{two.say_new.title(one)} no longer counts as a change outside, so nobody has to approve it"
