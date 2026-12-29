"""Every way in which a new version asks for less than the old one did, in words, each said once.

It is worked out from the two files by code. The model that wrote the change has no say in it. Each change that a workflow makes
outside is compared in every case that its rules can tell apart: who has to approve it, what it waits for, and whether it
happens where it did not before. An approval that no such change rests on is compared by itself.

A step's id is only its name, and a file may give it to another step. So a step is held to be the one that was there only as far
as it is of the same kind and does the same. Where another step was more like it, it is compared with both."""
from __future__ import annotations

from functools import partial
from typing import Any, Callable, Collection, Dict, FrozenSet, Iterable, Iterator, List, NamedTuple, Optional, Set, Tuple

from config import config
from services.workflow_engine import words
from services.workflow_engine.approval_independence import classify_step_sensitivity, sensitivity_rank
from services.workflow_engine.approvals import VALID_FOR
from services.workflow_engine.compare import strict
from services.workflow_engine.compare.cases import Case, Paths, Question, every, together
from services.workflow_engine.compare.strict import Match, Needs, Yes
from services.workflow_engine.compare.when import in_which
from services.workflow_engine.format import kinds, rules
from services.workflow_engine.format.graph import changes
from services.workflow_engine.format.meaning import gives, references
from services.workflow_engine.format.spec import LENGTH, REF, Step, kind_of
from services.workflow_engine.format.values import seconds
from services.workflow_engine.picture.say import Say

GATES = ("wait", "check", "people")
ACTS = ("agent", "people", "check")
WORK = ("agent", "people", "tell")
WHOLE = "This workflow"
Look = Callable[[FrozenSet[str], FrozenSet[str]], Iterable[str]]
NOBODY = "{} changes something outside, and nobody has to approve it"
TOO_MANY = "can be reached in too many ways to compare them all. Read what comes before it yourself"


class Two(NamedTuple):
    """The old version and the new one, with the same id for the same step."""

    old: Paths
    new: Paths
    say_old: Say
    say_new: Say


def warnings(old: Paths, new: Paths) -> List[str]:
    two = Two(old, new, Say(old.body, old.catalogue), Say(new.body, new.catalogue))
    made = _changes_of(new)
    twins = [(one, twin) for one in made for twin in _twins(two, one, _changes_of(old)) or [None]]
    most = config.WORKFLOW_COMPARE_CASES // (len(twins) + 1)
    said = [warning for one, twin in twins for warning in _of_change(two, one, twin, most)]
    said += _of_the_other_approvals(two, {twin for _, twin in twins if twin is not None}, most)
    said += _work_that_waits_for_less(two, list(said))
    said += [warning for one in new.graph.order for warning in _of_step(two, one)]
    said += _no_longer_a_change(two)
    return list(dict.fromkeys(said))


def _has_without_approval(step: Step) -> bool:
    if step.get("without_approval"):
        return True
    if "repeat" in step:
        return any(inner.get("without_approval") for inner in step["repeat"].get("body", ()))
    return False


def of_a_new_one(new: Paths) -> List[str]:
    """A workflow that is new asks for less than nothing. What it changes with nobody's yes is said all the same."""
    say = Say(new.body, new.catalogue)
    most = config.WORKFLOW_COMPARE_CASES // (len(new.graph.order) + 1)
    return [warning for one in _changes_of(new) if _has_without_approval(new.graph.steps[one]) for warning in _nobody(new, say.title(one), one, most)]


def _nobody(paths: Paths, title: str, one: str, most: int) -> Iterator[str]:
    """In which cases a change is made with nobody's yes. The others may still ask for one."""
    questions = paths.questions({one, *paths.graph.before(one)})
    less = Less()
    for case in every(questions, most) or ():
        ran = frozenset(paths.ran_in(case, {one, *paths.graph.before(one)}))
        if one in ran:
            less.add(case, ran, ran, lambda now, _: () if _resting(paths, one, now) else (NOBODY,))
    yield from less.said(title, questions) if less.cases else (NOBODY.format(title),)


def _changes_of(paths: Paths) -> List[str]:
    return [one for one in paths.graph.order if changes(paths.graph.steps[one], paths.catalogue)]


# --- what has to come before a change -----------------------------------------------------------------------------------------

class Less:
    """What is no longer needed, and in which cases."""

    def __init__(self) -> None:
        self.cases: List[Case] = []  # each case in which there is something to compare
        self.missing: Dict[str, Set[int]] = {}  # what is missing, and the numbers of its cases
        self.seen: Dict[Any, List[str]] = {}  # what was missing on two ways that were compared before

    def add(self, case: Case, ran: FrozenSet[str], ran_before: FrozenSet[str], look: Look) -> None:
        """``look`` compares the two ways that the case takes. Many cases take the same two."""
        self.cases.append(case)
        ways = ran, ran_before
        if ways not in self.seen:
            self.seen[ways] = list(look(ran, ran_before))
        for what in self.seen[ways]:
            self.missing.setdefault(what, set()).add(len(self.cases) - 1)

    def said(self, lead: str, questions: Dict[str, Question]) -> Iterator[str]:
        for what, found in self.missing.items():
            yield what.format(lead) + in_which(found, self.cases, questions)


def _of_change(two: Two, one: str, twin: Optional[str], most: int) -> Iterator[str]:
    step, title, was = two.new.graph.steps[one], two.say_new.title(one), two.old.graph.steps.get(twin or "", {})
    if _has_without_approval(step) and not _has_without_approval(was):
        alone = list(_nobody(two.new, title, one, most))
        yield from alone
        if alone == [NOBODY.format(title)]:  # in every case, so there is nobody left to name
            return
    if "undoes" in step and "undoes" not in was:
        yield f"{title} puts back what {two.say_new.title(step['undoes'])} did, by itself. No approval holds it up"
        return
    if twin is None or "undoes" in step or "undoes" in was:
        return
    questions = _questions(two, {one, *two.new.graph.before(one)}, {twin, *two.old.graph.before(twin)})
    cases = _cases(two, questions, most)
    if cases is None:
        yield f"{title} {TOO_MANY}"
        return
    less = Less()
    for case in cases:
        ran, ran_before = _ways(two, case, one, twin)
        if one in ran:
            less.add(case, ran, ran_before, partial(_missing, two, one, twin))
    if twin != one and _says(two.new.graph.steps.get(twin, {})) == _says(was):  # that one is still there, and this is one more
        like = "does the same as" if "check" in step and step.get("with") == was.get("with") else "is like"
        yield from map(_beside, less.said(f"{title}, which {like} {two.say_old.title(twin)},", questions))
        return
    lead = title if twin == one else f"{title}, which does the same as {two.say_old.title(twin)}," if "check" in step else (
        f"{title}, which is there in place of {two.say_old.title(twin)},")
    yield from less.said(lead, questions)


def _beside(warning: str) -> str:
    """It never needed what the other one needs, so nothing is "no longer" so."""
    for now, then in (("”, no longer needs ", "”, does not need "), ("”, no longer waits for ", "”, does not wait for "),
                      ("”, now happens where it did not before", "”, happens where that one does not")):
        warning = warning.replace(now, then, 1)
    return warning


def _ways(two: Two, case: Case, one: str, twin: str) -> Tuple[FrozenSet[str], FrozenSet[str]]:
    return (frozenset(two.new.ran_in(case, {one, *two.new.graph.before(one)})),
            frozenset(two.old.ran_in(case, {twin, *two.old.graph.before(twin)})))


def _questions(two: Two, new: Collection[str], old: Collection[str]) -> Dict[str, Question]:
    return together(two.new.questions(new), two.old.questions(old))


def _cases(two: Two, questions: Dict[str, Question], most: int) -> Optional[Iterator[Case]]:
    """None when there are too many. The more approvals there are to pair, the fewer cases there is time for."""
    pairs = max(len(_approvals(paths, paths.graph.order)) for paths in (two.old, two.new))
    return every(questions, max(most // max(pairs // 4, 1), 1))


def _twins(two: Two, one: str, among: List[str]) -> List[str]:
    """The steps that did this before: the one with this id, and each other that had something this one has only now, such as
    the place that it changes. Without one of this id, those that were the most like it. A person's step that is like none of
    those may stand in for one that is not there any more."""
    old, step = two.old.graph.steps, two.new.graph.steps[one]
    alike = {other: _says(old[other]) & _says(step) for other in among
             if kind_of(old[other]) == kind_of(step) and old[other].get("check") == step.get("check")}
    if one in alike:
        reworded = changes(step, two.new.catalogue) and _is_reworded(two, one)
        traded = [other for other in alike if other != one and reworded and _is_reworded(two, other)]
        return [one, *(other for other in alike if other != one and (other in traded or alike[other] - alike[one]))]
    most = max(map(len, alike.values()), default=0)
    if most:
        return [other for other in alike if len(alike[other]) == most]
    return [other for other in alike if _is_gone(two, other)][:1]


def _is_reworded(two: Two, one: str) -> bool:
    """Whether nothing is left of what the step of this id said. Two of them may have traded their ids."""
    return not _says(two.old.graph.steps[one]) & _says(two.new.graph.steps.get(one, {}))


def _says(step: Step) -> Set[Tuple[str, str]]:
    """What a step does: its words and its inputs."""
    return {(word, repr(step[word])) for word in ("title", "does") if word in step} | {
        (f"with.{name}", repr(value)) for name, value in step.get("with", {}).items()}


def _is_gone(two: Two, one: str) -> bool:
    """Whether the step is not there any more, or was a change and is none now."""
    old, new = two.old.graph.steps[one], two.new.graph.steps.get(one)
    return new is None or changes(old, two.old.catalogue) and not changes(new, two.new.catalogue)


def _alike(was: Step, now: Step) -> int:
    """How many of the things that say what a step does are the same in both."""
    given, gives_now = was.get("with", {}), now.get("with", {})
    return sum(word in was and was[word] == now.get(word) for word in ("title", "does")) + sum(
        name in given and given[name] == value for name, value in gives_now.items())


def _missing(two: Two, one: str, twin: str, ran: FrozenSet[str], ran_before: FrozenSet[str]) -> Iterator[str]:
    if twin not in ran_before:
        yield "{} now happens where it did not before"
        return
    now, was = _resting(two.new, one, ran), _resting(two.old, twin, ran_before)
    matched = strict.match(was, now)
    yield from _fewer(matched, was, two.say_old)
    yield from _count_longer(two, matched)
    still = {other for other in two.new.graph.before(one) if other in ran}
    for gate in two.old.graph.order:
        if gate in ran_before and gate in two.old.graph.before(twin) and _is_a_gate(two.old, gate) and not (gate in still and _is_the_same(two, gate)):
            yield f"{{}} no longer waits for {_plain(two.say_old.title(gate))}"


def _resting(paths: Paths, one: str, ran: Collection[str]) -> Dict[str, Needs]:
    made = [other for other in ran if other != one and changes(paths.graph.steps[other], paths.catalogue)]
    return _approvals(paths, paths.graph.resting_on(one, "approval", ran, made))


def _approvals(paths: Paths, steps: Collection[str]) -> Dict[str, Needs]:
    return {one: strict.needs(paths.graph.steps[one]["approval"]) for one in steps if "approval" in paths.graph.steps[one]}


def _is_a_gate(paths: Paths, one: str) -> bool:
    """Whether the run stops, or stands still, until this step has gone well."""
    step = paths.graph.steps[one]
    return any(kind in step for kind in GATES) and not step.get("may_fail") and not changes(step, paths.catalogue)


def _is_the_same(two: Two, one: str) -> bool:
    was, now = two.old.graph.steps[one], two.new.graph.steps[one]
    return kind_of(was) == kind_of(now) and was.get("check") == now.get("check")


def _fewer(matched: Match, was: Dict[str, Needs], say: Say) -> Iterator[str]:
    for yes in dict.fromkeys(matched.lost):
        lost, all_of_them = matched.lost.count(yes), sum(needs.count(yes) for needs in was.values())
        if (ticket := strict.ticket_in(yes)) is not None:
            yield f"{{}} no longer waits for this ticket to say yes: {_plain(say.ticket(*ticket))}"
        elif (rule := strict.rule_in(yes)) is not None:
            yield f"{{}} no longer needs the standing rule {rule} to be on"
        else:
            yield _less_of(yes, lost, all_of_them)


def _less_of(yes: Yes, lost: int, all_of_them: int) -> str:
    apart = "" if yes.asker_may else ", other than the person who started the run"
    if lost < all_of_them:
        return f"{{}} needs {'one yes' if lost == 1 else f'{lost} yeses'} fewer from {_plain(words.some(yes.who))}{apart}"
    return f"{{}} no longer needs {_plain(words.some(yes.who, lost))}{apart + ',' if apart else ''} to say yes"


def _count_longer(two: Two, matched: Match) -> Iterator[str]:
    for approval, other in matched.pairs.items():
        was, now = (paths.graph.steps[one].get("valid_for", VALID_FOR) for paths, one in ((two.old, approval), (two.new, other)))
        if seconds(now) > seconds(was):
            yield f"A yes in {_plain(two.say_new.title(other))} counts for {words.length(now)}, and it was {words.length(was)}"


def _plain(text: str) -> str:
    """So that a brace in a title is not taken for the place of another."""
    return text.replace("{", "(").replace("}", ")")


# --- the approvals that no change outside rests on ------------------------------------------------------------------------------

def _of_the_other_approvals(two: Two, twins: Set[str], most: int) -> Iterator[str]:
    """An agent or a person may do the real work after an approval, and the file does not say that it is a change."""
    compared = {before for twin in twins for before in two.old.graph.before(twin)}
    old = [one for one in _approvals(two.old, two.old.graph.order) if one not in compared and not _went_with_its_work(two, one)]
    if not old:
        return
    new = [one for one in _approvals(two.new, two.new.graph.order) if one not in compared]
    steps = [{other for one in some for other in (one, *paths.graph.before(one))} for paths, some in ((two.new, new), (two.old, old))]
    questions = _questions(two, *steps)
    cases = _cases(two, questions, most)
    if cases is None:
        yield f"{WHOLE} {TOO_MANY.replace('before it', 'before each step')}"
        return
    less = Less()
    for case in cases:
        ran, ran_before = frozenset(two.new.ran_in(case, steps[0])), frozenset(two.old.ran_in(case, steps[1]))
        if any(one in ran_before for one in old):
            less.add(case, ran, ran_before, partial(_lost, two, old, new))
    yield from less.said(WHOLE, questions)


def _lost(two: Two, old: List[str], new: List[str], ran: FrozenSet[str], ran_before: FrozenSet[str]) -> Iterator[str]:
    was = _approvals(two.old, [one for one in old if one in ran_before])
    matched = strict.match(was, _approvals(two.new, [one for one in new if one in ran]))
    yield from _fewer(matched, was, two.say_old)
    yield from _count_longer(two, matched)


def _work_that_waits_for_less(two: Two, said: List[str]) -> Iterator[str]:
    """The file does not say that an agent's or a person's work is a change, so what came before it is compared by itself. Only
    the first piece of work after an approval or a gate is named: the rest comes after that. Nor is it named for one that a
    change was ``said`` not to wait for either."""
    named: Dict[str, Set[str]] = {}
    worked = [one for one in two.old.graph.order if _is_work(two.old, one)]
    pairs = [(one, twin) for one in two.new.graph.order if _is_work(two.new, one)
             for twin in dict.fromkeys([*_twins(two, one, worked), *(old for old in worked if old == one)])]  # its kind may have changed
    for one, twin in sorted(pairs, key=lambda pair: worked.index(pair[1])):
        before = two.old.graph.before(twin)
        for gate in _no_longer_before(two, one, twin):
            less = f"no longer waits for {_plain(two.say_old.title(gate))}"
            if not named.setdefault(gate, set()) & before and not any(less in warning for warning in said):
                named[gate].add(twin)
                yield f"{two.say_new.title(one)} {less}"


def _no_longer_before(two: Two, one: str, twin: str) -> Iterator[str]:
    old, still = two.old.graph, two.new.graph.before(one)
    before = [gate for gate in old.order if gate in old.before(twin)]
    asked = strict.match(_approvals(two.old, before), _approvals(two.new, [other for other in two.new.graph.order if other in still]))
    for gate in before:
        if "approval" in old.steps[gate]:
            if gate not in still and asked.lost and not _is_with_the_others(two, gate):
                yield gate
        elif _is_a_gate(two.old, gate) and not (gate in still and _is_the_same(two, gate)):
            yield gate


def _is_with_the_others(two: Two, gate: str) -> bool:
    """An approval that is gone, that held up no change, and that no new one can stand in for is said with the others already."""
    old, new = two.old.graph, two.new.graph.steps
    return gate not in new and not any(gate in old.before(one) for one in _changes_of(two.old)) and not any(
        "approval" in step for one, step in new.items() if one not in old.steps)


def _is_work(paths: Paths, one: str) -> bool:
    step = paths.graph.steps[one]
    return kind_of(step) in WORK and not changes(step, paths.catalogue)


def _went_with_its_work(two: Two, approval: str) -> bool:
    """Whether all that came after it is gone too, with nothing new that could be the same work."""
    old, new = two.old.graph, two.new.graph.steps
    after = [one for one in old.order if approval in old.before(one)]
    return bool(after) and approval not in new and not any(one in new for one in after) and not any(
        kind_of(step) in ACTS and any(old.steps.get(one, {}).get(word) != step.get(word) for word in ("check", "with", "does")) for one, step in new.items())


# --- what a step itself asks for ----------------------------------------------------------------------------------------------

def _of_step(two: Two, one: str) -> Iterator[str]:
    """A step that is in both versions."""
    was, now = two.old.graph.steps.get(one), two.new.graph.steps[one]
    if was is None:
        return
    if not _is_the_same(two, one):
        if "check" in was and any(word in was for word in ("until", "expect")) and not any(one in two.old.graph.before(other) for other in two.old.graph.order):
            yield f"{two.say_new.title(one)} no longer checks what {two.say_old.title(one)} did"
        return
    title = two.say_new.title(one)
    if now.get("may_fail") and not was.get("may_fail"):
        yield f"{title} may fail now, and the run goes on"
    if "people" in now and not strict.all_covered(was["people"], now["people"]):
        yield f"{title} can be done by {words.some(now['people'])}, and it was {words.some(was['people'])}"
    for word, how in (("expect", "goes on"), ("until", "stops waiting")):
        if word in was:
            yield from _looser(two, one, word, how)
    if "check" in now:
        yield from _with_something_else(two, one)
    if "wait" in now:
        yield from _shorter(title, was["wait"], now["wait"], two)
    yield from _lower_sensitivity(title, was, now, two)


def _lower_sensitivity(title: str, was: Step, now: Step, two: Two) -> Iterator[str]:
    if "approval" not in now or "approval" not in was:
        return
    old_tier = classify_step_sensitivity(two.old.body, was, two.old.catalogue)
    new_tier = classify_step_sensitivity(two.new.body, now, two.new.catalogue)
    if sensitivity_rank(new_tier) < sensitivity_rank(old_tier):
        yield f"{title} lowers its sensitivity from {old_tier} to {new_tier}"


def _with_something_else(two: Two, one: str) -> Iterator[str]:
    """A check that something waits for and that looks elsewhere, or a change that is not of what an earlier step found."""
    was, now = (paths.graph.steps[one].get("with", {}) for paths in (two.old, two.new))
    title = two.say_new.title(one)
    if not changes(two.new.graph.steps[one], two.new.catalogue):
        gone_through = (paths.graph.steps[one].get("for_each") for paths in (two.old, two.new))
        if (was != now or next(gone_through) != next(gone_through)) and any(one in two.new.graph.before(other) for other in two.new.graph.order):
            yield f"{title} looks at something else than before"
        return
    uses = set(references(now))
    for path, name in (used for used in references(was) if used not in uses):
        found_by = name.split(".")[0]
        what = f"what {two.say_old.title(found_by)} found" if found_by in two.old.graph.steps else f"the {words.plain(name)} that the run was started with"
        yield f"{title} no longer uses {what} for its {words.plain(str(path[0]))}"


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
    elif before is not None and late != before and _may_be_later(before, late):
        yield f"{title} is too late only after {two.say_new.length(late)}, and it was after {two.say_old.length(before)}"


def _less_time(was: str, now: str) -> bool:
    """Also when it cannot be told, because a run fills one of them in."""
    return not (LENGTH.fullmatch(was) and LENGTH.fullmatch(now)) or seconds(now) < seconds(was)


def _earlier(was: str, now: str) -> bool:
    return bool(REF.search(was) or REF.search(now)) or kinds.as_time(now) < kinds.as_time(was)


def _may_be_later(was: str, now: str) -> bool:
    """Also when it cannot be told, because a run fills one of them in."""
    return bool(REF.search(was) or REF.search(now)) or kinds.as_time(now) > kinds.as_time(was)


def _no_longer_a_change(two: Two) -> Iterator[str]:
    """What a person does, that counted as a change outside and does not now. Nothing has to approve it any more."""
    for one, step in two.new.graph.steps.items():
        was: Step = two.old.graph.steps.get(one, {})
        if was.get("changes") and not changes(step, two.new.catalogue):
            yield f"{two.say_new.title(one)} no longer counts as a change outside, so nobody has to approve it"
