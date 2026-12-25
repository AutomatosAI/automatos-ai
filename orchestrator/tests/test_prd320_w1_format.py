"""PRD-320 US-101: a workflow file is read, or refused with the line that is wrong."""
from __future__ import annotations

import pytest

from services.workflow_engine.format import BadWorkflow, CheckSpec, WrongType, parse
from services.workflow_engine.format import kinds, rules, values
from services.workflow_engine.format.graph import Graph

CHECKS = {
    "pull.read": CheckSpec(takes={"repo": "text", "number": "number"},
                           gives={"tests": {"one_of": ["passed", "failed", "running"]}, "commit": "text", "size": "number",
                                  "labels": {"list_of": "text"}, "opened": "time"}),
    "pull.merge": CheckSpec(takes={"repo": "text", "commit": "text"}, gives={"merged": "yes/no"}, changes=True),
    "pull.revert": CheckSpec(takes={"repo": "text"}, gives={"reverted": "yes/no"}, changes=True,
                             reverses=("pull.merge",)),
}

GOOD = """\
# A change, from its pull request to live.
name: change-to-live
title: Take a change live
about: ${repo}#${pull}
facts: {repo: text, pull: number}
starts: {by: hand}
steps:
  - id: tests
    title: Wait for its tests
    check: pull.read
    with: {repo: "${repo}", number: "${pull}"}
    until: {fact: tests, not_in: [running]}
    give_up_after: 4h
  - id: review
    title: Review the change
    after: [tests]
    when: {fact: tests.tests, in: [passed]}
    agent: Reviewer
    does: Review ${about}.
    gives: {risk: {one_of: [low, high]}, findings: text}
  - id: approve
    title: Approve the change
    after: [review]
    approval:
      - from: [role:admin, person:pat@example.com]
        count: 2
    valid_for: 2d
  - id: merge
    title: Merge it
    after: [approve]
    check: pull.merge
    with: {repo: "${repo}", commit: "${tests.commit}"}
"""


def refused(text: str, *words: str) -> BadWorkflow:
    with pytest.raises(BadWorkflow) as caught:
        parse(text, CHECKS)
    for word in words:
        assert word in str(caught.value), str(caught.value)
    return caught.value


def with_line(old: str, new: str) -> str:
    assert GOOD.count(old) == 1, old
    return GOOD.replace(old, new)


def test_a_good_file_is_read_and_kept_word_for_word():
    read = parse(GOOD, CHECKS)
    assert read.text == GOOD
    assert [step["id"] for step in read.body["steps"]] == ["tests", "review", "approve", "merge"]
    assert read.digest != parse(GOOD + "\n", CHECKS).digest


@pytest.mark.parametrize("old, new, line, said", [
    ("title: Take a change live\n", "", None, "has no title"),
    ("title: Take a change live", "title: Take a change live\ntitle: Again", 4, "title is given twice"),
    ("title: Take a change live", "titel: Take a change live", 3, "no field called titel"),
    ("name: change-to-live", "name: Change To Live", 2, "small letters"),
    ("about: ${repo}#${pull}", "about: ${tests.commit}", 4, "It can only use facts"),
    ("pull: number}", "pull: whole}", 5, "not a kind of value"),
    ("starts: {by: hand}", "starts: {by: magic}", 6, "starts"),
    ("  - id: review", "  - id: tests", 14, "two steps are called tests"),
    ("  - id: review", "  - id: repo", 14, "same name as a fact"),
    ("    agent: Reviewer\n", "    agent: Reviewer\n    check: pull.read\n", 14, "exactly one of"),
    ("    agent: Reviewer\n", "    agent: Reviewer\n    changes: true\n", 19, "no field called changes"),
    ("    agent: Reviewer", "    agent: ${repo}", 18, "cannot be filled in"),
    ("    does: Review ${about}.\n", "", 14, "does is missing"),
    ("    does: Review ${about}.", "    does: Review ${merge.merged}.", 19, "does not come before it"),
    ("    does: Review ${about}.", "    does: Review ${tests.size.big}.", 19, "there is no big"),
    ("    does: Review ${about}.", "    does: Review ${tests}.", 19, "which part of tests"),
    ("    does: Review ${about}.", "    does: Review ${nobody}.", 19, "nothing gives it"),
    ("after: [review]", "after: [nobody]", 23, "there is no such step"),
    ("in: [passed]", "in: [pased]", 17, "should be one of passed, failed, running"),
    ("{fact: tests.tests, in: [passed]}", "{fact: tests.tests, over: 3}", 17, "only a number or a time"),
    ("{fact: tests.tests, in: [passed]}", "{fact: tests.tests, is: passed}", 17, "A rule is one fact"),
    ("not_in: [running]", "not_in: [runing]", 12, "should be one of"),
    ("    give_up_after: 4h", "    give_up_after: soon", 13, "length of time"),
    ("check: pull.merge", "check: pull.marge", 31, "no check called pull.marge"),
    ('commit: "${tests.commit}"}', 'commit: 3}', 32, "should be text"),
    ('commit: "${tests.commit}"}', 'commit: "${tests.size}"}', 32, "should be text"),
    ('commit: "${tests.commit}"}', 'comit: "${tests.commit}"}', 32, "takes repo, commit"),
    ("role:admin", "role:boss", 25, "is not role:"),
    ("count: 2", "count: 0", 26, "number of people"),
    ("count: 2", "count: 2\n        one: 1", 27, "no field called one"),
    ("valid_for: 2d", "valid_for: 2 days", 27, "length of time"),
])
def test_each_mistake_is_refused_with_its_line(old, new, line, said):
    problem = refused(with_line(old, new), said)
    assert (problem.line if line else None) == line, str(problem)


@pytest.mark.parametrize("text, said", [
    ("", "empty"), ("- a\n- b", "list of fields"), ("name: [", "cannot be read"),
    ("a: &x 1\nb: *x", "anchor"), ("a: !!python/object:os.system x", "tag"), ("name: x\n" + "a" * 300_000, "over 256 KB"),
    ("[" * 60 + "]" * 60, "too deep"), ("? [a]\n: 1", "one word"),
])
def test_a_file_that_is_not_a_workflow_is_refused(text, said):
    refused(text, said)


@pytest.mark.parametrize("leak", [
    "https://example.com/hook", "postgres://db", "ghp_" + "a1" * 12, "password: hunter22", "api_" + "key=" + "a1" * 8,
    "-----BEGIN KEY", "xoxb-" + "1234567890-abc",
])
def test_a_secret_or_an_address_is_refused_wherever_it_is(leak):
    problem = refused(GOOD + f"# {leak}\n", "Name a connection")
    assert problem.line == GOOD.count("\n") + 1
    assert leak not in str(problem)


def test_words_mean_what_they_say():
    """Only true and false are yes and no, and a date stays text."""
    text = with_line("one_of: [low, high]", "one_of: [yes, no, 2026-12-25, 1.5, on]")
    assert parse(text, CHECKS).body["steps"][1]["gives"]["risk"]["one_of"] == ["yes", "no", "2026-12-25", 1.5, "on"]


def test_steps_that_go_round_in_a_circle_are_refused():
    refused(with_line("    check: pull.read", "    after: [merge]\n    check: pull.read"), "circle")


# --- a change needs an approval ----------------------------------------------------------------------

def test_a_change_with_no_approval_is_refused_unless_the_file_says_so():
    text = with_line("after: [approve]", "after: [review]")
    assert refused(text, "with no approval").line == 28
    assert parse(text + "    without_approval: true\n", CHECKS)


def test_a_way_round_the_approval_is_found():
    """The approval is skipped when its rule does not hold, and the merge has another way in."""
    text = with_line("after: [approve]", "after: [approve, review]").replace(
        "    after: [review]\n    approval:", "    after: [review]\n    when: {fact: review.risk, in: [high]}\n    approval:")
    refused(text, "with no approval")


def test_two_ways_with_an_approval_each_are_enough():
    text = GOOD.replace("    after: [review]\n    approval:", "    after: [review]\n    when: {fact: review.risk, in: [high]}\n    approval:")
    text = text.replace("  - id: merge\n", "  - id: quick\n    title: Quick yes\n    after: [review]\n    when: {fact: review.risk, in: [low]}\n"
                        "    approval:\n      - from: [role:editor]\n  - id: merge\n").replace("after: [approve]", "after: [approve, quick]")
    assert parse(text, CHECKS)


def test_a_change_cannot_use_what_its_approvers_could_not_see():
    late = ("  - id: again\n    title: Read it again\n    after: [approve]\n    check: pull.read\n"
            "    with: {repo: \"${repo}\", number: \"${pull}\"}\n  - id: merge\n")
    text = GOOD.replace("  - id: merge\n", late).replace("after: [approve]\n    check: pull.merge", "after: [again]\n    check: pull.merge")
    assert parse(text, CHECKS)
    refused(text.replace("${tests.commit}", "${again.commit}"), "not known yet when approve is asked")


def test_a_person_who_changes_something_needs_an_approval_too():
    step = "  - id: phone\n    title: Phone the shop\n    people: [role:editor]\n    does: Change the price.\n    changes: true\n"
    refused(GOOD + step, "with no approval")
    assert parse(GOOD + step.replace("    people", "    after: [approve]\n    people"), CHECKS)


def test_only_a_check_that_changes_nothing_is_asked_again():
    refused(GOOD + "    until: {fact: merged, in: [true]}\n", "cannot have until")


def test_undoing_is_for_a_change_that_came_before():
    step = "  - id: back\n    title: Put it back\n    after: [merge]\n    check: pull.revert\n    with: {repo: \"${repo}\"}\n    undoes: %s\n"
    assert parse(GOOD + step % "merge", CHECKS)
    refused(GOOD + step % "tests", "is not the reverse")
    refused(GOOD + step.replace("after: [merge]", "after: [approve]") % "merge", "does not come before it")
    refused(GOOD + (step % "merge").replace("${repo}", "other"), "its repo is not the same")
    refused(GOOD + (step % "merge").replace("pull.revert", "pull.merge").replace('"}', '", commit: x}'), "is not the reverse")


def test_after_a_check_that_may_fail_only_that_is_known():
    text = GOOD + "    may_fail: true\n  - id: tell\n    title: Say so\n    after: [merge]\n    people: [role:editor]\n    does: Say %s.\n"
    assert parse(text % "${merge.failed} ${merge.error}", CHECKS)
    refused(text % "${merge.merged}", "there is no merged")


# --- what may have been skipped ----------------------------------------------------------------------

def test_a_step_cannot_use_one_that_may_have_been_skipped():
    step = "  - id: end\n    title: End\n    after: [review, tests]\n    people: [role:editor]\n    does: Read ${review.findings}.\n"
    refused(GOOD + step, "may have been skipped")
    assert parse(GOOD + step.replace("[review, tests]", "[review]"), CHECKS)


def test_the_order_is_known():
    graph = Graph(parse(GOOD, CHECKS).body)
    assert graph.before("merge") == {"tests", "review", "approve"}
    assert graph.may_be_skipped("merge") and not graph.may_be_skipped("tests")


# --- values and rules --------------------------------------------------------------------------------

@pytest.mark.parametrize("value, kind", [
    ("3", "number"), (True, "number"), (float("nan"), "number"), (3, "text"), ("yes", "yes/no"), ("2026-12-25T10:00:00", "time"),
    ("2026-12-25", "time"), ([1, "a"], {"list_of": "number"}), ({"a": 1}, {"b": "number"}), (1, {"one_of": [True]}),
])
def test_a_value_of_another_kind_is_refused_and_never_converted(value, kind):
    with pytest.raises(WrongType):
        kinds.fit(value, kind, "it")


def test_filling_in_happens_once():
    """What a fact holds is text, also when it looks like a reference."""
    facts = {"a": "${b}", "b": "secret", "many": ["x", "y"], "ok": True}
    assert values.fill("say ${a}", facts) == "say ${b}"
    assert values.fill("${many}", facts) == ["x", "y"]
    assert values.fill("${many} ${ok}", facts) == "x, y yes"


@pytest.mark.parametrize("rule, answer", [
    ({"fact": "n", "over": 2}, False), ({"fact": "n", "at_least": 2}, True), ({"fact": "n", "in": [2.0]}, True),
    ({"fact": "ok", "in": [1]}, False), ({"fact": "none", "empty": True}, True),
    ({"fact": "when", "under": "2026-12-25T10:00:00+02:00"}, False),
    ({"all": [{"fact": "n", "in": [2]}, {"any": [{"fact": "ok", "in": [False]}, {"fact": "n", "under": 3}]}]}, True),
])
def test_a_rule_is_worked_out(rule, answer):
    facts = {"n": 2, "ok": True, "none": [], "when": "2026-12-25T09:00:00+00:00"}
    assert rules.holds(rule, lambda name: values.look_up(name, facts)) is answer


def test_a_check_says_what_its_answer_has_to_be():
    text = GOOD.replace("    until: {fact: tests, not_in: [running]}\n", "    until: {fact: tests, not_in: [running]}\n    expect: {fact: tests, in: [passed]}\n")
    assert parse(text, CHECKS).body["steps"][0]["expect"] == {"fact": "tests", "in": ["passed"]}
    refused(text.replace("in: [passed]", "in: [green]"), "green")
    refused(text.replace("expect: {fact: tests", "expect: {fact: nothing"), "nothing")
    refused(GOOD + "    expect: {fact: merged, in: [true]}\n", "cannot have expect")
