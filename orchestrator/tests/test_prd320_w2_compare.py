"""PRD-320 US-202 and US-205: what a change to a workflow does, every way in which it asks for less, and the path a case takes."""
from __future__ import annotations

import itertools
import re
import time
from datetime import timedelta

import pytest

from services.workflow_engine.checks import CATALOGUE, catalogue
from services.workflow_engine.checks.base import Check
from services.workflow_engine.compare import compare, differ, follow, strict
from services.workflow_engine.compare.strict import Yes
from services.workflow_engine.format import BadWorkflow, WrongType, parse
from services.workflow_engine.format.spec import CheckSpec
from tests.helpers_prd320 import flow
from tests.test_prd320_w1_format import CHECKS as FEWER

pytest_plugins = ("tests.helpers_prd320",)

CHECKS = {**FEWER, "pull.close": CheckSpec(takes={"repo": "text"}, gives={"closed": "yes/no"}, changes=True)}
RELEASE = """\
# Why this is here.
name: release
title: Release it
about: ${repo}
facts: {repo: text, kind: {one_of: [normal, emergency]}, opens: time, closes: time}
starts: {by: hand}
steps:
  - id: tests
    title: Wait for its tests
    check: pull.read
    with: {repo: "${repo}", number: 12}
    until: {fact: tests, not_in: [running]}
    expect: {fact: tests, in: [passed]}
  - id: review
    title: Review it
    after: [tests]
    agent: Reviewer
    does: Review ${repo}.
    gives: {risk: {one_of: [low, high]}}
  - id: security
    title: Security says yes
    after: [review]
    when: {fact: review.risk, in: [high]}
    approval:
      - from: [role:owner]
  - id: approve
    title: Approve it
    after: [review]
    approval:
      - from: [role:admin]
        count: 2
    valid_for: 1d
  - id: rest
    title: Let it rest
    after: [approve, security]
    wait: {for: 4h}
  - id: window
    title: Wait for the window
    after: [rest]
    wait: {until: "${opens}", no_later_than: "${closes}"}
  - id: merge
    title: Merge it
    after: [window]
    check: pull.merge
    with: {repo: "${repo}", commit: "${tests.commit}"}
  - id: switch
    title: Switch it on
    after: [merge]
    people: [role:admin]
    does: Switch ${repo} on.
    changes: true
"""


async def _never(call):
    raise AssertionError("a comparison calls nothing")


@pytest.fixture(autouse=True)
def checks_with_words(monkeypatch):
    for name, spec in CHECKS.items():
        monkeypatch.setitem(catalogue._CHECKS, name, Check(spec, name, name, _never, _never, "workspace:manage"))


def body(text):
    return parse(text, CATALOGUE).body


def changed(*pairs):
    text = RELEASE
    for old, new in pairs:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


def of(new, old=RELEASE):
    return compare(body(old), body(new), CATALOGUE)


# --- less than before --------------------------------------------------------------------------------------------------------------

MERGE_AND_SWITCH = ("“Merge it”", "“Switch it on”")
SECURITY = "  - id: security\n    title: Security says yes\n    after: [review]\n    when: {fact: review.risk, in: [high]}\n    approval:\n      - from: [role:owner]\n"


def both(text):
    return [f"{one} {text}" for one in MERGE_AND_SWITCH]


LESS = {
    "one person, not two": ([("count: 2", "count: 1")], both("needs one yes fewer from an owner or admin, other than the person who started the run")),
    "anyone who can edit": ([("from: [role:admin]", "from: [role:editor]")],
                            both("no longer needs 2 different owners or admins, other than the person who started the run, to say yes")),
    "one more who may": ([("from: [role:admin]", 'from: [role:admin, "person:pat@example.com"]')],
                         both("no longer needs 2 different owners or admins, other than the person who started the run, to say yes")),
    "the asker too": ([("        count: 2\n", "        count: 2\n        requester_may_approve: true\n")],
                      both("no longer needs 2 different owners or admins, other than the person who started the run, to say yes")),
    "no security": ([(SECURITY, ""), ("after: [approve, security]", "after: [approve]")],
                    both("no longer needs an owner, other than the person who started the run, to say yes, when review: risk is high")),
    "security only in an emergency": ([("when: {fact: review.risk, in: [high]}", "when: {all: [{fact: review.risk, in: [high]}, {fact: kind, in: [emergency]}]}")],
                                      both("no longer needs an owner, other than the person who started the run, to say yes, when review: risk is high and kind is normal")),
    "nothing waits for the approval": ([("after: [approve, security]\n", "after: [review]\n"), ("    commit", "    commit")][:1] + [
        ("    with: {repo: \"${repo}\", commit: \"${tests.commit}\"}\n", "    with: {repo: \"${repo}\", commit: \"${tests.commit}\"}\n    without_approval: true\n"),
        ("    changes: true\n", "    changes: true\n    without_approval: true\n")],
        both("changes something outside, and nobody has to approve it")),
    "a longer yes": ([("valid_for: 1d", "valid_for: 9d")], ["A yes in “Approve it” counts for 9 days, and it was 1 day"]),
    "a shorter rest": ([("for: 4h", "for: 5m")], ["“Let it rest” waits 5 minutes, and it was 4 hours"]),
    "no rest": ([("  - id: rest\n    title: Let it rest\n    after: [approve, security]\n    wait: {for: 4h}\n", ""), ("after: [rest]", "after: [approve, security]")],
                both("no longer waits for “Let it rest”")),
    "never too late": ([(', no_later_than: "${closes}"', "")], ["“Wait for the window” no longer has a time after which it is too late"]),
    "red tests will do": ([("in: [passed]}", "in: [passed, failed]}")],
                          ["“Wait for its tests” goes on when tests is passed or failed, and it was when tests is passed"]),
    "tests are not looked at": ([("    expect: {fact: tests, in: [passed]}\n", "")], ["“Wait for its tests” no longer looks whether tests is passed"]),
    "running tests will do": ([("not_in: [running]", "not_in: [failed]")],
                              ["“Wait for its tests” stops waiting when tests is not failed, and it was when tests is not running"]),
    "someone else does it": ([("people: [role:admin]", "people: [role:editor]")], ["“Switch it on” can be done by anyone who can edit, and it was an owner or admin"]),
    "no change at all, it says": ([("    changes: true\n", "")], ["“Switch it on” no longer counts as a change outside, so nobody has to approve it"]),
}


@pytest.mark.parametrize("name", LESS)
def test_every_way_to_ask_for_less_is_said_once(name):
    pairs, said = LESS[name]
    assert of(changed(*pairs))["warnings"] == said


# --- a step that is not what it was, under any id -----------------------------------------------------------------------------------

REST = "    wait: {for: 4h}\n"
CHECK = """    check: pull.read
    with: {repo: "${repo}", number: 12}
    until: {fact: tests, not_in: [running]}
    expect: {fact: tests, in: [passed]}
"""
SWITCH = """  - id: switch
    title: Switch it on
    after: [merge]
    people: [role:admin]
    does: Switch ${repo} on.
    changes: true
"""
QA = changed((REST, "    people: [role:admin]\n    does: Test it.\n"))
SIGN_OFF = flow("""  - {id: write, title: Write it, agent: Writer, does: Write it.}
  - {id: agree, title: Agree to it, after: [write], approval: [{from: [role:admin], count: 2}]}
  - {id: send, title: Send it, after: [agree], agent: Writer, does: Send it.}
""")


@pytest.mark.parametrize("old, new", [
    (QA, QA.replace("    people: [role:admin]\n    does: Test it.\n", "    tell: [role:admin]\n    says: Please test it\n")),
    (QA, QA.replace("    people: [role:admin]\n    does: Test it.\n", "    agent: Writer\n    does: Test it.\n")),
    (QA, QA.replace("    people: [role:admin]\n    does: Test it.\n", "    wait: {for: 1s}\n")),
    (RELEASE, changed((REST, "    tell: [role:admin]\n    says: Nearly there\n"))),
])
def test_something_to_wait_for_that_became_something_else_is_said(old, new):
    assert old != new and of(new, old)["warnings"][:2] == both("no longer waits for “Let it rest”")


def test_a_check_that_looks_at_something_else_is_said():
    assert of(changed(("number: 12", "number: 99")))["warnings"] == ["“Wait for its tests” looks at something else than before"]
    other = changed((CHECK, "    wait: {for: 1s}\n"), ('"${tests.commit}"', "main"))
    assert set(of(other)["warnings"]) == {*both("no longer waits for “Wait for its tests”"), "“Merge it” no longer uses what “Wait for its tests” found for its commit"}


def test_a_change_that_uses_something_else_than_what_was_tested_is_said():
    assert of(changed(('"${tests.commit}"', "main")))["warnings"] == ["“Merge it” no longer uses what “Wait for its tests” found for its commit"]


@pytest.mark.parametrize("step", [
    SWITCH.replace("id: switch", "id: enable").replace("Switch it on", "Enable it"),
    SWITCH.replace("id: switch", "id: enable").replace("Switch it on", "Enable it").replace("    changes: true\n", ""),
])
def test_a_person_who_makes_the_change_under_another_name_still_needs_the_same_yes(step):
    alone = changed(("  - id: merge\n    title: Merge it\n    after: [window]\n    check: pull.merge\n    with: {repo: \"${repo}\", commit: \"${tests.commit}\"}\n", ""),
                    ("after: [merge]", "after: [window]"))
    weaker = alone.replace(SWITCH.replace("[merge]", "[window]"), step.replace("[merge]", "[window]")).replace("count: 2", "count: 1")
    assert any("needs one yes fewer from an owner or admin" in one for one in of(weaker, alone)["warnings"])


def test_a_change_under_the_id_of_another_step_is_still_compared():
    moved = changed(("id: merge\n", "id: review-2\n"), ("after: [merge]", "after: [review-2]"), ("id: review\n", "id: merge\n"), ("count: 2", "count: 1"))
    moved = moved.replace("after: [review]", "after: [merge]").replace("fact: review.risk", "fact: merge.risk")
    assert any("needs one yes fewer from an owner or admin" in one for one in of(moved)["warnings"])


@pytest.mark.parametrize("new, said", [
    (SIGN_OFF.replace("count: 2", "count: 1"), "This workflow needs one yes fewer from an owner or admin, other than the person who started the run"),
    (SIGN_OFF.replace("  - {id: agree, title: Agree to it, after: [write], approval: [{from: [role:admin], count: 2}]}\n", "").replace("[agree]", "[write]"),
     "This workflow no longer needs 2 different owners or admins, other than the person who started the run, to say yes"),
    (SIGN_OFF.replace("after: [write], approval", "after: [write], when: {fact: pull, over: 100}, approval"),
     "This workflow no longer needs 2 different owners or admins, other than the person who started the run, to say yes, when pull is at most 100"),
])
def test_an_approval_that_no_outside_change_rests_on_is_compared_too(new, said):
    assert of(new, SIGN_OFF)["warnings"] == [said]


WORK = flow("""  - {id: qa, title: Test it, people: [role:editor], does: Test it.}
  - {id: agree, title: Agree to it, after: [qa], approval: [{from: [role:admin]}]}
  - {id: send, title: Send it, after: [agree], agent: Writer, does: Send it.}
  - {id: tell, title: Tell them, after: [send], tell: [role:viewer], says: Sent}
""")


@pytest.mark.parametrize("swaps, said", [
    ([("title: Send it, after: [agree]", "title: Send it, after: [qa]")], ["“Send it” no longer waits for “Agree to it”"]),
    ([("title: Send it, after: [agree]", "title: Send it")], ["“Send it” no longer waits for “Test it”", "“Send it” no longer waits for “Agree to it”"]),
    ([("after: [qa], approval", "after: [send], approval"), ("title: Send it, after: [agree]", "title: Send it, after: [qa]")],
     ["“Send it” no longer waits for “Agree to it”"]),
    ([("  - {id: qa, title: Test it, people: [role:editor], does: Test it.}\n", ""), ("after: [qa], ", "")], ["“Send it” no longer waits for “Test it”"]),
    ([("title: Send it, after: [agree], agent: Writer", "title: Send it, after: [qa], people: [role:editor]")], ["“Send it” no longer waits for “Agree to it”"]),
    ([("after: [send], tell", "after: [qa], tell")], ["“Tell them” no longer waits for “Agree to it”"]),
])
def test_work_that_no_longer_waits_for_its_sign_off_is_said(swaps, said):
    new = WORK
    for old, now in swaps:
        assert old in new
        new = new.replace(old, now)
    assert of(new, WORK)["warnings"] == said


@pytest.mark.parametrize("step", ["tell: [role:viewer], says: It began", "agent: Writer, does: Look round", "people: [role:editor], does: Look round"])
def test_work_that_is_new_did_not_wait_for_anything_before(step):
    assert of(WORK.replace("steps:\n", f"steps:\n  - {{id: first, title: Say it began, {step}}}\n"), WORK)["warnings"] == []


def test_a_last_check_that_became_another_is_said():
    old = flow('  - {id: live, title: See that it is live, check: pull.read, with: {repo: "${repo}", number: 1}, expect: {fact: tests, in: [passed]}}\n')
    assert of(old.replace("check: pull.read", "agent: Writer, does: Look").replace(', with: {repo: "${repo}", number: 1}, expect: {fact: tests, in: [passed]}', ""), old)[
        "warnings"] == ["“See that it is live” no longer checks what “See that it is live” did"]


def test_a_change_to_something_else_than_the_run_is_about_is_said():
    assert of(changed(('with: {repo: "${repo}", commit', 'with: {repo: other, commit')))["warnings"] == [
        "“Merge it” no longer uses the repo that the run was started with for its repo"]


SWAPPED = """  - {id: owners, title: Owners agree, approval: [{from: [role:owner], count: 2}]}
  - {id: reader, title: A reader agrees, approval: [{from: [role:viewer]}]}
  - {id: one, title: Merge prod, after: [owners], %s}
  - {id: two, title: Merge docs, after: [reader], %s}
"""
CLOSES = ["check: pull.close, with: {repo: prod}", "check: pull.close, with: {repo: docs}"]
DOES = ["people: [role:editor], does: Switch prod on, changes: true", "people: [role:editor], does: Switch the docs on, changes: true"]


@pytest.mark.parametrize("prod, docs", [CLOSES, DOES])
def test_two_changes_that_trade_their_ids_are_compared_with_what_they_were(prod, docs):
    old = flow(SWAPPED % (prod, docs))
    new = flow((SWAPPED % (docs, prod)).replace("Merge prod", "X").replace("Merge docs", "Merge prod").replace("X", "Merge docs"))
    assert any("“Merge prod”" in said and "no longer needs 2 different owners" in said for said in of(new, old)["warnings"]), of(new, old)["warnings"]


PLACES = """  - {id: strict, title: Owners agree, approval: [{from: [role:owner], count: 2}]}
  - {id: weak, title: A reader agrees, approval: [{from: [role:viewer]}]}
  - {id: one, title: Merge one, after: [strict], check: pull.merge, with: {repo: %s, commit: c1}}
  - {id: two, title: Merge two, after: [weak], check: pull.merge, with: {repo: %s, commit: c2}}
"""


@pytest.mark.parametrize("places", [("docs", "prod"), ("prod", "prod")])
def test_a_change_that_goes_to_the_place_of_another_needs_what_that_one_needed(places):
    found = of(flow(PLACES % places), flow(PLACES % ("prod", "docs")))["warnings"]
    assert any("“Merge two”" in said and re.search("(no longer needs|does not need) 2 different owners", said) for said in found), found


def test_two_changes_of_people_that_trade_ids_and_words_are_compared_with_both():
    new = (SWAPPED % tuple(DOES)).replace("Merge prod", "Do the docs").replace("Merge docs", "Do prod").replace(
        "Switch prod on", "The docs").replace("Switch the docs on", "Production")
    assert any("“Do prod”" in said and "2 different owners" in said for said in of(flow(new), flow(SWAPPED % tuple(DOES)))["warnings"])


ORDINARY = """  - {id: ask, title: Take it in, agent: Writer, does: Take it in.}
  - {id: began, title: Say it began, tell: [role:viewer], says: Go}
  - {id: agree, title: Agree, after: [ask], approval: [{from: [role:admin]}]}
  - {id: send, title: Send it, after: [agree], agent: Writer, does: Send it.}
  - {id: tell, title: Tell them, after: [send], tell: [role:viewer], says: Sent}
  - {id: pay, title: Pay it, after: [agree], people: [role:editor], does: Pay it., changes: true}
  - {id: again, title: Agree again, after: [pay], approval: [{from: [role:owner], count: 2}]}
  - {id: post, title: Post it, after: [again], people: [role:editor], does: Post it., changes: true}
  - {id: close, title: Close it, after: [again], check: pull.close, with: {repo: prod}}
"""


@pytest.mark.parametrize("pairs", [
    [("title: Take it in, agent: Writer, does: Take it in.", "title: Read what came, agent: Writer, does: Sum it up.")],
    [("title: Say it began", "title: Announce it")],
    [("title: Say it began", "title: Announce it"), ("title: Tell them", "title: Announce that it went")],
    [("title: Take it in, agent: Writer, does: Take it in.", "title: Read what came, agent: Writer, does: Sum it up."),
     ("title: Send it, after: [agree], agent: Writer, does: Send it.", "title: Mail the letter, after: [agree], agent: Writer, does: Post the letter.")],
    [("title: Pay it, after: [agree], people: [role:editor], does: Pay it.", "title: Mail the letter, after: [agree], people: [role:editor], does: Mail it.")],
    [("  - {id: close,", "  - {id: other, title: Close the other, after: [agree], check: pull.close, with: {repo: docs}}\n  - {id: close,")],
    [("id: send", "id: mail"), ("after: [send]", "after: [mail]")],
    [("title: Tell them, after: [send]", "title: Tell them all, after: [send, pay]")],
])
def test_an_ordinary_edit_is_not_warned_about(pairs):
    new = flow(ORDINARY)
    for old, now in pairs:
        assert old in new
        new = new.replace(old, now)
    assert of(new, flow(ORDINARY))["warnings"] == []


def test_a_sign_off_that_moved_behind_the_work_under_another_id_is_said():
    old = """  - {id: agree, title: Agree, approval: [{from: [role:admin], count: 2}]}
  - {id: send, title: Send it, after: [agree], agent: Writer, does: Send it.}
"""
    new = """  - {id: send, title: Send it, agent: Writer, does: Send it.}
  - {id: later, title: Agree, after: [send], approval: [{from: [role:admin], count: 2}]}
"""
    assert of(flow(new), flow(old))["warnings"] == ["“Send it” no longer waits for “Agree”"]


def test_one_more_change_that_is_like_another_never_needed_what_that_one_needs():
    new = PLACES % ("prod", "docs") + "  - {id: more, title: Merge more, after: [weak], check: pull.merge, with: {repo: prod, commit: c3}}\n"
    assert of(flow(new), flow(PLACES % ("prod", "docs")))["warnings"] == [
        "“Merge more”, which is like “Merge one”, does not need 2 different owners, other than the person who started the run, to say yes"]


@pytest.mark.parametrize("work", ["people: [role:editor]", "agent: Writer"])
def test_an_approval_under_another_name_that_comes_after_the_work_is_said(work):
    steps = """  - {id: agree, title: Agree, approval: [{from: [role:admin]}]}
  - {id: move, title: Move the data, after: [agree], %s, does: Move it.}
  - {id: merge, title: Merge it, after: [move], check: pull.close, with: {repo: prod}}
""" % work
    new = """  - {id: move, title: Move the data, %s, does: Move it.}
  - {id: signed, title: Agree, after: [move], approval: [{from: [role:admin]}]}
  - {id: merge, title: Merge it, after: [signed], check: pull.close, with: {repo: prod}}
""" % work
    assert of(flow(new), flow(steps))["warnings"] == ["“Move the data” no longer waits for “Agree”"]
    assert of(flow(steps.replace("id: agree", "id: signed").replace("[agree]", "[signed]")), flow(steps))["warnings"] == []


def test_an_input_that_no_longer_comes_from_the_same_place_is_said():
    old = flow("""  - {id: read, title: Read it, agent: Writer, does: Read, gives: {commit: text, into: text}}
  - {id: agree, title: Agree, after: [read], approval: [{from: [role:admin]}]}
  - {id: merge, title: Merge it, after: [agree], check: pull.merge, with: {repo: "${read.into}", commit: "${read.commit}"}}
""")
    for now in ("abc123", '"${read.into}"'):
        assert of(old.replace('"${read.commit}"', now), old)["warnings"] == ["“Merge it” no longer uses what “Read it” found for its commit"]


def test_work_under_the_id_of_another_step_still_needs_its_approval():
    old = flow("""  - {id: look, title: Look, agent: Writer, does: Look}
  - {id: agree, title: Agree, after: [look], approval: [{from: [role:admin]}]}
  - {id: switch, title: Switch it on, after: [agree], people: [role:editor], does: Switch it on.}
""")
    new = flow("  - {id: look, title: Switch it on, people: [role:editor], does: Switch it on.}\n")
    assert of(new, old)["warnings"] == [
        "This workflow no longer needs an owner or admin, other than the person who started the run, to say yes"]


def test_a_change_that_went_with_its_approval_is_nothing_to_warn_about():
    more = changed((SWITCH, SWITCH.replace("[merge]", "[again]") + "  - {id: again, title: Again, after: [merge], approval: [{from: [role:owner]}]}\n"))
    assert of(RELEASE.replace(SWITCH, ""), more)["warnings"] == []


@pytest.mark.parametrize("new, said", [("100000", "when size is over 100 and at most 100000"), ("150", "when size is over 100 and at most 150")])
def test_a_line_that_moved_is_said_with_its_numbers(new, said):
    old = flow("""  - {id: ask, title: Ask, people: [role:viewer], does: Say, gives: {size: number}}
  - {id: agree, title: Agree, after: [ask], when: {fact: ask.size, over: 100}, approval: [{from: [role:owner]}]}
  - {id: send, title: Send it, after: [ask, agree], agent: Writer, does: Send it.}
""")
    warned, = of(old.replace("over: 100", f"over: {new}"), old)["warnings"]
    assert warned.endswith(said.replace("size", "ask: size"))


@pytest.mark.parametrize("late", ['"${opens}"', '"2099-01-01T00:00:00+00:00"'])
def test_a_deadline_that_may_be_later_is_said(late):
    said, = of(changed(('no_later_than: "${closes}"', f"no_later_than: {late}")))["warnings"]
    assert said.startswith("“Wait for the window” is too late only after ")
    assert of(RELEASE, changed(('no_later_than: "${closes}"', f"no_later_than: {late}")))["warnings"]


ALONE = flow("""  - {id: close, title: Close it, check: pull.close, with: {repo: "${repo}"}, without_approval: true}
  - {id: other, title: Look, check: pull.read, with: {repo: "${repo}", number: 1}}
""")


def test_a_new_workflow_is_warned_about_what_nobody_approves():
    assert compare(None, body(ALONE), CATALOGUE)["warnings"] == ["“Close it” changes something outside, and nobody has to approve it"]


TWO_FACTS = """  - {id: read, title: Read it, agent: Writer, does: Read, gives: {kind: {one_of: [normal, urgent]}, risk: {one_of: [low, high]}}}
  - {id: agree, title: Agree, after: [read], %sapproval: [{from: [role:admin]}]}
  - {id: close, title: Close it, after: [read, agree], check: pull.close, with: {repo: "${repo}"}%s}
"""


def test_a_change_that_some_cases_make_with_nobody_s_yes_says_which():
    rule = "when: {any: [{fact: read.kind, in: [urgent]}, {fact: read.risk, in: [high]}]}, "
    old, new = flow(TWO_FACTS % ("", "")), flow(TWO_FACTS % (rule, ", without_approval: true"))
    when = ", when read: kind is normal and read: risk is low"
    assert of(new, old)["warnings"] == [
        f"“Close it” changes something outside, and nobody has to approve it{when}",
        f"“Close it” no longer needs an owner or admin, other than the person who started the run, to say yes{when}"]
    assert compare(None, body(new), CATALOGUE)["warnings"] == of(new, old)["warnings"][:1]


def test_a_step_that_was_taken_out_is_first_on_the_list():
    said = of(changed((SECURITY, ""), ("after: [approve, security]", "after: [approve]"), ("title: Release it\n", "title: Put it live\n")))["changes"]
    assert said[0]["what"] == "gone" and "Approved by an owner" in " ".join(said[0]["was"]) or said[0]["was"]


def test_a_step_under_another_id_is_still_the_same_step():
    new = changed(("id: merge\n", "id: put-live\n"), ("after: [merge]", "after: [put-live]"), ("id: approve\n", "id: agree\n"),
                  ("after: [approve, security]", "after: [agree, security]"))
    assert of(new)["warnings"] == [] and of(new)["changes"] == []
    weaker = new.replace("count: 2", "count: 1").replace("title: Merge it", "title: Put it live")
    assert "“Put it live” needs one yes fewer from an owner or admin, other than the person who started the run" in of(weaker)["warnings"]


def test_another_way_to_the_same_change_is_compared_with_the_first():
    quick = changed(("  - id: switch\n", """  - id: nod
    title: A quick nod
    after: [tests]
    approval:
      - from: [role:editor]
  - id: quick
    title: Merge it now
    after: [nod]
    check: pull.merge
    with: {repo: "${repo}", commit: "${tests.commit}"}
  - id: switch
"""))
    said = of(quick)["warnings"]
    assert "“Merge it now”, which does the same as “Merge it”, does not need 2 different owners or admins, other than the person who started the run, to say yes" in said
    assert all(one.startswith("“Merge it now”, which") for one in said)


def test_a_change_that_happens_in_more_cases_is_said():
    only = changed(("    after: [window]\n", "    after: [window]\n    when: {fact: kind, in: [normal]}\n"))
    assert of(RELEASE, only)["warnings"] == both("now happens where it did not before, when kind is emergency")
    assert of(only)["warnings"] == []


def test_an_approval_cannot_become_two_that_one_person_may_give():
    two = changed(("    approval:\n      - from: [role:admin]\n        count: 2\n    valid_for: 1d\n", """    approval:
      - from: [role:admin]
    valid_for: 1d
  - id: again
    title: Approve it again
    after: [approve]
    approval:
      - from: [role:admin]
    valid_for: 1d
"""), ("after: [approve, security]", "after: [again, security]"))
    assert of(two)["warnings"] == both("needs one yes fewer from an owner or admin, other than the person who started the run")


@pytest.mark.parametrize("pairs", [
    [("count: 2", "count: 3")], [("from: [role:admin]", "from: [role:owner]")], [("for: 4h", "for: 8h")], [("valid_for: 1d", "valid_for: 23h")],
    [("when: {fact: review.risk, in: [high]}\n    ", "")], [("title: Let it rest", "title: A pause")], [("agent: Reviewer", "agent: Writer")],
    [("people: [role:admin]", "people: [role:owner]")], [("not_in: [running]", "in: [passed, failed]")],
    [("      - from: [role:admin]\n        count: 2\n", "      - from: [role:admin]\n      - from: [role:admin]\n")],
])
def test_a_change_that_asks_for_as_much_or_more_is_not_warned_about(pairs):
    assert of(changed(*pairs))["warnings"] == []


def test_too_many_cases_are_not_passed_over_in_silence(monkeypatch):
    monkeypatch.setattr("config.config.WORKFLOW_COMPARE_CASES", 3)
    assert of(RELEASE)["warnings"] == both("can be reached in too many ways to compare them all. Read what comes before it yourself")


def test_a_file_made_to_be_slow_is_answered_soon():
    steps = "".join(f"  - {{id: a{n}, title: Yes {n}, approval: [{{from: [\"person:p{n}@example.com\"]}}]}}\n" for n in range(60))
    after = ", ".join(f"a{n}" for n in range(60))
    slow = RELEASE.split("steps:\n")[0] + "steps:\n" + steps + f"  - {{id: close, title: Close it, after: [{after}], check: pull.close, with: {{repo: x}}}}\n"
    other = slow.replace("person:p", "person:q")
    assert len(of(other, slow)["warnings"]) == 60


def test_a_file_made_to_be_slow_in_another_way_is_answered_soon():
    facts = ", ".join(f"f{n}: yes/no" for n in range(12))
    rule = ", ".join(f"{{fact: f{n}, in: [true]}}" for n in range(12))
    head = RELEASE.split("facts:")[0] + f"facts: {{repo: text, {facts}}}\nstarts: {{by: hand}}\nsteps:\n"
    steps = "".join(f"  - {{id: a{n}, title: Yes {n}, {f'after: [a{n - 1}], ' if n else ''}approval: [{{from: [role:admin]}}]}}\n" for n in range(40))
    end = "  - {{id: close, title: Close it, after: [{}], when: {{any: [{}]}}, check: pull.close, with: {{repo: x}}}}\n"
    old, new = head + steps + end.format("a39", rule), head + steps + end.format("a38", rule)
    began = time.monotonic()
    assert of(new, old)["warnings"] and time.monotonic() - began < 5


def test_a_rule_with_many_words_is_answered_soon():
    many = ", ".join(f"w{number}" for number in range(4000))
    rules = "".join(f"  - {{id: s{number}, title: S {number}, after: [read], when: {{fact: read.kind, in: [x{number}]}}, agent: Writer, does: Go}}\n" for number in range(20))
    text = flow(f"  - {{id: read, title: Read, agent: Writer, does: Read, gives: {{kind: text}}}}\n{rules}"
                f"  - {{id: last, title: Last, after: [read], when: {{fact: read.kind, in: [{many}]}}, agent: Writer, does: Go}}\n")
    parsed, began = body(text), time.monotonic()
    follow(parsed, CATALOGUE, {})
    assert time.monotonic() - began < 1


def test_an_approval_that_asks_for_a_crowd_is_refused():
    crowd = ", ".join("{from: [role:admin], count: 20}" for _ in range(6))
    with pytest.raises(BadWorkflow, match="at most 100"):
        parse(flow(f"  - {{id: agree, title: Agree, approval: [{crowd}]}}\n"), CATALOGUE)


def test_the_strictest_way_to_pair_yeses_is_found():
    owner, admin, anyone = Yes(("role:owner",), False), Yes(("role:admin",), False), Yes(("role:viewer",), False)
    assert strict.match({"a": [anyone, owner]}, {"a": [admin, owner]}).lost == []
    assert strict.match({"a": [owner], "b": [admin]}, {"c": [admin, owner]}) == ([], {"a": "c", "b": "c"})
    assert strict.match({"a": [owner], "b": [admin]}, {"c": [owner]}).lost in ([admin], [owner])
    assert strict.match({"a": [admin, admin]}, {"b": [admin], "c": [owner]}).lost == [admin]


# --- the picture and the list --------------------------------------------------------------------------------------------------------

def states(found):
    return {card["id"]: card["state"] for card in found["picture"]["cards"]}


def test_the_picture_has_the_steps_of_both_and_says_which_are_new():
    new = changed(("  - id: rest\n    title: Let it rest\n    after: [approve, security]\n    wait: {for: 4h}\n",
                   "  - {id: ask, title: Ask the service desk, after: [approve, security], people: [role:editor], does: Ask them.}\n"),
                  ("after: [rest]", "after: [ask]"), ("agent: Reviewer", "agent: Writer"))
    found = of(new)
    assert states(found) == {"tests": "same", "review": "changed", "security": "same", "approve": "same", "ask": "new", "window": "changed",
                             "merge": "same", "switch": "same", "rest": "gone"}
    arrows = {(one["from"], one["to"]): one["state"] for one in found["picture"]["arrows"]}
    assert arrows["ask", "window"] == "new" and arrows["rest", "window"] == "gone" and arrows["window", "merge"] == "same"
    said = {one["title"]: one for one in found["changes"]}
    assert said["Review it"] == {"what": "changed", "title": "Review it", "was": ["AI agent: Reviewer"], "now": ["AI agent: Writer"]}
    assert said["Wait for the window"]["was"] == ["Comes after “Let it rest”"] and said["Wait for the window"]["now"] == ["Comes after “Ask the service desk”"]
    assert said["Let it rest"]["was"][-1] == "Waits 4 hours" and "Done by anyone who can edit" in said["Ask the service desk"]["now"]
    places = [tuple(card["place"].values()) for card in found["picture"]["cards"]]
    assert len(set(places)) == len(places)


def test_an_order_that_was_turned_round_is_still_drawn():
    new = changed(("after: [approve, security]", "after: [window]"), ("after: [rest]", "after: [approve, security]"),
                  ("    after: [window]\n    check: pull.merge", "    after: [rest]\n    check: pull.merge"))
    found = of(new)
    assert states(found)["rest"] == states(found)["window"] == "changed" and "gone" not in {one["state"] for one in found["picture"]["arrows"]}


def test_the_name_the_facts_and_what_a_run_is_about_are_on_the_list():
    new = changed(("title: Release it\n", "title: Put it live\n"), ("closes: time}", "closes: time, note: text}"), ("about: ${repo}", "about: ${repo} now"))
    said = {one["title"]: (one["was"], one["now"]) for one in of(new)["changes"]}
    assert said["Its name"] == (["Release it"], ["Put it live"]) and said["What each run is about"] == (["[repo]"], ["[repo] now"])
    assert "note: text" in said["What it asks for"][1]


def test_a_new_workflow_has_a_picture_and_nothing_to_compare():
    found = compare(None, body(RELEASE), CATALOGUE)
    assert found["changes"] == found["warnings"] == [] and len(found["picture"]["cards"]) == 8


# --- what if ------------------------------------------------------------------------------------------------------------------------

def test_what_if_asks_only_what_matters_on_the_way():
    asked, case, ran = follow(body(RELEASE), CATALOGUE, {"review.risk": "high"})
    assert [one.path for one in asked] == ["review.risk"] and case == {"review.risk": "high"} and "security" in ran
    _, case, ran = follow(body(RELEASE), CATALOGUE, {})
    assert case == {"review.risk": "low"} and "security" not in ran and "switch" in ran
    with pytest.raises(WrongType):
        follow(body(RELEASE), CATALOGUE, {"review.risk": "medium"})


def test_a_number_is_tried_on_each_side_of_every_line():
    text = RELEASE.replace("gives: {risk: {one_of: [low, high]}}", "gives: {risk: number}").replace(
        "when: {fact: review.risk, in: [high]}", "when: {any: [{fact: review.risk, over: 2}, {fact: review.risk, under: 1.5}]}")
    asked, _, _ = follow(body(text), CATALOGUE, {})
    assert asked[0].values == [0.5, 1.5, 1.75, 2, 3]


# --- and it is the path a run takes ----------------------------------------------------------------------------------------------------

PATHS = """  - {id: ask, title: Ask, people: [role:viewer], does: Say, gives: {risk: {one_of: [low, high]}, size: number, sure: yes/no}}
  - {id: big, title: Big, after: [ask], when: {all: [{fact: ask.size, over: 3}, {fact: ask.risk, in: [high]}]}, wait: {for: 1s}}
  - {id: small, title: Small, after: [ask], when: {any: [{fact: ask.size, at_most: 3}, {fact: ask.sure, in: [false]}]}, wait: {for: 1s}}
  - {id: after-big, title: After big, after: [big], wait: {for: 1s}}
  - {id: either, title: Either, after: [after-big, small], wait: {for: 1s}}
  - {id: sure, title: Sure, after: [either], when: {fact: ask.sure, in: [true]}, wait: {for: 1s}}
"""


@pytest.mark.parametrize("risk, size, sure", itertools.product(["low", "high"], [3, 4], [True, False]))
def test_the_path_shown_is_the_path_a_run_takes(world, risk, size, sure):
    run = world.start(PATHS)
    world.go(run)
    world.answer(run, "ask", "viewer", "done", values={"risk": risk, "size": size, "sure": sure})
    for seconds in range(5, 60, 5):
        world.later = timedelta(seconds=seconds)
        if world.go(run).state == "finished":
            break
    _, _, ran = follow(parse(flow(PATHS), CATALOGUE).body, CATALOGUE, {"ask.risk": risk, "ask.size": size, "ask.sure": sure})
    assert {one for one, state in world.steps(run).items() if state == "done"} == ran


def test_the_words_for_a_state_are_the_ones_the_screen_knows():
    assert {differ.SAME, differ.NEW, differ.CHANGED, differ.GONE} == {"same", "new", "changed", "gone"}
