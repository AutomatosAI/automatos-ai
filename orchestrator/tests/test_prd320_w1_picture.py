"""PRD-320 US-106 and rule 15: the picture shows everything a file does."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from services.workflow_engine import examples, store
from services.workflow_engine.checks import CATALOGUE, catalogue
from services.workflow_engine.checks.base import Check
from services.workflow_engine.format import CheckSpec, parse
from services.workflow_engine.format.errors import Fault
from services.workflow_engine.format.meaning import check_meaning
from services.workflow_engine.format.shape import check_shape
from services.workflow_engine.format.starting import check_starts
from services.workflow_engine.picture import draw
from tests.helpers_prd320 import flow

pytest_plugins = ("tests.helpers_prd320",)


@pytest.fixture(autouse=True)
def a_check_that_measures(outside_system, monkeypatch):
    spec = CheckSpec(takes={"repo": "text", "number": "number"}, gives={
        "tests": {"one_of": ["passed", "failed", "running"]}, "commit": "text", "size": "number"})
    monkeypatch.setitem(catalogue._CHECKS, "test.size", Check(spec, "Measure it", "Measure {repo}", outside_system.read))

EXAMPLES = sorted((Path(store.__file__).parent / "examples").glob("*.yaml"))
EVERYTHING = """name: everything
title: Everything there is
about: ${repo}
facts: {repo: text, pull: number, urgent: yes/no, opens: time, closes: time, level: {one_of: [1, 2]}, names: {list_of: text}}
starts: {by: hand}
steps:
  - {id: read, title: Read it, check: test.size, with: {repo: "${repo}", number: 12}, until: {any: [{fact: size, over: 3}, {fact: tests, in: [passed]}]}, give_up_after: 2h, expect: {fact: tests, in: [passed, failed]}}
  - {id: look, title: Look, after: [read], when: {all: [{fact: urgent, in: [true]}, {any: [{fact: read.size, at_least: 5}, {fact: names, empty: false}]}, {fact: opens, under: "2030-01-01T00:00:00Z"}, {fact: level, in: [1]}]}, agent: Reviewer, does: "Look at ${repo}, commit ${read.commit}", gives: {commit: text, found: {list_of: text}}}
  - {id: check, title: Check it by hand, after: [read], people: [role:editor, "person:pat@example.com"], does: "Check ${repo}", gives: {good: yes/no}}
  - {id: approve, title: Approve, after: [look, check], approval: [{from: [role:admin], count: 2}, {from: [role:owner, "person:pat@example.com"], requester_may_approve: true}], valid_for: 2d}
  - {id: rest, title: Rest, after: [approve], wait: {for: 1h}}
  - {id: window, title: Window, after: [rest], wait: {until: "${opens}", no_later_than: "${closes}"}}
  - {id: merge, title: Merge, after: [window], check: test.merge, with: {repo: "${repo}", number: 12}, may_fail: true}
  - {id: back, title: Put it back, after: [merge], when: {fact: merge.failed, in: [false]}, check: test.unmerge, with: {repo: "${repo}", number: 12}, undoes: merge}
  - {id: tell, title: Say so, after: [merge], people: [role:viewer], does: "Tell ${repo}", changes: true}
  - {id: post, title: Post it, people: [role:viewer], does: Post it, changes: true, without_approval: true}
"""
_REST = 'opens: "2031-01-01T00:00:00Z", closes: "2031-01-02T00:00:00Z", level: 1, names: [a]'
BY_ITSELF = [EVERYTHING.replace("starts: {by: hand}", f"starts: {starts}") for starts in (
    f'{{by: schedule, at: "0 9 * * 1", zone: Europe/London, with: {{repo: "to ${{schedule.time}}", pull: 7, urgent: true, {_REST}}}}}',
    f'{{by: ticket, column: review, with: {{repo: "${{ticket.id}}", pull: 7, urgent: false, {_REST}}}}}',
    f'{{by: webhook, with: {{repo: "${{body.repo.name}}", pull: "${{body.number}}", urgent: false, {_REST}}}}}')]


def words_of(picture):
    """Everything a person can read on it."""
    head = picture["head"]
    said = [head["title"], head["name"], head["starts"], *(fact["label"] + fact["says"] for fact in head["facts"])]
    said += ["".join(part.get("text") or f"[{part['fact']}]" for part in head["about"])]
    said += [one["label"] + "".join(part.get("text") or f"[{part['fact']}]" for part in one["parts"]) for one in head["given"]]
    for card in picture["cards"]:
        said += [card["title"], *("".join(part.get("text") or f"[{part['fact']}]" for part in line["parts"]) for line in card["lines"])]
    return said


def seen(body):
    """What a person sees: the words, which card has them, and the arrows. Not the ids."""
    picture = draw(body, CATALOGUE)
    number = {card["id"]: at for at, card in enumerate(picture["cards"])}
    return json.dumps([words_of(picture), sorted([number[one["from"]], number[one["to"]]] for one in picture["arrows"])])


def leaves(value, path=()):
    if isinstance(value, dict):
        for key, one in value.items():
            yield from leaves(one, (*path, key))
    elif isinstance(value, list):
        for at, one in enumerate(value):
            yield from leaves(one, (*path, at))
    else:
        yield path, value


def others(value, body):
    """Other values that could stand where ``value`` does."""
    if isinstance(value, bool):
        return [not value]
    if isinstance(value, (int, float)):
        return [value + 1, value + 2]
    facts = ["${%s}" % name for name in body["facts"]] + ["${read.commit}", "${tests.commit}", "${release.saw}"]
    roles = ["role:owner", "role:admin", "role:editor", "role:viewer", "person:sam@example.com"]
    return [value + "x", "9h", "running", "passed", "text", "number", "yes/no", "time", "Writer", "2031-05-05T00:00:00Z", "30 7 1 * *", "Asia/Tokyo", "done",
            "${schedule.time}", "${ticket.id}", "${ticket.title}", "${body.other}", *facts, *roles,
            *body["facts"], *CATALOGUE]


def put(body, path, value):
    changed = copy.deepcopy(body)
    at = changed
    for key in path[:-1]:
        at = at[key]
    at[path[-1]] = value
    return changed


def without(body):
    """The file with one field or one list item taken away, each in turn."""
    def places(value, path=()):
        for key in value if isinstance(value, dict) else range(len(value)) if isinstance(value, list) else ():
            yield (*path, key)
            yield from places(value[key], (*path, key))
    for path in places(body):
        changed = copy.deepcopy(body)
        at = changed
        for key in path[:-1]:
            at = at[key]
        del at[path[-1]]
        yield path, changed


def still_good(body):
    """``body`` when a file could say it. What ``parse`` checks, without writing and reading thousands of files."""
    try:
        check_shape(body)
        check_starts(body)
        check_meaning(body, CATALOGUE)
    except Fault:
        return None
    return body


SAYS_WHAT_IS_SO_ANYWAY = {  # writing out what a missing field means changes nothing
    "requester_may_approve": False, "count": 1, "valid_for": "7d", "give_up_after": "1d", "changes": False, "may_fail": False,
    "without_approval": False,
}


def does_the_same(path, value):
    return path[-1] in SAYS_WHAT_IS_SO_ANYWAY and value == SAYS_WHAT_IS_SO_ANYWAY[path[-1]] or path[-1] == "id"


@pytest.mark.parametrize("source", [*(path.read_text("utf-8") for path in EXAMPLES), EVERYTHING, *BY_ITSELF],
                         ids=[*(path.stem for path in EXAMPLES), "everything", "on-a-schedule", "by-a-ticket", "by-a-call"])
def test_every_change_that_alters_what_a_file_does_alters_its_picture(outside_system, source):
    body = parse(source, CATALOGUE).body
    was, tried = seen(body), 0
    for path, value in leaves(body):
        for other in others(value, body):
            changed = still_good(put(body, path, other)) if other != value else None
            if changed is not None and changed != body and path[-1] != "id":
                tried += 1
                assert seen(changed) != was, f"{'.'.join(map(str, path))}: {value!r} -> {other!r} does not show"
    for path, less in without(body):
        changed = still_good(less)
        gone = body
        for key in path:
            gone = gone[key]
        if changed is not None and changed != body and not does_the_same(path, gone):
            tried += 1
            assert seen(changed) != was, f"without {'.'.join(map(str, path))} it looks the same"
    assert tried > 50


@pytest.mark.parametrize("source", [*(path.read_text("utf-8") for path in EXAMPLES), EVERYTHING, *BY_ITSELF])
def test_no_card_shows_what_only_a_file_has(outside_system, source):
    said = "\n".join(words_of(draw(parse(source, CATALOGUE).body, CATALOGUE)))
    for never in ("${", "role:", "person:", "\x02", *CATALOGUE):
        assert never not in said


def test_each_step_a_person_does_says_whether_it_changes_something_outside(outside_system):
    picture = draw(parse(EVERYTHING, CATALOGUE).body, CATALOGUE)
    said = {card["id"]: words for card in picture["cards"] for words in ["\n".join(
        "".join(part.get("text", "") for part in line["parts"]) for line in card["lines"])]}
    assert "Changes nothing outside this workspace" in said["check"]
    assert "Changes something outside" in said["tell"] and "nobody has to approve it" in said["post"]
    assert "in some cases" not in said["post"]
    assert {card["id"] for card in picture["cards"] if card["unapproved"]} == {"post"}
    assert {card["id"] for card in picture["cards"] if card["changes"]} == {"merge", "back", "tell", "post"}


def test_a_fact_is_told_apart_from_text_that_looks_like_one(outside_system):
    body = parse(EVERYTHING.replace('does: "Tell ${repo}"', 'does: "Tell [repo] \\x02repo\\x03"'), CATALOGUE).body
    tell = next(card for card in draw(body, CATALOGUE)["cards"] if card["id"] == "tell")
    assert {"text": "Tell [repo] repo"} in [line["parts"][0] for line in tell["lines"]]


def test_two_answers_with_one_name_say_which_step_they_are_from(outside_system):
    one = EVERYTHING.replace("  - {id: post", '  - {id: also, title: Also, after: [read], people: [role:viewer], does: "See ${read.commit}"}\n  - {id: post')
    both = one.replace("  - {id: post", '  - {id: too, title: Too, after: [check], people: [role:viewer], does: "See ${again.commit}"}\n'
                       '  - {id: again, title: Read again, check: test.size, with: {repo: "${repo}", number: 1}}\n  - {id: post')
    both = both.replace("after: [check], people: [role:viewer], does: \"See ${again", "after: [check, again], people: [role:viewer], does: \"See ${again")
    assert "See [commit]" in words_of(draw(parse(one, CATALOGUE).body, CATALOGUE))
    said = words_of(draw(parse(both, CATALOGUE).body, CATALOGUE))
    assert "See [commit (from “Read it”)]" in said and "See [commit (from “Read again”)]" in said


def test_every_card_is_below_what_it_waits_for_and_no_two_share_a_place(outside_system):
    for source in (*(path.read_text("utf-8") for path in EXAMPLES), EVERYTHING):
        picture = draw(parse(source, CATALOGUE).body, CATALOGUE)
        row = {card["id"]: card["place"]["row"] for card in picture["cards"]}
        places = [(at["row"], at["column"]) for at in [card["place"] for card in picture["cards"]]
                  + [spot for arrow in picture["arrows"] for spot in arrow["through"]]]
        assert all(row[one["from"]] < row[one["to"]] for one in picture["arrows"]) and len(places) == len(set(places))


def test_the_examples_are_offered_with_the_agents_they_need():
    offered = {one["name"]: one for one in examples.offered()}
    assert set(offered) == {
        "change-to-live", "new-starter", "release-window",
        "order-fulfilment-webhook", "alert-triage-and-fix-loop",
    } == {path.stem for path in EXAMPLES}
    assert offered["change-to-live"]["agents"] == ["Reviewer"] and offered["change-to-live"]["source"].startswith("# From a pull")


def test_a_change_that_only_some_cases_need_a_yes_for_says_so(outside_system):
    source = flow("""  - {id: read, title: Read it, agent: Writer, does: Read, gives: {risk: {one_of: [low, high]}}}
  - {id: agree, title: Agree, after: [read], when: {fact: read.risk, in: [high]}, approval: [{from: [role:admin]}]}
  - {id: post, title: Post it, after: [read, agree], people: [role:editor], does: Post it., changes: true, without_approval: true}
""")
    card, = (card for card in draw(parse(source, CATALOGUE).body, CATALOGUE)["cards"] if card["id"] == "post")
    said = "".join(part["text"] for part in card["lines"][-1]["parts"])
    assert said == "Changes something outside, and in some cases nobody has to approve it. Just before, “Agree” must still hold, unless skipped"
