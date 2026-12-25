"""PRD-320 US-303 and US-305: a ticket's status is an approval, and what a change rests on is read again just before it."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from sqlalchemy import text

from services.workflow_engine.checks import catalogue, checks_here
from services.workflow_engine.checks.base import CheckFailed, NoAnswer, Ticket
from services.workflow_engine.compare import compare
from services.workflow_engine.format import BadWorkflow, parse
from services.workflow_engine.format.edit import editable
from services.workflow_engine.naming import not_named
from tests.helpers_prd320 import FACTS, flow

pytest_plugins = ("tests.helpers_prd320",)

SAYS_YES = "{ticket: test.ticket, with: {change: CHG1}, approved_when: {fact: approval, in: [approved]}"
APPROVE = "  - {id: approve, title: Approve it, approval: [%s]}\n"
BY_TICKET = APPROVE % (SAYS_YES + ", refused_when: {fact: approval, in: [rejected]}}")
MERGE = '  - {id: merge, title: Merge it, after: [%s], check: test.merge, with: {repo: "${repo}", number: "${pull}"}}\n'
FLOW = BY_TICKET + MERGE % "approve"
ABOUT = "Change CHG1. Deploy acme/shop, pull request #12"


def at(minutes: float) -> str:
    return (datetime.now(timezone.utc) + timedelta(minutes=minutes)).isoformat()


def ticket(approval: str = "approved", says: str = ABOUT, set_by: Any = ("ann",), kind: str = "normal", opens: float = -5, closes: float = 60) -> Ticket:
    return Ticket({"approval": approval, "kind": kind, "opens": at(opens), "closes": at(closes)}, says, list(set_by), "automatos")


@pytest.fixture
def there(world):
    world.outside.ticket = ticket()
    return world.outside


# --- a yes from a ticket ------------------------------------------------------------------------------------------------------------------

def test_a_ticket_that_says_yes_lets_the_change_be_made(world, there):
    run = world.go(world.start(FLOW, by="admin"))
    assert run.state == "finished" and there.asked == ["ticket", "already", "do"]
    assert there.calls[-1].acts_for == world.people["admin"]
    rests_on = world.step(run.id, "merge")["rests_on"]
    assert [(one["ticket"], one["with"], one["gave"]["approval"], one["set_by"]) for one in rests_on] == [("test.ticket", {"change": "CHG1"}, "approved", ["ann"])]


@pytest.mark.parametrize("answer, why", [
    (ticket("requested"), "approval: requested"),
    (ticket("sort of approved"), "approval: sort of approved"),
    (ticket(says="Change CHG1. Deploy acme/shop, pull request #13"), "It does not name number 12"),
    (ticket(says="Change CHG1. Deploy acme/shop-admin #12"), "It does not name repo acme/shop"),
    (ticket(set_by=["automatos"]), "Automatos set that status itself, so it does not count"),
    (ticket(set_by=["ann", "automatos"]), "Automatos set that status itself, so it does not count"),
    (ticket(set_by=[]), "It does not say who set that status, so it does not count"),
    (CheckFailed("There is no such record"), "There is no such record"),
    (NoAnswer("The line is dead"), "The line is dead"),
])
def test_anything_short_of_a_yes_waits_and_says_why(world, there, answer, why):
    there.ticket = answer
    run = world.go(world.start(FLOW, by="admin"))
    assert run.state == "running" and there.asked == ["ticket"]
    assert [one["why"] for one in run.waits] == [f"Waiting for a ticket. Read change CHG1: {why}"]


def test_a_ticket_that_does_not_answer_in_time_is_no_yes(world, there, monkeypatch):
    async def hangs(_call):
        import asyncio
        await asyncio.sleep(60)
    monkeypatch.setitem(catalogue._CHECKS, "test.ticket", replace(catalogue._CHECKS["test.ticket"], ticket=hangs, timeout_seconds=0.01))
    run = world.go(world.start(FLOW, by="admin"))
    assert run.state == "running" and "No answer in 0.01 seconds" in run.waits[0]["why"]


def test_it_is_asked_again_and_less_often_the_longer_it_takes(world, there):
    there.ticket = ticket("requested")
    run_id = world.start(FLOW, by="admin")
    world.go(run_id)
    world.later = timedelta(seconds=20)
    world.go(run_id)
    assert there.asked == ["ticket"]
    world.later = timedelta(seconds=31)
    world.go(run_id)
    assert there.asked == ["ticket"] * 2
    world.later = timedelta(hours=1)
    world.go(run_id)
    world.later = timedelta(hours=1, seconds=100)
    world.go(run_id)
    assert there.asked == ["ticket"] * 3
    there.ticket = ticket()
    world.later = timedelta(hours=1, seconds=310)
    assert world.go(run_id).state == "finished"


def test_a_slow_ticket_is_not_asked_again_at_once(world, there):
    """An answer that took longer than the pause between two of them is as old as its call, and still the latest there can be."""
    there.ticket = ticket("requested")
    run_id = world.start(FLOW, by="admin")
    [claim] = world.look(run_id).claims
    world.later = timedelta(seconds=40)
    assert world.make(claim).claims == [] and world.look(run_id).claims == []
    world.later = timedelta(seconds=71)
    assert len(world.look(run_id).claims) == 1


def test_a_refused_key_is_somebodys_to_mend(world, there):
    there.ticket = CheckFailed("The key was refused")
    assert world.go(world.start(FLOW, by="admin")).waits[0]["stuck"] is True


def test_a_ticket_that_says_no_ends_the_run(world, there):
    there.ticket = ticket("rejected")
    run = world.go(world.start(FLOW, by="admin"))
    assert (run.state, run.outcome) == ("stopped", "Read change CHG1: it says no. approval: rejected")


def test_a_no_in_a_ticket_about_something_else_is_not_a_no_to_this(world, there):
    there.ticket = ticket("rejected", says="Change CHG1. Something else")
    assert world.go(world.start(FLOW, by="admin")).state == "running"


def test_a_ticket_and_a_person_are_both_needed(world, there):
    run_id = world.start(APPROVE % (SAYS_YES + "}, {from: [role:admin]}") + MERGE % "approve")
    world.go(run_id)
    assert world.step(run_id, "approve")["why"] == "Waiting for a yes from an owner or admin"
    world.answer(run_id, "approve", "admin")
    assert world.go(run_id).state == "finished"
    assert there.calls[-1].acts_for == world.people["admin"]


def test_someone_has_to_be_allowed_to_make_the_change(world, there):
    """The ticket is nobody here, so the person who started the run has to be allowed to, or one more yes is asked for."""
    run_id = world.start(FLOW, by="editor")
    world.go(run_id)
    assert "Nobody who said yes may do this themselves" in world.step(run_id, "merge")["why"] and "do" not in there.asked
    world.answer(run_id, "approve", "admin")
    assert world.go(run_id).state == "finished" and there.calls[-1].acts_for == world.people["admin"]


# --- read again just before the change ------------------------------------------------------------------------------------------------------

def held_up(world, by: str = "admin", rest: str = MERGE % "again") -> Any:
    """A run whose ticket said yes, and that now waits an hour before the change."""
    run_id = world.start(BY_TICKET + "  - {id: again, title: Wait an hour, after: [approve], wait: {for: 1h}}\n" + rest, by=by)
    world.go(run_id)
    world.later = timedelta(minutes=61)
    return run_id


def test_a_yes_that_was_taken_back_in_the_ticket_does_not_count(world, there):
    run_id = held_up(world)
    there.ticket = ticket("requested")
    run = world.go(run_id)
    assert run.state == "running" and "do" not in there.asked
    assert [(one["step"], one["why"]) for one in run.waits] == [
        ("approve", "Waiting for a ticket. Read change CHG1: approval: requested"), ("merge", "Waiting for Approve it again")]
    there.ticket = ticket()
    world.later = timedelta(minutes=75)
    assert world.go(run_id).state == "finished"


def test_a_ticket_that_cannot_be_reached_now_holds_the_change_up(world, there):
    run_id = held_up(world)
    there.ticket = NoAnswer("The line is dead")
    assert world.go(run_id).state == "running" and "do" not in there.asked


def test_a_no_given_since_then_ends_the_run(world, there):
    run_id = held_up(world)
    there.ticket = ticket("rejected")
    assert world.go(run_id).state == "stopped" and "do" not in there.asked


def test_a_reading_is_made_once_however_many_workers_look(world, there):
    run_id = held_up(world)
    first, second = world.look(run_id), world.look(run_id)
    assert len(first.claims) == 1 and second.claims == []
    assert world.make(first.claims[0]).claims


def test_a_reading_that_came_back_too_late_is_dropped(world, there):
    run_id = held_up(world)
    late = world.look(run_id).claims[0]
    world.later += timedelta(minutes=5)
    assert world.look(run_id).claims
    assert world.make(late).claims == [] and "do" not in there.asked


def test_a_run_that_is_stopped_while_it_reads_makes_no_change(world, there):
    run_id = held_up(world)
    reading = world.look(run_id).claims[0]
    world.control("stop", run_id)
    world.make(reading)
    assert world.run(run_id).state == "stopped" and "do" not in there.asked


# --- windows, and the kind of change (US-305) ---------------------------------------------------------------------------------------------------

READ = "  - {id: read, title: Read the change, check: test.ticket, with: {change: CHG1}}\n"
PERSON = "  - {id: approve, title: Approve it, after: [read], approval: [{from: [role:admin]}], valid_for: 7d}\n"
WINDOW = '  - {id: window, title: The window, after: [approve], wait: {until: "${read.opens}", no_later_than: "${read.closes}"}}\n'
IN_A_WINDOW = READ + PERSON + WINDOW + MERGE % "window"


def approved(world, steps: str) -> Any:
    run_id = world.start(steps)
    world.go(run_id)
    world.answer(run_id, "approve", "admin")
    return run_id


def test_a_window_is_read_again_and_the_change_is_made_in_it(world, there):
    run_id = approved(world, IN_A_WINDOW)
    world.later = timedelta(minutes=10)
    run = world.go(run_id)
    assert run.state == "finished" and there.asked == ["ticket", "ticket", "already", "do"]
    assert [one["read"] for one in world.step(run_id, "merge")["rests_on"] if "read" in one] == ["read"]


def test_a_window_that_moved_after_the_approval_is_respected(world, there):
    run_id = approved(world, IN_A_WINDOW)
    there.ticket = ticket(opens=120, closes=180)
    world.later = timedelta(minutes=10)
    run = world.go(run_id)
    assert run.state == "running" and run.waits[0]["why"].startswith("The window was moved. Waiting until") and "do" not in there.asked
    world.later = timedelta(minutes=121)
    assert world.go(run_id).state == "finished"


def test_a_window_that_was_moved_forward_and_is_over_is_missed(world, there):
    run_id = approved(world, IN_A_WINDOW)
    there.ticket = ticket(closes=5)
    world.later = timedelta(minutes=10)
    run = world.go(run_id)
    assert run.state == "failed" and "It is too late. The window ended at" in run.outcome and "do" not in there.asked


def test_a_window_that_closed_while_the_run_was_paused_is_missed(world, there):
    run_id = approved(world, IN_A_WINDOW)
    world.control("pause", run_id)
    world.later = timedelta(minutes=90)
    assert world.go(run_id).state == "paused"
    world.control("resume", run_id)
    run = world.go(run_id)
    assert run.state == "failed" and "too late" in run.outcome and "do" not in there.asked


def test_a_window_that_cannot_be_read_now_holds_the_change_up(world, there):
    run_id = approved(world, IN_A_WINDOW)
    there.ticket = NoAnswer("The line is dead")
    world.later = timedelta(minutes=10)
    run = world.go(run_id)
    assert run.waits[0]["why"] == "Reading Read the change again. The line is dead" and "do" not in there.asked
    there.ticket = ticket()
    world.later = timedelta(minutes=12)
    assert world.go(run_id).state == "finished"


def test_a_change_that_is_gone_ends_the_step(world, there):
    run_id = approved(world, IN_A_WINDOW)
    there.ticket = CheckFailed("There is no such record")
    world.later = timedelta(minutes=10)
    run = world.go(run_id)
    assert run.state == "failed" and "There is no such record" in run.outcome


BY_KIND = (READ + '  - {id: more, title: Ask an owner too, after: [read], when: {fact: read.kind, in: [emergency]}, approval: [{from: [role:owner]}]}\n'
           + PERSON.replace("after: [read]", "after: [read, more]") + MERGE % "approve")


def test_a_change_of_another_kind_by_now_is_not_made(world, there):
    run_id = approved(world, BY_KIND)
    there.ticket = ticket(kind="emergency")
    world.later = timedelta(minutes=10)
    run = world.go(run_id)
    assert run.state == "failed" and "do" not in there.asked
    assert "Things changed since Ask an owner too was decided. Then kind: normal. Now kind: emergency" in run.outcome


def test_a_change_of_the_same_kind_is_made(world, there):
    run_id = approved(world, BY_KIND)
    world.later = timedelta(minutes=10)
    assert world.go(run_id).state == "finished" and there.asked.count("ticket") == 2


def test_what_was_read_before_a_change_of_our_own_is_left_alone(world, there):
    """The first change may be what moved it."""
    run_id = approved(world, IN_A_WINDOW + '  - {id: undo, title: Undo it, after: [merge], check: test.merge, with: {repo: "${repo}", number: "${pull}"}}\n')
    world.later = timedelta(minutes=10)
    world.go(run_id)
    assert world.run(run_id).state == "finished" and there.asked.count("ticket") == 2


def test_a_window_is_read_again_also_after_a_change_of_our_own(world, there):
    """Staging went out in the window. Then the ticket moved to next week, so live has to wait."""
    more = '  - {id: seen, title: Look at staging, after: [merge], people: [role:editor], does: Look}\n  - {id: live, title: Go live, after: [seen], check: test.merge, with: {repo: "${repo}", number: "${pull}"}}\n'
    run_id = approved(world, IN_A_WINDOW + more)
    world.later = timedelta(minutes=10)
    world.go(run_id)
    assert world.steps(run_id)["merge"] == "done"
    there.ticket = ticket(opens=600, closes=700)
    world.answer(run_id, "seen", "editor", "done", values={})
    world.later = timedelta(minutes=16)
    run = world.go(run_id)
    assert run.state == "running" and run.waits[0]["why"].startswith("The window was moved. Waiting until") and there.asked.count("do") == 1


def test_a_slow_window_and_a_slow_ticket_are_read_together(world, there):
    steps = READ + BY_TICKET.replace("title: Approve it", "title: Approve it, after: [read]") + WINDOW + "  - {id: rest, title: Rest, after: [window], wait: {for: 9m}}\n" + MERGE % "rest"
    run_id = world.start(steps, by="admin")
    first = world.go(run_id)
    world.later = timedelta(minutes=10)
    claims = world.look(run_id).claims
    assert first.state != "finished" and {claim.read for claim in claims} == {"0", "again"}
    world.later = timedelta(minutes=10, seconds=25)
    assert world.make(claims[0]).claims == []
    world.later = timedelta(minutes=10, seconds=50)
    assert [claim.call.step for claim in world.make(claims[1]).claims] == ["merge"]


# --- while a person makes the change -------------------------------------------------------------------------------------------------------------

BY_HAND = "  - {id: ship, title: Ship it, after: [%s], people: [role:editor], does: 'Ship ${repo} #${pull}', changes: true}\n"


def test_a_person_who_is_making_the_change_is_asked_when_the_ticket_takes_it_back(world, there):
    run_id = world.start(BY_TICKET + BY_HAND % "approve", by="admin")
    world.go(run_id)
    assert world.step(run_id, "ship")["why"] == "Waiting for anyone who can edit to do it"
    there.ticket = NoAnswer("The line is dead")
    world.later = timedelta(minutes=6)
    world.go(run_id)
    assert world.step(run_id, "ship")["why"] == "Waiting for anyone who can edit to do it"  # it said yes last, and nothing says otherwise
    there.ticket = ticket("requested")
    world.later = timedelta(minutes=12)
    world.go(run_id)
    assert world.step(run_id, "ship")["why"].startswith("Approve it does not hold any more. approval: requested. Waiting for")


def test_and_when_the_window_closes_early(world, there):
    run_id = approved(world, READ + PERSON + WINDOW + BY_HAND % "window")
    world.go(run_id)
    there.ticket = ticket(closes=3)
    world.later = timedelta(minutes=6)
    world.go(run_id)
    assert world.step(run_id, "ship")["why"].startswith("It is too late. The window ended at")


# --- a pack that is gone ----------------------------------------------------------------------------------------------------------------------------

def test_a_ticket_whose_pack_is_gone_is_no_yes_and_nobody_can_end_the_wait(world, there, monkeypatch):
    run_id = held_up(world)
    monkeypatch.delitem(catalogue._CHECKS, "test.ticket")
    run = world.go(run_id)
    assert run.state == "running" and "do" not in there.asked
    assert run.waits[0]["stuck"] and "The check test.ticket is not here any more" in run.waits[0]["why"]


# --- the file -----------------------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("source, why", [
    ("{ticket: test.ticket, with: {change: CHG1}}", "approved_when is the rule that says when the ticket says yes"),
    ("{ticket: test.read, with: {repo: a, number: 1}, approved_when: {fact: tests, in: [passed]}}", "an approval cannot be read from test.read"),
    ("{ticket: test.nothing, approved_when: {fact: approval, in: [a]}}", "there is no check called test.nothing"),
    ("{ticket: test.ticket, approved_when: {fact: approval, in: [a]}}", "test.ticket takes change, and was given nothing"),
    ("{ticket: test.ticket, with: {change: CHG1}, approved_when: {fact: status, in: [a]}}", "status"),
    ("{ticket: test.ticket, with: {change: '${nothing}'}, approved_when: {fact: approval, in: [a]}}", "nothing gives it"),
    ("{ticket: test.ticket, with: {change: CHG1}, count: 2, approved_when: {fact: approval, in: [a]}}", "no field called count"),
    ("{ticket: test.ticket, from: [role:admin]}", "each line says where the yes comes from"),
    (", ".join(["{ticket: test.ticket, with: {change: CHG1}, approved_when: {fact: approval, in: [a]}}"] * 11), "at most 10 tickets"),
])
def test_a_ticket_line_that_could_never_work_is_refused(world, source, why):
    with world.sessions() as db, pytest.raises(BadWorkflow, match=why):
        parse(flow(APPROVE % source + MERGE % "approve"), checks_here(db, world.id))


def lines(world, steps: str, one: str = "approve"):
    from services.workflow_engine.picture import draw
    from services.workflow_engine.picture.say import in_words

    with world.sessions() as db:
        here = checks_here(db, world.id)
        card = next(card for card in draw(parse(flow(steps), here).body, here)["cards"] if card["id"] == one)
        return [in_words(line) for line in card["lines"]]


def test_the_picture_says_what_the_ticket_has_to_say(world):
    assert lines(world, FLOW) == [
        "Needs a ticket that says yes. Read change CHG1. It says yes when approval is approved", "The run ends if approval is rejected",
        "A ticket has to name everything that will be changed. A status that Automatos set does not count"]


def warned(world, old: str, new: str):
    with world.sessions() as db:
        here = checks_here(db, world.id)
        return compare(parse(flow(old), here).body, parse(flow(new), here).body, here)["warnings"]


def test_a_ticket_in_place_of_a_person_or_of_another_rule_asks_for_less(world):
    person = APPROVE % "{from: [role:admin]}" + MERGE % "approve"
    assert warned(world, person, FLOW) == ["“Merge it” no longer needs an owner or admin, other than the person who started the run, to say yes"]
    assert warned(world, FLOW, person) == [
        "“Merge it” no longer waits for this ticket to say yes: Read change CHG1. It says yes when approval is approved"]
    assert warned(world, FLOW, FLOW.replace("[approved]", "[approved, requested]")) != []
    assert warned(world, FLOW, FLOW.replace("CHG1", "CHG2")) != []
    both = APPROVE % (SAYS_YES + "}, {from: [role:viewer]}") + MERGE % "approve"
    assert warned(world, FLOW, both) == [] and warned(world, both, FLOW) != []
    assert warned(world, FLOW, APPROVE % "{from: [role:viewer]}" + MERGE % "approve") != []


def test_a_number_in_a_rule_over_a_ticket_can_be_changed_on_the_picture(world):
    late = FLOW.replace("{fact: approval, in: [approved]}", "{fact: opens, at_least: '2027-01-01T00:00:00Z'}")
    with world.sessions() as db:
        found = editable(parse(flow(late), checks_here(db, world.id)).body)["approve"]
    assert ["steps", 0, "approval", 0, "approved_when", "at_least"] in [one["path"] for one in found]


@pytest.mark.parametrize("value, text_, named", [
    (12, "pull request #12", True), (12, "12", True), (12, "at 12:30", False), (12, "112", False), (12, "v1.12", False), (12, "12.3", False),
    (12, "2026-12-25", False), (12, "12,000 users", False), ("acme/web", "https://github.com/acme/web/pull/12", True),
    ("acme/web", "acme/web-admin", False), ("acme/web", "acme/web.js", False), ("acme/web", "not-acme/web", False), ("acme/web", "ACME/WEB", False),
    ("1.2.3", "version 1.2.3.", True), ("1.2.3", "version 1.2.30", False), ("a  b", "a\n b", True), (["a", "b"], "a", False), (["a", "b"], "a, b", True), ("", "", True)])
def test_a_thing_is_named_only_by_itself(value, text_, named):
    assert (not_named({"it": value}, text_) == []) is named


def test_the_run_shows_what_the_ticket_said_and_what_it_is_short_of(world, there):
    from services.workflow_engine import views

    def shown(run_id):
        with world.sessions() as db:
            return views.run(db, world.id, run_id, reader=world.people["editor"])["steps"]["approve"]["tickets"]
    run_id = world.start(FLOW, by="admin")
    assert [(one["says"], one["short_of"], one["at"], one["found"]) for one in shown(run_id)] == [("Read change CHG1", "It has not been read yet", None, [])]
    there.ticket = ticket("requested")
    world.go(run_id)
    [said] = shown(run_id)
    assert (said["short_of"], said["set_by"], said["found"][0]) == ("approval: requested", "ann", {"label": "approval", "value": "requested"})
    there.ticket = NoAnswer("The line is dead")
    world.later = timedelta(minutes=5)
    world.go(run_id)
    assert (shown(run_id)[0]["short_of"], shown(run_id)[0]["found"]) == ("The line is dead", [])


def test_auto_is_told_which_checks_an_approval_can_be_read_from(world, there):
    from services.workflow_engine.guide import guide

    with world.sessions() as db:
        said = {line.split("`")[1]: "An approval can be read from it" in line for line in guide(db, world.id).splitlines() if line.startswith("- `test.")}
    assert said == {"test.ticket": True, "test.read": False, "test.merge": False, "test.unmerge": False}


def test_nothing_of_the_ticket_is_kept_but_its_answer(world, there):
    there.ticket = ticket(says=ABOUT + " and a secret plan")
    run = world.go(world.start(FLOW, by="admin"))
    with world.sessions() as db:
        kept = db.execute(text("SELECT record::text FROM workflow_runs WHERE id = :id"), {"id": run.id}).scalar()
    assert "secret plan" not in kept and FACTS["repo"] in kept


# --- a ticket about nothing

@pytest.mark.parametrize("after, why", [
    ("  - {id: do, title: Restart it, after: [approve], people: [role:editor], does: Restart the production database, changes: true}\n",
     "do uses nothing that a ticket could name, so any ticket would do"),
    ("  - {id: do, title: Look at it, after: [approve], people: [role:editor], does: 'Look at ${repo}'}\n", "no step after it changes something outside"),
])
def test_a_ticket_has_to_be_about_a_change(world, after, why):
    with world.sessions() as db, pytest.raises(BadWorkflow, match=why):
        parse(flow(BY_TICKET + after), checks_here(db, world.id))


def test_and_when_an_older_file_has_one_no_ticket_will_do(world, there):
    from services.workflow_engine import by_ticket
    assert by_ticket._to_name([]) == {"a change": None}
    named = by_ticket._to_name([{"says": "Restart it", "inputs": {}}, {"says": "Merge", "inputs": {"note": "", "number": 12}}])
    assert not_named(named, "None at all, or 12") == ["anything of “Restart it”"]
