"""PRD-320 US-402 and US-403: what a file may say starts it, and the times of a schedule on a wall clock."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from services.workflow_engine.compare import compare
from services.workflow_engine.format import BadWorkflow, parse, times
from services.workflow_engine.picture import draw
from tests.helpers_prd320 import flow

LONDON = "Europe/London"
WAIT = "  - {id: rest, title: Rest, wait: {for: 1h}}\n"
GIVEN = "with: {repo: acme/shop, pull: 7}"


def starting(starts: str) -> str:
    source = flow(WAIT)
    assert "starts: {by: hand}" in source
    return source.replace("starts: {by: hand}", f"starts: {starts}")


def utc(said: str) -> datetime:
    return datetime.fromisoformat(said).replace(tzinfo=timezone.utc)


@pytest.mark.parametrize("starts, says", [
    ("{by: hand}", "A person starts it"),
    (f'{{by: schedule, at: "0 9 * * 1", zone: {LONDON}, {GIVEN}}}', "Every Monday at 09:00, London time"),
    (f'{{by: schedule, at: "30 7 * * 1-5", zone: America/New_York, {GIVEN}}}', "Every weekday at 07:30, New York time"),
    (f'{{by: schedule, at: "0 9 1 * *", zone: UTC, {GIVEN}}}', "On day 1 of every month at 09:00, UTC time"),
    (f'{{by: schedule, at: "*/15 * * * *", zone: UTC, {GIVEN}}}', "Every 15 minutes, UTC time"),
    (f'{{by: schedule, at: "10 */4 * * *", zone: UTC, {GIVEN}}}', "Every 4 hours, 10 minutes past, UTC time"),
    (f'{{by: schedule, at: "*/25 * * * *", zone: UTC, {GIVEN}}}', "At the times that “*/25 * * * *” gives, UTC time"),
    (f'{{by: schedule, at: "0 9 * 1-3 0,6", zone: UTC, {GIVEN}}}', "At the times that “0 9 * 1-3 0,6” gives, UTC time"),
    ('{by: ticket, column: review, with: {repo: "${ticket.title}", pull: 7}}', "A ticket that comes into Review"),
    ('{by: webhook, with: {repo: "${body.repository.name}", pull: "${body.number}"}}', "A signed call from another system"),
])
def test_what_starts_it_is_said_in_words(starts, says):
    assert draw(parse(starting(starts), {}).body, {})["head"]["starts"] == says


@pytest.mark.parametrize("starts, why", [
    ("{by: magic}", "starts says what starts a run"),
    ("{by: hand, at: noon}", "starts by hand has no at"),
    (f'{{by: schedule, at: "0 9 * * 1", {GIVEN}}}', "starts by schedule needs zone"),
    (f'{{by: schedule, at: "0 9 * * 1", zone: Mars/Base, {GIVEN}}}', "Mars/Base is not a time zone"),
    (f'{{by: schedule, at: "0 9 * * 1", zone: ../etc/passwd, {GIVEN}}}', "is not a time zone"),
    (f'{{by: schedule, at: every monday, zone: UTC, {GIVEN}}}', "at is five fields"),
    (f'{{by: schedule, at: "0 9 30 2 *", zone: UTC, {GIVEN}}}', "never comes"),
    (f'{{by: schedule, at: "* * * * *", zone: UTC, {GIVEN}}}', "at most once in 5 minutes"),
    (f'{{by: schedule, at: "0,2 9 * * *", zone: UTC, {GIVEN}}}', "at most once in 5 minutes"),
    (f"{{by: ticket, column: somewhere, {GIVEN}}}", "there is no column somewhere"),
    ('{by: schedule, at: "0 9 * * 1", zone: UTC}', "a run needs repo, pull, and with does not give it"),
    ("{by: webhook, with: {repo: a, pull: 7, more: 1}}", "this workflow has no fact more"),
    ('{by: webhook, with: {repo: a, pull: "seven"}}', "pull should be number"),
    ('{by: ticket, column: review, with: {repo: a, pull: "${ticket.id}"}}', "pull should be number, and ${ticket.id} is text"),
    ('{by: ticket, column: review, with: {repo: "${body.name}", pull: 7}}', "it can use ${ticket.id}, ${ticket.title}"),
    ('{by: webhook, with: {repo: "${body}", pull: 7}}', "it can use ${body.name-of-a-part}"),
    ('{by: schedule, at: "0 9 * * 1", zone: UTC, with: {repo: "${schedule.day}", pull: 7}}', "there is no day"),
])
def test_what_could_never_start_a_run_is_refused_on_its_line(starts, why):
    with pytest.raises(BadWorkflow) as problem:
        parse(starting(starts), {})
    assert why in str(problem.value) and problem.value.line == starting(starts)[:starting(starts).index("starts:")].count("\n") + 1


# --- the clock on the wall ----------------------------------------------------------------------------------------------------------

def test_the_last_time_that_has_passed_is_found_whatever_was_missed():
    slot = times.latest("0 9 * * 1", LONDON, utc("2026-12-01T00:00"), utc("2026-12-25T00:00"))
    assert (slot.local, slot.at) == ("2026-12-21T09:00", utc("2026-12-21T09:00"))
    assert times.latest("0 9 * * 1", LONDON, slot.at, utc("2026-12-25T00:00")) is None
    assert times.following("0 9 * * 1", LONDON, slot.at).local == "2026-12-28T09:00"


def test_a_time_that_the_clocks_skip_comes_once_when_they_jump():
    day = [times.latest("30 1 * * *", LONDON, utc(f"2027-03-28T{hour:02}:00"), utc(f"2027-03-28T{hour + 1:02}:00")) for hour in range(23)]
    assert [slot.at for slot in day if slot] == [utc("2027-03-28T01:30")]  # which their clock calls 02:30


def test_a_time_that_comes_twice_is_one_time():
    day = [times.latest("30 1 * * *", LONDON, utc(f"2027-10-31T{hour:02}:00"), utc(f"2027-10-31T{hour + 1:02}:00")) for hour in range(23)]
    assert [(slot.local, slot.at) for slot in day if slot] == [("2027-10-31T01:30", utc("2027-10-31T00:30"))]
    assert times.following("30 1 * * *", LONDON, utc("2027-10-31T00:30")).at == utc("2027-11-01T01:30")


def test_every_hour_still_comes_every_hour_apart_from_the_one_that_is_there_twice():
    found = {slot.at for minute in range(0, 360) if (slot := times.latest(
        "30 * * * *", LONDON, utc("2027-10-30T23:00"), datetime.fromtimestamp(utc("2027-10-30T23:00").timestamp() + minute * 60, timezone.utc)))}
    assert sorted(f"{one:%H:%M}" for one in found) == ["00:30", "02:30", "03:30", "04:30", "23:30"]


def test_a_change_to_how_it_starts_is_on_the_list_of_changes():
    was = parse(starting('{by: webhook, with: {repo: "${body.name}", pull: 7}}'), {}).body
    now = parse(starting('{by: webhook, with: {repo: "${body.name}", pull: 8}}'), {}).body
    hand = parse(starting("{by: hand}"), {}).body
    assert [(one["title"], one["was"], one["now"]) for one in compare(was, now, {})["changes"]] == [
        ("What it fills in when it starts by itself", ["repo: [the call's name]", "pull: 7"], ["repo: [the call's name]", "pull: 8"])]
    assert [one["title"] for one in compare(hand, now, {})["changes"]] == ["What starts it", "What it fills in when it starts by itself"]
