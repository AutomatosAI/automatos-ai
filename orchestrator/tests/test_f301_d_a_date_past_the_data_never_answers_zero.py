"""F301 B1 (build 14 retest) — a date past the data never comes back as a count of 0.

#1895 (Analyst, build 14): "How many Harvest Club boxes go out on Monday 5 October?"
Its one query (audit row 350) counted ``subscription_orders`` rows with ``shipped_on =
'2026-10-05'``; shipped_on ends at 2026-09-11. The tool answered one row,
``harvest_club_boxes_scheduled: 0``, plus a note that October is not recorded yet. The
card led with "There are 0 Harvest Club boxes scheduled …". Right: 63 active CLUB
subscribers.

Now the tool asks the SQL writer once more — the date is past the data, count from the
state that decides it, here are the tables that hold such state — and returns that
answer with a line saying how it was worked out. If the second answer is no better,
the agent gets no rows and no count, only what to answer from. A date inside the data
whose answer really is 0 stays 0, and so does a quiet day: one that has come, with
nothing recorded since an earlier one.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from tests import helpers_shop_database as shop

PAST_THE_DATA = (
    "SELECT COUNT(so.order_id) AS harvest_club_boxes_scheduled FROM subscription_orders AS so "
    "JOIN subscription_plans AS sp ON so.plan_code = sp.plan_code "
    "WHERE sp.name = 'Harvest Club' AND so.shipped_on = '2026-10-05' LIMIT 1000"
)
FROM_THE_STATE = (
    "SELECT COUNT(s.subscriber_id) AS harvest_club_boxes FROM subscribers AS s JOIN subscription_plans AS sp "
    "ON s.plan_code = sp.plan_code WHERE sp.name = 'Harvest Club' AND s.status = 'active' LIMIT 1000"
)
QUESTION = "How many Harvest Club boxes are scheduled to go out on Monday, October 5th, 2026?"


def _counted(sql, column, n):
    return {"success": True, "sql": sql, "columns": [column], "data": [{column: n}], "row_count": 1}


ZERO = _counted(PAST_THE_DATA, "harvest_club_boxes_scheduled", 0)


def test_the_writer_is_asked_again_from_the_state_that_decides_it(monkeypatch):
    service = shop.use_shop(monkeypatch, [ZERO, _counted(FROM_THE_STATE, "harvest_club_boxes", 63)],
                            facts=shop.SHOP_FACTS)

    answer = shop.ask_like_a_board_agent(QUESTION)

    assert answer["data"] == [{"harvest_club_boxes": 63}] and answer["sql"] == FROM_THE_STATE
    assert answer["derived"].startswith(
        "How this was worked out: subscription_orders.shipped_on has nothing recorded after 2026-09-11, "
        "and the question is about 2026-10-05, so counting rows for that date would give 0 only because "
        "it has not happened yet.")
    again = service.asked[1]["text"]
    assert again.startswith(QUESTION + "\n\nsubscription_orders.shipped_on has nothing recorded after 2026-09-11")
    assert "do not filter on that date" in again and "keeping the question's other filters" in again
    assert "subscribers (plan_code: CLUB | REGULAR | TASTER; status: active | cancelled | paused)" in again
    assert "subscription_orders (" not in again  # the table whose dates ran out is no candidate


def test_the_owners_words_carry_the_redirect_too(monkeypatch):
    service = shop.use_shop(monkeypatch, [ZERO, _counted(FROM_THE_STATE, "harvest_club_boxes", 63)],
                            facts=shop.SHOP_FACTS)

    shop.ask_like_a_board_agent(QUESTION, caller_context={"user_query": "How many club boxes go out on Monday?"})

    first, second = service.asked
    assert first["owner_question"] == "How many club boxes go out on Monday?"
    assert second["owner_question"].startswith("How many club boxes go out on Monday?\n\nsubscription_orders.shipped_on")


def test_when_the_second_answer_is_no_better_there_is_no_count_to_lead_with(monkeypatch):
    shop.use_shop(monkeypatch, [ZERO, {"success": False, "sql": None, "error": "Execution error", "data": []}],
                  facts=shop.SHOP_FACTS)

    answer = shop.ask_like_a_board_agent(QUESTION)

    written = json.dumps(answer)
    assert answer["not_recorded"] is True and answer["data"] == [] and "row_count" not in answer
    assert '"harvest_club_boxes_scheduled": 0' not in written  # the 0 row is gone, not just explained
    assert answer["answer"].startswith(
        "Not recorded yet, so there is no count to give: subscription_orders.shipped_on has nothing "
        "recorded after 2026-09-11, and the question is about 2026-10-05. Do not answer 0.")
    assert "subscribers (plan_code: CLUB | REGULAR | TASTER; status: active | cancelled | paused)" in answer["answer"]


def test_a_second_answer_past_the_data_too_is_withheld_as_well(monkeypatch):
    service = shop.use_shop(monkeypatch, [ZERO, ZERO], facts=shop.SHOP_FACTS)

    answer = shop.ask_like_a_board_agent(QUESTION)

    assert len(service.asked) == 2 and answer["not_recorded"] is True and answer["data"] == []


def test_a_date_inside_the_data_whose_answer_is_0_is_still_0(monkeypatch):
    inside = PAST_THE_DATA.replace("2026-10-05", "2026-09-06")  # a Sunday: nothing shipped
    service = shop.use_shop(monkeypatch, _counted(inside, "harvest_club_boxes_scheduled", 0),
                            facts=shop.SHOP_FACTS)

    answer = shop.ask_like_a_board_agent("How many Harvest Club boxes went out on Sunday 6 September?")

    assert len(service.asked) == 1
    assert answer["data"] == [{"harvest_club_boxes_scheduled": 0}] and answer["row_count"] == 1
    assert "not_recorded" not in answer and "derived" not in answer and "notes" not in answer


@pytest.mark.parametrize("today", ["2026-10-05", "2026-10-06", "2026-12-24"])
def test_a_day_that_has_come_with_nothing_recorded_is_a_real_0(monkeypatch, today):
    service = shop.use_shop(monkeypatch, ZERO, facts=shop.SHOP_FACTS, today=today)

    answer = shop.ask_like_a_board_agent("How many Harvest Club boxes went out on Monday 5 October?")

    assert len(service.asked) == 1  # not asked again, and not swapped for a count of something else
    assert answer["data"] == [{"harvest_club_boxes_scheduled": 0}] and answer["row_count"] == 1
    assert "not_recorded" not in answer and "derived" not in answer
    assert answer["notes"] == [
        "subscription_orders.shipped_on has nothing recorded after 2026-09-11, and this query asks about "
        "2026-10-05, which has already come. 0 or no rows is what the database holds for it: give that "
        "answer, and say the last date recorded is 2026-09-11. If the question is about something still to "
        "happen, answer from what is recorded now instead (for example, who is active)."
    ]


def test_a_day_that_has_come_with_rows_needs_no_note(monkeypatch):
    """The first and last dates are a few minutes old: rows newer than them speak for themselves."""
    shop.use_shop(monkeypatch, _counted(PAST_THE_DATA, "harvest_club_boxes_scheduled", 2),
                  facts=shop.SHOP_FACTS, today="2026-10-05")

    answer = shop.ask_like_a_board_agent(QUESTION)

    assert answer["data"] == [{"harvest_club_boxes_scheduled": 2}] and "notes" not in answer


def _asked(monkeypatch, where, *, today, schema=shop.SHOP_SCHEMA, facts=shop.SHOP_FACTS):
    """What an all-zero answer to ``where`` is held back for, and the notes it goes out with."""
    from modules.nl2sql import agent_answer, not_recorded

    monkeypatch.setattr(agent_answer, "today", lambda zone: today)
    sql = where if where.startswith("SELECT") else f"SELECT COUNT(*) AS n FROM subscription_orders WHERE {where}"
    past = not_recorded.past_the_data(_counted(sql, "n", 0), schema, facts)
    return [p.asked for p in past], agent_answer.nothing_since_notes(sql, schema, facts)


OCTOBER = [
    "shipped_on >= '2026-10-01' AND shipped_on < '2026-11-01'",
    "shipped_on BETWEEN '2026-10-01' AND '2026-10-31'",
    "shipped_on >= DATE '2026-10-01' AND shipped_on < DATE '2026-10-01' + INTERVAL '1 month'",
    "shipped_on >= CAST('2026-10-01' AS DATE) AND shipped_on < CAST('2026-10-01' AS DATE) + INTERVAL '1 MONTH'",
    "shipped_on BETWEEN '2026-10-01'::date AND ('2026-10-01'::date + INTERVAL '1 month' - INTERVAL '1 day')",
    "box_month = '2026-10-01'",  # a column of month starts: the row stands for all of October
    "box_month >= '2026-10-01'",
]


@pytest.mark.parametrize("where", OCTOBER)
def test_a_period_that_has_started_is_still_not_recorded_until_it_is_over(monkeypatch, where):
    assert _asked(monkeypatch, where, today="2026-10-04") == (["2026-10-01 to 2026-10-31"], [])

    held_back, notes = _asked(monkeypatch, where, today="2026-11-01")
    assert held_back == []
    assert len(notes) == 1 and "asks about 2026-10-01 to 2026-10-31, which has already come" in notes[0]


@pytest.mark.parametrize("where", [
    "shipped_on >= '2026-10-03' AND shipped_on < '2026-10-04'",   # yesterday
    "shipped_on >= '2026-10-04' AND shipped_on < '2026-10-05'",   # today
    "shipped_on >= '2026-10-01'",                                 # since the 1st: no end is named
    "shipped_on >= DATE '2026-10-04' - INTERVAL '7 days'",
])
def test_a_period_that_has_come_is_a_real_0(monkeypatch, where):
    held_back, notes = _asked(monkeypatch, where, today="2026-10-04")

    assert held_back == [] and len(notes) == 1


def test_a_date_still_to_come_decides_when_another_has_come(monkeypatch):
    """The answer never says "do not answer 0" beside a note saying "give that answer"."""
    both = PAST_THE_DATA.replace("so.shipped_on = '2026-10-05'",
                                 "so.shipped_on >= '2026-09-20' AND so.shipped_on <> '2026-09-25' "
                                 "AND so.box_month = '2026-11-01'")
    shop.use_shop(monkeypatch, _counted(both, "harvest_club_boxes_scheduled", 0),
                  facts=shop.SHOP_FACTS, today="2026-10-04")

    answer = shop.ask_like_a_board_agent(QUESTION)

    assert answer["not_recorded"] is True and "Do not answer 0" in answer["answer"]
    assert len(answer["notes"]) == 1 and "2026-11-01 to 2026-11-30. Rows for that date do not exist yet" in answer["notes"][0]


@pytest.mark.parametrize("where", ["shipped_on = '2026-13-45'", "box_month >= '9999-12-01'", "shipped_on < '2026-10-05'"])
def test_a_date_that_cannot_be_read_or_has_no_start_never_breaks_the_answer(monkeypatch, where):
    assert _asked(monkeypatch, where, today="2026-10-04")[1] == []


def test_today_is_the_workspaces_own_day(monkeypatch):
    """At 01:00 UTC on 5 October it is still the 4th in New York, so the 5th is still to come."""
    from datetime import datetime, timezone

    from modules.nl2sql import agent_answer

    class _Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 10, 5, 1, 0, tzinfo=timezone.utc).astimezone(tz)

    monkeypatch.setattr(agent_answer, "datetime", _Clock)
    sql = "SELECT COUNT(*) FROM subscription_orders WHERE shipped_on = '2026-10-05'"

    def still_to_come(**zone):
        return agent_answer.dates_past_the_data(sql, {**shop.SHOP_SCHEMA, **zone}, shop.SHOP_FACTS)

    assert agent_answer.today(None) == "2026-10-05"
    assert still_to_come(zone="America/New_York") and not still_to_come(zone="Europe/London")


def test_the_schema_a_query_is_checked_against_carries_the_workspaces_zone(monkeypatch):
    from modules.nl2sql import agent_answer

    service = shop.use_shop(monkeypatch, ZERO, facts=shop.SHOP_FACTS)
    monkeypatch.setattr(agent_answer, "load_zone", lambda workspace_id: {shop.WORKSPACE: "America/New_York"}[workspace_id])

    schema = asyncio.run(agent_answer.ground_source(service, shop.SOURCE_ID, shop.WORKSPACE))

    assert schema == {**shop.SHOP_SCHEMA, "zone": "America/New_York"}


def test_rows_with_something_in_them_are_an_answer_even_past_the_data(monkeypatch):
    """A non-zero value means the data does reach that far for some rows: never re-asked."""
    service = shop.use_shop(monkeypatch, _counted(PAST_THE_DATA, "harvest_club_boxes_scheduled", 2),
                            facts=shop.SHOP_FACTS)

    answer = shop.ask_like_a_board_agent(QUESTION)

    assert len(service.asked) == 1 and answer["data"] == [{"harvest_club_boxes_scheduled": 2}]


def test_platform_query_data_gives_no_count_either(monkeypatch):
    from modules.tools.discovery.handlers_scheduling import query_data

    shop.use_shop(monkeypatch, [ZERO, ZERO], facts=shop.SHOP_FACTS)

    answer = asyncio.run(query_data(db=None, workspace_id=shop.WORKSPACE, params={"question": QUESTION}))

    assert answer["row_count"] is None and answer["data"] == [] and answer["not_recorded"] is True
    assert answer["answer"].startswith("Not recorded yet, so there is no count to give")


def test_any_table_and_any_date_column_not_just_this_shop(monkeypatch):
    from modules.nl2sql import agent_answer, not_recorded

    monkeypatch.setattr(agent_answer, "today", lambda zone: "2026-04-01")
    schema = {
        "tables": [
            {"name": "bookings", "columns": [{"name": "room_id", "type": "integer"},
                                             {"name": "night_of", "type": "timestamp without time zone"}]},
            {"name": "rooms", "columns": [{"name": "room_id", "type": "integer"},
                                          {"name": "state", "type": "character varying"}]},
        ],
        "relationships": [{"from_table": "bookings", "from_column": "room_id",
                           "to_table": "rooms", "to_column": "room_id"}],
    }
    facts = {"bookings.night_of": {"range": ["2025-01-01 00:00:00", "2026-03-31 00:00:00"]},
             "rooms.state": {"values": ["free", "held", "let"]}}
    result = {"success": True, "sql": "SELECT COUNT(*) FROM bookings WHERE night_of >= '2026-12-24'",
              "data": [], "row_count": 0}

    past = not_recorded.past_the_data(result, schema, facts)

    assert [(p.table, p.column, p.last, p.asked) for p in past] == [("bookings", "night_of", "2026-03-31", "2026-12-24")]
    assert "rooms (state: free | held | let)" in not_recorded.redirect_instruction(past, result["sql"], schema, facts)
