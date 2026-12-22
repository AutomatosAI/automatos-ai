"""PRD-300 (14 Dec 2026): the dashboard sources search finds what a person would mean, and never answers nothing.

Auto searched a calendar app's read actions for "events". The search wanted every word in the action's NAME, so an
action named ``…_FIND_EVENT`` did not match; the answer said no read action matched, and Auto told the owner the app
had no action that lists events.

* Pure (``dashboard_source_search``): a word matches the action's own name (singular or plural), its display name
  or its description, without regard to case; the actions that match every word come first, then those that match
  some; a search that matches nothing finds every action and says so; a description is one short line.
* Through the tool (``platform_list_dashboard_sources`` with ``app``), the answer measured as the model reads it, as
  ``test_prd300_auto_reads_the_whole_guide.py`` measures it: ``events`` finds the find-event action; a word found
  only in a description matches; nothing matched answers every read action with the sentence; the whole-name search
  is unchanged (its schemas and its own description); a long list still pages whole; each listed description is one
  short line.

Made-up app and action names. No database, model or network.
"""
from __future__ import annotations

import asyncio
import uuid
from unittest.mock import MagicMock

import pytest

from config import config
from modules.tools.discovery import dashboard_source_search as search
from modules.tools.discovery import handlers_dashboard_sources as sources
from modules.tools.discovery import handlers_dashboards as handlers
from services.dashboards.feeds.action_fields import input_listing, output_listing
from tests.test_prd300_auto_reads_the_whole_guide import _follow, _reaches_whole

WORKSPACE = uuid.UUID(int=14)
APP, LABEL = "PLANNER", "Planner"
FIND_EVENT = f"{APP}_FIND_EVENT"
LIST_CALENDARS = f"{APP}_LIST_CALENDARS"
FREE_BUSY = f"{APP}_GET_FREE_SLOTS"
LIST_REMINDERS = f"{APP}_LIST_REMINDERS"
FILLERS = 40
LONG_WHAT = ("Lists the things in the planner that match a query, newest first, with paging and every field the "
             "provider answers for each one.\nA second line the list never shows.")


def _schema(fields, about):
    return {"type": "object", "properties": {f"field_{n}": {"type": "string", "description": about}
                                             for n in range(fields)}}


def _entry(name, label, what):
    return {"action": name, "label": label, "what": what,
            "input": input_listing(_schema(6, "A filter, as the provider writes it.")),
            "output": output_listing(_schema(8, "One field of each thing the provider answers."))}


def _calendar():
    """The four named actions, then ``FILLERS`` more whose words match none of the tests' searches."""
    named = [
        _entry(FIND_EVENT, "Find event", "Finds events in a calendar by a time range and text."),
        _entry(FREE_BUSY, "Get free slots", "Answers when people are free or busy over a time range."),
        _entry(LIST_CALENDARS, "List calendars", "Lists the calendars the account can see."),
        _entry(LIST_REMINDERS, "List reminders", "Lists the reminders set on an event."),
    ]
    fillers = [_entry(f"{APP}_LIST_THINGS_{n:02d}", f"List things {n}", LONG_WHAT) for n in range(FILLERS)]
    return {entry["action"]: entry for entry in sorted(named + fillers, key=lambda entry: entry["action"])}


def _connected(monkeypatch, every):
    """A connected app whose read actions are ``every``, the action cache replaced; the caller an owner. The rows
    come back in NAME order, whatever order they are asked for in, as ``connected.cached_actions`` gives them."""
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    monkeypatch.setattr(handlers, "role_of_user", lambda db, ws, user_id, super_admin: "owner")
    monkeypatch.setattr(sources, "connected_apps", lambda db, ws: (APP,))
    monkeypatch.setattr(sources, "described_read_actions", lambda db, app: [
        (name, entry["label"], entry["what"]) for name, entry in sorted(every.items())])
    monkeypatch.setattr(sources, "app_labels", lambda db, apps: {APP: LABEL})
    monkeypatch.setattr(sources, "app_actions", lambda db, app, connected, labels: {
        "app": app, "label": LABEL, "actions": [dict(every[name]) for name in sorted(connected[app])]})
    return every


@pytest.fixture
def planner(monkeypatch):
    """The app of ``_calendar()``."""
    return _connected(monkeypatch, _calendar())


REPORTS, SALES_REPORTS = 30, 10


@pytest.fixture
def reports(monkeypatch):
    """An app whose early names match one word of "sales report" and whose late names match both, so the rank
    order and the name order differ."""
    early = [_entry(f"{APP}_AAA_REPORT_{n:02d}", f"Report {n}", "A report.") for n in range(REPORTS)]
    late = [_entry(f"{APP}_ZZZ_SALES_REPORT_{n:02d}", f"Sales report {n}", "A sales report.")
            for n in range(SALES_REPORTS)]
    return _connected(monkeypatch, {entry["action"]: entry for entry in early + late})


def _sources(**params):
    return asyncio.run(sources.list_dashboard_sources_tool(MagicMock(), WORKSPACE,
                                                           {"_driving_user_id": 1, "app": APP, **params}))


def _names(answer):
    return [entry["action"] for entry in answer["app"]["actions"]]


def _texts():
    return [search.ActionText(name, entry["label"], entry["what"]) for name, entry in _calendar().items()]


# ── pure ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("word, forms", [
    ("events", {"EVENTS", "EVENT"}), ("event", {"EVENT", "EVENTS"}), ("categories", {"CATEGORIES", "CATEGORY"}),
    ("category", {"CATEGORY", "CATEGORIES"}), ("boxes", {"BOXES", "BOX", "BOXE"}), ("box", {"BOX", "BOXES"}),
    ("address", {"ADDRESS", "ADDRESSES"}),
])
def test_a_word_stands_for_its_singular_and_its_plural(word, forms):
    assert search.word_forms(word) == forms


def test_events_finds_the_find_event_action_by_its_name():
    hits = search.found([search.ActionText(FIND_EVENT), search.ActionText(LIST_CALENDARS)], ("EVENTS",), APP)

    assert hits.names == (FIND_EVENT,) and hits.every == 1 and hits.everything is False


def test_a_word_found_only_in_a_description_or_a_display_name_matches_without_regard_to_case():
    described = search.ActionText(FREE_BUSY, "Get free slots", "Answers when people are free or BUSY.")
    labelled = search.ActionText(f"{APP}_GET_X1", "Agenda of the day", "")

    assert search.found([described], search.search_words("busy"), APP).names == (FREE_BUSY,)
    assert search.found([labelled], search.search_words("agendas"), APP).names == (labelled.name,)


def test_every_word_matched_comes_first_then_some_by_how_many_each_in_the_caches_order():
    texts = [search.ActionText(f"{APP}_LIST_THINGS"), search.ActionText(f"{APP}_LIST_EVENT_REMINDERS"),
             search.ActionText(f"{APP}_FIND_EVENT"), search.ActionText(f"{APP}_LIST_EVENTS")]

    hits = search.found(texts, search.search_words("list events reminders"), APP)

    assert hits.names == (f"{APP}_LIST_EVENT_REMINDERS", f"{APP}_LIST_EVENTS", f"{APP}_LIST_THINGS",
                          f"{APP}_FIND_EVENT")
    assert hits.every == 1


def test_a_search_that_matches_nothing_finds_every_action_in_its_order_and_says_so():
    texts = _texts()

    hits = search.found(texts, search.search_words("invoices"), APP)

    assert hits.names == tuple(text.name for text in texts) and hits.everything is True and hits.every == 0


def test_no_search_finds_every_action_and_says_nothing():
    hits = search.found(_texts(), (), APP)

    assert hits.everything is False and hits.every == len(hits.names) == len(_texts())


@pytest.mark.parametrize("text, short", [
    ("Finds events.", "Finds events."), ("  Finds   events.\nMore.", "Finds events."), ("\n\nSecond.", "Second."),
    (None, ""), ("", ""),
])
def test_a_description_is_its_first_line_with_single_spaces(text, short):
    assert search.short_what(text) == short


def test_a_long_description_is_cut_to_the_named_length_with_an_ellipsis():
    cut = search.short_what(LONG_WHAT)

    assert len(cut) <= search.WHAT_SHORT_CHARS and cut.endswith(search.ELLIPSIS)
    assert LONG_WHAT.startswith(cut[:-len(search.ELLIPSIS)])


# ── through the tool ──────────────────────────────────────────────────────────

def test_events_finds_the_find_event_action_and_says_what_it_does(planner):
    answer = _sources(search="events")

    assert _names(answer)[0] == FIND_EVENT and _reaches_whole(answer)
    assert answer["app"]["actions"][0]["what"] == "Finds events in a calendar by a time range and text."
    assert answer["app"]["matching"] == 2                     # the reminders "set on an event" match too
    assert "about_search" not in answer["app"]                # each matches the one word


def test_a_word_found_only_in_a_description_matches(planner):
    answer = _sources(search="busy")

    assert _names(answer) == [FREE_BUSY] and "about_search" not in answer["app"]


def test_some_words_matched_are_listed_after_every_word_matched_with_a_sentence(planner):
    answer = _sources(search="calendar events")

    assert _names(answer)[:2] == [FIND_EVENT, LIST_CALENDARS]
    assert answer["app"]["about_search"] == sources.SOME_MATCH.format(every=1)


def test_a_search_that_matches_nothing_answers_every_read_action_with_the_sentence(planner):
    first = _sources(search="invoices")
    entries, calls = _follow(lambda offset: _sources(search="invoices", offset=offset), "app")

    assert [entry["action"] for entry in entries] == list(planner) and calls > 1
    last = _sources(search="invoices", offset=first["page"]["next_offset"])
    assert first["app"]["matching"] == len(planner)
    assert first["app"]["about_search"] == last["app"]["about_search"] == sources.NOTHING_MATCHED.format(label=LABEL)
    assert first["app"]["actions"] and "never means the app cannot read it" in sources.NOTHING_MATCHED


def test_an_app_with_no_read_action_still_says_so(planner, monkeypatch):
    monkeypatch.setattr(sources, "described_read_actions", lambda db, app: [])

    answer = _sources(search="events")

    assert answer["app"]["actions"] == [] and answer["app"]["cut"] == [sources.NO_READ_ACTIONS.format(label=LABEL)]
    assert "about_search" not in answer["app"]


def test_the_whole_name_search_is_unchanged(planner):
    answer = _sources(search=FIND_EVENT.lower())

    assert answer["app"]["actions"] == [planner[FIND_EVENT]] and answer["app"]["matching"] == 1
    assert answer["app"]["cut"] == [] and "about_search" not in answer["app"] and _reaches_whole(answer)


def test_a_long_list_still_pages_whole_and_each_description_is_one_short_line(planner):
    entries, calls = _follow(lambda offset: _sources(offset=offset), "app")

    assert [entry["action"] for entry in entries] == list(planner) and calls > 1
    assert all(len(entry["what"]) <= search.WHAT_SHORT_CHARS and "\n" not in entry["what"] for entry in entries)
    fillers = [entry for entry in entries if entry["action"].startswith(f"{APP}_LIST_THINGS_")]
    assert fillers and all(entry["what"] == search.short_what(LONG_WHAT) for entry in fillers)


def test_a_long_list_of_partial_matches_pages_whole_every_word_matched_first(planner):
    first = _sources(search="list things")
    entries, calls = _follow(lambda offset: _sources(search="list things", offset=offset), "app")

    names = [entry["action"] for entry in entries]
    assert calls > 1 and len(names) == len(set(names)) == FILLERS + 2   # the fillers, then the two other lists
    assert names[:FILLERS] == [name for name in planner if name.startswith(f"{APP}_LIST_THINGS_")]
    assert names[FILLERS:] == [LIST_CALENDARS, LIST_REMINDERS]
    assert first["app"]["about_search"] == sources.SOME_MATCH.format(every=FILLERS)


def test_the_rank_order_survives_the_caches_name_order_across_pages(reports):
    first = _sources(search="sales report")
    entries, calls = _follow(lambda offset: _sources(search="sales report", offset=offset), "app")

    names = [entry["action"] for entry in entries]
    late = sorted(name for name in reports if "_ZZZ_" in name)
    early = sorted(name for name in reports if "_AAA_" in name)
    assert calls > 1 and names == late + early                       # each read once, in rank order
    assert first["app"]["about_search"] == sources.SOME_MATCH.format(every=SALES_REPORTS)
    assert _names(first)[:SALES_REPORTS] == late                     # the sentence is true of the page


def test_in_window_order_puts_the_rows_back_in_the_windows_order():
    rows = [{"action": "B"}, {"action": "A"}, {"action": "C"}]

    assert sources.in_window_order(rows, ["C", "A", "B"]) == [{"action": "C"}, {"action": "A"}, {"action": "B"}]
    assert rows == [{"action": "B"}, {"action": "A"}, {"action": "C"}]


# ── short words ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("word, forms", [("is", {"IS"}), ("as", {"AS"}), ("us", {"US"}), ("bus", {"BUS"})])
def test_a_short_word_makes_no_singular_shorter_than_three_letters(word, forms):
    assert search.word_forms(word) == forms


@pytest.mark.parametrize("word", ["is", "as", "us"])
def test_a_short_word_never_matches_inside_a_name(word):
    hits = search.found(_texts(), search.search_words(word), APP)

    assert hits.everything is True and hits.every == 0              # nothing matched it


def test_a_short_word_still_matches_a_whole_word_of_a_name():
    texts = [search.ActionText(f"{APP}_LIST_ITEMS_07"), search.ActionText(f"{APP}_LIST_ITEMS_70")]

    assert search.found(texts, ("07",), APP).names == (f"{APP}_LIST_ITEMS_07",)


def test_events_as_list_matches_by_its_long_words_only(planner):
    hits = search.found(_texts(), search.search_words("events as list"), APP)

    assert hits.every == 0 and FREE_BUSY not in hits.names and hits.everything is False
    assert _names(_sources(search="events"))[0] == FIND_EVENT
