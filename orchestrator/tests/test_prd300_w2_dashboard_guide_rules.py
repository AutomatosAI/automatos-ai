"""PRD-300 W2 (G12, G13): what the rules for Auto say about time words and about the reads only managers see.

* Time words: the rules say once that they are UTC and a week starts on Monday, so a label says "since Monday" or
  "this week" and never promises the reader's own time zone.
* The reads only a workspace owner or admin may use: one paragraph names every ``managers_only`` read of
  ``NAMED_READS`` and no other read, says anyone else is told the figure is not theirs to see, and tells Auto to
  say so in one sentence of its closing words and still draft the tile. A managers-only read added to
  ``NAMED_READS`` appears in it, because the list is read when the rules are asked for.
* The rules of choice of Wave 2b (G14): one sentence each, after the rules of feeds and shapes, on when a ``List``
  is better than a ``Table``, that a ``Progress`` takes only a target the person or a feed gives, and that a
  ``Section`` keeps a group's title and tiles together in place of a ``Heading``; and how a ``List`` and a
  ``Progress`` bind to a ``table`` and a ``value`` shape.
* A ``List``'s tones (D22, the owner's decision of 11 Dec 2026): one more rule of choice says to give a tone only to
  a status word whose meaning is plain, to leave a neutral or unsure word out and never to mark every word; the
  binding sentence says tones are written on the ``List`` as ``tones: [{status, tone}]`` and never bound.

* Editing in place (D23, D26, the owner's answers of 11 Dec 2026): three rules of layout, just before the rules of
  choice, say to lay a dashboard out by width with Columns only on a module's page, never to repeat the
  dashboard's title as a Heading, and to give a column of times a date or datetime format.

No database, model or network.
"""
from __future__ import annotations

from types import MappingProxyType

from modules.tools.discovery import dashboard_guide
from services.dashboards.feeds import reads
from services.dashboards.feeds.reads import NAMED_READS, NamedRead

MANAGERS_ONLY = ("cost.tracker", "agent.performance", "playbook.metrics")
PARAGRAPH_START = "Some of core's reads show their figures only to a workspace owner or admin:"


def _managers_paragraph():
    (paragraph,) = [rule for rule in dashboard_guide.feed_rules() if rule.startswith(PARAGRAPH_START)]
    return paragraph


def test_the_rules_say_once_that_time_words_are_utc_and_a_week_starts_on_monday():
    rules = dashboard_guide.feed_rules()

    saying = [rule for rule in rules if "UTC" in rule]
    assert len(saying) == 1 and dashboard_guide.TIME_WORDS_RULE in saying[0]
    assert saying[0].count("a week starts on Monday") == 1
    assert "\"since Monday\" or \"this week\"" in saying[0]
    assert "never promises the reader's own time zone" in saying[0]


def test_the_paragraph_names_every_managers_only_read_and_no_other():
    paragraph = _managers_paragraph()

    for name, read in NAMED_READS.items():
        assert (name in paragraph) is read.managers_only, name
    assert paragraph == dashboard_guide.MANAGERS_ONLY_RULE.format(
        reads="cost.tracker, agent.performance and playbook.metrics")
    assert [name for name, read in NAMED_READS.items() if read.managers_only] == list(MANAGERS_ONLY)


def test_the_paragraph_says_what_others_see_and_that_auto_still_drafts_the_tile():
    paragraph = _managers_paragraph()

    assert "told the figure is not theirs to see" in paragraph
    assert "say so in one sentence of your closing words" in paragraph
    assert "still draft the tile" in paragraph


def test_a_managers_only_read_added_to_the_list_appears_in_the_paragraph(monkeypatch):
    added = NamedRead(name="spend.forecast", label="Spend: what the month will cost", managers_only=True,
                      params=MappingProxyType({}), outline={}, run=lambda db, ctx, params: {})
    member_read = NamedRead(name="team.notes", label="Notes", managers_only=False, params=MappingProxyType({}),
                            outline={}, run=lambda db, ctx, params: {})
    monkeypatch.setattr(reads, "NAMED_READS", MappingProxyType({**NAMED_READS, added.name: added,
                                                               member_read.name: member_read}))

    paragraph = _managers_paragraph()

    assert paragraph.endswith(dashboard_guide.MANAGERS_ONLY_RULE.split("{reads}")[1])
    assert "cost.tracker, agent.performance, playbook.metrics and spend.forecast." in paragraph
    assert "team.notes" not in paragraph


def test_the_rules_end_with_the_four_rules_of_choice_one_sentence_each():
    rules = dashboard_guide.feed_rules()
    choices = [dashboard_guide.LIST_RULE, dashboard_guide.PROGRESS_RULE, dashboard_guide.SECTION_RULE,
               dashboard_guide.TONES_RULE]

    assert rules[-4:] == choices == dashboard_guide.choice_rules()
    for rule in choices:
        assert rule.count(".") == 1 and rule.endswith("."), rule
        assert rules.count(rule) == 1


def test_a_list_is_for_a_queue_to_scan_and_a_table_for_comparing_values():
    rule = dashboard_guide.LIST_RULE

    assert "Use a List when the person asks for a queue or a list to scan" in rule
    assert "a status in words and a time" in rule
    assert "use a Table when they compare several values across rows" in rule


def test_a_progress_needs_a_target_the_person_or_a_feed_gives():
    rule = dashboard_guide.PROGRESS_RULE

    assert "only when the person names a target or a feed gives one" in rule
    assert "never with a target you made up" in rule


def test_a_section_keeps_a_group_together_in_place_of_a_heading():
    rule = dashboard_guide.SECTION_RULE

    assert "two or more groups" in rule
    assert "in a Section, in place of a Heading above them" in rule


def test_a_list_s_tones_are_for_plain_status_words_only_and_never_every_word():
    rule = dashboard_guide.TONES_RULE

    assert "Give a List's tones only for a status word whose meaning for the person is plain" in rule
    assert "done or paid is good; overdue or failed is bad; waiting too long is warn" in rule
    assert "leave a word out when it is neutral or when you are unsure" in rule
    assert "never mark every word" in rule


def test_the_rules_say_how_a_list_s_tones_are_written_and_that_they_never_bind():
    (binding,) = [rule for rule in dashboard_guide.feed_rules() if rule.startswith("A tile binds to its feed's")]

    assert "its tones are never bound: they are written on the List as tones: [{status, tone}], tone good, warn or " \
           "bad, and an item takes the tone of its status word" in binding


def test_the_rules_say_how_a_list_and_a_progress_bind_to_their_shapes():
    (binding,) = [rule for rule in dashboard_guide.feed_rules() if rule.startswith("A tile binds to its feed's")]

    assert "A List's items bind to .../data/rows of a table shape whose columns are keyed title, second, status and " \
           "time" in binding
    assert "a Progress's value to .../data/value, and its of to a number or to another feed's .../data/value" in binding


def test_the_three_rules_of_layout_come_just_before_the_rules_of_choice():
    rules = dashboard_guide.feed_rules()
    layout = [dashboard_guide.WIDTH_RULE, dashboard_guide.TITLE_RULE, dashboard_guide.DATES_RULE]

    assert rules[-7:-4] == layout == dashboard_guide.layout_rules()
    assert all(rules.count(rule) == 1 and rule.endswith(".") for rule in layout)


def test_a_dashboard_is_laid_out_by_width_and_columns_only_on_a_module_page():
    rule = dashboard_guide.WIDTH_RULE

    assert "Lay a dashboard out by width" in rule
    assert "quarter, third, half, two-thirds or full (full when left out)" in rule
    assert "four figures side by side are a quarter each" in rule
    assert "Use Columns only on a module's page, never on a dashboard" in rule


def test_the_title_is_never_repeated_and_a_column_of_times_has_a_date_format():
    assert "Never repeat the dashboard's title as a Heading" in dashboard_guide.TITLE_RULE
    assert '{"style": "date"} for the day' in dashboard_guide.DATES_RULE
    assert '{"style": "datetime"} for the day and the time of day' in dashboard_guide.DATES_RULE
    assert "UTC" not in dashboard_guide.DATES_RULE


def test_the_rules_of_choice_are_a_new_list_on_every_call():
    first = dashboard_guide.choice_rules()
    first.clear()
    assert len(dashboard_guide.choice_rules()) == 4
