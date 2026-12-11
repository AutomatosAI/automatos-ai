"""PRD-300 W2 (G12, G13): what the rules for Auto say about time words and about the reads only managers see.

* Time words: the rules say once that they are UTC and a week starts on Monday, so a label says "since Monday" or
  "this week" and never promises the reader's own time zone.
* The reads only a workspace owner or admin may use: one paragraph names every ``managers_only`` read of
  ``NAMED_READS`` and no other read, says anyone else is told the figure is not theirs to see, and tells Auto to
  say so in one sentence of its closing words and still draft the tile. A managers-only read added to
  ``NAMED_READS`` appears in it, because the list is read when the rules are asked for.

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
