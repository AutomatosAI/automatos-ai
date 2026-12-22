"""PRD-300 (15 Dec 2026): two faults of a person's first look at dashboards with a real model.

* Auto drafted a bar chart and said "I've added a Tasks by status bar chart"; the not-done line took its place ("I
  haven't added anything in this reply") over a ``platform_draft_dashboard`` that was done. The same for "I've changed
  Tasks by status to a pie chart." over ``platform_change_dashboard``. A done draft or change now backs what it did,
  and still never "saved": the draft is on the screen, unsaved. A change that was refused backs nothing.
* Six of a reply's nine calls read the dashboard and its guide, one part a call, and the chat's cap of eight calls to
  one tool (every platform action is ``platform_execute``) cut the reply short. Those reads are not counted.
"""
from __future__ import annotations

import inspect

import pytest

from consumers.chatbot.calls_counted import counts_to_cap
from consumers.chatbot.claim_removed import without_unbacked_claims
from modules.tools.discovery.dashboard_guide_parts import PARTS
from tests.helpers_receipts_rule import call, tracker_of

READ, DRAFT, CHANGE, SHOW = (f"platform_{name}" for name in (
    "read_dashboard", "draft_dashboard", "change_dashboard", "show_dashboard_tile"))
REFUSED = call(CHANGE, {"dashboard_id": "d"}, {"success": False, "error": "A chart's kind is one of bar, line, area or parts."})


def _removed(answer, *calls):
    """The reply as the owner gets it in Auto's voice; None when nothing is taken out."""
    removed = without_unbacked_claims(answer, tracker_of(calls).outcomes, True)
    return None if removed is None else removed.text


@pytest.mark.parametrize("said, done", [
    ("I've added a Tasks by status bar chart to \"Your agents, the last 7 days\". It isn't saved yet.", DRAFT),
    ("I've changed Tasks by status to a pie chart. It's on your screen as a draft.", CHANGE),
    ("I've updated the chart.", CHANGE), ("I've replaced the bar chart with a donut.", CHANGE),
    ("I've removed the cost tile.", CHANGE), ("I've moved the chart to the top.", CHANGE),
    ("I've created a dashboard with three tiles.", DRAFT), ("I've built the dashboard.", DRAFT),
    ("I've created a chart of your tasks by status.", SHOW)])
def test_a_done_dashboard_draft_or_change_is_never_denied(said, done):
    assert _removed(said, READ, done) is None


@pytest.mark.parametrize("said, calls", [
    ("I've saved the dashboard.", (READ, DRAFT)), ("I've saved the dashboard.", (READ, CHANGE)),
    ("I've changed Tasks by status to a donut.", (READ, REFUSED)),
    ("I've added the cost tile to your dashboard.", (READ, SHOW)),
    ("I've moved card #0422 to done.", (READ, CHANGE)),
    ("I've deleted the old dashboard.", (READ, DRAFT))])
def test_a_claim_the_dashboard_calls_did_not_do_is_still_taken_out(said, calls):
    removed = _removed(said, *calls)
    assert removed is not None and said not in removed
    assert removed.startswith("Just to be clear: I haven't")


def test_reading_a_dashboard_or_its_guide_spends_no_cap():
    reads = [{"action": READ, "params": {"part": part}} for part in PARTS]
    assert sum(counts_to_cap("platform_execute", args) for args in reads) == 0
    assert counts_to_cap(READ, {"part": PARTS[0]}) == 0


@pytest.mark.parametrize("tool, args", [
    ("platform_execute", {"action": DRAFT}), ("platform_execute", {"action": CHANGE}),
    ("platform_execute", {"action": "platform_list_tasks"}), ("platform_execute", {}), ("platform_execute", None),
    ("platform_execute", {"action": [READ]}), ("composio_execute", {"action": READ}), ("search_knowledge", {"query": "x"})])
def test_every_other_call_counts(tool, args):
    assert counts_to_cap(tool, args) == 1


def test_the_chat_loop_counts_by_this_rule():
    from consumers.chatbot import service

    loop = inspect.getsource(service.StreamingChatService._stream_tool_loop)
    assert "cumulative_attempts.get(name, 0) + counts_to_cap(name, args)" in loop
