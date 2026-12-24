"""Reading the tool names in a skill's text: each word is checked once, against a table, never by walking the tools."""
from __future__ import annotations

import pytest

from services import cli_session_prompt, session_tools


def test_every_spelling_of_a_tool_leads_to_the_first_tool_that_has_it():
    for tool in session_tools.SESSION_TOOLS:
        for spelling in (tool.name, tool.action, *tool.also_runs):
            first = next(t.name for t in session_tools.SESSION_TOOLS if spelling in (t.name, t.action, *t.also_runs))
            assert session_tools.equivalent_of(spelling) == first, spelling


@pytest.mark.parametrize("mentioned", ["", "  ", None, "report", "platform_made_up_action"])
def test_a_word_that_names_no_tool_leads_to_none(mentioned):
    assert session_tools.equivalent_of(mentioned) is None


def test_a_name_is_looked_up_without_walking_the_tools(monkeypatch):
    monkeypatch.setattr(session_tools, "SESSION_TOOLS", None)  # walking it would raise

    assert session_tools.equivalent_of(" platform_submit_report ") == "submit_report"


def test_each_word_of_a_text_is_checked_once_and_the_tools_keep_their_order(monkeypatch):
    checked, real = [], cli_session_prompt._a_session_tool
    monkeypatch.setattr(cli_session_prompt, "_a_session_tool", lambda word: checked.append(word) or real(word))
    text = "use submit_report, then use the report: platform_made_up_action. Then use submit_report again, the report."

    assert cli_session_prompt.tool_names_in(text) == ["submit_report", "platform_made_up_action"]
    assert checked == ["use", "submit_report", "then", "the", "report", "again"]
