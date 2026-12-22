"""PRD-315 2.3: an agent's report never shows a tool call its model wrote out as text.

Some models answer with the call spelled out in their provider's markup in place of a real one. The text was saved as
the agent's finding and as its report, so the Command Center showed "tool_call_begin". It is taken out before a
finding or a report is saved, and when one saved earlier is read. Text that only mentions a tool, or shows a call as
an example, is left as it was written.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace as NS

import pytest

from services.activity_service import ActivityService
from services.heartbeat_outcome import read_exec_outcome
from services.tool_call_markup import NOTHING_WRITTEN, as_written

WS = "dacae30f-7840-40c1-8d03-25c3910affd0"

BARE = ('<tool_calls_begin><tool_call_begin>function<tool_sep>list_tickets\n```json\n{"status": "blocked"}\n```'
        "<tool_call_end><tool_calls_end>")
BARS = ('<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>list_tickets<｜tool▁sep｜>{"limit": 5}'
        "<｜tool▁call▁end｜><｜tool▁calls▁end｜>")
SECTION = ('<|tool_calls_section_begin|><|tool_call_begin|>functions.list_tickets:0<|tool_call_argument_begin|>'
           '{"limit": 5}<|tool_call_end|><|tool_calls_section_end|>')
TAGGED = '<tool_call>\n{"name": "list_tickets", "arguments": {"limit": 5}}\n</tool_call>'
INVOKED = ('<function_calls>\n<invoke name="list_tickets">\n<parameter name="limit">5</parameter>\n</invoke>\n'
           "</function_calls>")
NAMED = '<function=list_tickets>{"limit": 5}</function>'
CUT_OFF = '<tool_call_begin>function<tool_sep>list_tickets\n```json\n{"status": "blo'

EVERY_FORM = pytest.mark.parametrize("call", [BARE, BARS, SECTION, TAGGED, INVOKED, NAMED, CUT_OFF],
                                     ids=["bare", "bars", "section", "tagged", "invoked", "named", "cut-off"])


@EVERY_FORM
def test_a_call_written_as_text_is_taken_out_and_the_words_stay(call):
    assert as_written(f"Two tickets are blocked.\n\n{call}") == "Two tickets are blocked."


@EVERY_FORM
def test_a_text_that_was_only_a_call_says_that_nothing_was_written(call):
    assert as_written(call) == NOTHING_WRITTEN


def test_what_follows_a_call_is_kept():
    assert as_written(f"First I look.\n\n{BARE}\n\nAll clear.") == "First I look.\n\nAll clear."
    # A call cut off before its closing mark never takes the section after it.
    assert as_written("<tool_call_begin>function<tool_sep>list_tickets\n\n## Metrics\n3 calls") == "## Metrics\n3 calls"


def test_a_call_after_a_word_in_backticks_is_taken_out():
    assert as_written(f"The `status` filter was used. {TAGGED}") == "The `status` filter was used."


@pytest.mark.parametrize("text", [
    "The run used the list_tickets tool twice.",
    "The model wrote <tool_call_begin> in its answer, so the parser failed.",
    "Write `<tool_call>{\"name\": \"list_tickets\"}</tool_call>` to call it.",
    f"An example:\n\n```\n{TAGGED}\n```\n\nThat is the format.",
    "Revenue < cost, and a > b.",
    'Wrap it in <invoke name="search"> before sending. Then retry the run tomorrow.',
    'The parser reads `x = <tool_call>{"a": 1}</tool_call>` as one call.',
    "  spaces are kept  ",
    "",
    None,
    5,
])
def test_ordinary_text_comes_back_as_it_was(text):
    assert as_written(text) == text


def test_a_runs_finding_is_saved_without_the_call():
    assert read_exec_outcome({"result": f"Nothing is late.\n\n{BARE}"}) == ("Nothing is late.", False, "")
    # Taken out before the text is cut to length, so a long call leaves no half of itself behind.
    long_call = '<tool_call>{"name": "write", "arguments": {"text": "' + "x" * 2000 + '"}}</tool_call>'
    assert read_exec_outcome({"result": f"Nothing is late. {long_call}"})[0] == "Nothing is late."


def test_a_finding_saved_earlier_is_shown_without_the_call():
    def shown(detail):
        return ActivityService._routine_summary([{"check": "agent_health", "detail": "Agent responsive"},
                                                 {"check": "llm_analysis", "detail": detail}])

    assert shown(f"Two invoices are overdue. {BARE}") == "Two invoices are overdue"
    assert "tool_call" not in shown(BARE)


@pytest.fixture
def reports(monkeypatch):
    """A ReportService over a stand-in session and file store: ``(service, files, inserted)``."""
    import services.knowledge_flywheel as flywheel
    import services.report_service as report_service
    from core.services.notification_dispatcher import NotificationDispatcher

    files, inserted = {}, []
    old = NS(id="r-1", workspace_id=WS, agent_id=7, agent_name="Scout", heartbeat_result_id=None,
             report_type="heartbeat", title="Morning check", summary=BARE, status="ok", file_path="reports/old.md",
             file_type="markdown", file_size_bytes=10, metrics={}, attachments=[], grade=None, grade_notes=None,
             graded_by=None, graded_at=None, created_at=datetime(2026, 1, 5, tzinfo=timezone.utc))
    files[old.file_path] = f"# Morning check\n\nAll clear.\n\n{BARE}"

    class _Files:
        def __init__(self, workspace_id):
            pass

        async def write_file(self, path, content):
            files[path] = content
            return {"success": True}

        async def read_file(self, path):
            return {"success": True, "content": files[path]}

    class _Session:
        def execute(self, statement, params=None):
            if "INSERT INTO agent_reports" in str(statement):
                inserted.append(params)
                return NS(fetchone=lambda: ("r-2",))
            return NS(fetchone=lambda: old, fetchall=lambda: [old], scalar=lambda: 1)

        def commit(self):
            pass

        def rollback(self):
            pass

    async def _nothing(*args, **kwargs):
        return None

    monkeypatch.setattr(report_service, "WorkspaceClient", _Files)
    monkeypatch.setattr(report_service, "_shadow_report_triage", lambda **kwargs: None)
    monkeypatch.setattr(flywheel, "ingest_agent_output", _nothing)
    monkeypatch.setattr(NotificationDispatcher, "dispatch", _nothing)
    return report_service.ReportService(_Session(), WS), files, inserted


def test_a_report_is_saved_without_the_call(reports):
    service, files, inserted = reports
    saved = asyncio.run(service.create_report(
        agent_id=7, agent_name="Scout", title="Morning check", content=f"# Morning check\n\nAll clear.\n\n{BARE}"))
    assert saved["success"] is True
    assert files[saved["file_path"]] == "# Morning check\n\nAll clear."
    assert inserted[0]["summary"] == "All clear."


def test_a_report_saved_earlier_is_read_without_the_call(reports):
    service, _files, _inserted = reports
    listed = asyncio.run(service.list_reports())["reports"][0]
    opened = asyncio.run(service.get_report("r-1"))["report"]
    latest = asyncio.run(service.get_latest_report(agent_id=7))["report"]
    assert listed["summary"] == opened["summary"] == latest["summary"] == NOTHING_WRITTEN
    assert opened["content"] == latest["content"] == "# Morning check\n\nAll clear."
