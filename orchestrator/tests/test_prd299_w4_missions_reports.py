"""PRD-299 wave 4 (missions-b): the agents' heartbeat runs and reports a server key reads.

Through POST /api/v1/mcp with real keys, on a workspace with two agents (one whose last heartbeat completed and
made a Deliverable, one whose last heartbeat failed), three reports (one graded with a person's words), and another
workspace with an agent, a heartbeat run and a report of its own:

- platform_list_heartbeat_results gives each named agent's latest run without the path of its Deliverable; a
  failed run's summary reads as one fixed sentence; another workspace's agent is not listed; agent_ids that are
  not whole numbers are refused; a key without agents:read is refused. Off a key's turn the path is given;
- platform_get_report_stats counts the key's own workspace's reports only; a key without agent_reports:read is
  refused; a period outside the four reads as 7d;
- platform_get_latest_report with report_id reads that one report without its file path, its grader or the
  grader's words; an id that is not a UUID and another workspace's report answer "Report not found". Off a key's
  turn the report keeps its file path and still leaves out its grader and the grader's words.

agent_reports has no SQLAlchemy model: the module's engine builds it, with its grading columns, when the models
built the database. The workspace worker that holds a report's text is stood in for.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.activity_key_view import FAILED_TEXT
from modules.tools.discovery.heartbeat_results_key_view import AGENT_IDS_REFUSED, RESULT_FIELDS
from tests.helpers_harness_runs import AGENT_REPORTS
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, \
    tool_text

RESULTS, STATS, LATEST = "platform_list_heartbeat_results", "platform_get_report_stats", "platform_get_latest_report"
AGENTS = ("mcp:connect", "agents:read")
REPORTS = ("mcp:connect", "agent_reports:read")
TABLES = ("tool_execution_logs", "agent_reports", "deliverables", "heartbeat_results", "agents", "sdk_api_keys")
GRADING = ("ALTER TABLE agent_reports ADD COLUMN IF NOT EXISTS grade INTEGER, ADD COLUMN IF NOT EXISTS grade_notes "
           "TEXT, ADD COLUMN IF NOT EXISTS graded_by INTEGER, ADD COLUMN IF NOT EXISTS graded_at TIMESTAMPTZ")
DELIVERABLE_PATH = "deliverables/scout/brief.md"
REPORT_PATH = "reports/scout/a.md"
STORED_ERROR = "LLM unavailable: provider at 10.0.0.9 timed out"
GRADER_WORDS = "Sloppy work, ask Dana to redo it"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    with eng.begin() as conn:
        built = not conn.execute(text("SELECT to_regclass('agent_reports') IS NOT NULL")).scalar()
        if built:
            conn.execute(text(AGENT_REPORTS))
            conn.execute(text(GRADING))
    yield eng
    if built:
        with eng.begin() as conn:
            conn.execute(text("DROP TABLE IF EXISTS agent_reports"))
    eng.dispose()


def _agent(s, ws, name):
    return s.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status) VALUES (:n, 'custom', CAST(:w AS uuid), "
        "'active') RETURNING id"), {"n": name, "w": ws}).scalar()


def _beat(s, ws, agent, status, detail):
    at = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(minutes=5)
    s.execute(text(
        "INSERT INTO heartbeat_results (source_type, source_id, workspace_id, status, findings, created_at) VALUES "
        "('agent', :sid, CAST(:w AS uuid), :st, CAST(:f AS jsonb), :at)"),
        {"sid": str(agent), "w": ws, "st": status, "f": json.dumps([{"check": "llm_analysis", "detail": detail}]),
         "at": at})


def _deliverable(s, ws, agent):
    s.execute(text(
        "INSERT INTO deliverables (workspace_id, source_type, source_id, artifact_type, title, storage_type, "
        "file_path, file_name, agent_id) VALUES (CAST(:w AS uuid), 'task', '1', 'document', 'Brief', 'workspace', "
        ":p, 'brief.md', :a)"), {"w": ws, "p": DELIVERABLE_PATH, "a": agent})


def _report(s, ws, agent, title, status="ok", grade=None, notes=None):
    return str(s.execute(text(
        "INSERT INTO agent_reports (workspace_id, agent_id, agent_name, report_type, title, summary, status, "
        "file_path, metrics, grade, grade_notes, graded_by) VALUES (CAST(:w AS uuid), :a, 'Scout', 'research', :t, "
        "'Found it', :st, :p, CAST('{}' AS jsonb), :g, :n, :by) RETURNING id"),
        {"w": ws, "a": agent, "t": title, "st": status, "p": REPORT_PATH, "g": grade, "n": notes,
         "by": 7 if grade else None}).scalar())


def _seed(new_session, ws, other):
    s = new_session()
    ids = {"scout": _agent(s, ws, "Scout"), "probe": _agent(s, ws, "Probe"), "theirs": _agent(s, other, "Elsewhere")}
    _beat(s, ws, ids["scout"], "success", "Prices are steady")
    _deliverable(s, ws, ids["scout"])
    _beat(s, ws, ids["probe"], "error", STORED_ERROR)
    _beat(s, other, ids["theirs"], "success", "Elsewhere finding")
    ids["graded"] = _report(s, ws, ids["scout"], "Market scan", grade=2, notes=GRADER_WORDS)
    _report(s, ws, ids["scout"], "Market scan 2")
    _report(s, ws, ids["probe"], "Probe run", status="critical")
    ids["their_report"] = _report(s, other, ids["theirs"], "Elsewhere report")
    s.commit()
    s.close()
    return ids


class _Worker:
    """The workspace worker, stood in for: every report's text."""

    def __init__(self, workspace_id):
        self.workspace_id = workspace_id

    async def read_file(self, path):
        return {"success": True, "content": "# Market scan\nPrices are steady."}


@pytest.fixture
def floor(new_session, monkeypatch):
    monkeypatch.setattr("services.report_service.WorkspaceClient", _Worker)
    monkeypatch.setattr("services.report_linked_files.report_text_rows", lambda workspace_id, report_id: [])
    ws, other = make_workspace(new_session, "prd299-w4-reports"), make_workspace(new_session, "prd299-w4-reports-o")
    ids = _seed(new_session, ws, other)
    yield NS(ws=ws, other=other, ids=ids, client=route_client(monkeypatch), new_session=new_session)
    for each in (ws, other):
        drop_workspace(new_session, each, TABLES)


def _call(floor, scopes, action, params):
    key = mint_server_key(floor.new_session, floor.ws, scopes)["key"]
    return call_tool(floor.client, key, "run_action", {"action": action, "params": params})


def _read(floor, scopes, action, params):
    reply = _call(floor, scopes, action, params)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply), tool_text(reply)


def _direct(floor, handler, params):
    s = floor.new_session()
    try:
        return asyncio.run(handler(s, UUID(floor.ws), params))
    finally:
        s.close()


# ── platform_list_heartbeat_results ────────────────────────────────────────────


def test_a_key_reads_an_agents_latest_run_without_its_deliverables_path(floor):
    answer, said = _read(floor, AGENTS, RESULTS, {"agent_ids": [floor.ids["scout"]]})
    (result,) = answer["results"]
    assert tuple(result) == RESULT_FIELDS
    assert (result["agent_name"], result["status"], result["summary"]) == ("Scout", "completed", "Prices are steady")
    assert DELIVERABLE_PATH not in said and "latest_file_path" not in said


def test_a_failed_run_reads_as_one_sentence(floor):
    answer, said = _read(floor, AGENTS, RESULTS, {"agent_ids": [floor.ids["probe"]]})
    assert [(r["status"], r["summary"]) for r in answer["results"]] == [("failed", FAILED_TEXT)]
    assert "10.0.0.9" not in said


def test_another_workspaces_agent_is_not_listed(floor):
    answer, said = _read(floor, AGENTS, RESULTS, {"agent_ids": [floor.ids["theirs"]]})
    assert answer["results"] == [] and "Elsewhere" not in said


def test_agent_ids_that_are_not_whole_numbers_are_refused(floor):
    reply = _call(floor, AGENTS, RESULTS, {"agent_ids": ["scout"]})
    assert (reply["isError"], tool_text(reply)) == (True, AGENT_IDS_REFUSED)


def test_without_agents_read_the_runs_are_refused(floor):
    reply = _call(floor, REPORTS, RESULTS, {"agent_ids": [floor.ids["scout"]]})
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)


def test_off_a_keys_turn_the_runs_answer_as_the_route_does(floor):
    from modules.tools.discovery.handlers_heartbeat_results import list_heartbeat_results

    answer = _direct(floor, list_heartbeat_results, {"agent_ids": [floor.ids["scout"]]})
    assert answer["results"][0]["latest_file_path"] == DELIVERABLE_PATH


# ── platform_get_report_stats ──────────────────────────────────────────────────


def test_a_key_counts_its_own_workspaces_reports(floor):
    answer, said = _read(floor, REPORTS, STATS, {"period": "30d"})
    assert (answer["total"], answer["ungraded_count"], answer["avg_grade"], answer["period"]) == (3, 2, 2.0, "30d")
    assert answer["by_status"] == {"ok": 2, "critical": 1} and answer["by_type"] == {"research": 3}
    assert GRADER_WORDS not in said


def test_without_agent_reports_read_the_counts_are_refused(floor):
    reply = _call(floor, AGENTS, STATS, {})
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)


def test_a_period_outside_the_four_reads_as_seven_days(floor):
    from modules.tools.discovery.handlers_report_stats import get_report_stats

    assert _direct(floor, get_report_stats, {"period": "3650d"})["period"] == "7d"


# ── platform_get_latest_report by report_id ────────────────────────────────────


def test_a_key_reads_one_report_by_its_id_without_its_path_or_its_grader(floor):
    answer, said = _read(floor, REPORTS, LATEST, {"report_id": floor.ids["graded"]})
    assert (answer["report"]["id"], answer["report"]["title"]) == (floor.ids["graded"], "Market scan")
    for unseen in (REPORT_PATH, GRADER_WORDS, "grade_notes", "graded_by", "file_path"):
        assert unseen not in said, unseen


@pytest.mark.parametrize("which", ["not-a-uuid", "theirs", "unknown"])
def test_a_report_id_that_names_none_of_the_workspaces_reports_is_not_found(floor, which):
    said = {"not-a-uuid": "1 OR 1=1", "theirs": floor.ids["their_report"], "unknown": str(uuid4())}[which]
    reply = _call(floor, REPORTS, LATEST, {"report_id": said})
    assert reply["isError"] is True and "Report not found" in tool_text(reply)
    assert "Elsewhere" not in tool_text(reply)


def test_off_a_keys_turn_one_report_keeps_its_path_and_leaves_out_its_grader(floor):
    from modules.tools.discovery.handlers_reports import get_latest_report

    report = _direct(floor, get_latest_report, {"report_id": floor.ids["graded"]})["report"]
    assert report["file_path"] == REPORT_PATH and report["grade"] == 2
    assert "grade_notes" not in report and "graded_by" not in report
