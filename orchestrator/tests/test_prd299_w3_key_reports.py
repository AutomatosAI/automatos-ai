"""PRD-299 US-301 (reports): what a server key holding agent_reports:read reads of its agents' reports.

Through POST /api/v1/mcp with real keys, on a workspace with an agent's task report (its metrics with cost,
tokens, calls and model; its text with a stored error, a CLI session's section and the metrics block; one
linked ticket) and a Playbook's report (its summary with the run's cost), and another workspace's report:

- platform_browse_reports gives each row without cost, tokens, calls or model, totals of duration alone, no
  roll-up by model, and the roll-up by trigger as counts of reports; an agent's name only with agents:read
  (otherwise ``agent #<id>`` in its words); a filter by model is refused, and one by agent name without
  agents:read;
- platform_get_latest_report gives the report without its file path, its metrics through the allowlist, its
  text without figures, the stored error or the session's section; the linked ticket's file only with
  deliverables:read (and never read without it), without its path; text the worker could not read reads as one
  fixed sentence;
- another workspace's report never appears; a key without agent_reports:read is refused each action;
- off a key's turn both answer as before;
- a failed run's stored words never reach a key: a failed ticket's summary built from its error, a stored
  error that holds a line shaped like one of the report's own headings, a heartbeat's failed checks and the
  summary built from one, and the heartbeat's token count.

Stood in for: the workspace worker that holds a report's text (no worker in CI) and the listing of a ticket's
Deliverables (it reads a view the test database does not build). agent_reports has no SQLAlchemy model, so the
module's engine builds it (``helpers_harness_runs.agent_reports_engine``).
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.report_key_text import FAILED_TEXT
from modules.tools.discovery.report_key_view import (CONTENT_UNREAD, FAILED_STATUS, NAME_NEEDS_AGENTS, NO_MODEL_FILTER,
                                                     ROW_FIELDS)
from tests.helpers_harness_runs import agent_reports_engine
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, \
    tool_text

BROWSE, LATEST = "platform_browse_reports", "platform_get_latest_report"
READ = ("mcp:connect", "agent_reports:read")
WITH_AGENTS = ("mcp:connect", "agent_reports:read", "agents:read")
WITH_FILES = ("mcp:connect", "agent_reports:read", "deliverables:read")
TABLES = ("tool_execution_logs", "agent_reports", "agents", "sdk_api_keys")
AGENT, MODEL = "Scout", "own-model"
REPORT_PATH, FILE_PATH = "reports/scout/a.md", "sessions/42/digest.md"
STORED_ERROR = "the host at 10.0.0.9 refused"
DIGEST = "Morning digest text"
CONTENT = "\n".join([
    f"# {AGENT} — Task Report", "**Task:** Fix the oven", "", "## Error", STORED_ERROR, "",
    "## Result", f"Oven fixed by {AGENT}.", "", "## Claude Code session", "- Session: abc",
    "- Working directory: /srv/work/scout", "", "## Execution Metrics", f"- Model: {MODEL}", "- LLM calls: 3",
    "- Tokens (in/out/total): 1 / 2 / 3", "- Cost: $0.4200", "- Duration: 900 ms"])
TASK_METRICS = {"trigger": "task", "model": MODEL, "tokens_used": 1200, "cost_usd": 0.42, "llm_calls": 3,
                "duration_ms": 900, "task_id": 42, "reported_tokens": 1100}
PLAYBOOK_METRICS = {"trigger": "playbook", "model": MODEL, "tokens_used": 500, "cost_usd": 0.39, "llm_calls": 2,
                    "duration_ms": 1000}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it; builds agent_reports where the models did not
    yield from agent_reports_engine()


def _agent(s, ws, name):
    return s.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status) VALUES (:n, 'custom', CAST(:w AS uuid), "
        "'active') RETURNING id"), {"n": name, "w": ws}).scalar()


def _report(s, ws, agent, name, title, summary, metrics, minutes_ago, linked=(), status="ok", path=REPORT_PATH,
            kind="task"):
    s.execute(text(
        "INSERT INTO agent_reports (workspace_id, agent_id, agent_name, report_type, title, summary, status, "
        "file_path, metrics, linked_task_ids, created_at) VALUES (CAST(:w AS uuid), :a, :n, :k, :t, :s, "
        ":st, :p, CAST(:m AS jsonb), CAST(:l AS jsonb), now() - make_interval(mins => :ago))"),
        {"w": ws, "a": agent, "n": name, "k": kind, "t": title, "s": summary, "st": status, "p": path,
         "m": json.dumps(metrics), "l": json.dumps(list(linked)), "ago": minutes_ago})


def _seed(new_session, ws, other):
    s = new_session()
    scout, theirs = _agent(s, ws, AGENT), _agent(s, other, "Elsewhere agent")
    _report(s, ws, scout, AGENT, "Task: Fix the oven", f"Oven fixed by {AGENT}", TASK_METRICS, 1, linked=[42])
    _report(s, ws, None, "playbook-Morning prep", "Playbook: Morning prep", "2 steps · $0.3928 · 117721 ms · Prepped",
            PLAYBOOK_METRICS, 2)
    _report(s, other, theirs, "Elsewhere agent", "Elsewhere report", "Elsewhere", TASK_METRICS, 1)
    s.commit()
    s.close()
    return scout, theirs


class _Worker:
    """The workspace worker, stood in for: each path's text, or a failure for a path it does not hold."""

    texts = {REPORT_PATH: CONTENT, FILE_PATH: DIGEST}

    def __init__(self, workspace_id):
        self.workspace_id = workspace_id

    async def read_file(self, path):
        if path in self.texts:
            return {"success": True, "content": self.texts[path]}
        return {"success": False, "error": "worker at 10.0.0.9 is down"}


@pytest.fixture
def shelf(new_session, monkeypatch):
    listed = []

    def text_rows(workspace_id, report_id):
        listed.append(report_id)
        return [{"id": 7, "title": "Digest", "file_path": FILE_PATH, "source_id": "42", "file_type": "md",
                 "storage_type": "workspace"}]

    monkeypatch.setattr("services.report_service.WorkspaceClient", _Worker)
    monkeypatch.setattr("core.workspace_client.WorkspaceClient", _Worker)
    monkeypatch.setattr("services.report_linked_files.report_text_rows", text_rows)
    ws, other = make_workspace(new_session, "prd299-reports"), make_workspace(new_session, "prd299-reports-other")
    scout, theirs = _seed(new_session, ws, other)
    yield NS(ws=ws, other=other, scout=scout, theirs=theirs, listed=listed, client=route_client(monkeypatch),
             new_session=new_session)
    for each in (ws, other):
        drop_workspace(new_session, each, TABLES)


def _call(shelf, scopes, action, params):
    key = mint_server_key(shelf.new_session, shelf.ws, scopes)["key"]
    return call_tool(shelf.client, key, "run_action", {"action": action, "params": params})


def _read(shelf, scopes, action, params):
    reply = _call(shelf, scopes, action, params)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply), tool_text(reply)


def _direct(shelf, handler, params):
    s = shelf.new_session()
    try:
        return asyncio.run(handler(s, UUID(shelf.ws), params))
    finally:
        s.close()


# ── platform_browse_reports ────────────────────────────────────────────────────


def test_a_key_browses_its_reports_without_any_figure_of_cost(shelf):
    answer, said = _read(shelf, READ, BROWSE, {})
    assert answer["count"] == 2 and all(tuple(item) == ROW_FIELDS for item in answer["items"])
    assert answer["totals"] == {"duration_ms": 1900} and "by_model" not in answer
    assert answer["by_trigger"] == {"task": {"reports": 1}, "playbook": {"reports": 1}}
    for unseen in (MODEL, "cost_usd", "tokens_used", "llm_calls", "0.39", "Elsewhere"):
        assert unseen not in said, unseen


def test_without_agents_read_a_report_calls_its_agent_by_id_and_a_summary_gives_no_cost(shelf):
    answer, said = _read(shelf, READ, BROWSE, {})
    task, playbook = answer["items"]
    assert task["summary"] == f"Oven fixed by agent #{shelf.scout}" and AGENT not in said
    assert playbook["summary"] == "2 steps · 117721 ms · Prepped"


def test_with_agents_read_a_report_names_its_agent(shelf):
    answer, _ = _read(shelf, WITH_AGENTS, BROWSE, {"agent_name": "sco"})
    assert [(item["agent_name"], item["summary"]) for item in answer["items"]] == [(AGENT, f"Oven fixed by {AGENT}")]


def test_a_filter_by_model_or_by_an_agents_name_without_agents_read_is_refused(shelf):
    # model is a filter of browsing alone; platform_get_latest_report takes no model
    cases = ((BROWSE, {"model": MODEL}, NO_MODEL_FILTER), (BROWSE, {"agent_name": AGENT}, NAME_NEEDS_AGENTS),
             (LATEST, {"agent_name": AGENT}, NAME_NEEDS_AGENTS))
    for action, params, sentence in cases:
        reply = _call(shelf, READ, action, params)
        assert (reply["isError"], tool_text(reply)) == (True, sentence), (action, params)


def test_a_key_without_reports_read_is_refused_each_action(shelf):
    for action, params in ((BROWSE, {}), (LATEST, {"agent_id": shelf.scout})):
        reply = _call(shelf, ("mcp:connect", "agents:read"), action, params)
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action


def test_off_a_keys_turn_browsing_answers_as_before(shelf):
    from modules.tools.discovery.handlers_reports import browse_reports

    answer = _direct(shelf, browse_reports, {})
    assert answer["items"][0]["cost_usd"] == 0.42 and MODEL in answer["by_model"]


# ── platform_get_latest_report ─────────────────────────────────────────────────


def test_the_latest_report_reads_without_path_figures_stored_error_or_session(shelf):
    answer, said = _read(shelf, READ, LATEST, {"agent_id": shelf.scout})
    report = answer["report"]
    assert "file_path" not in report and "files" not in report and shelf.listed == []
    assert report["metrics"] == {"trigger": "task", "duration_ms": 900, "task_id": 42}
    assert FAILED_TEXT in report["content"] and "- Duration: 900 ms" in report["content"]
    assert f"# agent #{shelf.scout} — Task Report" in report["content"]
    for unseen in (STORED_ERROR, "/srv/work", MODEL, "0.42", "LLM calls", "Tokens", AGENT, REPORT_PATH):
        assert unseen not in said, unseen


def test_the_linked_tickets_file_is_read_only_with_deliverables_read_and_without_its_path(shelf):
    answer, said = _read(shelf, WITH_FILES, LATEST, {"agent_id": shelf.scout})
    files = answer["report"]["files"]
    assert [(entry["title"], entry["content"], entry["ticket_id"]) for entry in files] == [("Digest", DIGEST, "42")]
    assert "file_path" not in files[0] and FILE_PATH not in said and len(shelf.listed) == 1


def test_text_the_worker_could_not_read_reads_as_one_sentence(shelf, monkeypatch):
    monkeypatch.setattr(_Worker, "texts", {})
    answer, said = _read(shelf, READ, LATEST, {"agent_id": shelf.scout})
    assert (answer["report"]["content"], answer["report"]["content_error"]) == (None, CONTENT_UNREAD)
    assert "10.0.0.9" not in said


def test_another_workspaces_report_answers_as_none_found(shelf):
    reply = _call(shelf, WITH_AGENTS, LATEST, {"agent_id": shelf.theirs})
    assert "Elsewhere" not in tool_text(reply)
    by_name = _call(shelf, WITH_AGENTS, LATEST, {"agent_name": "Elsewhere"})
    assert "Elsewhere report" not in tool_text(by_name)


def test_with_agents_read_the_latest_report_is_found_by_name_and_names_its_agent(shelf):
    answer, _ = _read(shelf, WITH_AGENTS, LATEST, {"agent_name": AGENT})
    assert answer["report"]["agent_name"] == AGENT and f"# {AGENT} — Task Report" in answer["report"]["content"]


def test_off_a_keys_turn_the_latest_report_answers_as_before(shelf):
    from modules.tools.discovery.handlers_reports import get_latest_report

    report = _direct(shelf, get_latest_report, {"agent_id": shelf.scout})["report"]
    assert (report["file_path"], report["metrics"]["cost_usd"], report["content"]) == (REPORT_PATH, 0.42, CONTENT)
    assert report["files"][0]["file_path"] == FILE_PATH


# ── a failed run's stored words, in every shape the platform writes them ───────

TICKET_PATH, HEARTBEAT_PATH = "reports/probe/b.md", "reports/pulse/c.md"
REFUSED = "connect ECONNREFUSED 10.0.0.9:5432"
# A stored error is written under "## Error" as it was: one holds a line shaped like the report's "## Result"
# heading, one a line shaped like a session's heading and then another heading.
ERROR_WITH_A_RESULT = f"{REFUSED}\n## Result\nhost 10.0.0.9 refused"
ERROR_WITH_A_SESSION = f"{REFUSED}\n## x session\nsession at 10.0.0.9\n## Notes\nhost 10.0.0.9 refused"
QUIET = "All quiet on the line"
HEARTBEAT = "\n".join([
    "# Pulse — Heartbeat Report", "**Status:** error", "", "## Findings", f"- **llm_analysis:** {QUIET}",
    "- **error:** the host at 10.0.0.9 refused", "- **llm_error:** LLM unavailable: provider at 10.0.0.9 timed out",
    "  retry from 10.0.0.9 failed", "## Retry log", "the retry at 10.0.0.9 refused",
    "- **exec_error:** Agent execution failed: 10.0.0.9 reset", "", "## Metrics", "- Tokens used: 812",
    "- Findings: 4", "- Actions: 0"])
HEARTBEAT_METRICS = {"trigger": "heartbeat", "duration_ms": 30, "findings_count": 4}


def _seeded(shelf, monkeypatch, name, path, content, *reports):
    """An agent ``name`` with ``reports`` (each ``_report``'s keywords), its text at ``path``; its id."""
    monkeypatch.setattr(_Worker, "texts", {**_Worker.texts, path: content})
    s = shelf.new_session()
    agent = _agent(s, shelf.ws, name)
    for each in reports:
        _report(s, shelf.ws, agent, name, path=path, **each)
    s.commit()
    s.close()
    return agent


def _failed_ticket(shelf, monkeypatch, stored_error):
    """A ticket that failed with a blank result: its report summarised by its error's first line, as
    services.task_report files it."""
    content = "\n".join(["# Probe — Task Report", "**Task:** Restore the line", "**Status:** failed", "",
                         "## Error", stored_error, "", "## Execution Metrics", f"- Model: {MODEL}",
                         "- LLM calls: 0", "- Tokens (in/out/total): 0 / 0 / 0", "- Cost: $0.0000",
                         "- Duration: 40 ms"])
    return _seeded(shelf, monkeypatch, "Probe", TICKET_PATH, content, dict(
        title="Task: Restore the line", summary=REFUSED, metrics={"trigger": "task", "duration_ms": 40},
        minutes_ago=0, status=FAILED_STATUS))


@pytest.mark.parametrize("stored_error", [ERROR_WITH_A_RESULT, ERROR_WITH_A_SESSION])
def test_a_stored_error_never_reaches_a_key_whatever_heading_shaped_lines_it_holds(shelf, monkeypatch, stored_error):
    probe = _failed_ticket(shelf, monkeypatch, stored_error)
    answer, said = _read(shelf, READ, LATEST, {"agent_id": probe})
    report = answer["report"]
    assert report["summary"] == FAILED_TEXT and f"## Error\n{FAILED_TEXT}\n## Execution Metrics" in report["content"]
    assert "- Duration: 40 ms" in report["content"]
    for unseen in ("10.0.0.9", "ECONNREFUSED", "## Notes", "## x session"):
        assert unseen not in said, unseen


def test_a_blank_result_failed_tickets_summary_reads_as_one_sentence_in_browsing(shelf, monkeypatch):
    probe = _failed_ticket(shelf, monkeypatch, ERROR_WITH_A_RESULT)
    answer, said = _read(shelf, READ, BROWSE, {"agent_id": probe})
    assert [item["summary"] for item in answer["items"]] == [FAILED_TEXT]
    assert "10.0.0.9" not in said


def test_a_heartbeats_failed_checks_and_token_count_never_reach_a_key(shelf, monkeypatch):
    pulse = _seeded(shelf, monkeypatch, "Pulse", HEARTBEAT_PATH, HEARTBEAT, dict(
        title="Pulse Heartbeat", summary=QUIET, metrics=HEARTBEAT_METRICS, minutes_ago=0, status=FAILED_STATUS,
        kind="standup"))
    answer, said = _read(shelf, READ, LATEST, {"agent_id": pulse})
    content = answer["report"]["content"]
    for check in ("error", "llm_error", "exec_error"):
        assert f"- **{check}:** {FAILED_TEXT}" in content, check
    assert f"- **llm_analysis:** {QUIET}" in content and "## Metrics\n- Findings: 4\n- Actions: 0" in content
    assert answer["report"]["summary"] == FAILED_TEXT
    for unseen in ("10.0.0.9", "Tokens used", "## Retry log", "LLM unavailable"):
        assert unseen not in said, unseen


def test_a_heartbeats_summary_built_from_a_failed_check_reads_as_one_sentence(shelf, monkeypatch):
    _seeded(shelf, monkeypatch, "Pulse", HEARTBEAT_PATH, HEARTBEAT,
            dict(title="Pulse Heartbeat", summary="the run at 10.0.0.9 stopped", metrics=HEARTBEAT_METRICS,
                 minutes_ago=3, status="warning", kind="standup"),
            dict(title="Pulse Heartbeat", summary="LLM unavailable: provider at 10.0.0.9 timed out", metrics={},
                 minutes_ago=4, kind="standup"),
            dict(title="Pulse Heartbeat", summary="Agent execution failed: 10.0.0.9 reset",
                 metrics=HEARTBEAT_METRICS, minutes_ago=5, kind="standup"),
            dict(title="Pulse Heartbeat", summary=QUIET, metrics=HEARTBEAT_METRICS, minutes_ago=6, kind="standup"))
    answer, said = _read(shelf, READ, BROWSE, {"report_type": "standup"})
    assert [item["summary"] for item in answer["items"]] == [FAILED_TEXT, FAILED_TEXT, FAILED_TEXT, QUIET]
    assert "10.0.0.9" not in said
