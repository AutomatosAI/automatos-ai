"""PRD-315 3.4: a heartbeat or a Playbook's run tells the owner once in each place.

A heartbeat's tick files a report (``report_submitted``) and says it finished (``heartbeat_complete``), and
a Playbook's run says it ended (``playbook_complete``) and files a report: both rows landed in the bell, one
above the other, for one thing that happened. Now a place takes one notice for it, and every channel a person
chose for either event still gets one.

This drives the real ReportService, the real dispatcher and the real calls around them. Only the workspace
file, the metrics rollup, the knowledge ingest, the triage shadow, the settings and the sends are stubbed.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest

from core.services import notification_dispatcher as nd
from core.services.notification_dispatcher import NotificationDispatcher
from core.services.notification_once import one_notice_each, report_then_notify
from services.heartbeat_outcome import TICK_STOPPED, failed_check
from services.heartbeat_report import summary_of

WS = "11111111-1111-1111-1111-111111111111"
AGENT = 17
REPORT, HEARTBEAT, PLAYBOOK = "report_submitted", "heartbeat_complete", "playbook_complete"


class _Session:
    """Enough of a session for the report writer."""

    def __init__(self, broken=False, commit_fails=False):
        self.broken = broken
        self.commit_fails = commit_fails

    def execute(self, statement, *a, **k):
        if self.broken:
            raise RuntimeError("the reports table is not there")
        return NS(fetchone=lambda: ("report-1",), scalar=lambda: None)

    def commit(self):
        if self.commit_fails:
            raise RuntimeError("the connection went away")

    def rollback(self):
        pass

    def close(self):
        pass


def _to(destination, connection=None):
    return {"destination": destination, "enabled": True, "channel_connection_id": connection, "user_id": None}


@pytest.fixture
def told(monkeypatch):
    """Every notice that went out, as ``(place, event or text)``, and the choices it was sent by."""
    import services.knowledge_flywheel as flywheel
    import services.report_service as report_service

    record = NS(sent=[], links=[], choices={}, delivers=True)

    class _Files:
        def __init__(self, workspace_id):
            pass

        async def write_file(self, path, content):
            return {"success": True}

    async def _no_ingest(*a, **k):
        return None

    async def _outside(workspace_id, body, *, channel):
        if record.delivers:
            record.sent.append((channel, "report" if "Report:" in body else "heartbeat"))
        return record.delivers

    async def _connection(self, connection_id, body):
        record.sent.append((connection_id, "report" if "Report:" in body else "heartbeat"))
        return True

    def _bell(self, user_id, event_type, title, message, link_type, link_id, *a, **k):
        record.sent.append(("bell", event_type))
        record.links.append((link_type, link_id))
        return "notice-1"

    monkeypatch.setattr(report_service, "WorkspaceClient", _Files)
    monkeypatch.setattr(report_service, "compute_execution_metrics", lambda *a, **k: {})
    monkeypatch.setattr(report_service, "_shadow_report_triage", lambda **k: None)
    monkeypatch.setattr(flywheel, "ingest_agent_output", _no_ingest)
    monkeypatch.setattr(nd, "send_workspace_notification", _outside)
    monkeypatch.setattr(NotificationDispatcher, "_load_auto_reporting", lambda self: {})
    monkeypatch.setattr(NotificationDispatcher, "_get_preferences",
                        lambda self, event_type, user_id: record.choices.get(event_type, []))
    monkeypatch.setattr(NotificationDispatcher, "_send_to_channel_connection", _connection)
    monkeypatch.setattr(NotificationDispatcher, "_insert_in_app", _bell)
    return record


async def _file_report(session=None):
    from services.report_service import ReportService

    return await ReportService(session or _Session(), WS).create_report(
        agent_id=AGENT, agent_name="Bookkeeper", title="Bookkeeper Heartbeat", content="# Two orders bounced",
        report_type="standup")


async def _say_finished():
    await NotificationDispatcher(_Session(), WS).dispatch(
        event_type=HEARTBEAT, title="Bookkeeper Heartbeat", link_type="heartbeat", link_id="9", agent_id=AGENT)


def _tick(session=None, **options):
    asyncio.run(report_then_notify(_file_report(session), _say_finished, **options))


# ── a heartbeat ─────────────────────────────────────────────────────────────

def test_a_heartbeat_is_one_row_in_the_bell_and_it_opens_the_report(told):
    _tick()
    assert told.sent == [("bell", REPORT)]                    # was: report_submitted and heartbeat_complete
    assert told.links == [("report", "report-1")]


def test_a_channel_chosen_for_either_event_still_gets_its_notice(told):
    told.choices.update({REPORT: [_to("slack"), _to("in_app")], HEARTBEAT: [_to("telegram"), _to("in_app")]})
    _tick()
    assert told.sent == [("slack", "report"), ("bell", REPORT), ("telegram", "heartbeat")]


def test_a_channel_chosen_for_both_events_hears_it_once(told):
    told.choices.update({REPORT: [_to("slack"), _to("channel", "room-a")],
                         HEARTBEAT: [_to("slack"), _to("channel", "room-a"), _to("channel", "room-b")]})
    _tick()
    assert told.sent == [("slack", "report"), ("room-a", "report"), ("room-b", "heartbeat")]


def test_an_event_a_person_silenced_leaves_the_other_one(told):
    told.choices[REPORT] = [_to("silent")]
    _tick()
    assert told.sent == [("bell", HEARTBEAT)]


def test_a_report_that_was_not_filed_leaves_the_heartbeats_own_notice(told):
    _tick(_Session(broken=True))
    assert told.sent == [("bell", HEARTBEAT)]


def test_a_report_rolled_back_with_its_bell_row_leaves_the_heartbeats_own_notice(told):
    """The report's bell row is in the report's transaction: when that is lost, the bell has said nothing yet. What
    went to a channel was sent, and is not said there twice."""
    told.choices.update({REPORT: [_to("slack"), _to("in_app")], HEARTBEAT: [_to("slack"), _to("in_app")]})
    _tick(_Session(commit_fails=True))
    assert told.sent == [("slack", "report"), ("bell", REPORT), ("bell", HEARTBEAT)]


def test_a_heartbeat_that_stopped_on_an_error_says_so_in_its_one_notice():
    stopped = failed_check("error")
    assert summary_of([stopped]) == TICK_STOPPED          # was: nothing under the title
    assert summary_of([stopped, {"check": "llm_analysis", "detail": "Two orders bounced."}]) == "Two orders bounced."
    assert summary_of([{"check": "llm_analysis", "detail": ""}]) is None
    assert summary_of([]) is None


def test_two_channels_that_are_down_post_one_row_in_the_bell(told):
    told.delivers = False
    told.choices.update({REPORT: [_to("slack")], HEARTBEAT: [_to("telegram")]})
    _tick()
    assert told.sent == [("bell", REPORT)]


def test_a_silent_heartbeat_files_its_report_and_adds_nothing(told):
    _tick(silent=True)
    assert told.sent == [("bell", REPORT)]


@pytest.mark.parametrize("fails", [False, True])
def test_an_agents_tick_tells_the_owner_once(told, monkeypatch, fails):
    """The real tick, whether it ran or stopped on an error: report first, then its ending, as one notice."""
    from services import heartbeat_service

    async def _yes(*a, **k):
        return True

    class _Factory:
        def __init__(self, db_session=None):
            pass

        async def execute_with_prompt(self, **kwargs):
            return {"status": "success", "result": "Two orders bounced."}

    def _find(*a):
        if fails:
            raise RuntimeError("the agent could not be read")
        return NS(get=lambda agent_id: NS(configuration={}, name="Bookkeeper"))

    async def _report(agent_id, workspace_id, result):
        await _file_report()

    service = heartbeat_service.HeartbeatService()
    service._trial_skip = lambda ws: None
    service._is_within_active_hours = _yes
    service._store_heartbeat_result = _yes
    service._auto_create_report = _report
    service._dispatch_heartbeat_notification = lambda result: _say_finished()
    monkeypatch.setattr(heartbeat_service, "agent_pause_refusal", lambda db, agent: None)
    monkeypatch.setattr("core.services.auto_cadence.build_cadence_block", lambda config: "")
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: NS(query=_find, close=lambda: None))
    monkeypatch.setattr("modules.agents.factory.agent_factory.AgentFactory", _Factory)

    asyncio.run(service._agent_tick(AGENT, WS, {"force_run": True}))

    assert told.sent == [("bell", REPORT)]


# ── a Playbook's run ────────────────────────────────────────────────────────

def _run_ends(monkeypatch):
    """What the executor does when a run ends well: say so, then file the report, told where that was heard."""
    from api.recipe_executor import _dispatch_playbook_event
    from services import playbook_report, report_metrics

    async def _metrics(*a, **k):
        return {}

    monkeypatch.setattr(report_metrics, "settled_execution_metrics", _metrics)

    async def _end():
        session = _Session()
        heard = await _dispatch_playbook_event(session, WS, "exec-1", PLAYBOOK, "Playbook complete: Stock", None)
        await playbook_report.auto_create_playbook_report(
            db=session, workspace_id=WS, recipe=NS(id=3, name="Stock"), recipe_execution_id="exec-1",
            execution=NS(started_at=None, completed_at=None), step_results=[], total_duration_ms=1,
            total_tokens=0, final_output="Done", success=True, told=heard)

    asyncio.run(_end())


def test_a_playbooks_run_is_one_row_in_the_bell(told, monkeypatch):
    _run_ends(monkeypatch)
    assert told.sent == [("bell", PLAYBOOK)]                  # was: playbook_complete and report_submitted


def test_a_channel_chosen_for_reports_still_gets_a_playbooks_report(told, monkeypatch):
    told.choices[REPORT] = [_to("slack"), _to("in_app")]
    _run_ends(monkeypatch)
    assert told.sent == [("bell", PLAYBOOK), ("slack", "report")]


def test_a_run_whose_ending_was_not_delivered_is_told_by_its_report(told, monkeypatch):
    sends = NotificationDispatcher.dispatch

    async def _the_ending_fails(self, *args, **kwargs):
        if kwargs["event_type"] == PLAYBOOK:
            raise RuntimeError("the notice could not be written")
        return await sends(self, *args, **kwargs)

    monkeypatch.setattr(NotificationDispatcher, "dispatch", _the_ending_fails)
    _run_ends(monkeypatch)
    assert told.sent == [("bell", REPORT)]


# ── outside the block ───────────────────────────────────────────────────────

def test_two_notices_raised_on_their_own_both_ring(told):
    async def _both():
        with one_notice_each():
            await _file_report()
        await _file_report()
        await _say_finished()

    asyncio.run(_both())
    assert told.sent == [("bell", REPORT), ("bell", REPORT), ("bell", HEARTBEAT)]
