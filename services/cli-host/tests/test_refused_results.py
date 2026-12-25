"""A result the backend will not take ends as an error on the ticket, never as a retry without end.

The host sent a refused result again about once a second for ever, and a host asked to
restart waits for every held result, so it neither restarted nor took new tickets.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from automatos_cli_host import host as host_module
from automatos_cli_host.api import BackendError
from automatos_cli_host.config import HostConfig
from automatos_cli_host.host import Host
from automatos_cli_host.refused_results import MAX_RESULT_BYTES, MAX_SERVER_ERRORS, RefusedResults
from automatos_cli_host.session import SessionOutcome

RESULT = {"attempt": 2, "status": "success", "result_text": "Done.", "usage": {"input_tokens": 5},
          "files_touched": ["a.md"], "permission_denials": [], "session_id": "s-1", "exit_reason": "completed"}


class _Api:
    """Answers each result with the next status (the last one repeats); 200 takes it.
    A heartbeat is taken unless ``down``."""

    def __init__(self, *statuses, down=False):
        self.statuses = list(statuses)
        self.sent = []
        self.down = down

    def heartbeat(self, host_id, capabilities, running):
        if self.down:
            raise BackendError(500, "Internal server error", "http://backend/heartbeat")
        return {}

    def result(self, host_id, task_id, payload):
        self.sent.append(payload)
        status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        if status != 200:
            raise BackendError(status, "no", "http://backend/result")
        return {"applied": True, "status": "error"}


def _host(short_tmp, api, now):
    host = Host(HostConfig(url="http://127.0.0.1:9", state_dir=short_tmp / "state", allow_dirs=[short_tmp / "ws"]))
    host.api = api
    host.refused_results = RefusedResults(host.cfg.refused_results_dir, clock=lambda: now[0])
    host.pending_results["7"] = dict(RESULT)
    return host


@pytest.mark.parametrize("status", [400, 413, 422])
def test_a_refused_result_becomes_a_short_error_and_the_full_one_is_kept(short_tmp, status):
    api = _Api(status, 200)
    host = _host(short_tmp, api, [0.0])
    host._retry_results("h1")
    host._retry_results("h1")
    assert host.pending_results == {} and len(api.sent) == 2      # nothing left to hold a restart back
    error = api.sent[1]
    assert (error["status"], error["attempt"], error["session_id"]) == ("error", 2, "s-1")
    assert error["result_text"] == "" and error["files_touched"] == [] and error["usage"] == RESULT["usage"]
    kept = Path(host.cfg.refused_results_dir) / "ticket-7-attempt-2.json"
    assert str(kept) in error["error"] and f"HTTP {status}" in error["error"]
    assert json.loads(kept.read_text()) == RESULT


def test_a_refused_error_is_dropped(short_tmp):
    api = _Api(422)
    host = _host(short_tmp, api, [0.0])
    for _ in range(4):
        host._retry_results("h1")
    assert len(api.sent) == 2 and host.pending_results == {}


def test_a_server_error_is_retried_with_a_growing_wait_then_given_up(short_tmp):
    now = [0.0]
    api = _Api(500)
    host = _host(short_tmp, api, now)
    host._retry_results("h1")
    host._retry_results("h1")
    assert len(api.sent) == 1                                      # not again until its wait is over
    for _ in range(MAX_SERVER_ERRORS - 1):
        now[0] += 60
        host._retry_results("h1")
    assert api.sent == [RESULT] * MAX_SERVER_ERRORS
    assert host.pending_results["7"]["status"] == "error"


def _try(host, now, times):
    for _ in range(times):
        now[0] += 60
        host._retry_results("h1")


def test_the_short_error_is_sent_until_the_backend_takes_it(short_tmp):
    """Given up after as many 500s again, the ticket was never told where its result is."""
    now = [0.0]
    api = _Api(*[500] * (MAX_SERVER_ERRORS * 4), 200)
    host = _host(short_tmp, api, now)
    _try(host, now, MAX_SERVER_ERRORS * 4)
    assert host.pending_results["7"]["status"] == "error"
    _try(host, now, 1)
    assert host.pending_results == {} and "ticket-7-attempt-2.json" in api.sent[-1]["error"]


def test_a_host_waiting_to_restart_gives_the_short_error_up(short_tmp):
    now = [0.0]
    api = _Api(500)
    host = _host(short_tmp, api, now)
    host.request_restart("new code")
    _try(host, now, MAX_SERVER_ERRORS * 2)
    assert len(api.sent) == MAX_SERVER_ERRORS * 2 and host.pending_results == {}


def test_a_500_while_the_backend_answers_nothing_never_costs_the_result(short_tmp, monkeypatch):
    """With its database down the backend answers every call with a 500, the heartbeat too."""
    now = [0.0]
    api = _Api(*[500] * (MAX_SERVER_ERRORS * 3), 200, down=True)
    host = _host(short_tmp, api, now)
    monkeypatch.setattr(host, "capabilities", lambda: {})
    host._heartbeat("h1")
    _try(host, now, MAX_SERVER_ERRORS * 3)
    assert host.pending_results == {"7": RESULT}
    api.down = False
    host._heartbeat("h1")
    _try(host, now, 1)
    assert host.pending_results == {} and api.sent[-1] == RESULT


@pytest.mark.parametrize("over", [0, 1])
def test_a_result_larger_than_the_backend_takes_is_never_sent(short_tmp, monkeypatch, over):
    """The backend refuses it without reading it, which reaches the host as a lost connection:
    it was sent again without end."""
    empty = SessionOutcome("success", session_id="s-1").as_result_payload(2)
    text = "x" * (MAX_RESULT_BYTES - len(json.dumps(empty)) + over)

    class _Session:
        def __init__(self, *_args, **_kwargs):
            self.attempt, self.session_id, self.cli, self.proc, self.pgid, self.started_at = 2, "s-1", "claude", None, None, 0.0
            self.handle_hook = None

        def run(self):
            return SessionOutcome("success", result_text=text, session_id="s-1")

    monkeypatch.setattr(host_module, "Session", _Session)
    api = _Api(200)
    host = _host(short_tmp, api, [0.0])
    host.pending_results.clear()
    host.hooks = NS(session_env=dict, register=lambda *_args: None)
    monkeypatch.setattr(host, "_upload", lambda *_args: [])
    host._start({"task_id": 7, "attempt": 2})
    host.threads["7"].join(timeout=30)
    host._retry_results("h1")
    assert host.pending_results == {} and len(api.sent) == 1
    kept = Path(host.cfg.refused_results_dir) / "ticket-7-attempt-2.json"
    if over:
        assert api.sent[0]["status"] == "error" and "too large" in api.sent[0]["error"] and str(kept) in api.sent[0]["error"]
        assert json.loads(kept.read_text())["result_text"] == text
    else:
        assert api.sent[0]["result_text"] == text and not kept.exists()


def test_the_size_limit_is_the_backends():
    main = Path(__file__).resolve().parents[3] / "orchestrator" / "main.py"
    megabytes = re.search(r"^MAX_BODY_SIZE = (\d+) \* 1024 \* 1024\b", main.read_text(encoding="utf-8"), re.MULTILINE)
    assert megabytes and int(megabytes.group(1)) * 1024 * 1024 == MAX_RESULT_BYTES


@pytest.mark.parametrize("status", [0, 408, 409, 429, 502, 503, 504])
def test_an_outage_or_a_busy_backend_never_costs_the_result(short_tmp, status):
    api = _Api(*[status] * (MAX_SERVER_ERRORS * 2), 200)
    host = _host(short_tmp, api, [0.0])
    for _ in range(MAX_SERVER_ERRORS * 2 + 1):
        host._retry_results("h1")
    assert api.sent == [RESULT] * (MAX_SERVER_ERRORS * 2 + 1) and host.pending_results == {}


def test_a_stopping_host_tries_a_waiting_result_once_more(short_tmp):
    api = _Api(500, 200)
    host = _host(short_tmp, api, [0.0])
    host._retry_results("h1")
    host.stop.set()
    host._retry_results("h1")
    assert len(api.sent) == 2 and host.pending_results == {}
