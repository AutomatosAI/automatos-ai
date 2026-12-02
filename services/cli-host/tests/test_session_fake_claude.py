"""One ticket through a supervised interactive session, against the fake ``claude``.

Proves the turn the PRD describes: files written under the host's state dir
(never in the repo), the trust decision recorded, the CLI spawned under a pty
with the invariant-safe argv, hooks gating tools (an in-directory Write allowed,
``git push`` denied, a TUI permission prompt denied), the contract injected as
additionalContext, ``Stop`` ending the turn, usage read from the transcript, the
process terminated, and an honest outcome for early exit, bad cwd and cancel.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path

from automatos_cli_host.config import HostConfig
from automatos_cli_host.hook_server import HookServer
from automatos_cli_host.session import Session
from automatos_cli_host.session_files import host_config_dir

from conftest import FAKE_CLAUDE


def _cfg(short_tmp, **over) -> HostConfig:
    base = dict(state_dir=short_tmp / "state", cli_binaries={"claude": str(FAKE_CLAUDE)}, use_worktrees=False,
                session_timeout_seconds=120)
    base.update(over)
    return HostConfig(**base)


def _ticket(workdir: Path, **over) -> dict:
    t = {"task_id": 42, "attempt": 1, "session_id": str(uuid.uuid4()), "agent_name": "Dwight",
         "title": "Say hi", "prompt": "OBJECTIVE: write hello.txt\nOUTPUT: the file\nTOOLS: Write\nBOUNDARIES: this dir",
         "cwd": str(workdir), "model": "sonnet", "allowed_tools": [], "provider": "claude"}
    t.update(over)
    return t


def _run(short_tmp, ticket, cfg=None, allow=None, **session_kw):
    cfg = cfg or _cfg(short_tmp)
    hooks = HookServer(cfg.socket_path)
    hooks.start()
    allow = allow or [str(short_tmp / "ws")]
    s = Session(ticket, cfg, allow, cfg.socket_path, **{"default_root": allow[0], **session_kw})
    hooks.register(str(ticket["task_id"]), s.handle_hook)
    try:
        return s, s.run()
    finally:
        hooks.unregister(str(ticket["task_id"]))
        hooks.stop()


def test_happy_turn(short_tmp, fake_home, env_clean):
    workdir = short_tmp / "ws" / "repo"
    workdir.mkdir(parents=True)
    ticket = _ticket(workdir)
    s, out = _run(short_tmp, ticket)

    assert out.status == "success", out
    assert out.exit_reason == "completed"
    assert "Done. Wrote hello.txt" in out.result_text
    assert "Push was denied by policy" in out.result_text        # the fake saw the deny
    assert "Contract seen" in out.result_text                    # additionalContext delivered
    assert (workdir / "hello.txt").read_text() == "hi\n"
    assert out.files_touched == [str((workdir / "hello.txt").resolve())]  # the fake reports its real cwd
    stages = sorted(d["stage"] for d in out.permission_denials)
    assert stages == ["PermissionRequest", "PreToolUse"]
    assert any("git push" in json.dumps(d) for d in out.permission_denials)
    assert out.usage["total_tokens"] == 150 and out.usage["model"] == "sonnet"
    assert "usd" not in json.dumps(out.usage)
    assert out.session_id == ticket["session_id"]
    assert out.transcript_path and Path(out.transcript_path).exists()
    assert s.proc is not None and s.proc.poll() is not None      # terminated after Stop

    # Session files live under the host's state dir — nothing in the repo. The CLI's
    # settings sit in the host-only config folder, out of the session's own folder.
    sdir = short_tmp / "state" / "sessions" / "42"
    assert (sdir / "ticket.md").exists() and (sdir / "system_prompt.md").exists()
    assert (host_config_dir(sdir) / "settings.json").exists() and not (sdir / "settings.json").exists()
    assert not (workdir / ".automatos").exists()
    # The trust decision for the registered directory was recorded where Claude reads it.
    state = json.loads((fake_home / ".claude.json").read_text())
    assert state["projects"][str(workdir.resolve())]["hasTrustDialogAccepted"] is True
    # Events streamed the lifecycle.
    events = []
    while not s.events.empty():
        events.append(s.events.get_nowait()["event"])
    assert events[0] == "SessionStart" and "Stop" in events and "PreToolUse" in events


def test_cwd_outside_the_allowlist_never_starts_a_process(short_tmp, fake_home, env_clean):
    outside = short_tmp / "elsewhere"
    outside.mkdir()
    s, out = _run(short_tmp, _ticket(outside))
    assert out.status == "error" and out.exit_reason == "cwd_not_allowed"
    assert s.proc is None and "register it with --allow" in (out.error or "")


def test_claude_exiting_before_stop_is_an_error_with_diagnostics(short_tmp, fake_home, env_clean, monkeypatch):
    workdir = short_tmp / "ws" / "repo"
    workdir.mkdir(parents=True)
    monkeypatch.setenv("FAKE_CLAUDE_SCENARIO", "exit-early")
    _, out = _run(short_tmp, _ticket(workdir))
    assert out.status == "error" and out.exit_reason == "exited_before_stop"
    assert "code 3" in (out.error or "")


def test_cancel_terminates_a_running_session(short_tmp, fake_home, env_clean, monkeypatch):
    workdir = short_tmp / "ws" / "repo"
    workdir.mkdir(parents=True)
    monkeypatch.setenv("FAKE_CLAUDE_SCENARIO", "slow")
    monkeypatch.setenv("FAKE_CLAUDE_SLOW_SECONDS", "60")
    cfg = _cfg(short_tmp)
    hooks = HookServer(cfg.socket_path)
    hooks.start()
    ticket = _ticket(workdir)
    s = Session(ticket, cfg, [str(short_tmp / "ws")], cfg.socket_path, default_root=str(short_tmp / "ws"))
    hooks.register("42", s.handle_hook)
    holder = {}
    t = threading.Thread(target=lambda: holder.setdefault("out", s.run()))
    t.start()
    try:
        deadline = time.time() + 30
        while s.transcript_path is None and time.time() < deadline:
            time.sleep(0.1)
        assert s.transcript_path is not None, "SessionStart never arrived"
        s.request_cancel()
        t.join(timeout=30)
        assert not t.is_alive()
        out = holder["out"]
        assert out.status == "cancelled" and out.exit_reason == "cancelled"
        assert s.proc.poll() is not None
    finally:
        hooks.stop()


def test_a_session_the_host_stops_is_not_the_operators_cancel(short_tmp, fake_home, env_clean, monkeypatch):
    """F015 (night 1): tickets ended by the host shutting down were recorded as
    cancelled by the operator. The host's stop says so, and why."""
    workdir = short_tmp / "ws" / "repo"
    workdir.mkdir(parents=True)
    monkeypatch.setenv("FAKE_CLAUDE_SCENARIO", "slow")
    monkeypatch.setenv("FAKE_CLAUDE_SLOW_SECONDS", "60")
    cfg = _cfg(short_tmp)
    hooks = HookServer(cfg.socket_path)
    hooks.start()
    s = Session(_ticket(workdir), cfg, [str(short_tmp / "ws")], cfg.socket_path, default_root=str(short_tmp / "ws"))
    hooks.register("42", s.handle_hook)
    holder = {}
    t = threading.Thread(target=lambda: holder.setdefault("out", s.run()))
    t.start()
    try:
        deadline = time.time() + 30
        while s.transcript_path is None and time.time() < deadline:
            time.sleep(0.1)
        assert s.transcript_path is not None, "SessionStart never arrived"
        s.request_cancel(host_reason="the CLI host on mac stopped (SIGTERM)")
        t.join(timeout=30)
        out = holder["out"]
        assert (out.status, out.error, out.exit_reason) == (
            "host_stopped", "the CLI host on mac stopped (SIGTERM)", "cancelled")
        assert out.as_result_payload(1)["status"] == "host_stopped"
    finally:
        hooks.stop()


def test_not_onboarded_claude_is_refused_before_spawn(short_tmp, env_clean, monkeypatch):
    home = short_tmp / "home2"
    home.mkdir()
    (home / ".claude.json").write_text("{}")
    monkeypatch.setenv("HOME", str(home))
    workdir = short_tmp / "ws" / "repo"
    workdir.mkdir(parents=True)
    s, out = _run(short_tmp, _ticket(workdir))
    assert out.status == "error" and out.exit_reason == "claude_not_onboarded" and s.proc is None


def test_a_session_that_never_starts_is_an_error_not_a_four_hour_wait(short_tmp, fake_home, env_clean, monkeypatch):
    workdir = short_tmp / "ws" / "repo"
    workdir.mkdir(parents=True)
    monkeypatch.setenv("FAKE_CLAUDE_SCENARIO", "no-start")
    cfg = _cfg(short_tmp, startup_timeout_seconds=3)
    s, out = _run(short_tmp, _ticket(workdir), cfg=cfg)
    assert out.status == "error" and out.exit_reason == "no_session_start"
    assert "login screen" in (out.error or "") and s.proc.poll() is not None


def test_a_turn_that_ends_on_an_api_error_fails_at_once_with_its_words(short_tmp, fake_home, env_clean, monkeypatch):
    """The API dropped a response a minute in: Claude Code printed the error, fired
    StopFailure (never Stop) and sat at its empty prompt until the 4 h session
    timeout failed the ticket as "session exceeded 14400 s"."""
    workdir = short_tmp / "ws" / "repo"
    workdir.mkdir(parents=True)
    monkeypatch.setenv("FAKE_CLAUDE_SCENARIO", "api-error")
    started = time.monotonic()
    s, out = _run(short_tmp, _ticket(workdir))
    assert time.monotonic() - started < 60                       # not the 120 s session timeout
    assert (out.status, out.exit_reason) == ("error", "api_error"), out.error
    assert "API Error: Connection lost mid-response" in out.error and "session exceeded" not in out.error
    assert out.resets_at is None and "API Error" not in out.result_text     # a failure, never the answer
    assert s.proc is not None and s.proc.poll() is not None      # the host ended the idle session


def test_a_note_written_in_the_ticket_folder_lands_in_the_deliverables_folder(short_tmp, fake_home, env_clean, monkeypatch):
    """PRD-245 S0.7: DRG-DEV's note under ~/.automatos/cli-host/sessions/121 was
    invisible to Deliverables. Now the ticket names the folder, and what the
    session writes in its own folder is copied there and reported."""
    workdir = short_tmp / "ws" / "repo"
    workdir.mkdir(parents=True)
    monkeypatch.setenv("FAKE_CLAUDE_SESSION_NOTE", "1")
    s, out = _run(short_tmp, _ticket(workdir))
    assert out.status == "success", out
    sdir = short_tmp / "state" / "sessions" / "42"
    dest = short_tmp / "ws" / "sessions" / "42"
    assert f"Deliverables: save any file you produce under {dest}/" in (sdir / "ticket.md").read_text()
    assert (sdir / "note.md").exists()                                          # where the session put it
    assert (dest / "note.md").read_text() == (sdir / "note.md").read_text()      # …and the copy beside the ticket
    assert str(dest / "note.md") in out.files_touched and str(sdir / "note.md") in out.files_touched
    assert str((workdir / "hello.txt").resolve()) in out.files_touched
    assert sorted(p.name for p in dest.iterdir()) == ["note.md"]                 # the host's ticket.md never travels
    assert any(p.endswith("/42/ticket.md") for p in out.files_touched)           # …though the session did touch it


def test_without_a_default_root_nothing_is_copied(short_tmp, fake_home, env_clean, monkeypatch):
    workdir = short_tmp / "ws" / "repo"
    workdir.mkdir(parents=True)
    monkeypatch.setenv("FAKE_CLAUDE_SESSION_NOTE", "1")
    s, out = _run(short_tmp, _ticket(workdir), default_root=None)
    assert out.status == "success", out
    sdir = short_tmp / "state" / "sessions" / "42"
    assert (sdir / "note.md").exists() and not (short_tmp / "ws" / "sessions").exists()
    assert [p for p in out.files_touched if p.endswith("note.md")] == [str(sdir / "note.md")]
    assert "Deliverables:" not in (sdir / "ticket.md").read_text()


def test_a_claude_plan_turn_without_exitplanmode_still_hands_its_plan_over(short_tmp, fake_home, env_clean):
    """PRD-253 Wave P: a Plan turn's plan is the ExitPlanMode text when one was
    presented, otherwise its final message — on Claude Code as on every CLI. A turn
    that ended without the tool finished its ticket with no plan approved."""
    from automatos_cli_host.permission_modes import PLAN_EVENT

    workdir = short_tmp / "ws" / "repo"
    workdir.mkdir(parents=True)
    s, out = _run(short_tmp, _ticket(workdir, permission_mode="plan"))
    assert out.status == "success", out
    assert not (workdir / "hello.txt").exists()                      # Plan refused the edit
    assert s.plan == {"text": out.result_text, "approved_in_turn": False}
    events = []
    while not s.events.empty():
        events.append(s.events.get_nowait())
    assert [e["text"] for e in events if e.get("event") == PLAN_EVENT] == [out.result_text]
    assert any(f.endswith("plan.md") for f in out.files_touched)


def test_a_whole_turn_runs_over_the_keyed_hook_channel(short_tmp, fake_home, env_clean):
    """#818: Windows' hook channel (a named pipe both ends authenticate; here the same
    server over a Unix socket) carries a whole turn: the gate, the contract, Stop."""
    from automatos_cli_host.hook_pipe import PipeHookServer

    workdir = short_tmp / "ws" / "repo"
    workdir.mkdir(parents=True)
    ticket = _ticket(workdir)
    cfg = _cfg(short_tmp)
    hooks = PipeHookServer(address=str(short_tmp / "k.sock"), family="AF_UNIX")
    hooks.start()
    s = Session(ticket, cfg, [str(short_tmp / "ws")], cfg.socket_path, default_root=str(short_tmp / "ws"))
    s.hook_env = hooks.session_env()
    hooks.register("42", s.handle_hook)
    try:
        out = s.run()
    finally:
        hooks.unregister("42")
        hooks.stop()

    assert out.status == "success", out
    assert "Push was denied by policy" in out.result_text and "Contract seen" in out.result_text
    assert (workdir / "hello.txt").read_text() == "hi\n"
    assert not cfg.socket_path.exists()          # nothing went over the Unix hook socket
