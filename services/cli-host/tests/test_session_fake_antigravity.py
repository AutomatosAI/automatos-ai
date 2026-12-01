"""End-to-end Session tests driving ``fake_antigravity.py`` (PRD-283 S1.4)."""
from __future__ import annotations

import sys
import threading
import time
import uuid

from automatos_cli_host.config import HostConfig
from automatos_cli_host.hook_server import HookServer
from automatos_cli_host.permission_modes import MODE_AUTO, MODE_EDITS, MODE_MANUAL, MODE_PLAN
from automatos_cli_host.presets import ANTIGRAVITY
from automatos_cli_host.sandbox import SessionSandbox
from automatos_cli_host.session import Session
from automatos_cli_host.session_files import host_config_dir
from automatos_cli_host.terminal_server import Grant, TerminalServer
from conftest import FAKE_ANTIGRAVITY


def _run_session(short_tmp, monkeypatch, *, scenario="happy", extra_ticket=None, on_ask=None, sandbox=False):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("FAKE_ANTIGRAVITY_SCENARIO", scenario)
    workdir = short_tmp / "ws" / "repo"
    workdir.mkdir(parents=True, exist_ok=True)
    cfg = HostConfig(
        state_dir=short_tmp / "state",
        cli_binaries={"antigravity": str(FAKE_ANTIGRAVITY)},
        use_worktrees=False,
        session_timeout_seconds=60,
        ask_timeout=10.0,
        session_sandbox=SessionSandbox(enabled=sandbox),
    )
    ticket = {
        "task_id": 501,
        "attempt": 1,
        "session_id": str(uuid.uuid4()),
        "agent_id": 9,
        "agent_name": "Antigravity Agent",
        "title": "Spike task",
        "prompt": "do the work",
        "system_prompt": "SOUL_MARKER: stay concise",
        "cwd": str(workdir),
        "provider": "antigravity",
        "model": "gemini-3.8-flash-medium",
        "allowed_tools": [],
        **(extra_ticket or {}),
    }
    hooks = HookServer(cfg.socket_path)
    hooks.start()
    allow = [str(short_tmp / "ws")]
    s = Session(ticket, cfg, allow, cfg.socket_path, default_root=allow[0])
    hooks.register(str(ticket["task_id"]), s.handle_hook)

    stop_watcher = threading.Event()
    if on_ask is not None:
        def _watch():
            while not stop_watcher.is_set():
                try:
                    ev = s.events.get(timeout=0.05)
                except Exception:
                    continue
                if ev.get("event") == "PermissionRequest" and ev.get("request_id"):
                    s.resolve_ask(ev["request_id"], on_ask(ev))
        threading.Thread(target=_watch, daemon=True).start()

    try:
        return s, s.run(), cfg, workdir
    finally:
        stop_watcher.set()
        hooks.unregister(str(ticket["task_id"]))
        hooks.stop()


def test_happy_turn_denies_git_push_records_usage_and_cleans_up_plugin_dir(
    short_tmp, fake_antigravity_home, monkeypatch, env_clean
):
    s, out, cfg, workdir = _run_session(short_tmp, monkeypatch, scenario="happy")
    assert out.status == "success" and out.exit_reason == "completed", out
    assert "Antigravity done (soul=True)." in out.result_text
    assert (workdir / "deliverable.txt").read_text(encoding="utf-8") == "done\n"
    assert any("git push" in str(d.get("input", {}).get("command", "")) for d in out.permission_denials)
    assert out.usage["input_tokens"] == 120 and out.usage["output_tokens"] == 35
    assert out.usage["cache_read_input_tokens"] == 40
    # The host-only config folder (settings.json, hooks.json, mcp_config.json) is removed after turn end.
    assert not host_config_dir(cfg.state_dir / "sessions" / "501").exists()
    # Runtime Canvas takeover detects the transcript and builds ``agy --resume <id>``.
    srv = TerminalServer([str(short_tmp / "ws")], str(short_tmp / "ws"),
                         cli_binaries={"antigravity": str(FAKE_ANTIGRAVITY)},
                         sessions_dir=cfg.sessions_dir, home=fake_antigravity_home)
    grant = Grant(token="t", cwd=str(workdir), expires_at=time.time() + 60, task_id="501",
                  launch={"kind": "antigravity", "session_id": out.session_id, "model": "gemini-3.8-flash-medium"})
    argv, meta = srv.command_for(grant, workdir)
    assert "--resume" in argv and out.session_id in argv and meta["resumed"] is True


def test_resumed_turn_skips_session_start_injects_ticket_only_and_reports_delta_usage(
    short_tmp, fake_antigravity_home, monkeypatch, env_clean
):
    _, turn1, _, _ = _run_session(short_tmp, monkeypatch, scenario="happy")
    assert turn1.status == "success" and turn1.session_id

    _, turn2, _, _ = _run_session(
        short_tmp, monkeypatch, scenario="happy",
        extra_ticket={"task_id": 502, "attempt": 2, "resume_session_id": turn1.session_id},
    )
    assert turn2.status == "success" and turn2.session_id == turn1.session_id
    # On resumed turn, soul was NOT re-injected (already persisted in trajectory).
    assert "soul=False" in turn2.result_text
    # Delta usage reports only turn 2's 120 input tokens, not cumulative 240.
    assert turn2.usage["input_tokens"] == 120 and turn2.usage["output_tokens"] == 35


def test_mcp_bridge_allows_automatos_tools_and_blocks_personal_servers(
    short_tmp, fake_antigravity_home, monkeypatch, env_clean
):
    _, out, cfg, _ = _run_session(
        short_tmp, monkeypatch, scenario="mcp",
        extra_ticket={"session_tools": ["board_summary"],
                      "session_tools_path": "/api/v1/session-tools/mcp",
                      "session_token": "tok-session-501"},
    )
    assert out.status == "success" and "schema_ok=True mcp_ok=True personal_blocked=True" in out.result_text
    assert not host_config_dir(cfg.state_dir / "sessions" / "501").exists()


def test_plan_mode_and_operator_hold_approval(short_tmp, fake_antigravity_home, monkeypatch, env_clean):
    s_plan, plan_out, _, _ = _run_session(short_tmp, monkeypatch, scenario="plan",
                                          extra_ticket={"permission_mode": MODE_PLAN})
    assert plan_out.status == "success" and "Plan:" in plan_out.result_text and s_plan.plan is not None

    # Turn 2 after plan approval runs in edit mode and resumes the same conversation.
    s_edit, edit_out, _, workdir = _run_session(
        short_tmp, monkeypatch, scenario="happy",
        extra_ticket={"task_id": 503, "attempt": 2, "permission_mode": MODE_EDITS,
                      "plan_approved": True, "resume_session_id": plan_out.session_id},
    )
    assert edit_out.status == "success" and s_edit.plan is None and (workdir / "deliverable.txt").exists()

    # Manual mode holds writes; Auto mode runs unlisted commands without asking.
    _, manual_ok, _, _ = _run_session(short_tmp, monkeypatch, scenario="manual-edit",
                                      extra_ticket={"permission_mode": MODE_MANUAL}, on_ask=lambda _ev: True)
    assert manual_ok.status == "success" and "manual_wrote=True" in manual_ok.result_text

    _, auto_ok, _, _ = _run_session(short_tmp, monkeypatch, scenario="hold-bash",
                                    extra_ticket={"permission_mode": MODE_AUTO})
    assert auto_ok.status == "success" and "hold_ran=True" in auto_ok.result_text

    _, approved, _, _ = _run_session(short_tmp, monkeypatch, scenario="hold-bash", on_ask=lambda _ev: True)
    assert approved.status == "success" and "hold_ran=True" in approved.result_text

    _, denied, _, _ = _run_session(short_tmp, monkeypatch, scenario="hold-bash", on_ask=lambda _ev: False)
    assert denied.status == "success" and "hold_ran=False" in denied.result_text


def test_missing_hooks_and_partial_hooks_fail_as_ungated_exit(
    short_tmp, fake_antigravity_home, monkeypatch, env_clean
):
    _, no_hooks, _, _ = _run_session(short_tmp, monkeypatch, scenario="no-hooks")
    assert no_hooks.status == "error" and no_hooks.exit_reason == "ungated_exit"
    assert no_hooks.result_text == ""

    _, partial, _, _ = _run_session(short_tmp, monkeypatch, scenario="partial-hooks")
    assert partial.status == "error" and partial.exit_reason == "ungated_exit"
    assert partial.result_text == "" and "PreToolUse" in (partial.error or "")

    _, api_err, _, _ = _run_session(short_tmp, monkeypatch, scenario="api-error")
    assert api_err.status == "error" and api_err.exit_reason == "api_error"
    assert "503" in (api_err.error or "")

    _, sign_in, _, _ = _run_session(short_tmp, monkeypatch, scenario="sign-in")
    assert sign_in.status == "error" and ANTIGRAVITY.auth_probe.refusal in (sign_in.error or "")


def test_a_turn_that_ends_on_its_model_quota_is_a_pause_not_a_failure(
    short_tmp, fake_antigravity_home, monkeypatch, env_clean
):
    """PRD-283 S2.1: agy's quota sentence on its Stop error pauses the host for Antigravity."""
    _, out, _, _ = _run_session(short_tmp, monkeypatch, scenario="quota")
    assert out.exit_reason == "api_error"
    assert out.status == "usage_limit" and out.error.startswith("paused: antigravity usage limit")
    assert out.resets_at and out.reset_stated is False          # agy states no reset: the host re-checks
