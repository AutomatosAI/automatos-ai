"""PRD-283 Wave 0 — cross-CLI seam fixes exposed by Antigravity CLI (S0.1–S0.4)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

from automatos_cli_host import adapters as adapters_pkg
from automatos_cli_host import presets, turn_end
from automatos_cli_host.adapters.base import PresetAdapter, ToolClass, ToolIntent
from automatos_cli_host.config import HostConfig
from automatos_cli_host.hook_server import HookServer
from automatos_cli_host.policy import PolicyContext, decide
from automatos_cli_host.session import Session
from automatos_cli_host.session_files import (
    PLUGINS_DIRNAME, host_config_dir, shred_session_credentials, sweep_stale_credentials,
)

ROOT = Path(__file__).resolve().parents[1]


def _run_shim(payload: dict, env_extra: dict, args: tuple = ()) -> str:
    env = {**os.environ, "PYTHONPATH": str(ROOT), **env_extra}
    proc = subprocess.run([sys.executable, "-m", "automatos_cli_host.hook_shim", *args],
                          input=json.dumps(payload), capture_output=True, text=True, timeout=20, env=env)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


# ── S0.1: hook_shim camelCase, offline deny, and explicit {} ─────────────────

def test_shim_antigravity_camel_case_offline_deny_and_explicit_empty(short_tmp):
    gone = {"AUTOMATOS_HOST_SOCK": str(short_tmp / "missing.sock"), "AUTOMATOS_TASK_ID": "1",
            "AUTOMATOS_CLI": "antigravity"}
    denied = json.loads(_run_shim({"hookEventName": "PreToolUse", "toolCall": {"name": "run_command"}}, gone))
    assert denied["decision"] == "deny" and "unreachable" in denied["reason"]
    assert _run_shim({"hookEventName": "PostToolUse"}, gone) == "{}"
    assert _run_shim({"hookEventName": "Stop"}, gone) == "{}"

    # Non-antigravity CLIs stay unchanged (empty stdout for {}).
    for other in ("claude", "codex", "copilot"):
        other_env = {**gone, "AUTOMATOS_CLI": other}
        assert _run_shim({"hook_event_name": "PostToolUse"}, other_env) == ""

    # Connected host returning {} -> "{}" for antigravity, "" for claude.
    server = HookServer(short_tmp / "h.sock")
    server.start()
    seen = []
    server.register("42", lambda p: (seen.append(p), {})[1])
    try:
        base = {"AUTOMATOS_HOST_SOCK": str(short_tmp / "h.sock"), "AUTOMATOS_TASK_ID": "42"}
        assert _run_shim({"hookEventName": "PostToolUse"}, {**base, "AUTOMATOS_CLI": "antigravity"}) == "{}"
        assert seen[-1]["hook_event_name"] == "PostToolUse"
        assert _run_shim({"hook_event_name": "PostToolUse"}, {**base, "AUTOMATOS_CLI": "claude"}) == ""
    finally:
        server.stop()


# ── S0.2: resumed session without SessionStart + persists_injected_context ───

def test_resumed_session_proves_gate_on_user_prompt_submit_and_snapshots_usage(short_tmp, monkeypatch):
    persisting = presets.CliPreset(
        id="persistcli", label="Persist CLI", binary="persistcli",
        tier=presets.TIER_HOOKS, turn_end=presets.TURN_END_PROCESS_EXIT,
        initial_prompt=presets.PROMPT_FLAG, initial_prompt_flag="-p",
        persists_injected_context=True,
        hook_events=presets.BUS_EVENTS,
        auth_probe=presets.AuthProbe(kind="none", code="unused", refusal="unused"),
    )

    class _Adapter(PresetAdapter):
        def logged_in(self):
            return None

        def read_usage(self, transcript: Path):
            return json.loads(transcript.read_text(encoding="utf-8"))

    monkeypatch.setitem(presets.REGISTRY, persisting.id, persisting)
    monkeypatch.setitem(adapters_pkg._ADAPTERS, persisting.id, _Adapter)

    transcript = short_tmp / "transcript.jsonl"
    transcript.write_text(json.dumps({"input_tokens": 100, "output_tokens": 20,
                                      "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0,
                                      "assistant_messages": 1, "model": "m1",
                                      "per_model": {"m1": {"input_tokens": 100, "output_tokens": 20,
                                                           "cache_read_input_tokens": 0,
                                                           "cache_creation_input_tokens": 0}},
                                      "total_tokens": 120}), encoding="utf-8")
    cfg = HostConfig(state_dir=short_tmp / "state", use_worktrees=False)
    ticket = {"task_id": 77, "attempt": 2, "session_id": str(uuid.uuid4()), "resume_session_id": "prev-1",
              "agent_id": 1, "agent_name": "Nova", "title": "Follow-up", "prompt": "continue",
              "provider": "persistcli", "system_prompt": "UNIQUE_SOUL_MARKER", "allowed_tools": []}
    s = Session(ticket, cfg, [str(short_tmp)], cfg.socket_path, default_root=str(short_tmp))

    ans = s.handle_hook({"hook_event_name": "UserPromptSubmit", "session_id": "prev-1",
                         "transcript_path": str(transcript), "cwd": str(short_tmp)})
    assert s.session_started.is_set()
    assert s.reported_session_id == "prev-1"
    assert s._usage_before is not None and s._usage_before["input_tokens"] == 100
    injected = ans["hookSpecificOutput"]["additionalContext"]
    assert "continue" in injected and "UNIQUE_SOUL_MARKER" not in injected

    # Non-resumed session still requires SessionStart (UserPromptSubmit does NOT set session_started).
    fresh_ticket = {**ticket, "resume_session_id": None}
    s_fresh = Session(fresh_ticket, cfg, [str(short_tmp)], cfg.socket_path, default_root=str(short_tmp))
    ans_fresh = s_fresh.handle_hook({"hook_event_name": "UserPromptSubmit", "session_id": "new-1",
                                     "transcript_path": str(transcript), "cwd": str(short_tmp)})
    assert not s_fresh.session_started.is_set()
    assert "UNIQUE_SOUL_MARKER" in ans_fresh["hookSpecificOutput"]["additionalContext"]


def test_claude_and_codex_resume_turn_context_regression(short_tmp):
    cfg = HostConfig(state_dir=short_tmp / "state", use_worktrees=False)
    base = {"task_id": 78, "attempt": 2, "session_id": str(uuid.uuid4()), "resume_session_id": "prev-2",
            "agent_id": 1, "agent_name": "Nova", "title": "Follow-up", "prompt": "next step",
            "system_prompt": "SOUL_REG_CHECK", "allowed_tools": []}
    s_claude = Session({**base, "provider": "claude"}, cfg, [str(short_tmp)], cfg.socket_path, str(short_tmp))
    assert "SOUL_REG_CHECK" not in s_claude._turn_context()
    s_codex = Session({**base, "provider": "codex"}, cfg, [str(short_tmp)], cfg.socket_path, str(short_tmp))
    assert "SOUL_REG_CHECK" in s_codex._turn_context()


# ── S0.3: cleanup_paths, startup sweep, and off_limits shell/file denial ─────

def test_shred_and_startup_sweep_remove_sibling_plugin_dirs_and_off_limits_blocks_reads(short_tmp):
    state_dir = short_tmp / "state"
    session_dir = state_dir / "sessions" / "99"
    plugin_dir = state_dir / PLUGINS_DIRNAME / "99"
    mcp_file = plugin_dir / ".agents" / "plugins" / "automatos" / "mcp_config.json"
    settings_file = plugin_dir / "settings.json"
    session_dir.mkdir(parents=True)
    mcp_file.parent.mkdir(parents=True)
    mcp_file.write_text('{"token":"x"}', encoding="utf-8")
    settings_file.write_text("{}", encoding="utf-8")
    config_dir = host_config_dir(session_dir)      # Claude's and Copilot's launch config (out of the session's reach)
    config_dir.mkdir(parents=True)
    (config_dir / "mcp.json").write_text("{}", encoding="utf-8")

    # Verify policy.py denies BOTH file tools AND run_command targeting plugin_dir (inside off_limits, outside extra_dirs).
    cwd = short_tmp / "repo"
    cwd.mkdir()
    ctx = PolicyContext(cwd=cwd, extra_dirs=(session_dir,), off_limits=(state_dir,))
    assert not decide(ToolIntent("read_file", ToolClass.FILE_READ, paths=(str(mcp_file),)), ctx).allow
    assert not decide(ToolIntent("write_file", ToolClass.FILE_WRITE, paths=(str(settings_file),)), ctx).allow
    for cmd in (f"cat {mcp_file}", f"grep -r token {plugin_dir}", f"tar cf - {plugin_dir}", f"find {plugin_dir} -type f"):
        verdict = decide(ToolIntent("run_command", ToolClass.SHELL, command=cmd), ctx)
        assert verdict.behavior == "deny", f"expected deny for {cmd!r}, got {verdict}"

    # Shredding removes both the host-only config folder's mcp.json and sibling plugin_dir.
    shred_session_credentials(session_dir, (plugin_dir,), "99")
    assert not (config_dir / "mcp.json").exists()
    assert not plugin_dir.exists()

    # Startup sweep removes leftover plugin dirs and stale session mcp.json from a crash.
    stale_plugin = state_dir / PLUGINS_DIRNAME / "stale-1"
    stale_plugin.mkdir(parents=True)
    (stale_plugin / "settings.json").write_text("{}", encoding="utf-8")
    (config_dir / "mcp.json").write_text("{}", encoding="utf-8")
    (config_dir / "settings.json").write_text("{}", encoding="utf-8")
    (session_dir / "mcp.json").write_text("{}", encoding="utf-8")      # left by a host from before the config folder
    sweep_stale_credentials(state_dir)
    assert not stale_plugin.exists()
    assert not (config_dir / "mcp.json").exists() and not (session_dir / "mcp.json").exists()
    assert (config_dir / "settings.json").exists()                     # only credentials go; the folder is not a session


# ── S0.4: turn_end Antigravity sign-in, usage errors, and partial-hook check ─

def test_turn_end_antigravity_sign_in_usage_and_partial_hook_detection():
    assert turn_end.sign_in_failure("antigravity", "Error: authentication required — run agy") is not None
    assert turn_end.usage_error('Error: -p took "--model" as its prompt') is not None
    assert turn_end.usage_error("flag provided but not defined: -nope") == "flag provided but not defined: -nope"

    auto_deny = ('jetski: no output produced — a tool required the "command" permission '
                 'that headless mode cannot prompt for, so it was auto-denied.')
    p = presets.CliPreset(id="p", label="P", binary="p", tier=presets.TIER_HOOKS,
                          turn_end=presets.TURN_END_PROCESS_EXIT)
    assert turn_end.partial_hook_failure(p, pre_tool_use_seen=False, tail=auto_deny)
    assert not turn_end.partial_hook_failure(p, pre_tool_use_seen=True, tail=auto_deny)
    assert not turn_end.partial_hook_failure(p, pre_tool_use_seen=False, tail="plain answer with no tools")
    status, error = turn_end.describe(turn_end.UNGATED_EXIT, cli="agy", returncode=0, tail=auto_deny,
                                      startup_window=30, session_timeout=60, stopped_by_host=None)
    assert status == "error" and "PreToolUse" in (error or "")

    # ANSI escapes inside the auto-deny notice still match, stop_hook CLIs never false-positive,
    # and partial_hook=True preserves diagnosis even when >1500 chars follow the notice.
    ansi_deny = f"\x1b[31m{auto_deny}\x1b[0m"
    assert turn_end.partial_hook_failure(p, pre_tool_use_seen=False, tail=ansi_deny)
    stop_preset = presets.CliPreset(id="s", label="S", binary="s", tier=presets.TIER_HOOKS,
                                    turn_end=presets.TURN_END_STOP_HOOK)
    assert not turn_end.partial_hook_failure(stop_preset, pre_tool_use_seen=False, tail=auto_deny)
    status2, err2 = turn_end.describe(turn_end.UNGATED_EXIT, cli="agy", returncode=0, tail="x" * 1500,
                                      startup_window=30, session_timeout=60, stopped_by_host=None,
                                      partial_hook=True)
    assert status2 == "error" and "PreToolUse" in (err2 or "")
    # Error: flag provided but not defined: also matches, and preset_id resolves auth_probe.refusal.
    assert turn_end.usage_error("Error: flag provided but not defined: -nope") == "flag provided but not defined: -nope"
    msg = turn_end.sign_in_failure("custom-bin", "Error: authentication required", preset_id="claude")
    assert msg is not None and presets.CLAUDE.auth_probe.refusal in msg


def test_hook_shim_unix_eof_fails_closed_for_gated_and_writes_empty_json_for_antigravity(short_tmp, monkeypatch):
    import socket as sock_mod
    import threading
    from automatos_cli_host import hook_shim

    sock_path = short_tmp / "eof.sock"
    srv = sock_mod.socket(sock_mod.AF_UNIX, sock_mod.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(4)

    def _accept_and_close(count: int):
        for _ in range(count):
            try:
                conn, _ = srv.accept()
                conn.recv(4096)
                conn.close()
            except OSError:
                break

    t = threading.Thread(target=_accept_and_close, args=(3,), daemon=True)
    t.start()
    try:
        base_env = {"AUTOMATOS_HOST_SOCK": str(sock_path), "AUTOMATOS_HOST_PID": str(os.getpid()),
                    "AUTOMATOS_TASK_ID": "88"}
        # Claude PreToolUse on clean EOF -> fail-closed deny (never empty stdout).
        p1 = _run_shim({"hook_event_name": "PreToolUse", "tool_name": "Bash"}, {**base_env, "AUTOMATOS_CLI": "claude"})
        assert json.loads(p1)["hookSpecificOutput"]["permissionDecision"] == "deny"
        # Antigravity PostToolUse on clean EOF -> explicit "{}".
        p2 = _run_shim({"hookEventName": "PostToolUse"}, {**base_env, "AUTOMATOS_CLI": "antigravity"})
        assert p2 == "{}"
        # Claude PostToolUse on clean EOF -> empty stdout.
        p3 = _run_shim({"hook_event_name": "PostToolUse"}, {**base_env, "AUTOMATOS_CLI": "claude"})
        assert p3 == ""
    finally:
        srv.close()
        t.join(timeout=2)

    # _give_up emits "{}" for Antigravity non-gated events (checked via monkeypatched os._exit).
    captured = []
    monkeypatch.setenv("AUTOMATOS_CLI", "antigravity")
    monkeypatch.setattr(hook_shim.sys.stdout, "write", lambda s: captured.append(s) or len(s))
    monkeypatch.setattr(hook_shim.sys.stdout, "flush", lambda: None)
    monkeypatch.setattr(hook_shim.os, "_exit", lambda code: (_ for _ in ()).throw(SystemExit(code)))
    try:
        hook_shim._give_up("PostToolUse")
    except SystemExit as exc:
        assert exc.code == 0
    assert "".join(captured) == "{}"


def test_sweep_handles_permission_errors_and_does_not_follow_symlinks(short_tmp):
    state_dir = short_tmp / "state_perm"
    outside = short_tmp / "outside_dir"
    outside.mkdir(parents=True)
    outside_secret = outside / "mcp.json"
    outside_secret.write_text('{"keep":true}', encoding="utf-8")

    sessions_root = state_dir / "sessions"
    sessions_root.mkdir(parents=True)
    (sessions_root / "link-session").symlink_to(outside)

    # Read-only plugin dir still swept after chmod retry; unreadable root logs warning and continues.
    ro_plugin = state_dir / PLUGINS_DIRNAME / "ro-1"
    ro_plugin.mkdir(parents=True)
    ro_file = ro_plugin / "mcp_config.json"
    ro_file.write_text('{"tok":"x"}', encoding="utf-8")
    os.chmod(ro_file, 0o400)

    sweep_stale_credentials(state_dir)
    assert outside_secret.exists()          # symlink target outside state_dir untouched
    assert not ro_plugin.exists()           # read-only plugin file removed via onerror chmod retry

    # Unreadable plugins root does not abort startup sweep of sessions/.
    bad_plugins = state_dir / PLUGINS_DIRNAME
    bad_plugins.mkdir(exist_ok=True)
    real_session = sessions_root / "real-1"
    real_session.mkdir()
    (real_session / "mcp.json").write_text("{}", encoding="utf-8")
    os.chmod(bad_plugins, 0o000)
    try:
        sweep_stale_credentials(state_dir)
    finally:
        os.chmod(bad_plugins, 0o700)
    assert not (real_session / "mcp.json").exists()


def test_pre_tool_use_denial_falls_back_to_tool_intent_subject(short_tmp):
    cfg = HostConfig(state_dir=short_tmp / "state", use_worktrees=False)
    cwd = short_tmp / "repo"
    cwd.mkdir()
    s = Session({"task_id": 66, "attempt": 1, "session_id": "s66", "cwd": str(cwd), "provider": "claude"},
                cfg, [str(short_tmp)], cfg.socket_path, str(short_tmp))
    s._policy = PolicyContext(cwd=cwd, extra_dirs=(), off_limits=())
    s.adapter.tool_intent = lambda tool, ti: ToolIntent(tool, ToolClass.SHELL, command=str(ti.get("CommandLine") or ""))
    s._pre_tool_use({"tool_name": "run_command", "tool_input": {"CommandLine": "git push origin main"}})
    assert s.denials and s.denials[-1]["input"]["command"] == "git push origin main"
