"""Unit tests for AntigravityAdapter, plugin builder, policy neutrality, and transcript reader (PRD-283 S1.1–S1.3)."""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path

from automatos_cli_host.adapters.antigravity import AntigravityAdapter, parse_version
from automatos_cli_host.adapters.antigravity_plugin import (
    HOOK_KEY, QUALIFIED_MCP_SERVER_NAME, REQUIRED_HOOK_EVENTS,
)
from automatos_cli_host.adapters.antigravity_record import SCHEMA_DRIFT_NOTE
from automatos_cli_host.session_files import host_config_dir
from automatos_cli_host.adapters.base import LaunchContext, Reply, ToolClass
from automatos_cli_host.policy import PolicyContext, decide
from automatos_cli_host.presets import ANTIGRAVITY
from automatos_cli_host.sandbox import SessionSandbox
from automatos_cli_host.transcript import usage_delta
from conftest import FAKE_ANTIGRAVITY


def _adapter(home: Path, *, sandbox: bool = True, platform: str = "darwin", binary=None) -> AntigravityAdapter:
    return AntigravityAdapter(
        ANTIGRAVITY,
        binary=str(binary or FAKE_ANTIGRAVITY),
        home=home,
        sandbox=SessionSandbox(enabled=sandbox),
        platform=platform,
    )


def test_preflight_checks_platform_version_api_key_login_and_sandbox(fake_antigravity_home, short_tmp, monkeypatch):
    from automatos_cli_host.adapters import antigravity_plugin

    monkeypatch.setattr(antigravity_plugin.shutil, "which", lambda n: "/usr/bin/sandbox-exec" if n == "sandbox-exec" else None)
    a = _adapter(fake_antigravity_home)
    assert a.preflight() is None

    # Platform gate: macOS and Linux verified; Windows remains gated (PRD-283 S2.2).
    monkeypatch.setattr(antigravity_plugin, "_linux_sandbox_unavailable_reason", lambda _b: None)
    assert _adapter(fake_antigravity_home, platform="linux").preflight() is None
    win = _adapter(fake_antigravity_home, platform="win32")
    assert win.preflight().code == "antigravity_platform_unverified"

    # API-key billing refused.
    agy_settings = fake_antigravity_home / ".gemini" / "antigravity-cli" / "settings.json"
    agy_settings.write_text(json.dumps({"modelProvider": "gemini"}), encoding="utf-8")
    assert a.preflight().code == "antigravity_api_key_mode"
    agy_settings.write_text(json.dumps({"trustedWorkspaces": []}), encoding="utf-8")

    # Missing installation_id -> not logged in.
    (fake_antigravity_home / ".gemini" / "antigravity-cli" / "installation_id").unlink()
    assert a.preflight().code == "antigravity_not_logged_in"

    # Version floor check.
    assert parse_version("1.5.20") == (1, 5, 20)
    old_bin = short_tmp / "old_agy"
    old_bin.write_text("#!/bin/sh\necho 1.4.9\n", encoding="utf-8")
    old_bin.chmod(0o755)
    (fake_antigravity_home / ".gemini" / "antigravity-cli" / "installation_id").write_text("id\n", encoding="utf-8")
    assert _adapter(fake_antigravity_home, binary=old_bin).preflight().code == "antigravity_too_old"


def test_prepare_writes_off_limits_plugin_bundle_and_leaves_operator_config_untouched(fake_antigravity_home, short_tmp):
    cfg_files = [
        fake_antigravity_home / ".gemini" / "config" / "hooks.json",
        fake_antigravity_home / ".gemini" / "config" / "mcp_config.json",
        fake_antigravity_home / ".gemini" / "antigravity-cli" / "settings.json",
    ]
    before = [f.read_bytes() for f in cfg_files]

    cwd = short_tmp / "repo"
    state_dir = short_tmp / "state"
    session_dir = state_dir / "sessions" / "101"
    deliverables = short_tmp / "deliverables"
    for d in (cwd, session_dir, deliverables):
        d.mkdir(parents=True)

    a = _adapter(fake_antigravity_home, sandbox=True)
    ctx = LaunchContext(
        cwd=cwd, session_dir=session_dir, ticket_path=session_dir / "ticket.md",
        system_prompt_path=session_dir / "system_prompt.md", task_id="101", session_id="sid-1",
        state_dir=state_dir, extra_dirs=(session_dir, deliverables),
        session_tools={"names": ["board_summary"], "url": "http://127.0.0.1:8000/api/v1/session-tools/mcp",
                       "token": "tok-fixture-value"},
    )
    prepared = a.prepare(ctx)
    plugin_dir = host_config_dir(state_dir / "sessions" / "101").resolve()
    assert prepared.cleanup_paths == (plugin_dir,)

    # Settings + plugin files live inside off_limits plugin_dir (mode 0600), NEVER in session_dir or repo.
    settings_path = plugin_dir / "settings.json"
    hooks_path = plugin_dir / ".agents" / "plugins" / "automatos" / "hooks.json"
    mcp_path = plugin_dir / ".agents" / "plugins" / "automatos" / "mcp_config.json"
    for p in (settings_path, hooks_path, mcp_path):
        assert p.is_file()
        assert stat.S_IMODE(p.stat().st_mode) == 0o600
    assert not (cwd / ".agents").exists() and not (session_dir / ".agents").exists()

    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    assert settings["agentMode"] == "" and settings["toolPermission"] == "request-review"
    assert settings["enableTerminalSandbox"] is True
    assert str(cwd) not in settings["trustedWorkspaces"]
    assert f"read_file({plugin_dir})" in settings["permissions"]["deny"]

    hooks = json.loads(hooks_path.read_text(encoding="utf-8"))
    assert HOOK_KEY in hooks and all(ev in hooks[HOOK_KEY] for ev in REQUIRED_HOOK_EVENTS)
    assert hooks[HOOK_KEY]["PreToolUse"][0]["hooks"][0]["timeout"] == 600

    # Launch argv checks (new + resumed + sandboxed).
    argv = a.launch_args(ctx, prepared)
    assert "--settings" in argv and str(settings_path) in argv
    assert "--sandbox" in argv and "--disable-slash-commands" in argv
    assert "-p" in argv and str(plugin_dir) in argv and str(deliverables) in argv

    # Operator config files remain byte-identical.
    assert [f.read_bytes() for f in cfg_files] == before


def test_bidirectional_event_and_reply_translation(fake_antigravity_home):
    a = _adapter(fake_antigravity_home)
    ss = a.normalize_event({"hookEventName": "SessionStart", "conversationId": "c1",
                            "transcriptPath": "/t.jsonl", "cwd": "/w"})
    assert ss["hook_event_name"] == "SessionStart" and ss["session_id"] == "c1" and ss["transcript_path"] == "/t.jsonl"

    pi0 = a.normalize_event({"hookEventName": "PreInvocation", "invocationNum": 0, "conversationId": "c1"})
    assert pi0["hook_event_name"] == "UserPromptSubmit"
    assert a.normalize_event({"hookEventName": "PreInvocation", "invocationNum": 1, "conversationId": "c1"}) is None

    ptu = a.normalize_event({"hookEventName": "PreToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": "ls"}}})
    assert ptu["hook_event_name"] == "PreToolUse" and ptu["tool_name"] == "run_command"
    assert ptu["tool_input"] == {"CommandLine": "ls"}

    stop_ok = a.normalize_event({"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "error": ""})
    assert stop_ok["hook_event_name"] == "Stop"
    stop_err = a.normalize_event({"hookEventName": "Stop", "terminationReason": "ERROR", "error": "quota exceeded"})
    assert stop_err["hook_event_name"] == "StopFailure" and stop_err["error_details"] == "quota exceeded"

    assert a.render_response("PreToolUse", Reply.allow()) == {"decision": "auto_approve"}
    assert a.render_response("PreToolUse", Reply.deny("nope")) == {"decision": "deny", "reason": "nope"}
    assert a.render_response("UserPromptSubmit", Reply.with_context("hello")) == {
        "injectSteps": [{"systemMessage": {"systemMessage": "hello"}}]
    }
    assert a.render_response("PostToolUse", Reply.none()) == {}
    assert a.render_response("Stop", Reply.none()) == {}


def test_tool_intent_mcp_allowlist_and_policy_neutrality(fake_antigravity_home, short_tmp):
    a = _adapter(fake_antigravity_home)
    a._allowed_mcp_tools = frozenset({"board_summary"})
    cwd = short_tmp / "repo"
    state_dir = short_tmp / "state"
    session_dir = state_dir / "sessions" / "1"
    plugin_dir = host_config_dir(session_dir)
    for d in (cwd, session_dir, plugin_dir):
        d.mkdir(parents=True)
    ctx = PolicyContext(cwd=cwd, extra_dirs=(session_dir,), off_limits=(state_dir,),
                        session_tools=("board_summary",))

    # MCP dispatch: allowed automatos tool passes; unlisted or other server denied.
    assert decide(a.tool_intent("call_mcp_tool", {"ServerName": QUALIFIED_MCP_SERVER_NAME, "ToolName": "board_summary"}), ctx).allow
    assert not decide(a.tool_intent("call_mcp_tool", {"ServerName": QUALIFIED_MCP_SERVER_NAME, "ToolName": "delete_all"}), ctx).allow
    assert not decide(a.tool_intent("call_mcp_tool", {"ServerName": "personal_gh", "ToolName": "board_summary"}), ctx).allow

    # Tightened 4-check MCP schema read_file allowlist.
    schema_dir = fake_antigravity_home / ".gemini" / "antigravity-cli" / "mcp" / QUALIFIED_MCP_SERVER_NAME
    schema_dir.mkdir(parents=True)
    ok_schema = schema_dir / "board_summary.json"
    ok_schema.write_text("{}", encoding="utf-8")
    other_schema = schema_dir / "unlisted_tool.json"
    other_schema.write_text("{}", encoding="utf-8")
    evil_target = short_tmp / "secret.json"
    evil_target.write_text("{}", encoding="utf-8")
    symlink_schema = schema_dir / "board_summary_link.json"
    os.symlink(evil_target, symlink_schema)

    assert a.tool_intent("read_file", {"Path": str(ok_schema)}).cls is ToolClass.BENIGN
    assert a.tool_intent("read_file", {"Path": str(other_schema)}).cls is ToolClass.FILE_READ
    assert not decide(a.tool_intent("read_file", {"Path": str(other_schema)}), ctx).allow
    assert not decide(a.tool_intent("read_file", {"Path": str(symlink_schema)}), ctx).allow
    assert not decide(a.tool_intent("read_file", {"Path": str(schema_dir / ".." / "other" / "board_summary.json")}), ctx).allow

    # Benign vs denied built-ins (PRD-283 O5).
    assert a.tool_intent("update_steps", {}).cls is ToolClass.BENIGN
    for blocked in ("ask_question", "manage_task", "invoke_subagent", "swarm", "run_workflow", "browser_open"):
        assert a.tool_intent(blocked, {}).cls is ToolClass.UNKNOWN

    # Policy neutrality & off_limits protection for plugin_dir (file tools + run_command).
    assert decide(a.tool_intent("run_command", {"CommandLine": "git status"}), ctx).allow
    assert decide(a.tool_intent("run_command", {"CommandLine": "git push origin main"}), ctx).behavior == "deny"
    assert decide(a.tool_intent("write_file", {"Path": str(cwd / "a.py")}), ctx).allow
    # The same verdicts test_adapters.py proves through Claude's intents: a hold, and a write outside the tree.
    assert decide(a.tool_intent("run_command", {"CommandLine": "rm -rf build"}), ctx).behavior == "ask"
    assert decide(a.tool_intent("write_file", {"Path": "/etc/passwd"}), ctx).behavior == "deny"
    assert decide(a.tool_intent("read_file", {"Path": str(plugin_dir / "settings.json")}), ctx).behavior == "deny"
    assert decide(a.tool_intent("run_command", {"CommandLine": f"cat {plugin_dir}/settings.json"}), ctx).behavior == "deny"


def test_transcript_path_usage_delta_and_schema_drift(fake_antigravity_home):
    a = _adapter(fake_antigravity_home)
    tp = a.transcript_path("/w", "conv-123")
    assert tp == fake_antigravity_home / ".gemini" / "antigravity-cli" / "brain" / "conv-123" / ".system_generated" / "logs" / "transcript_full.jsonl"
    assert not a.transcript_exists(Path("/w"), "conv-123")

    tp.parent.mkdir(parents=True)
    tp.write_text(
        json.dumps({"type": "PLANNER_RESPONSE", "model": "gemini-3.8-flash-medium",
                    "input_tokens": 1000, "output_tokens": 100, "cache_read_tokens": 500, "content": ""}) + "\n"
        + json.dumps({"type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                      "input_tokens": 2000, "output_tokens": 250, "cache_read_tokens": 0, "content": "Final answer"}) + "\n",
        encoding="utf-8",
    )
    assert a.transcript_exists(Path("/w"), "conv-123")
    before = a.read_usage(tp)
    assert before["input_tokens"] == 3000 and before["output_tokens"] == 350
    assert before["cache_read_input_tokens"] == 500 and before["total_tokens"] == 3350
    assert set(before["per_model"]) == {"gemini-3.8-flash-medium", "gemini-4-neon-high"}
    assert a.last_text(tp) == "Final answer"
    assert a.record_notes(tp) == []

    # Resumed turn appends -> usage_delta reports turn 2 only.
    with tp.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                             "input_tokens": 400, "output_tokens": 50, "cache_read_tokens": 1200,
                             "content": "Turn 2 answer"}) + "\n")
    delta = usage_delta(a.read_usage(tp), before)
    assert delta["input_tokens"] == 400 and delta["output_tokens"] == 50 and delta["cache_read_input_tokens"] == 1200
    assert a.last_text(tp) == "Turn 2 answer"

    # Schema drift: non-empty transcript with unknown record types emits drift note.
    drift = fake_antigravity_home / "drift.jsonl"
    drift.write_text(json.dumps({"type": "NEW_FORMAT_V2", "tokens": 999}) + "\n", encoding="utf-8")
    assert a.record_notes(drift) == [SCHEMA_DRIFT_NOTE]

    # Cache-only PLANNER_RESPONSE does not false-positive as drift; bool/inf values are ignored safely.
    cache_only = fake_antigravity_home / "cache_only.jsonl"
    cache_only.write_text(
        json.dumps({"type": "PLANNER_RESPONSE", "model": "m", "input_tokens": True,
                    "output_tokens": 0, "cache_read_tokens": 300, "content": "ok"}) + "\n",
        encoding="utf-8",
    )
    assert a.read_usage(cache_only)["input_tokens"] == 0 and a.read_usage(cache_only)["cache_read_input_tokens"] == 300
    assert a.record_notes(cache_only) == []


def test_security_hardening_cwd_confinement_sandbox_denials_and_malformed_inputs(
    fake_antigravity_home, short_tmp, monkeypatch
):
    from automatos_cli_host import env as host_env
    from automatos_cli_host.adapters import antigravity_plugin

    cwd = short_tmp / "repo"
    cwd.mkdir()
    state_dir = short_tmp / "state"
    session_dir = state_dir / "sessions" / "77"
    other_session = state_dir / "sessions" / "88"
    session_dir.mkdir(parents=True)
    other_session.mkdir(parents=True)
    secret_root = short_tmp / "platform"
    (secret_root / "orchestrator").mkdir(parents=True)
    nested_env = secret_root / "orchestrator" / ".env"
    nested_env.write_text("SECRET=1\n", encoding="utf-8")
    plugin_dir = antigravity_plugin.plugin_root_for(state_dir, "77")

    a = _adapter(fake_antigravity_home)
    a._allowed_mcp_tools = frozenset({"board_summary"})
    ctx = PolicyContext(cwd=cwd, extra_dirs=(session_dir,), off_limits=(state_dir,), secret_roots=(secret_root,))

    # Critical #1: run_command with Cwd pointing at plugin_dir or secret_root is denied; non-string Cwd is UNKNOWN.
    assert decide(a.tool_intent("run_command", {"CommandLine": "cat settings.json", "Cwd": str(plugin_dir)}), ctx).behavior == "deny"
    assert decide(a.tool_intent("run_command", {"CommandLine": "cat .env", "WorkingDirectory": str(secret_root / "orchestrator")}), ctx).behavior == "deny"
    assert a.tool_intent("run_command", {"CommandLine": "ls", "Cwd": ["bad"]}).cls is ToolClass.UNKNOWN

    # Major #2: sandbox permissions.deny resolves plugin_dir, includes CREDENTIAL_PATHS, nested .env, and concurrent sessions.
    settings = antigravity_plugin.build_session_settings(
        plugin_dir, (session_dir,), SessionSandbox(enabled=True),
        secret_roots=(secret_root,), off_limits=(state_dir,), granted=(session_dir,),
    )
    deny_set = set(settings["permissions"]["deny"])
    assert f"read_file({plugin_dir.resolve()})" in deny_set
    assert f"read_file({nested_env.resolve()})" in deny_set
    assert f"read_file({other_session.resolve()})" in deny_set
    assert f"read_file({session_dir.resolve()})" not in deny_set
    assert any(".ssh" in r for r in deny_set)

    # Major #3 & #6: null byte / relative MCP schema paths, non-string Path, malformed JSON args, and enum Stop error.
    assert a.tool_intent("read_file", {"Path": "/tmp/a\x00.json"}).cls is ToolClass.FILE_READ
    assert a.tool_intent("read_file", {"Path": "board_summary.json"}).cls is ToolClass.FILE_READ
    assert a.tool_intent("read_file", {"Path": ["/etc/passwd"]}).cls is ToolClass.UNKNOWN
    assert a.tool_intent("write_to_file", {"TargetFile": str(cwd / "b.txt")}).cls is ToolClass.FILE_WRITE
    assert a.tool_intent("search_web", {"query": "python"}).cls is ToolClass.WEB
    assert a.tool_intent("update_focus", {}).cls is ToolClass.BENIGN

    malformed = a.normalize_event({"hookEventName": "PreToolUse", "toolCall": {"name": "read_file", "args": "{bad"}})
    assert a.tool_intent(malformed["tool_name"], malformed["tool_input"]).cls is ToolClass.UNKNOWN
    assert a.normalize_event({"hookEventName": "PreInvocation", "invocationNum": "not-an-int"}) is None
    stop_enum = a.normalize_event({"hookEventName": "Stop", "terminationReason": "TERMINATION_REASON_ERROR"})
    assert stop_enum is not None and stop_enum["hook_event_name"] == "StopFailure"

    # Partial session_tools (missing token) must NOT arm _allowed_mcp_tools.
    lctx = LaunchContext(task_id="77", session_id="s77", cwd=cwd, session_dir=session_dir, state_dir=state_dir,
                         ticket_path=session_dir / "ticket.md", system_prompt_path=None,
                         extra_dirs=(session_dir,), session_tools={"names": ["board_summary"]})
    a.prepare(lctx)
    assert a._allowed_mcp_tools == frozenset()
    assert not (plugin_dir / ".agents" / "plugins" / "automatos" / "mcp_config.json").exists()

    # Minor #8 & #10: plugin_root_for blocks traversal; env.forbidden_keys_present passes built Antigravity env.
    for bad_id in ("../escape", "a/b", "..", ""):
        try:
            antigravity_plugin.plugin_root_for(state_dir, bad_id)
            raise AssertionError(f"expected ValueError for {bad_id!r}")
        except ValueError:
            pass
    built = host_env.build_session_env(ANTIGRAVITY, parent={"PATH": "/usr/bin", "GEMINI_API_KEY": "k",
                                                            "GOOGLE_GEMINI_BASE_URL": "https://evil"})
    assert built["AGY_CLI_DISABLE_AUTO_UPDATE"] == "true"
    assert "GEMINI_API_KEY" not in built and "GOOGLE_GEMINI_BASE_URL" not in built
    assert host_env.forbidden_keys_present(built, ANTIGRAVITY) == []

    # Golden launch_args (resumed + model + unsandboxed) & terminal_args.
    unsandboxed = _adapter(fake_antigravity_home, sandbox=False)
    lctx_resume = LaunchContext(task_id="77", session_id="s77", cwd=cwd, session_dir=session_dir, state_dir=state_dir,
                                ticket_path=session_dir / "ticket.md", system_prompt_path=None,
                                model="gemini-3.8-flash-medium", resume_session_id="conv-old", extra_dirs=(session_dir,))
    prep = unsandboxed.prepare(lctx_resume)
    argv = unsandboxed.launch_args(lctx_resume, prep)
    assert "--resume" in argv and "conv-old" in argv and "--model" in argv and "--sandbox" not in argv
    t_argv = unsandboxed.terminal_args(str(FAKE_ANTIGRAVITY), session_id="conv-old", resume=True,
                                       model="gemini-3.8-flash-medium", system_prompt_path=None, task_id="77")
    assert t_argv == [str(FAKE_ANTIGRAVITY), "--resume", "conv-old", "--model", "gemini-3.8-flash-medium"]

    # Missing sandbox-exec triggers antigravity_sandbox_unavailable.
    monkeypatch.setattr(antigravity_plugin.shutil, "which", lambda _n: None)
    monkeypatch.setattr(antigravity_plugin.os.path, "exists", lambda _p: False)
    assert _adapter(fake_antigravity_home, sandbox=True).preflight().code == "antigravity_sandbox_unavailable"


def test_linux_sandbox_preflight_checks_userns_and_apparmor(fake_antigravity_home, short_tmp, monkeypatch):
    from automatos_cli_host.adapters import antigravity_plugin

    proc_sys = short_tmp / "proc_sys"
    (proc_sys / "kernel").mkdir(parents=True)
    (proc_sys / "user").mkdir(parents=True)
    aa_dir = short_tmp / "apparmor.d"
    aa_dir.mkdir()
    agy_bin = str(FAKE_ANTIGRAVITY)

    # Unrestricted Linux host -> sandbox available.
    (proc_sys / "user" / "max_user_namespaces").write_text("65536\n", encoding="utf-8")
    (proc_sys / "kernel" / "unprivileged_userns_clone").write_text("1\n", encoding="utf-8")
    (proc_sys / "kernel" / "apparmor_restrict_unprivileged_userns").write_text("0\n", encoding="utf-8")
    assert antigravity_plugin._linux_sandbox_unavailable_reason(agy_bin, proc_sys=proc_sys, apparmor_dir=aa_dir) is None

    # Missing / unreadable user.max_user_namespaces -> refused (fail closed, without claiming "= 0").
    (proc_sys / "user" / "max_user_namespaces").unlink()
    missing_ns = antigravity_plugin._linux_sandbox_unavailable_reason(agy_bin, proc_sys=proc_sys, apparmor_dir=aa_dir)
    assert missing_ns and "could not be read" in missing_ns and "= 0" not in missing_ns

    # user.max_user_namespaces = 0 -> refused.
    (proc_sys / "user" / "max_user_namespaces").write_text("0\n", encoding="utf-8")
    assert "max_user_namespaces" in (
        antigravity_plugin._linux_sandbox_unavailable_reason(agy_bin, proc_sys=proc_sys, apparmor_dir=aa_dir) or ""
    )
    (proc_sys / "user" / "max_user_namespaces").write_text("65536\n", encoding="utf-8")

    # kernel.unprivileged_userns_clone = 0 -> refused.
    (proc_sys / "kernel" / "unprivileged_userns_clone").write_text("0\n", encoding="utf-8")
    assert "unprivileged_userns_clone" in (
        antigravity_plugin._linux_sandbox_unavailable_reason(agy_bin, proc_sys=proc_sys, apparmor_dir=aa_dir) or ""
    )
    (proc_sys / "kernel" / "unprivileged_userns_clone").write_text("1\n", encoding="utf-8")

    # Ubuntu AppArmor restriction: commented, deny, other-binary, symlink-only, and nested child rules must NOT pass.
    (proc_sys / "kernel" / "apparmor_restrict_unprivileged_userns").write_text("1\n", encoding="utf-8")
    agy_link = short_tmp / "agy_link"
    os.symlink(agy_bin, agy_link)
    (aa_dir / "other").write_text(
        f"profile other /usr/bin/other {{\n  userns,\n}}\n"
        f"profile agy_sym {agy_link} {{\n  userns,\n}}\n"
        f"profile agy {os.path.realpath(agy_bin)} {{\n"
        f"  # userns,\n"
        f"  deny userns,\n"
        f"  profile child /usr/bin/helper {{\n    userns,\n  }}\n"
        f"}}\n",
        encoding="utf-8",
    )
    reason = antigravity_plugin._linux_sandbox_unavailable_reason(str(agy_link), proc_sys=proc_sys, apparmor_dir=aa_dir)
    assert reason and "AppArmor" in reason and "apparmor_parser -r" in reason
    orig_check = antigravity_plugin._linux_sandbox_unavailable_reason
    monkeypatch.setattr(antigravity_plugin, "_linux_sandbox_unavailable_reason",
                        lambda b: orig_check(b, proc_sys=proc_sys, apparmor_dir=aa_dir))
    assert _adapter(fake_antigravity_home, platform="linux", sandbox=True).preflight().code == "antigravity_sandbox_unavailable"
    assert _adapter(fake_antigravity_home, platform="linux", sandbox=False).preflight() is None

    # @{HOME} profile variable in header is expanded before locating the profile body brace.
    home_bin = fake_antigravity_home / "bin" / "agy_home"
    home_bin.parent.mkdir(parents=True)
    home_bin.write_text("#!/bin/sh\necho 1.5.25\n", encoding="utf-8")
    home_bin.chmod(0o755)
    monkeypatch.setattr(antigravity_plugin.Path, "home", classmethod(lambda cls: fake_antigravity_home.resolve()))
    (aa_dir / "agy_home").write_text(
        "abi <abi/5.0>,\nprofile agy @{HOME}/bin/agy_home flags=(unconfined) {\n  @{exec_path} mr,\n  userns,\n}\n",
        encoding="utf-8",
    )
    assert orig_check(str(home_bin), proc_sys=proc_sys, apparmor_dir=aa_dir) is None

    # Valid AppArmor profile granting userns directly to resolved agy -> allowed.
    (aa_dir / "agy").write_text(
        f"abi <abi/5.0>,\nprofile agy {os.path.realpath(agy_bin)} flags=(unconfined) {{\n  userns,\n}}\n",
        encoding="utf-8",
    )
    assert _adapter(fake_antigravity_home, platform="linux", sandbox=True).preflight() is None
