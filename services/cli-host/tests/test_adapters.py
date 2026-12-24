"""CLI adapter design — the seam itself: presets are honest data, the adapter
contract holds for every row, the policy is CLI-neutral, translation round-trips,
and a CLI this host cannot run is an honest result rather than another CLI."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from automatos_cli_host import policy, presets, session
from automatos_cli_host.adapters import NotServed, adapter_for, adapters, has_adapter
from automatos_cli_host.adapters.base import LaunchContext, Prepared, PresetAdapter, Reply, ToolClass
from automatos_cli_host.adapters.claude import ClaudeAdapter
from automatos_cli_host.presets import CLAUDE, CODEX, REGISTRY, UnknownCli, preset_for


# ── the table ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("preset", list(REGISTRY.values()), ids=list(REGISTRY))
def test_every_preset_is_internally_consistent(preset, tmp_path):
    """Table-driven: what a row promises never contradicts what its adapter would
    put on a command line, and the invariant fields are filled in."""
    assert preset.tier in presets.TIERS and preset.turn_end in presets.TURN_ENDS
    assert preset.hook_events <= presets.BUS_EVENTS
    assert preset.forbidden_args, f"{preset.id}: a CLI with no forbidden arguments has no stated invariant"
    assert preset.auth_probe is not None and preset.auth_probe.code and preset.auth_probe.refusal
    assert preset.strip_env, f"{preset.id}: name the credentials this CLI must never inherit"
    if preset.tier != presets.TIER_SEED:
        assert "PreToolUse" in preset.hook_events and "Stop" in preset.hook_events
        assert preset.hook_timeout("PreToolUse") is not None
    adapter = PresetAdapter(preset, str(tmp_path / preset.binary))
    ctx = LaunchContext(cwd=tmp_path, session_dir=tmp_path / "s", ticket_path=tmp_path / "t.md",
                        system_prompt_path=tmp_path / "sp.md", task_id="1", session_id="sid", model="m", worktree_name="wt")
    args = adapter.launch_args(ctx, Prepared())
    session.assert_args_honour_invariant(args, preset.forbidden_args)      # never intersects
    for required in preset.required_args:
        assert required in args, f"{preset.id}: {required} must always be on the command line"
    # How the CLI stops prompting: a stance (Claude's acceptEdits, Codex's approvals
    # off) — or, for a print-mode CLI (Copilot ``-p``), none at all: with no allow
    # flag it refuses what it would have asked, so the gate's allow is the only lift (D3).
    assert preset.ungated_stance or preset.turn_end == presets.TURN_END_PROCESS_EXIT
    assert all(tok in args for tok in preset.ungated_stance)


@pytest.mark.parametrize("preset", list(REGISTRY.values()), ids=list(REGISTRY))
def test_a_held_hook_outlasts_the_shims_wait(preset):
    """PRD-253 D4: the host may hold a call while the operator answers; the shim
    gives up at HOOK_WAIT_SECONDS and denies. The CLI's own timeout for a held
    event must sit above that — a CLI that kills the hook first decides the call
    itself, and Copilot's timed-out hook FAILS OPEN."""
    for event in preset.hold_events:
        assert float(preset.hook_timeout(event)) > presets.HOOK_WAIT_SECONDS, (preset.id, event)


def test_the_shim_waits_as_long_as_the_host_says():
    import inspect

    from automatos_cli_host import hook_shim
    assert f'"AUTOMATOS_HOOK_WAIT_SECONDS", "{presets.HOOK_WAIT_SECONDS}"' in inspect.getsource(hook_shim)


def test_the_host_answers_every_held_call_before_the_shim_gives_up():
    """PRD-253 D4, the other end: the host's hold ends below the shim's wait, so a
    held call is always answered by the host. ``--ask-timeout`` (an hour by default)
    is capped there; an answer that came after the shim gave up would be recorded
    for a call the CLI had already been told was denied."""
    import inspect

    assert presets.MAX_HOLD_SECONDS < presets.HOOK_WAIT_SECONDS
    assert presets.hold_seconds(3600.0) == presets.MAX_HOLD_SECONDS
    assert presets.hold_seconds(2.0) == 2.0 and presets.hold_seconds(None) == presets.UNSET_HOLD_SECONDS
    assert "hold_seconds(" in inspect.getsource(session.Session._ask_operator)


def test_the_registry_resolves_ids_and_defaults_to_claude():
    assert preset_for(None) is CLAUDE and preset_for("") is CLAUDE and preset_for(" Codex ") is CODEX
    with pytest.raises(UnknownCli):
        preset_for("grok")
    with pytest.raises(ValueError):   # a seed-tier CLI cannot end a turn on a hook it does not have
        presets.CliPreset(id="x", label="X", binary="x", tier=presets.TIER_SEED, turn_end=presets.TURN_END_STOP_HOOK)


def test_a_known_but_unserved_cli_is_honest_not_a_fallback(monkeypatch):
    """A CLI in the registry without an adapter (the picker and the claim filter
    know it) is never run as another CLI."""
    import automatos_cli_host.adapters as reg
    assert has_adapter("claude") and has_adapter("codex") and has_adapter("copilot") and has_adapter("antigravity")
    monkeypatch.delitem(reg._ADAPTERS, "codex")
    with pytest.raises(NotServed):
        adapter_for("codex")
    with pytest.raises(UnknownCli):
        adapter_for("grok")
    assert list(adapters()) == ["claude", "copilot", "antigravity"]


def test_a_ticket_for_an_unserved_cli_errors_before_any_process(tmp_path):
    cfg = SimpleNamespace(cli_binaries={}, sessions_dir=tmp_path, socket_path=tmp_path / "s.sock",
                          session_timeout_seconds=60, startup_timeout_seconds=5, use_worktrees=False, ask_timeout=1.0)
    (tmp_path / "ws").mkdir()
    s = session.Session({"task_id": 5, "attempt": 1, "session_id": "sid", "provider": "grok", "cwd": str(tmp_path / "ws")},
                        cfg, [str(tmp_path)], tmp_path / "s.sock", default_root=str(tmp_path))
    out = s.run()
    assert out.status == "error" and out.exit_reason == "cli_not_served" and "grok" in (out.error or "")
    assert s.proc is None
    assert s.handle_hook({"hook_event_name": "PreToolUse"}) == {}   # nothing to answer for


# ── the gate is CLI-neutral ──────────────────────────────────────────────────

def test_tool_intent_says_what_a_call_does(tmp_path):
    a = ClaudeAdapter(CLAUDE)
    edit = a.tool_intent("Edit", {"file_path": "/w/a.py", "old_string": "x"})
    assert edit.cls is ToolClass.FILE_WRITE and edit.paths == ("/w/a.py",) and edit.subject == "/w/a.py"
    read = a.tool_intent("Grep", {"pattern": "x"})
    assert read.cls is ToolClass.FILE_READ and read.paths == () and read.subject is None
    bash = a.tool_intent("Bash", {"command": "git status", "timeout": 5})
    assert bash.cls is ToolClass.SHELL and bash.command == "git status" and bash.subject == "git status"
    assert a.tool_intent("WebSearch", {"query": "q"}).cls is ToolClass.WEB
    assert a.tool_intent("TodoWrite", {}).cls is ToolClass.BENIGN
    assert a.tool_intent("mcp__x__y", {}).cls is ToolClass.UNKNOWN
    # the base adapter knows no tools: everything is unknown, so the policy denies it
    assert PresetAdapter(CODEX).tool_intent("unified_exec", {"cmd": "ls"}).cls is ToolClass.UNKNOWN


def test_the_web_fetch_subagent_is_a_web_read_and_no_other_subagent_is(tmp_path):
    """13 Nov 2026: Claude Code 2.1.32x reads a page only through its ``web-fetch``
    subagent, and the gate denied every Agent call, so no session could open a page.
    That one subagent is a web read; any other subagent is still denied."""
    a = ClaudeAdapter(CLAUDE)
    ctx = policy.PolicyContext(cwd=tmp_path)
    fetch = {"subagent_type": "web-fetch", "description": "Read a page", "prompt": "Fetch https://x and summarise"}
    for tool in ("Agent", "Task"):
        assert a.tool_intent(tool, fetch).cls is ToolClass.WEB
        assert policy.decide(a.tool_intent(tool, fetch), ctx).allow
    for other in ({"subagent_type": "general-purpose", "prompt": "p"}, {"subagent_type": "Explore"}, {"prompt": "p"}):
        assert a.tool_intent("Agent", other).cls is ToolClass.UNKNOWN
        assert policy.decide(a.tool_intent("Agent", other), ctx).behavior == "deny"
    assert a.tool_intent("Agent", "web-fetch").cls is ToolClass.UNKNOWN       # not a mapping: nothing to read


def test_policy_verdicts_are_the_same_through_intents(tmp_path):
    """The proof the seam changed nothing: the pre-seam verdicts, now reached
    through ToolIntent, for every class the policy knows."""
    ctx = policy.PolicyContext(cwd=tmp_path, allowed_bash=policy.bash_allowlist_from_config(["make build"]))
    a = ClaudeAdapter(CLAUDE)
    d = lambda name, ti: policy.decide(a.tool_intent(name, ti), ctx)
    assert d("Edit", {"file_path": str(tmp_path / "a.py")}).allow
    assert not d("Write", {"file_path": "/etc/passwd"}).allow
    assert d("Bash", {"command": "git status"}).allow
    assert d("Bash", {"command": "git push origin main"}).behavior == "deny"
    assert d("Bash", {"command": "rm -rf build"}).behavior == "ask"
    assert d("WebFetch", {"url": "https://x"}).allow
    assert d("Task", {}).behavior == "deny"
    assert d("Agent", {"subagent_type": "general-purpose", "prompt": "do it"}).behavior == "deny"
    # a multi-path write is judged on EVERY path
    two = a.tool_intent("Edit", {"file_path": str(tmp_path / "ok.py")})
    outside = two.__class__(tool="Edit", cls=ToolClass.FILE_WRITE, paths=(str(tmp_path / "ok.py"), "/etc/x"))
    assert policy.decide(outside, ctx).behavior == "deny"


# ── translation ──────────────────────────────────────────────────────────────

def test_claude_translation_is_identity_and_renders_the_wire_shape():
    a = ClaudeAdapter(CLAUDE)
    raw = {"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": {"command": "ls"}, "extra": 1}
    assert a.normalize_event(raw) == raw
    assert a.normalize_event({"hook_event_name": "SomethingNew"}) is None      # not on the bus → dropped
    assert a.normalize_event({}) == {}                                          # no name → passed through, ignored later
    assert a.render_response("PreToolUse", Reply.allow()) == {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "allow"}}
    deny = a.render_response("PreToolUse", Reply.deny("no"))
    assert deny["hookSpecificOutput"]["permissionDecision"] == "deny" and deny["hookSpecificOutput"]["permissionDecisionReason"] == "no"
    perm = a.render_response("PermissionRequest", Reply.deny("no"))
    assert perm["hookSpecificOutput"]["decision"] == {"behavior": "deny", "message": "no"}
    assert a.render_response("UserPromptSubmit", Reply.with_context("ctx"))["hookSpecificOutput"]["additionalContext"] == "ctx"
    assert a.render_response("Stop", Reply.none()) is None and a.render_response("PostToolUse", Reply.none()) is None
    # what the shim writes on its own when the host is unreachable: a deny for the held events only
    assert a.offline_deny("PreToolUse", "gone")["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert a.offline_deny("Stop", "gone") is None


# ── preflight ────────────────────────────────────────────────────────────────

def test_preflight_names_the_missing_binary_or_the_wrong_login(tmp_path, monkeypatch):
    missing = ClaudeAdapter(CLAUDE, str(tmp_path / "nope"))
    refusal = missing.preflight()
    assert refusal.code == "claude_missing" and "not installed" in refusal.message
    fake = tmp_path / "claude"
    fake.write_text("#!/bin/sh\necho 1.0\n")
    fake.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    (home / ".claude.json").write_text("{}")
    monkeypatch.setenv("HOME", str(home))
    present = ClaudeAdapter(CLAUDE, str(fake))
    refusal = present.preflight()
    assert refusal.code == "claude_not_onboarded" and "run `claude` once" in refusal.message.lower()
    info = present.detect()
    assert info["served"] is False and info["path"] == str(fake) and info["onboarded"] is False and info["tier"] == "native"
    (home / ".claude.json").write_text('{"hasCompletedOnboarding": true}')
    assert present.preflight() is None and present.detect()["served"] is True
    # the base adapter, with no probe of its own, never serves — nothing to check is not safe to spend on
    assert PresetAdapter(presets.CliPreset(id="z", label="Z", binary="z", tier=presets.TIER_SEED,
                                           turn_end=presets.TURN_END_PROCESS_EXIT, forbidden_args=("-x",),
                                           strip_env=frozenset({"K"})), str(fake)).preflight().code == "z_no_login_check"


def test_launch_args_follow_the_preset_not_the_cli_name(tmp_path):
    """Codex's row spells its launch differently in six places; the base builds it
    from the row alone (the adapter that RUNS it is a later wave)."""
    a = PresetAdapter(CODEX, "/usr/local/bin/codex")
    ctx = LaunchContext(cwd=tmp_path, session_dir=tmp_path / "s", ticket_path=tmp_path / "t.md",
                        system_prompt_path=tmp_path / "sp.md", task_id="9", session_id="sid", model="gpt-5.5", worktree_name="wt")
    args = a.launch_args(ctx, Prepared(env={"CODEX_HOME": "/h"}, args=[]))
    joined = " ".join(args)
    assert "--session-id" not in args                                      # Codex mints its own id
    assert "-C " + str(tmp_path) in joined and "-a never -s workspace-write" in joined
    assert "--dangerously-bypass-hook-trust" in args and "--enable worktrees --worktree" in joined
    assert "--append-system-prompt-file" not in args                       # the soul rides the bus
    assert "wt" not in args                                                # Codex names its own worktree
    assert "--model gpt-5.5" in joined and args[-1].startswith("Work the Automatos ticket")
    resumed = a.launch_args(LaunchContext(cwd=tmp_path, session_dir=tmp_path, ticket_path=tmp_path / "t",
                                          system_prompt_path=tmp_path / "a", task_id="9", session_id="sid",
                                          resume_session_id="old", worktree_name="wt"), Prepared())
    assert resumed[1:3] == ["resume", "old"] and "--worktree" not in resumed   # a subcommand; no worktree on resume
    session.assert_args_honour_invariant(resumed, CODEX.forbidden_args)
    with pytest.raises(RuntimeError):
        session.assert_args_honour_invariant(["codex", "exec", "x"], CODEX.forbidden_args)


# ── Codex (design §6) ────────────────────────────────────────────────────────

def test_codex_tool_intent_reads_what_codex_calls_things(tmp_path):
    from automatos_cli_host.adapters.codex import CodexAdapter, patch_paths
    a = CodexAdapter(CODEX)
    sh = a.tool_intent("exec_command", {"cmd": "git push origin main", "workdir": "/w", "yield_time_ms": 5})
    assert sh.cls is ToolClass.SHELL and sh.command == "git push origin main" and sh.subject == "git push origin main"
    assert a.tool_intent("shell", {"command": ["git", "status", "-s"]}).command == "git status -s"
    patch = "*** Begin Patch\n*** Update File: src/a.py\n@@\n-x\n+y\n*** Add File: docs/b.md\n+hi\n*** Delete File: old.txt\n*** End Patch\n"
    w = a.tool_intent("apply_patch", {"input": patch})
    assert w.cls is ToolClass.FILE_WRITE and w.paths == ("src/a.py", "docs/b.md", "old.txt") and w.subject == "src/a.py"
    assert a.tool_intent("apply_patch", patch).paths == w.paths            # a bare string payload works too
    assert patch_paths("*** Begin Patch\n*** Update File: a\n*** Move to: b\n*** End Patch") == ("a", "b")
    assert a.tool_intent("view_image", {"path": "/w/x.png"}).cls is ToolClass.FILE_READ
    assert a.tool_intent("web_search", {"query": "q"}).cls is ToolClass.WEB
    assert a.tool_intent("update_plan", {}).cls is ToolClass.BENIGN
    assert a.tool_intent("mcp__x", {}).cls is ToolClass.UNKNOWN
    # the same policy, Codex's names: the patch inside cwd allowed, the push denied
    ctx = policy.PolicyContext(cwd=tmp_path)
    assert policy.decide(a.tool_intent("apply_patch", {"input": f"*** Begin Patch\n*** Add File: {tmp_path}/n.txt\n+x\n*** End Patch"}), ctx).allow
    assert policy.decide(a.tool_intent("apply_patch", {"input": "*** Begin Patch\n*** Update File: /etc/hosts\n*** End Patch"}), ctx).behavior == "deny"
    assert policy.decide(sh, ctx).behavior == "deny"


def test_codex_rollout_reader_takes_the_last_cumulative_record(tmp_path):
    from automatos_cli_host.adapters.codex import CodexAdapter, find_rollout, last_agent_message, read_rollout_usage
    home = tmp_path / ".codex"
    p = home / "sessions" / "2026" / "09" / "11" / "rollout-2026-09-11T10-00-00-abc.jsonl"
    p.parent.mkdir(parents=True)
    tc = lambda model: {"type": "turn_context", "payload": {"model": model, "cwd": "/w"}}
    tk = lambda total, last: {"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": total, "last_token_usage": last}}}
    lines = [
        {"type": "session_meta", "payload": {"id": "abc", "cwd": "/w"}},
        tc("gpt-5.5"),
        tk({"input_tokens": 10, "cached_input_tokens": 2, "output_tokens": 3, "reasoning_output_tokens": 1}, {"input_tokens": 10, "cached_input_tokens": 2, "output_tokens": 3}),
        {"type": "event_msg", "payload": {"type": "agent_message", "message": "thinking"}},
        tc("gpt-5.5-mini"),
        tk({"input_tokens": 30, "cached_input_tokens": 12, "output_tokens": 8, "reasoning_output_tokens": 4}, {"input_tokens": 20, "cached_input_tokens": 10, "output_tokens": 5}),
        {"type": "event_msg", "payload": {"type": "agent_message", "message": "final answer"}},
    ]
    p.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    u = read_rollout_usage(p)
    # the last cumulative, never a sum; its 30 input tokens include the 12 cached ones, booked apart
    assert u["input_tokens"] == 18 and u["output_tokens"] == 8 and u["total_tokens"] == 26
    assert u["cache_read_input_tokens"] == 12 and u["reasoning_output_tokens"] == 4
    assert u["model"] == "gpt-5.5-mini" and u["assistant_messages"] == 2
    assert u["per_model"]["gpt-5.5"]["input_tokens"] == 8 and u["per_model"]["gpt-5.5-mini"]["input_tokens"] == 10
    assert u["per_model"]["gpt-5.5"]["cache_read_input_tokens"] == 2 and u["per_model"]["gpt-5.5-mini"]["cache_read_input_tokens"] == 10
    assert "usd" not in json.dumps(u)
    assert last_agent_message(p) == "final answer"
    assert find_rollout(home, "abc") == p and find_rollout(home, "zzz") is None
    assert CodexAdapter(CODEX).transcript_path("/w", "abc", tmp_path) == p


def test_codex_login_probe_reads_the_mode_never_a_value(tmp_path):
    from automatos_cli_host.adapters.codex import CodexAdapter
    home = tmp_path / "home"
    (home / ".codex").mkdir(parents=True)
    fake = tmp_path / "codex"
    fake.write_text("#!/bin/sh\necho 1\n")
    fake.chmod(0o755)
    a = CodexAdapter(CODEX, str(fake), home=home)
    assert a.preflight().code == "codex_not_logged_in"
    (home / ".codex" / "auth.json").write_text(json.dumps({"auth_mode": "apikey", "OPENAI_API_KEY": "fixture"}))
    r = a.preflight()
    assert r.code == "codex_api_key_login" and "ChatGPT" in r.message and a.login_mode() == "apikey"
    (home / ".codex" / "auth.json").write_text(json.dumps({"auth_mode": "chatgpt", "tokens": {"access_token": "fixture"}}))
    assert a.preflight() is None and a.login_mode() == "chatgpt"
    info = a.detect()
    assert info["served"] is True and info["login_mode"] == "chatgpt" and info["tier"] == "hooks"


def test_codex_seeding_drops_the_operators_mcp_servers(tmp_path):
    """PRD-245 S0.8 (D9): a Codex ticket must not inherit the operator's MCP
    servers — every ``[mcp_servers.*]`` table goes, every other table stays
    byte for byte, hooks and trust are still appended."""
    from automatos_cli_host.adapters.codex import CodexAdapter, strip_mcp_servers
    base = (
        'model = "gpt-fake"\n'
        'mcp_servers.inline.command = "x"\n'
        '\n'
        '[mcp_servers]\n'
        '\n'
        '[mcp_servers.context7]\n'
        'command = "npx"\n'
        'args = ["-y", "@upstash/context7-mcp"]\n'
        '\n'
        '[mcp_servers.context7.env]\n'
        'TOKEN = "fixture"\n'
        '\n'
        '[model]\n'
        'reasoning_effort = "medium"\n'
        '\n'
        '[mcp_servers.github]  # a comment\n'
        'url = "https://example.invalid/mcp"\n'
        '\n'
        '[projects."/somewhere/else"]\n'
        'trust_level = "trusted"\n'
    )
    stripped = strip_mcp_servers(base)
    assert stripped == 'model = "gpt-fake"\n\n[model]\nreasoning_effort = "medium"\n\n[projects."/somewhere/else"]\ntrust_level = "trusted"\n'
    assert "mcp_servers" not in stripped and "context7" not in stripped and "fixture" not in stripped
    assert strip_mcp_servers("") == "" and strip_mcp_servers('model = "m"\n') == 'model = "m"\n'
    home = tmp_path / "home"
    (home / ".codex").mkdir(parents=True)
    (home / ".codex" / "config.toml").write_text(base)
    text = CodexAdapter(CODEX, home=home)._config_text(tmp_path / "repo")
    assert text.startswith('model = "gpt-fake"') and "mcp_servers" not in text
    assert '[model]\nreasoning_effort = "medium"' in text and '[projects."/somewhere/else"]' in text
    assert "[[hooks.PreToolUse]]" in text and f'[projects.{json.dumps(str(tmp_path / "repo"))}]' in text
    assert (home / ".codex" / "config.toml").read_text() == base            # the operator's file is never written


def test_codex_seeding_drops_an_mcp_table_whose_name_is_quoted():
    """A TOML table name may be quoted and a quoted segment may hold a ``]``;
    such a header must still read as one table, or its server survives the strip."""
    from automatos_cli_host.adapters.codex import strip_mcp_servers

    base = (
        'model = "gpt-fake"\n'
        '\n'
        '[mcp_servers."x]y"]\n'
        'command = "weird"\n'
        '\n'
        "[mcp_servers.'lit]eral']\n"
        'command = "literal"\n'
        '\n'
        '[[mcp_servers.arrayed]]\n'
        'command = "arrayed"\n'
        '\n'
        '[mcp_servers]\n'
        '\n'
        '[model_providers.openai]\n'
        'name = "OpenAI"\n'
    )
    stripped = strip_mcp_servers(base)
    assert "mcp_servers" not in stripped
    for gone in ("weird", "literal", "arrayed"):
        assert gone not in stripped
    assert stripped == 'model = "gpt-fake"\n\n[model_providers.openai]\nname = "OpenAI"\n'


# ── PRD-245 W1: the Automatos tools a ticket may call ───────────────────────

def test_claude_writes_an_mcp_config_only_when_the_claim_offered_tools(tmp_path):
    """The bridge is per ticket: the config file carries the ticket's own token
    (0600, never argv), and a ticket that was offered nothing gets no file — so a
    token from an earlier attempt cannot linger beside it."""
    import json
    import stat

    from automatos_cli_host.adapters.claude import (
        MCP_CONFIG_FILENAME, MCP_SERVER_NAME, build_mcp_config, write_mcp_config,
    )

    session_dir = tmp_path / "sessions" / "200"
    session_dir.mkdir(parents=True)
    offered = {"names": ["board_summary"], "url": "http://127.0.0.1:8000/api/v1/session-tools/mcp", "token": "tok"}

    path = write_mcp_config(session_dir / MCP_CONFIG_FILENAME, offered)
    assert path is not None and stat.S_IMODE(path.stat().st_mode) == 0o600
    server = json.loads(path.read_text())["mcpServers"][MCP_SERVER_NAME]
    assert server == {"type": "http", "url": offered["url"], "headers": {"Authorization": "Bearer tok"}}

    # nothing offered → no file, and a stale one is removed
    assert write_mcp_config(path, None) is None and not path.exists()
    # half an offer is no offer
    assert build_mcp_config({"names": ["x"], "url": "", "token": "t"}) is None
    assert build_mcp_config({"names": ["x"], "url": "http://x", "token": ""}) is None
    assert build_mcp_config(None) is None


def test_claude_launch_carries_the_mcp_config_under_strict_and_never_the_token(tmp_path):
    from automatos_cli_host.adapters.base import LaunchContext
    from automatos_cli_host.adapters.claude import ClaudeAdapter
    from automatos_cli_host.presets import CLAUDE

    session_dir = tmp_path / "sessions" / "201"
    session_dir.mkdir(parents=True)
    adapter = ClaudeAdapter(CLAUDE)
    ctx = LaunchContext(
        cwd=tmp_path, session_dir=session_dir, ticket_path=session_dir / "ticket.md",
        system_prompt_path=session_dir / "system_prompt.md", task_id="201", session_id="sid",
        session_tools={"names": ["board_summary"], "url": "http://127.0.0.1:8000/x", "token": "tok-secret"},
    )
    args = adapter.launch_args(ctx, adapter.prepare(ctx))
    assert "--strict-mcp-config" in args                      # ours is the ONLY server
    assert args[args.index("--mcp-config") + 1].endswith(f"/{'mcp.json'}")
    assert not any("tok-secret" in a for a in args)           # the token rides the file
    # a ticket with no offer launches exactly as it did before the bridge
    plain = LaunchContext(
        cwd=tmp_path, session_dir=session_dir, ticket_path=session_dir / "ticket.md",
        system_prompt_path=session_dir / "system_prompt.md", task_id="201", session_id="sid",
    )
    assert "--mcp-config" not in adapter.launch_args(plain, adapter.prepare(plain))


def test_claude_trusts_the_ticket_folder_it_adds_so_no_dialog_stalls_the_launch(fake_home, tmp_path):
    """Claude Code 2.1.326 asks before it adds a folder it was never trusted in;
    an unattended ticket stalled on that question until the host gave up."""
    from automatos_cli_host.adapters.claude import is_directory_trusted

    cwd = tmp_path / "repo"
    session_dir = tmp_path / "sessions" / "353"
    cwd.mkdir()
    session_dir.mkdir(parents=True)
    adapter = ClaudeAdapter(CLAUDE)
    ctx = LaunchContext(
        cwd=cwd, session_dir=session_dir, ticket_path=session_dir / "ticket.md",
        system_prompt_path=session_dir / "system_prompt.md", task_id="353", session_id="sid",
    )
    args = adapter.launch_args(ctx, adapter.prepare(ctx))
    assert args[args.index("--add-dir") + 1] == str(session_dir)
    assert is_directory_trusted(cwd, fake_home)
    assert is_directory_trusted(session_dir, fake_home)


def test_claude_says_so_when_the_ticket_folder_is_still_untrusted(fake_home, tmp_path, monkeypatch, caplog):
    """A trust write that did not hold (another writer replaced ~/.claude.json in
    between, say) is a warning in the host log, not a silent launch that stalls on
    Claude Code's trust question."""
    import logging

    from automatos_cli_host.adapters import claude as claude_adapter

    monkeypatch.setattr(claude_adapter, "record_directory_trust", lambda cwd, home=None: False)
    session_dir = tmp_path / "sessions" / "354"
    session_dir.mkdir(parents=True)
    ctx = LaunchContext(
        cwd=tmp_path, session_dir=session_dir, ticket_path=session_dir / "ticket.md",
        system_prompt_path=session_dir / "system_prompt.md", task_id="354", session_id="sid",
    )
    with caplog.at_level(logging.WARNING, logger="automatos.cli_host.adapters.claude"):
        ClaudeAdapter(CLAUDE).prepare(ctx)
    assert "task 354" in caplog.text and "trust question" in caplog.text


def test_only_claude_code_is_asked_for_the_hook_of_a_turn_that_failed():
    """A Claude Code turn that ends on an API error fires StopFailure instead of Stop
    (its hooks reference). Unregistered, the host never heard of it and the session
    sat at its prompt until the 4 h timeout. Codex and Copilot were never checked
    against it, so their hook files do not gain it."""
    from automatos_cli_host.adapters.claude import build_settings
    from automatos_cli_host.presets import COPILOT

    hooks = build_settings(CLAUDE, python="/usr/bin/python3")["hooks"]
    assert hooks["StopFailure"][0]["hooks"][0]["command"].endswith("-m automatos_cli_host.hook_shim")
    assert "matcher" not in hooks["StopFailure"][0]                  # every error type, rate_limit included
    assert "StopFailure" not in CODEX.hook_events and "StopFailure" not in COPILOT.hook_events


def test_claude_reads_our_mcp_tools_as_platform_and_everyone_elses_as_unknown():
    from automatos_cli_host.adapters.base import ToolClass
    from automatos_cli_host.adapters.claude import ClaudeAdapter
    from automatos_cli_host.presets import CLAUDE

    adapter = ClaudeAdapter(CLAUDE)
    intent = adapter.tool_intent("mcp__automatos__board_summary", {})
    assert intent.cls is ToolClass.PLATFORM and intent.command == "board_summary"
    # someone else's server (the operator's own, were one ever loaded) is not ours
    assert adapter.tool_intent("mcp__notebooklm__notebook_query", {}).cls is ToolClass.UNKNOWN
    assert adapter.tool_intent("mcp__automatos__", {}).cls is ToolClass.PLATFORM   # empty name → denied by policy


# ── PRD-245 W4: the bridge, for Codex ───────────────────────────────────────

def test_codex_writes_the_mcp_table_and_carries_the_token_in_the_environment(tmp_path):
    """Codex reads a streamable-HTTP server's bearer token from an ENVIRONMENT
    VARIABLE named in its config, where Claude Code takes a literal header.

    The table below is byte-for-byte what ``codex mcp add --url … 
    --bearer-token-env-var …`` writes on 0.154.0. The env route is also the right
    one here rather than merely the available one: a Codex config home is per
    AGENT, so a token written into that FILE would outlive the ticket that minted
    it and be read by the agent's next one."""
    from automatos_cli_host.adapters.base import LaunchContext
    from automatos_cli_host.adapters.codex import (
        MCP_SERVER_NAME, MCP_TOKEN_ENV_VAR, CodexAdapter,
    )
    from automatos_cli_host.presets import CODEX

    operator = tmp_path / "home" / ".codex"
    operator.mkdir(parents=True)
    (operator / "config.toml").write_text(
        'model = "gpt-5"\n\n[mcp_servers.mine]\ncommand = "npx"\n\n[model_providers.x]\nname = "X"\n')
    state = tmp_path / "state"
    session_dir = state / "sessions" / "300"
    session_dir.mkdir(parents=True)
    adapter = CodexAdapter(CODEX, home=tmp_path / "home")

    ctx = LaunchContext(
        cwd=tmp_path, session_dir=session_dir, ticket_path=session_dir / "ticket.md",
        system_prompt_path=session_dir / "system_prompt.md", task_id="300", session_id="sid",
        agent_id="264", state_dir=state,
        session_tools={"names": ["board_summary"],
                       "url": "http://127.0.0.1:8000/api/v1/session-tools/mcp", "token": "tok-secret"},
    )
    prepared = adapter.prepare(ctx)
    config = (Path(prepared.env["CODEX_HOME"]) / "config.toml").read_text()

    assert f"[mcp_servers.{MCP_SERVER_NAME}]" in config
    assert 'url = "http://127.0.0.1:8000/api/v1/session-tools/mcp"' in config
    assert f'bearer_token_env_var = "{MCP_TOKEN_ENV_VAR}"' in config
    # the token itself is in the ENVIRONMENT (per process), never in the per-agent file
    assert prepared.env[MCP_TOKEN_ENV_VAR] == "tok-secret"
    assert "tok-secret" not in config
    # the operator's own servers are still stripped; everything else of theirs stays
    assert "[mcp_servers.mine]" not in config and "npx" not in config
    assert 'model = "gpt-5"' in config and "[model_providers.x]" in config
    assert "[[hooks." in config and "trust_level" in config


def test_codex_without_an_offer_gets_no_table_and_no_variable(tmp_path):
    """A ticket the backend offered no tools (an older backend, or the bridge
    off) launches exactly as it did before — and because ``prepare`` REWRITES the
    config every spawn, a previous ticket's table cannot linger in the agent's
    shared config home."""
    from automatos_cli_host.adapters.base import LaunchContext
    from automatos_cli_host.adapters.codex import MCP_TOKEN_ENV_VAR, CodexAdapter
    from automatos_cli_host.presets import CODEX

    (tmp_path / "home" / ".codex").mkdir(parents=True)
    state = tmp_path / "state"
    session_dir = state / "sessions" / "301"
    session_dir.mkdir(parents=True)
    adapter = CodexAdapter(CODEX, home=tmp_path / "home")
    ctx = LaunchContext(
        cwd=tmp_path, session_dir=session_dir, ticket_path=session_dir / "ticket.md",
        system_prompt_path=session_dir / "system_prompt.md", task_id="301", session_id="sid",
        agent_id="264", state_dir=state,
    )
    prepared = adapter.prepare(ctx)
    config = (Path(prepared.env["CODEX_HOME"]) / "config.toml").read_text()
    assert "mcp_servers" not in config and MCP_TOKEN_ENV_VAR not in prepared.env
    # half an offer is no offer
    half = LaunchContext(
        cwd=tmp_path, session_dir=session_dir, ticket_path=session_dir / "ticket.md",
        system_prompt_path=session_dir / "system_prompt.md", task_id="301", session_id="sid",
        agent_id="264", state_dir=state, session_tools={"names": ["x"], "url": "", "token": "t"},
    )
    assert MCP_TOKEN_ENV_VAR not in adapter.prepare(half).env


def test_codex_reads_our_mcp_tool_under_every_spelling_it_might_use(tmp_path):
    """NOT yet observed on a live Codex run (design §6.10): it may name an MCP
    tool as Claude does, dotted, or slashed. All of them map to the same tool and
    anything else stays UNKNOWN — which the policy denies. Widening this cannot
    weaken the gate: the NAME must still be on the ticket's own list."""
    from automatos_cli_host.adapters.base import ToolClass
    from automatos_cli_host.adapters.codex import CodexAdapter
    from automatos_cli_host.presets import CODEX

    adapter = CodexAdapter(CODEX, home=tmp_path)
    for spelling in ("mcp__automatos__board_summary", "automatos__board_summary",
                     "automatos.board_summary", "automatos/board_summary",
                     "mcp.automatos.board_summary"):
        intent = adapter.tool_intent(spelling, {})
        assert intent.cls is ToolClass.PLATFORM, spelling
        assert intent.command == "board_summary", spelling
    for other in ("mcp__notebooklm__notebook_query", "shell", "apply_patch",
                  "web_search", "automatos", "otherautomatos__x"):
        assert adapter.tool_intent(other, {}).cls is not ToolClass.PLATFORM, other
