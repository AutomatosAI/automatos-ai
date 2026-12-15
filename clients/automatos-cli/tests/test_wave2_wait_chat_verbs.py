"""Unit tests for Wave 2 approval waiting, chat repeat hints, and curated domain verbs (PRD-302 W2)."""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pytest
from click.testing import CliRunner

from automatos_cli.client import McpClient, TRUNCATION_SUFFIX
from automatos_cli.config import ENV_API_KEY, ENV_TIMEOUT, ENV_URL
from automatos_cli.context import AppContext
from automatos_cli.errors import PermissionDeniedError, WaitTimeoutError
from automatos_cli.exit_codes import ExitCode
from automatos_cli.main import cli
from automatos_cli.output import OutputMode
from automatos_cli.verbs import CURATED_VERBS
from automatos_cli.waiting import ensure_can_wait, wait_for_approval


def _rpc_text(rpc_id: int, payload: Any, *, is_error: bool = False) -> Dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return {"jsonrpc": "2.0", "id": rpc_id, "result": {"content": [{"type": "text", "text": text}], "isError": is_error}}


def test_ensure_can_wait_refuses_without_approvals_read():
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"tools": [{"name": "find_action"}]}})

    with McpClient("https://api.example.com", "fake-test-aaaaaaaaaa", transport=httpx.MockTransport(handler)) as c:
        with pytest.raises(PermissionDeniedError):
            ensure_can_wait(c)


def test_wait_for_approval_waits_for_outcome_and_handles_all_terminal_states():
    # Sequence mirrors real wire shape {"approval": <key_view>}:
    # pending -> approved with outcome=None (MUST keep polling!) -> approved with outcome.success=True.
    views: List[Dict[str, Any]] = [
        {"approval": {"id": 9, "status": "pending", "yours": True, "outcome": None}},
        {"approval": {"id": 9, "status": "approved", "yours": True, "outcome": None}},
        {"approval": {"id": 9, "status": "approved", "yours": True, "outcome": {"success": True, "result": {"deleted": True}}}},
    ]
    idx = {"n": 0}
    now = {"t": 0.0}

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        v = views[min(idx["n"], len(views) - 1)]
        idx["n"] += 1
        return httpx.Response(200, json=_rpc_text(body["id"], v))

    def fake_sleep(s: float) -> None:
        now["t"] += s

    with McpClient("https://api.example.com", "fake-test-aaaaaaaaaa", transport=httpx.MockTransport(handler)) as c:
        view, raw_rpc, code, note = wait_for_approval(
            c, 9, timeout=30.0, interval=1.0, sleep_fn=fake_sleep, clock_fn=lambda: now["t"]
        )
        assert code == ExitCode.OK and note is None
        assert view["outcome"]["success"] is True
        assert raw_rpc["jsonrpc"] == "2.0"
        assert idx["n"] == 3  # did NOT stop on approved+outcome=None!


def test_wait_for_approval_polls_question_until_answered_and_handles_room_card():
    views: List[Dict[str, Any]] = [
        {"approval": {"id": 11, "status": "approved", "yours": True, "kind": "question", "answer": None}},
        {"approval": {"id": 11, "status": "approved", "yours": True, "kind": "question", "answer": {"text": "Blue"}}},
    ]
    idx = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        v = views[min(idx["n"], len(views) - 1)]
        idx["n"] += 1
        return httpx.Response(200, json=_rpc_text(body["id"], v))

    with McpClient("https://api.example.com", "fake-test-aaaaaaaaaa", transport=httpx.MockTransport(handler)) as c:
        view, _raw, code, note = wait_for_approval(c, 11, timeout=10.0, interval=0.1, sleep_fn=lambda _s: None)
        assert code == ExitCode.OK and note is None and view["answer"]["text"] == "Blue"
        assert idx["n"] == 2

    def room_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        return httpx.Response(200, json=_rpc_text(body["id"], {"approval": {"id": 12, "status": "approved"}}))

    with McpClient("https://api.example.com", "fake-test-aaaaaaaaaa", transport=httpx.MockTransport(room_handler)) as c:
        _view, _raw, code, note = wait_for_approval(c, 12, timeout=10.0, interval=0.1, sleep_fn=lambda _s: None)
        assert code == ExitCode.OK and note is not None and "another caller" in note


@pytest.mark.parametrize(
    ("view", "expected_code"),
    [
        ({"id": 1, "status": "approved", "yours": True, "outcome": {"success": False, "message": "boom"}}, ExitCode.ACTION_ERROR),
        ({"id": 2, "status": "approved", "yours": True, "kind": "question", "answer": {"text": "Yes"}}, ExitCode.OK),
        ({"id": 3, "status": "approved", "yours": False}, ExitCode.OK),
        ({"id": 4, "status": "denied", "yours": True}, ExitCode.APPROVAL_DENIED),
        ({"id": 5, "status": "revoked", "yours": True}, ExitCode.APPROVAL_DENIED),
        ({"id": 6, "status": "expired", "yours": True}, ExitCode.APPROVAL_EXPIRED),
    ],
)
def test_wait_for_approval_terminal_codes(view: Dict[str, Any], expected_code: ExitCode):
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        return httpx.Response(200, json=_rpc_text(body["id"], view))

    with McpClient("https://api.example.com", "fake-test-aaaaaaaaaa", transport=httpx.MockTransport(handler)) as c:
        _v, _raw, code, _note = wait_for_approval(c, view["id"], timeout=10.0, interval=0.1, sleep_fn=lambda _s: None)
        assert code == expected_code


def test_wait_for_approval_timeout_raises_exit_6():
    now = {"t": 0.0}

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        return httpx.Response(200, json=_rpc_text(body["id"], {"id": 8, "status": "pending", "yours": True}))

    with McpClient("https://api.example.com", "fake-test-aaaaaaaaaa", transport=httpx.MockTransport(handler)) as c:
        with pytest.raises(WaitTimeoutError) as exc:
            wait_for_approval(c, 8, timeout=2.0, interval=1.0, sleep_fn=lambda s: now.__setitem__("t", now["t"] + s), clock_fn=lambda: now["t"])
        assert exc.value.exit_code == ExitCode.TIMEOUT
        assert "2s" in str(exc.value)

        now_frac = {"t": 0.0}
        with pytest.raises(WaitTimeoutError) as exc_frac:
            wait_for_approval(
                c, 8, timeout=0.5, interval=0.25,
                sleep_fn=lambda s: now_frac.__setitem__("t", now_frac["t"] + s),
                clock_fn=lambda: now_frac["t"],
            )
        assert "0.5s" in str(exc_frac.value) and "0s" not in str(exc_frac.value)


def test_wait_option_validation_rejects_bad_values_before_mutation_and_raw_mode_works(tmp_path: Path):
    calls: List[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        calls.append(body["method"])
        if body["method"] == "tools/list":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"tools": [{"name": "get_approval"}]}})
        return httpx.Response(
            200,
            json=_rpc_text(body["id"], {"approval": {"id": 15, "status": "approved", "yours": True, "outcome": {"success": True}}}),
        )

    runner = CliRunner()
    env = {ENV_URL: "https://api.example.com", ENV_API_KEY: "fake-test-aaaaaaaaaa"}
    transport = httpx.MockTransport(handler)

    def run(*args: str):
        obj = AppContext(output_mode=OutputMode.TABLE, config_path=tmp_path / "none.toml", env=env, transport=transport)
        return runner.invoke(cli, list(args), obj=obj)

    for bad_args in (
        ("call", "platform_delete_task", "--wait", "--wait-timeout", "nan"),
        ("call", "platform_delete_task", "--wait", "--wait-interval", "-1"),
        ("approvals", "wait", "15", "--wait-timeout", "0"),
        ("approvals", "wait", "0"),
    ):
        res = run(*bad_args)
        assert res.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert calls == []

    r_raw = run("approvals", "wait", "15", "--raw")
    assert r_raw.exit_code == 0
    raw_parsed = json.loads(r_raw.stdout)
    assert raw_parsed["jsonrpc"] == "2.0"


def test_chat_single_call_auto_uuid_and_repeat_hint_on_failure_or_504(tmp_path: Path):
    seen_args: List[Dict[str, Any]] = []
    seen_timeouts: List[float] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_timeouts.append(float(req.extensions.get("timeout", {}).get("read", 0.0)))
        body = json.loads(req.content.decode("utf-8"))
        args = body["params"]["arguments"]
        seen_args.append(args)
        msg = args["message"]
        if msg == "slow":
            return httpx.Response(200, json=_rpc_text(body["id"], "The agent's turn is still running.", is_error=True))
        if msg == "timeout504":
            return httpx.Response(504, json={"detail": "gateway timeout"})
        if msg == "trunc":
            return httpx.Response(200, json=_rpc_text(body["id"], '{"reply": "cut' + TRUNCATION_SUFFIX))
        return httpx.Response(200, json=_rpc_text(body["id"], {"reply": "Hello human", "chat_id": "c-1"}))

    runner = CliRunner()
    env = {ENV_URL: "https://api.example.com", ENV_API_KEY: "fake-test-aaaaaaaaaa"}
    transport = httpx.MockTransport(handler)

    def run(*args: str, stdin_text: str | None = None):
        obj = AppContext(output_mode=OutputMode.TABLE, config_path=tmp_path / "none.toml", env=env, transport=transport)
        return runner.invoke(cli, list(args), input=stdin_text, obj=obj)

    # Normal reply with --stdin and auto-generated UUID idempotency_key + 120s default timeout.
    r_ok = run("chat", "ag-pub-1", "--stdin", stdin_text="Hi from pipe")
    assert r_ok.exit_code == 0 and "Hello human" in r_ok.stdout
    uuid.UUID(seen_args[-1]["idempotency_key"])
    assert seen_timeouts[-1] == 120.0

    # Dash '-' reads stdin; supplying both positional message and --stdin fails with usage error (exit 2).
    assert run("chat", "ag-pub-1", "-", stdin_text="From dash").exit_code == 0
    assert seen_args[-1]["message"] == "From dash"
    assert run("chat", "ag-pub-1", "both", "--stdin", stdin_text="nope").exit_code == int(ExitCode.AUTH_OR_USAGE)

    # isError (90s still running) exits 1, makes ONLY ONE call (no auto-poll!), and prints idempotency_key + exact-args warning!
    before = len(seen_args)
    r_slow = run("chat", "ag-pub-1", "slow", "--idempotency-key", "idem-slow-1")
    assert r_slow.exit_code == int(ExitCode.ACTION_ERROR)
    assert len(seen_args) == before + 1
    assert "idem-slow-1" in r_slow.stderr and "do not add --chat-id" in r_slow.stderr

    # 504 exits 7, makes ONLY ONE call, and prints idempotency_key!
    before = len(seen_args)
    r_504 = run("chat", "ag-pub-1", "timeout504", "--idempotency-key", "idem-504-1")
    assert r_504.exit_code == int(ExitCode.TRANSIENT_ERROR)
    assert len(seen_args) == before + 1
    assert "idem-504-1" in r_504.stderr

    # Truncated response exits 8 and still prints the idempotency_key repeat hint.
    r_trunc = run("chat", "ag-pub-1", "trunc", "--idempotency-key", "idem-trunc-1")
    assert r_trunc.exit_code == int(ExitCode.TRUNCATED_RESPONSE)
    assert "idem-trunc-1" in r_trunc.stderr


def test_curated_domain_verbs_dispatch_expected_actions_and_params(tmp_path: Path):
    recorded: List[Dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if body["method"] == "tools/list":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"tools": [{"name": "get_approval"}]}})
        recorded.append(body["params"])
        return httpx.Response(200, json=_rpc_text(body["id"], {"ok": True}))

    runner = CliRunner()
    env = {ENV_URL: "https://api.example.com", ENV_API_KEY: "fake-test-aaaaaaaaaa"}
    transport = httpx.MockTransport(handler)

    def run(*args: str):
        obj = AppContext(output_mode=OutputMode.TABLE, config_path=tmp_path / "none.toml", env=env, transport=transport)
        return runner.invoke(cli, list(args), obj=obj)

    assert run("tasks", "create", "--title", "T", "--description", "D", "--priority", "high", "--json").exit_code == 0
    assert recorded[-1] == {
        "name": "run_action",
        "arguments": {"action": "platform_create_task", "params": {"title": "T", "description": "D", "priority": "high"}},
    }
    assert run("tasks", "move", "#0001", "--status", "done").exit_code == 0
    assert recorded[-1]["arguments"]["action"] == "platform_update_task_status"
    assert run("playbooks", "run", "42", "-p", "env=prod").exit_code == 0
    assert recorded[-1]["arguments"] == {
        "action": "platform_execute_playbook", "params": {"playbook_id": 42, "input_data": {"env": "prod"}},
    }
    assert run("agents", "get", "²", "--include", "persona", "--include", "plugins").exit_code == 0
    assert recorded[-1]["arguments"] == {
        "action": "platform_get_agent",
        "params": {"agent_name": "²", "include": ["persona", "plugins"]},
    }
    assert run("docs", "read", "12").exit_code == 0
    assert recorded[-1]["arguments"] == {"action": "platform_read_document", "params": {"document_id": 12}}
    assert run("docs", "read", "guide.md", "--page", "2").exit_code == 0
    assert recorded[-1]["arguments"] == {
        "action": "platform_read_document", "params": {"filename": "guide.md", "page": 2},
    }
    assert run("memory", "store", "Ship it", "--pinned").exit_code == 0
    assert recorded[-1]["arguments"] == {
        "action": "platform_store_memory", "params": {"content": "Ship it", "pinned": True},
    }
    assert run("deliverables", "list", "--agent-id", "7").exit_code == 0
    assert recorded[-1]["arguments"] == {"action": "platform_list_deliverables", "params": {"agent_id": 7}}
    assert run("approvals", "list", "--status", "pending", "--mine").exit_code == 0
    assert recorded[-1] == {"name": "list_approvals", "arguments": {"status": "pending", "mine": True}}


def test_wait_raw_never_decides_on_truncated_poll_and_recovers_from_transient_poll_error(tmp_path: Path):
    def trunc_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if body["method"] == "tools/list":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"tools": [{"name": "get_approval"}]}})
        params = body["params"]
        if params["name"] == "run_action":
            waiting = {"waiting_on_a_person": True, "approval_id": 19, "status": "pending", "action": "workspace_write_file"}
            return httpx.Response(200, json=_rpc_text(body["id"], waiting))
        return httpx.Response(200, json=_rpc_text(body["id"], '{"approval":{"id":19,"status":"pending"' + TRUNCATION_SUFFIX))

    runner = CliRunner()
    env = {ENV_URL: "https://api.example.com", ENV_API_KEY: "fake-test-aaaaaaaaaa"}
    transport = httpx.MockTransport(trunc_handler)

    for args in (
        ["approvals", "wait", "19", "--raw"],
        ["call", "workspace_write_file", "-p", "path=a.txt", "--wait", "--raw"],
    ):
        obj = AppContext(output_mode=OutputMode.TABLE, config_path=tmp_path / "none.toml", env=env, transport=transport)
        res = runner.invoke(cli, args, obj=obj)
        assert res.exit_code == int(ExitCode.TRUNCATED_RESPONSE)

    # Transient 503 during polling recovers on next tick rather than aborting a long CI gate.
    calls = {"n": 0}
    now = {"t": 0.0}

    def flaky_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        calls["n"] += 1
        if calls["n"] <= 4:  # exhausts McpClient's 1+3 retries on tick 1 -> TransientError
            return httpx.Response(503, json={"detail": "brief outage"})
        return httpx.Response(
            200, json=_rpc_text(body["id"], {"approval": {"id": 20, "status": "approved", "yours": True, "outcome": {"success": True}}}),
        )

    with McpClient("https://api.example.com", "fake-test-aaaaaaaaaa", transport=httpx.MockTransport(flaky_handler), sleep_fn=lambda _s: None) as c:
        view, _raw, code, _note = wait_for_approval(
            c, 20, timeout=30.0, interval=1.0,
            sleep_fn=lambda s: now.__setitem__("t", now["t"] + s),
            clock_fn=lambda: now["t"],
        )
        assert code == ExitCode.OK and view["outcome"]["success"] is True

    # Persistent 503 exhausting deadline re-raises TransientError (exit 7), never WaitTimeoutError (exit 6).
    from automatos_cli.errors import TransientError
    now2 = {"t": 0.0}
    always_503 = httpx.MockTransport(lambda _r: httpx.Response(503, json={"detail": "down"}))
    with McpClient("https://api.example.com", "fake-test-aaaaaaaaaa", transport=always_503, sleep_fn=lambda _s: None) as c:
        with pytest.raises(TransientError):
            wait_for_approval(
                c, 21, timeout=2.0, interval=1.0,
                sleep_fn=lambda s: now2.__setitem__("t", now2["t"] + s),
                clock_fn=lambda: now2["t"],
            )


def test_chat_ctrl_c_prints_key_json_error_includes_key_and_env_timeout_respects_120s_floor(tmp_path: Path):
    seen_timeouts: List[float] = []
    seen_keys: List[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_timeouts.append(float(req.extensions.get("timeout", {}).get("read", 0.0)))
        body = json.loads(req.content.decode("utf-8"))
        args = body["params"]["arguments"]
        if "idempotency_key" in args:
            seen_keys.append(args["idempotency_key"])
        msg = args["message"]
        if msg == "ctrlc":
            raise KeyboardInterrupt()
        if msg == "fail":
            return httpx.Response(200, json=_rpc_text(body["id"], "still running", is_error=True))
        return httpx.Response(200, json=_rpc_text(body["id"], {"reply": "ok"}))

    runner = CliRunner()
    env = {ENV_URL: "https://api.example.com", ENV_API_KEY: "fake-test-aaaaaaaaaa", ENV_TIMEOUT: "30"}
    transport = httpx.MockTransport(handler)

    def run(*args: str):
        obj = AppContext(output_mode=OutputMode.TABLE, config_path=tmp_path / "none.toml", env=env, transport=transport)
        return runner.invoke(cli, list(args), obj=obj)

    # Ctrl-C during chat prints auto-generated idempotency_key and exits 130.
    r_int = run("chat", "ag-1", "ctrlc")
    assert r_int.exit_code == int(ExitCode.INTERRUPTED)
    assert "idempotency_key:" in r_int.stderr

    # --json error envelope includes idempotency_key directly.
    r_err = run("chat", "ag-1", "fail", "--idempotency-key", "idem-json-1", "--json")
    assert r_err.exit_code == int(ExitCode.ACTION_ERROR)
    assert json.loads(r_err.stdout)["idempotency_key"] == "idem-json-1"

    # AUTOMATOS_TIMEOUT=30 does NOT shorten chat or call chat_with_agent below 120s, while explicit --timeout 45 warns.
    assert run("chat", "ag-1", "hello").exit_code == 0 and seen_timeouts[-1] == 120.0
    assert run("call", "chat_with_agent", "-p", "agent_id=ag-1", "-p", "message=hello").exit_code == 0
    assert seen_timeouts[-1] == 120.0
    r_short = run("chat", "ag-1", "hello", "--timeout", "45")
    assert r_short.exit_code == 0 and seen_timeouts[-1] == 45.0 and "<= 90s" in r_short.stderr
    r_call_short = run("call", "chat_with_agent", "-p", "agent_id=ag-1", "-p", "message=hello", "--timeout", "45")
    assert r_call_short.exit_code == 0 and seen_timeouts[-1] == 45.0 and "<= 90s" in r_call_short.stderr

    # Invalid negative --timeout fails with exit 2 WITHOUT printing the <= 90s warning, and empty --idempotency-key fails with exit 2.
    r_neg = run("chat", "ag-1", "hello", "--timeout", "-5")
    assert r_neg.exit_code == int(ExitCode.AUTH_OR_USAGE) and "<= 90s" not in r_neg.stderr
    r_call_neg = run("call", "chat_with_agent", "-p", "agent_id=ag-1", "-p", "message=hello", "--timeout", "-5")
    assert r_call_neg.exit_code == int(ExitCode.AUTH_OR_USAGE) and "<= 90s" not in r_call_neg.stderr
    assert run("chat", "ag-1", "hello", "--idempotency-key", "").exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert run("chat", "ag-1", "hello", "--idempotency-key", "   ").exit_code == int(ExitCode.AUTH_OR_USAGE)
    r_trim = run("chat", "ag-1", "hello", "--idempotency-key", "  trimmed-key  ")
    assert r_trim.exit_code == 0 and seen_keys[-1] == "trimmed-key"


def test_curated_wait_command_supports_interval_alias(tmp_path: Path):
    calls: List[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if body["method"] == "tools/list":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"tools": [{"name": "get_approval"}]}})
        name = body["params"]["name"]
        calls.append(name)
        if name == "run_action":
            return httpx.Response(
                200,
                json=_rpc_text(body["id"], {"waiting_on_a_person": True, "approval_id": 31, "status": "pending", "action": "platform_create_task"}),
            )
        return httpx.Response(
            200,
            json=_rpc_text(body["id"], {"approval": {"id": 31, "status": "approved", "yours": True, "outcome": {"success": True, "result": {"id": 99}}}}),
        )

    runner = CliRunner()
    obj = AppContext(
        output_mode=OutputMode.TABLE,
        config_path=tmp_path / "n.toml",
        env={ENV_URL: "https://api.example.com", ENV_API_KEY: "fake-test-aaaaaaaaaa"},
        transport=httpx.MockTransport(handler),
    )
    res = runner.invoke(
        cli, ["tasks", "create", "--title", "T", "--description", "D", "--wait", "--interval", "0.1", "--json"], obj=obj
    )
    assert res.exit_code == 0, res.output
    assert calls == ["run_action", "get_approval"]
    assert json.loads(res.stdout)["outcome"]["success"] is True


def test_every_curated_verb_command_emits_only_params_declared_in_verbs_py(tmp_path: Path):
    """Guard against drift between Click curated-verb implementations and stdlib verbs.py."""
    by_cmd = {v.command: v for v in CURATED_VERBS}
    samples = {
        "tasks snapshot": ["tasks", "snapshot", "--limit", "5"],
        "tasks list": ["tasks", "list", "--status", "open", "--priority", "high", "--agent", "a", "--search", "q", "--limit", "5", "--offset", "1"],
        "tasks get": ["tasks", "get", "#0001"],
        "tasks create": ["tasks", "create", "--title", "T", "--description", "D", "--priority", "high", "--agent", "a", "--agent-id", "1", "--tag", "x", "--status", "inbox"],
        "tasks update": ["tasks", "update", "#0001", "--title", "T", "--description", "D", "--priority", "low", "--status", "done", "--note", "n", "--tag", "x", "--blocked-reason", "r", "--agent", "a", "--agent-id", "1"],
        "tasks move": ["tasks", "move", "#0001", "--status", "blocked", "--blocked-reason", "r", "--note", "n"],
        "tasks assign": ["tasks", "assign", "#0001", "--agent", "a", "--agent-id", "1"],
        "approvals list": ["approvals", "list", "--status", "pending", "--limit", "5", "--mine"],
        "approvals get": ["approvals", "get", "1"],
        "approvals wait": ["approvals", "wait", "1", "--wait-interval", "0.1"],
        "agents list": ["agents", "list", "--status", "active", "--model-state", "ready"],
        "agents get": ["agents", "get", "bot", "--include", "persona"],
        "agents status": ["agents", "status"],
        "chat": ["chat", "ag-1", "hi", "--chat-id", "c1", "--model", "m1", "--end-user", "u1", "--idempotency-key", "k1"],
        "playbooks list": ["playbooks", "list", "--status", "active", "--search", "s", "--limit", "5", "--offset", "0"],
        "playbooks get": ["playbooks", "get", "my-pb"],
        "playbooks run": ["playbooks", "run", "my-pb", "-p", "a=1"],
        "missions list": ["missions", "list", "--state", "active", "--limit", "5"],
        "missions get": ["missions", "get", "m1", "--include-cost"],
        "missions create": ["missions", "create", "--goal", "Ship", "--tag", "q4"],
        "docs list": ["docs", "list", "--limit", "5", "--search", "s", "--offset", "0"],
        "docs search": ["docs", "search", "auth", "--limit", "5", "--team", "eng", "--scope", "workspace"],
        "docs read": ["docs", "read", "doc.md", "--page", "0", "--offset", "0"],
        "deliverables list": ["deliverables", "list", "--type", "report", "--search", "s", "--agent-id", "1", "--limit", "5"],
        "deliverables get": ["deliverables", "get", "d1", "--include-content"],
        "memory search": ["memory", "search", "q", "--limit", "5"],
        "memory store": ["memory", "store", "note", "--type", "fact", "--importance", "0.8", "--scope", "workspace", "--pinned"],
        "memory profiles": ["memory", "profiles"],
        "dashboards list": ["dashboards", "list", "--offset", "0"],
        "dashboards get": ["dashboards", "get", "d1", "--offset", "0"],
        "dashboards guide": ["dashboards", "guide", "rules", "--offset", "0"],
        "dashboards sources": ["dashboards", "sources", "--app", "shop", "--search", "s", "--datasource", "t1", "--offset", "0"],
        "dashboards try-feed": ["dashboards", "try-feed", "--feed", "{}"],
        "dashboards check": ["dashboards", "check", "--title", "T", "--document", "{}", "--dashboard-id", "d1"],
        "dashboards create": ["dashboards", "create", "--title", "T", "--document", "{}", "--described-as", "s", "--audience", "workspace", "--note", "n"],
        "dashboards save": ["dashboards", "save", "d1", "--document", "{}", "--note", "n"],
        "dashboards change": ["dashboards", "change", "d1", "orders", "--kind", "bar", "--width", "half", "--label", "l", "--colour-each-bar", "--ring", "--trend", "--move-to", "1", "--remove"],
        "dashboards update": ["dashboards", "update", "d1", "--title", "T", "--audience", "managers"],
        "dashboards history": ["dashboards", "history", "d1", "--version", "v1", "--against", "previous", "--offset", "0"],
        "dashboards restore": ["dashboards", "restore", "d1", "v1", "--note", "n"],
        "dashboards refresh": ["dashboards", "refresh", "d1"],
        "dashboards delete": ["dashboards", "delete", "d1"],
    }
    assert set(samples.keys()) == set(by_cmd.keys())

    sent: List[Dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if body["method"] == "tools/list":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"tools": [{"name": "get_approval"}]}})
        sent.append(body["params"])
        if body["params"]["name"] == "get_approval":
            return httpx.Response(200, json=_rpc_text(body["id"], {"approval": {"id": 1, "status": "approved", "yours": True, "outcome": {"success": True}}}))
        return httpx.Response(200, json=_rpc_text(body["id"], {"ok": True}))

    runner = CliRunner()
    env = {ENV_URL: "https://api.example.com", ENV_API_KEY: "fake-test-aaaaaaaaaa"}
    transport = httpx.MockTransport(handler)
    for cmd_name, argv in samples.items():
        sent.clear()
        obj = AppContext(output_mode=OutputMode.TABLE, config_path=tmp_path / "n.toml", env=env, transport=transport)
        res = runner.invoke(cli, argv, obj=obj)
        assert res.exit_code == 0, f"{cmd_name} failed: {res.output}"
        spec = by_cmd[cmd_name]
        call = sent[-1]
        if spec.is_route_tool:
            assert call["name"] == spec.action
            emitted_keys = set(call["arguments"].keys())
        else:
            assert call["name"] == "run_action" and call["arguments"]["action"] == spec.action
            emitted_keys = set(call["arguments"]["params"].keys())
        undeclared = emitted_keys - set(spec.all_params)
        assert not undeclared, f"{cmd_name} emitted params missing from verbs.py: {sorted(undeclared)}"
        missing_req = set(spec.required_params) - emitted_keys
        assert not missing_req, f"{cmd_name} missed required params declared in verbs.py: {sorted(missing_req)}"
