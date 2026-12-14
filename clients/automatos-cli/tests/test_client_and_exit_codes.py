"""Unit tests for McpClient, safe retries, truncation, params, actions/find/call, and exit codes (PRD-302 W1)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pytest
from click.testing import CliRunner

from automatos_cli.client import (
    MAX_ARGUMENTS_CHARS,
    MAX_WRITE_ARGUMENTS_CHARS,
    TRUNCATION_SUFFIX,
    McpClient,
)
from automatos_cli.commands.tasks import SNAPSHOT_DEFAULT_LIMIT
from automatos_cli.config import ENV_API_KEY, ENV_URL
from automatos_cli.context import AppContext
from automatos_cli.errors import PayloadTooLargeError, TransientError
from automatos_cli.exit_codes import ExitCode
from automatos_cli.main import cli
from automatos_cli.output import OutputMode
from automatos_cli.params import parse_call_params


def _rpc_tool_text(rpc_id: int, text: str, *, is_error: bool = False) -> Dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": rpc_id,
        "result": {"content": [{"type": "text", "text": text}], "isError": is_error},
    }


def test_tasks_snapshot_asks_for_a_number_of_tickets_one_reply_holds(tmp_path: Path):
    """With no --limit the snapshot asks for SNAPSHOT_DEFAULT_LIMIT open tickets, never for the server's
    own default: an older server's default lists more than one reply holds, and exits 8."""
    asked: List[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body["method"] != "tools/call":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"tools": []}})
        asked.append(body["params"])
        return httpx.Response(200, json=_rpc_tool_text(body["id"], '{"open_tasks": []}'))

    env = {ENV_URL: "https://api.example.com", ENV_API_KEY: "fake-test-aaaaaaaaaa"}
    for argv in (["tasks", "snapshot", "--json"], ["tasks", "snapshot", "--limit", "5", "--json"]):
        obj = AppContext(output_mode=OutputMode.TABLE, config_path=tmp_path / "none.toml", env=env,
                         transport=httpx.MockTransport(handler))
        assert CliRunner().invoke(cli, argv, obj=obj).exit_code == int(ExitCode.OK)

    sent = [json.dumps(params) for params in asked]
    assert f'"limit": {SNAPSHOT_DEFAULT_LIMIT}' in sent[0] and '"limit": 5}' in sent[-1]


def test_parse_call_params_types_and_file(tmp_path: Path):
    payload_file = tmp_path / "body.json"
    payload_file.write_text(json.dumps({"title": "From file", "priority": "low"}), encoding="utf-8")
    merged = parse_call_params(
        ["priority=high", "count:=3", 'tags:=["ci","bug"]', "flag:=true"],
        f"@{payload_file}",
    )
    assert merged == {"title": "From file", "priority": "high", "count": 3, "tags": ["ci", "bug"], "flag": True}


def test_retry_policy_429_retries_but_504_never_retries_mutations_or_reads_that_wait():
    calls: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        name = (body.get("params") or {}).get("name") or body.get("method")
        calls.append(name)
        if name == "run_action":
            return httpx.Response(504, json={"detail": "gateway timeout"})
        if name == "ping" and len(calls) < 3:
            return httpx.Response(503, headers={"Retry-After": "nan"})
        if name == "find_action" and calls.count("find_action") == 1:
            return httpx.Response(429, headers={"Retry-After": "0.1"})
        return httpx.Response(200, json=_rpc_tool_text(body["id"], json.dumps({"matches": []})))

    sleeps: List[float] = []
    with McpClient(
        "https://api.example.com", "fake-test-aaaaaaaaaa",
        transport=httpx.MockTransport(handler), sleep_fn=sleeps.append,
    ) as client:
        client.ping()
        assert calls.count("ping") == 3
        assert all(s > 0 for s in sleeps)
        client.find_action("board")
        assert calls.count("find_action") == 2
        with pytest.raises(TransientError, match="may already have run"):
            client.run_action("platform_create_task", {"title": "Once"})
        assert calls.count("run_action") == 1


def test_preflight_argument_size_bounds_read_and_write():
    transport = httpx.MockTransport(lambda _r: httpx.Response(200))
    with McpClient("https://api.example.com", "fake-test-aaaaaaaaaa", transport=transport) as client:
        with pytest.raises(PayloadTooLargeError):
            client.find_action("x" * (MAX_ARGUMENTS_CHARS + 10))
        with pytest.raises(PayloadTooLargeError):
            client.call_tool("run_action", {"action": "platform_create_task", "params": {"b": "x" * (MAX_WRITE_ARGUMENTS_CHARS + 10)}})


def test_truncation_exits_8_raw_succeeds_and_plain_text_is_valid_json_string(tmp_path: Path):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        action = (body.get("params") or {}).get("arguments", {}).get("action")
        if action == "big_action":
            return httpx.Response(200, json=_rpc_tool_text(body["id"], '{"items": [' + TRUNCATION_SUFFIX))
        return httpx.Response(200, json=_rpc_tool_text(body["id"], "Generated report ready."))

    runner = CliRunner()
    env = {ENV_URL: "https://api.example.com", ENV_API_KEY: "fake-test-aaaaaaaaaa"}
    transport = httpx.MockTransport(handler)

    # Truncated response exits 8 under --json (post-subcommand flag!) and never writes broken JSON.
    obj1 = AppContext(output_mode=OutputMode.TABLE, config_path=tmp_path / "none.toml", env=env, transport=transport)
    r1 = runner.invoke(cli, ["call", "big_action", "--json"], obj=obj1)
    assert r1.exit_code == int(ExitCode.TRUNCATED_RESPONSE)
    assert json.loads(r1.stdout)["code"] == "truncated_response"

    # --raw on truncated response succeeds (exit 0) and writes raw JSON-RPC payload!
    obj_raw = AppContext(output_mode=OutputMode.TABLE, config_path=tmp_path / "none.toml", env=env, transport=transport)
    r_raw = runner.invoke(cli, ["call", "big_action", "--raw"], obj=obj_raw)
    assert r_raw.exit_code == int(ExitCode.OK)
    assert "…(truncated)" in r_raw.stdout

    # Legitimate plain-text tool result emits a valid JSON string under --json!
    obj2 = AppContext(output_mode=OutputMode.TABLE, config_path=tmp_path / "none.toml", env=env, transport=transport)
    r2 = runner.invoke(cli, ["call", "text_action", "--json"], obj=obj2)
    assert r2.exit_code == int(ExitCode.OK)
    assert json.loads(r2.stdout) == "Generated report ready."


def test_find_actions_describe_call_waiting_transient_and_sigint_exit_codes(tmp_path: Path):
    tools = [
        {
            "name": "platform_board_snapshot",
            "description": "",  # empty description must not crash actions list
            "inputSchema": {"type": "object", "properties": {"status": {"type": "string"}}, "required": []},
            "annotations": {"readOnlyHint": True, "destructiveHint": False},
        },
        {
            "name": "platform_delete_task",
            "description": "Delete a task.",
            "inputSchema": {"type": "object", "properties": {"task_id": {"type": "integer"}}, "required": ["task_id"]},
            "annotations": {"readOnlyHint": False, "destructiveHint": True},
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["X-Automatos-Client"].startswith("cli/")
        body = json.loads(request.content.decode("utf-8"))
        if body["method"] == "tools/list":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"tools": tools}})
        params = body["params"]
        if params["name"] == "find_action":
            m = {"matches": [{"action": "platform_board_snapshot", "description": "Read the board."}]}
            return httpx.Response(200, json=_rpc_tool_text(body["id"], json.dumps(m)))
        action = params["arguments"]["action"]
        if action == "platform_delete_task":
            w = {"waiting_on_a_person": True, "approval_id": 42, "status": "pending", "action": action, "message": "Approve."}
            return httpx.Response(200, json=_rpc_tool_text(body["id"], json.dumps(w)))
        if action == "forbidden_action":
            return httpx.Response(200, json=_rpc_tool_text(body["id"], "That action isn't available to this key.", is_error=True))
        if action == "boom_504":
            return httpx.Response(504, json={"detail": "timeout"})
        if action == "interrupt_me":
            raise KeyboardInterrupt()
        return httpx.Response(200, json=_rpc_tool_text(body["id"], json.dumps({"id": 7, "title": "Ship CLI"})))

    runner = CliRunner()
    env = {ENV_URL: "https://api.example.com", ENV_API_KEY: "fake-test-aaaaaaaaaa"}
    transport = httpx.MockTransport(handler)

    def run(*args: str):
        obj = AppContext(output_mode=OutputMode.TABLE, config_path=tmp_path / "none.toml", env=env, transport=transport)
        return runner.invoke(cli, list(args), obj=obj)

    # actions list handles empty description & post-subcommand --json
    assert run("actions", "list").exit_code == 0
    r_list = run("actions", "list", "--read-only", "--json")
    assert r_list.exit_code == 0 and [t["name"] for t in json.loads(r_list.stdout)] == ["platform_board_snapshot"]

    # actions describe (missing action -> exit 1)
    assert run("actions", "describe", "platform_delete_task", "--json").exit_code == 0
    assert run("actions", "describe", "missing_action").exit_code == int(ExitCode.ACTION_ERROR)

    # find (-q prints matching action names) & call -q
    assert "platform_board_snapshot" in run("find", "board").stdout
    assert run("find", "board", "-q").stdout.strip() == "platform_board_snapshot"
    r_ok = run("call", "platform_create_task", "-p", "title=Ship CLI", "-q")
    assert r_ok.exit_code == 0 and r_ok.stdout.strip() == "7"

    # waiting_on_a_person -> exit 3 (and --raw emits raw JSON-RPC)
    r_wait = run("call", "platform_delete_task", "-p", "task_id:=7", "-q")
    assert r_wait.exit_code == int(ExitCode.WAITING_APPROVAL) and r_wait.stdout.strip() == "42"
    r_wait_raw = run("call", "platform_delete_task", "-p", "task_id:=7", "--raw")
    assert r_wait_raw.exit_code == int(ExitCode.WAITING_APPROVAL) and '"jsonrpc"' in r_wait_raw.stdout

    # isError -> exit 1, usage -> exit 2, 504 -> exit 7, SIGINT -> exit 130
    assert run("call", "forbidden_action").exit_code == int(ExitCode.ACTION_ERROR)
    assert run("call").exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert run("find", "board", "--limit", "26").exit_code == int(ExitCode.AUTH_OR_USAGE)
    r_504 = run("call", "boom_504")
    assert r_504.exit_code == int(ExitCode.TRANSIENT_ERROR) and "may already have run" in r_504.stderr
    assert run("call", "interrupt_me").exit_code == int(ExitCode.INTERRUPTED)

    # --category matches resource tokens (including plural/singular like tasks -> platform_delete_task) but not partial substrings.
    r_cat = run("actions", "list", "--category", "board", "--json")
    assert r_cat.exit_code == 0 and [t["name"] for t in json.loads(r_cat.stdout)] == ["platform_board_snapshot"]
    r_tasks = run("actions", "list", "--category", "tasks", "--json")
    assert r_tasks.exit_code == 0 and [t["name"] for t in json.loads(r_tasks.stdout)] == ["platform_delete_task"]
    r_cat_miss = run("actions", "list", "--category", "snap", "--json")
    assert r_cat_miss.exit_code == 0 and json.loads(r_cat_miss.stdout) == []


def test_call_chat_with_agent_defaults_to_120s_and_quiet_ignores_action_field(tmp_path: Path):
    seen_timeouts: List[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_timeouts.append(float(request.extensions.get("timeout", {}).get("read", 0.0)))
        body = json.loads(request.content.decode("utf-8"))
        if body["params"]["name"] == "chat_with_agent":
            return httpx.Response(200, json=_rpc_tool_text(body["id"], json.dumps({"reply": "ok"})))
        return httpx.Response(200, json=_rpc_tool_text(body["id"], json.dumps({"message": "Done", "action": "platform_update_task"})))

    runner = CliRunner()
    env = {ENV_URL: "https://api.example.com", ENV_API_KEY: "fake-test-aaaaaaaaaa"}
    transport = httpx.MockTransport(handler)
    r_chat = runner.invoke(
        cli, ["call", "chat_with_agent", "-p", "agent_id=a1", "-p", "message=hi"],
        obj=AppContext(output_mode=OutputMode.TABLE, config_path=tmp_path / "n.toml", env=env, transport=transport),
    )
    assert r_chat.exit_code == 0 and seen_timeouts[-1] == 120.0

    r_q = runner.invoke(
        cli, ["call", "platform_update_task", "-q"],
        obj=AppContext(output_mode=OutputMode.TABLE, config_path=tmp_path / "n.toml", env=env, transport=transport),
    )
    assert r_q.exit_code == 0 and r_q.stdout.strip() == ""


def test_actions_list_category_inflection_and_partial_prefix_rejection(tmp_path: Path):
    tool_names = [
        "platform_list_watches",
        "platform_get_watch",
        "platform_list_policies",
        "platform_create_policy",
        "platform_list_memories",
        "platform_store_memory",
        "platform_list_marketplace_categories",
        "platform_get_category",
        "platform_list_statuses",
        "platform_update_task_status",
        "platform_list_documents",
        "platform_read_document",
        "platform_list_deliverables",
        "workspace_read_file",
        "list_approvals",
        "platform_board_snapshot",
    ]
    tools = [{"name": n, "description": n, "annotations": {"readOnlyHint": True}} for n in tool_names]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"tools": tools}})

    runner = CliRunner()
    env = {ENV_URL: "https://api.example.com", ENV_API_KEY: "fake-test-aaaaaaaaaa"}
    transport = httpx.MockTransport(handler)

    def listed(category: str) -> List[str]:
        obj = AppContext(output_mode=OutputMode.TABLE, config_path=tmp_path / "n.toml", env=env, transport=transport)
        res = runner.invoke(cli, ["actions", "list", "--category", category, "--json"], obj=obj)
        assert res.exit_code == 0, res.output
        return [t["name"] for t in json.loads(res.stdout)]

    assert listed("watches") == ["platform_list_watches", "platform_get_watch"]
    assert listed("watch") == ["platform_list_watches", "platform_get_watch"]
    assert listed("policies") == ["platform_list_policies", "platform_create_policy"]
    assert listed("policy") == ["platform_list_policies", "platform_create_policy"]
    assert listed("memories") == ["platform_list_memories", "platform_store_memory"]
    assert listed("memory") == ["platform_list_memories", "platform_store_memory"]
    assert listed("categories") == ["platform_list_marketplace_categories", "platform_get_category"]
    assert listed("category") == ["platform_list_marketplace_categories", "platform_get_category"]
    assert listed("statuses") == ["platform_list_statuses", "platform_update_task_status"]
    assert listed("status") == ["platform_list_statuses", "platform_update_task_status"]
    assert listed("docs") == ["platform_list_documents", "platform_read_document"]
    assert listed("deliverables") == ["platform_list_deliverables"]
    assert listed("workspace") == ["workspace_read_file"]
    assert listed("approvals") == ["list_approvals"]
    for partial in ("boa", "plat", "p"):
        assert listed(partial) == []
