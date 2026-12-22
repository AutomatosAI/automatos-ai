"""PRD-302 Wave 2 — in-process ASGI contract tests for curated verbs & approval waiting
against real FastAPI ``POST /api/v1/mcp``, real Postgres, and real scoped server keys.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest
from click.testing import CliRunner

_CLI_SRC = Path(__file__).resolve().parents[2] / "clients" / "automatos-cli" / "src"
if str(_CLI_SRC) not in sys.path:
    sys.path.insert(0, str(_CLI_SRC))

from automatos_cli.config import ENV_API_KEY, ENV_URL  # noqa: E402
from automatos_cli.context import AppContext  # noqa: E402
from automatos_cli.exit_codes import ExitCode  # noqa: E402
from automatos_cli.main import cli  # noqa: E402
from automatos_cli.output import OutputMode  # noqa: E402
from tests.helpers_prd299 import (  # noqa: E402
    WORKSPACE_TABLES,
    drop_workspace,
    make_workspace,
    mint_server_key,
    route_client,
)

FULL_DEV_SCOPES = (
    "mcp:connect", "tasks:read", "tasks:write", "approvals:read",
    "agents:read", "documents:read", "memory:read",
)
NO_APPROVALS_SCOPES = ("mcp:connect", "tasks:read", "tasks:write")


@pytest.fixture(scope="module")
def engine():
    from sqlalchemy import create_engine
    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def workspace(new_session):
    ws = make_workspace(new_session, "prd302-w2-cli")
    yield ws
    drop_workspace(new_session, ws, tables=("approval_grants", *WORKSPACE_TABLES))


@pytest.fixture
def mcp_transport(monkeypatch):
    tc = route_client(monkeypatch)

    def forward(req: httpx.Request) -> httpx.Response:
        path = req.url.raw_path.decode("ascii")
        resp = tc.request(req.method, path, content=req.content, headers=dict(req.headers))
        return httpx.Response(resp.status_code, headers=dict(resp.headers), content=resp.content)

    try:
        yield httpx.MockTransport(forward)
    finally:
        tc.close()


def _invoke(transport, tmp_path: Path, key: str, *args: str):
    runner = CliRunner()
    obj = AppContext(
        output_mode=OutputMode.TABLE,
        config_path=tmp_path / "config.toml",
        env={ENV_URL: "http://testserver", ENV_API_KEY: key},
        allow_insecure_http=True,
        transport=transport,
    )
    return runner.invoke(cli, list(args), obj=obj)


def test_curated_tasks_agents_docs_memory_and_approval_wait_precheck(
    new_session, workspace, mcp_transport, tmp_path,
):
    dev_key = mint_server_key(new_session, workspace, FULL_DEV_SCOPES)["key"]
    narrow_key = mint_server_key(new_session, workspace, NO_APPROVALS_SCOPES)["key"]

    # 1. Create, get, move, and list a board task through curated verbs.
    r_create = _invoke(
        mcp_transport, tmp_path, dev_key,
        "tasks", "create", "--title", "Wave 2 Task", "--description", "Created via tasks create", "-q",
    )
    assert r_create.exit_code == 0, r_create.stderr
    task_ref = r_create.stdout.strip()
    assert task_ref

    r_move = _invoke(
        mcp_transport, tmp_path, dev_key,
        "tasks", "move", task_ref, "--status", "blocked", "--blocked-reason", "waiting on review", "--json",
    )
    assert r_move.exit_code == 0, r_move.stderr

    r_list = _invoke(mcp_transport, tmp_path, dev_key, "tasks", "list", "--json")
    assert r_list.exit_code == 0, r_list.stderr
    assert "Wave 2 Task" in r_list.stdout

    # 2. Agents, docs, and memory curated reads succeed.
    assert _invoke(mcp_transport, tmp_path, dev_key, "agents", "list", "--json").exit_code == 0
    assert _invoke(mcp_transport, tmp_path, dev_key, "docs", "list", "--json").exit_code == 0
    assert _invoke(mcp_transport, tmp_path, dev_key, "memory", "profiles", "--json").exit_code == 0

    # 3. Narrow key without approvals:read is refused UPFRONT (exit 2) before executing --wait!
    r_refused = _invoke(
        mcp_transport, tmp_path, narrow_key,
        "call", "platform_delete_task", "-p", f"task_id={task_ref}", "--wait",
    )
    assert r_refused.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert "approvals:read" in r_refused.stderr

    # 4. Raising an approval without --wait exits 3, and `approvals list --mine` + `approvals get` read it cleanly!
    r_del = _invoke(mcp_transport, tmp_path, dev_key, "call", "platform_delete_task", "-p", f"task_id={task_ref}", "-q")
    assert r_del.exit_code == int(ExitCode.WAITING_APPROVAL), r_del.stderr
    approval_id = r_del.stdout.strip()
    assert approval_id.isdigit()

    r_ap_list = _invoke(mcp_transport, tmp_path, dev_key, "approvals", "list", "--mine", "--json")
    assert r_ap_list.exit_code == 0, r_ap_list.stderr
    assert any(str(a["id"]) == approval_id for a in json.loads(r_ap_list.stdout).get("approvals", []))

    r_ap_get = _invoke(mcp_transport, tmp_path, dev_key, "approvals", "get", approval_id, "--json")
    assert r_ap_get.exit_code == 0, r_ap_get.stderr
    ap_data = json.loads(r_ap_get.stdout)
    ap_view = ap_data["approval"]
    assert ap_view["status"] == "pending" and ap_view["yours"] is True

    # 5. Simulate human denial in DB and verify `approvals wait` unwraps {"approval": ...} and exits 4!
    from sqlalchemy import text
    with new_session() as db:
        db.execute(
            text("UPDATE approval_grants SET status = 'denied', revoked_at = now() WHERE id = :aid"),
            {"aid": int(approval_id)},
        )
        db.commit()
    r_wait = _invoke(mcp_transport, tmp_path, dev_key, "approvals", "wait", approval_id, "--interval", "0.1", "--json")
    assert r_wait.exit_code == int(ExitCode.APPROVAL_DENIED), r_wait.stderr
    assert json.loads(r_wait.stdout)["status"] == "denied"
