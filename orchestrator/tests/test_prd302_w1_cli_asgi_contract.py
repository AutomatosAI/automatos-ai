"""PRD-302 US-302-05 — in-process ASGI contract tests driving the real ``automatos`` CLI
against the real FastAPI ``POST /api/v1/mcp`` route, real Postgres, and real scoped server keys.

Note: runs in the orchestrator test environment without installing ``automatos-cli``; relies on
``click`` (via ``uvicorn`` in ``requirements.lock``) and ``httpx`` (in ``requirements-dev.lock``).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest
from click.testing import CliRunner

# Allow running under orchestrator pytest without installing clients/automatos-cli globally.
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

BOARD_READ = ("mcp:connect", "tasks:read")
BOARD_RW = ("mcp:connect", "tasks:read", "tasks:write")
NO_CONNECT = ("tasks:read",)


@pytest.fixture(scope="module")
def engine():
    from sqlalchemy import create_engine
    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def workspace(new_session):
    ws = make_workspace(new_session, "prd302-w1-cli")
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


def _invoke(transport, tmp_path: Path, key: str, *args: str, url: str = "http://testserver"):
    runner = CliRunner()
    obj = AppContext(
        output_mode=OutputMode.TABLE,
        config_path=tmp_path / "config.toml",
        env={ENV_URL: url, ENV_API_KEY: key},
        allow_insecure_http=True,
        transport=transport,
    )
    return runner.invoke(cli, list(args), obj=obj)


def test_cli_reports_404_when_mcp_disabled_and_401_403_on_bad_keys(
    new_session, workspace, mcp_transport, monkeypatch, tmp_path,
):
    from config import config

    good = mint_server_key(new_session, workspace, BOARD_READ)
    no_conn = mint_server_key(new_session, workspace, NO_CONNECT)

    monkeypatch.setattr(config, "MCP_SERVER_ENABLED", False)
    r404 = _invoke(mcp_transport, tmp_path, good["key"], "auth", "status")
    assert r404.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert "404" in r404.stderr

    monkeypatch.setattr(config, "MCP_SERVER_ENABLED", True)
    bad_key = good["key"][:-6] + ("000000" if not good["key"].endswith("000000") else "111111")
    r401 = _invoke(mcp_transport, tmp_path, bad_key, "auth", "status")
    assert r401.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert "401" in r401.stderr

    r403 = _invoke(mcp_transport, tmp_path, no_conn["key"], "auth", "status")
    assert r403.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert "403" in r403.stderr


def test_cli_auth_status_actions_list_find_and_scoped_calls(
    new_session, workspace, mcp_transport, tmp_path,
):
    read_key = mint_server_key(new_session, workspace, BOARD_READ)["key"]
    rw_key = mint_server_key(new_session, workspace, BOARD_RW)["key"]

    # 1. auth status succeeds without echoing the key.
    st = _invoke(mcp_transport, tmp_path, read_key, "--json", "auth", "status")
    assert st.exit_code == 0, st.stderr
    st_data = json.loads(st.stdout)
    assert st_data["reachable"] is True and st_data["callable_tools"] >= 3
    assert read_key not in st.stdout

    # 2. actions list shows tasks:read actions and no tasks:write actions.
    al = _invoke(mcp_transport, tmp_path, read_key, "--json", "actions", "list")
    assert al.exit_code == 0, al.stderr
    names = {t["name"] for t in json.loads(al.stdout)}
    assert "platform_board_snapshot" in names
    assert "platform_create_task" not in names

    # 3. find works end-to-end (with post-subcommand --json too).
    fn = _invoke(mcp_transport, tmp_path, read_key, "find", "list tasks on the board", "--json")
    assert fn.exit_code == 0, fn.stderr
    matches = json.loads(fn.stdout).get("matches", [])
    assert any(m["action"] in ("platform_list_tasks", "platform_board_snapshot") for m in matches)

    # 4. Calling a write action with a read-only key returns isError -> exit 1 (no side effects).
    denied = _invoke(mcp_transport, tmp_path, read_key, "call", "platform_create_task", "-p", "title=Should Fail")
    assert denied.exit_code == int(ExitCode.ACTION_ERROR)

    # 5. Calling create_task with tasks:write succeeds, and delete_task pauses with waiting_on_a_person -> exit 3!
    created = _invoke(
        mcp_transport, tmp_path, rw_key, "-q", "call", "platform_create_task",
        "-p", "title=From CLI", "-p", "description=Created via ASGI contract test",
    )
    assert created.exit_code == 0, created.stderr
    task_ref = created.stdout.strip()
    assert task_ref

    deleted = _invoke(mcp_transport, tmp_path, rw_key, "-q", "call", "platform_delete_task", "-p", f"task_id={task_ref}")
    assert deleted.exit_code == int(ExitCode.WAITING_APPROVAL), deleted.stderr
    assert deleted.stdout.strip().isdigit()
    assert "waiting for a person" in deleted.stderr
