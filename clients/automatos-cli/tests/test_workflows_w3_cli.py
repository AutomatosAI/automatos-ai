"""PRD-324 Wave 3 (US-304) CLI tests: ``workflows triggers list`` and ``signals list|send``."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from click.testing import CliRunner

from automatos_cli.context import AppContext
from automatos_cli.exit_codes import ExitCode
from automatos_cli.main import cli
from automatos_cli.output import OutputMode
from automatos_cli.session import HumanSession, save_sessions

DEF_ID = "77777777-7777-4777-8777-777777777777"
RUN_ID = "99999999-9999-4999-8999-999999999999"
WS_ID = "88888888-8888-4888-8888-888888888888"


def _save_human(config_path: Path, token: str = "ams_wf_w3_test_token") -> None:
    sess_path = config_path.parent / "session.json"
    save_sessions(
        {
            "default": HumanSession(
                profile="default",
                url="https://auto.example.com",
                mode="oidc_broker",
                session_token=token,
                email="operator@example.com",
                workspace_id=WS_ID,
            )
        },
        sess_path,
        env={},
    )


def _invoke(
    args: List[str],
    *,
    transport: httpx.BaseTransport,
    config_path: Path,
    mode: OutputMode = OutputMode.JSON,
    stdin_text: Optional[str] = None,
):
    runner = CliRunner()
    ctx = AppContext(config_path=config_path, env={}, transport=transport, output_mode=mode)
    return runner.invoke(cli, args, input=stdin_text, obj=ctx, catch_exceptions=False)


def test_triggers_list_json_quiet_and_table(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    seen: List[Tuple[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((req.method, req.url.path))
        return httpx.Response(
            200,
            json={
                "triggers": [
                    {
                        "definition_id": DEF_ID,
                        "name": "incident-triage",
                        "title": "Incident triage",
                        "sort": "event",
                        "on": True,
                        "says": "When alert.fired arrives",
                        "source": "alertmanager",
                        "event_type": "alert.fired",
                        "signature_profile": None,
                        "address": None,
                        "problem": None,
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    res_json = _invoke(["workflows", "triggers", "list", "--json"], transport=transport, config_path=cfg)
    assert res_json.exit_code == ExitCode.OK
    assert seen[0] == ("GET", "/api/workflow-definitions/triggers")
    data = json.loads(res_json.stdout)
    assert len(data["triggers"]) == 1
    assert data["triggers"][0]["source"] == "alertmanager"

    res_quiet = _invoke(["workflows", "triggers", "list", "-q"], transport=transport, config_path=cfg)
    assert res_quiet.exit_code == ExitCode.OK
    assert res_quiet.stdout.strip() == DEF_ID

    res_table = _invoke(["workflows", "triggers", "list"], transport=transport, config_path=cfg, mode=OutputMode.TABLE)
    assert res_table.exit_code == ExitCode.OK
    assert "incident-triage" in res_table.stdout
    assert "alertmanager" in res_table.stdout
    assert "alert.fired" in res_table.stdout


def test_signals_list_filters_json_quiet_and_table(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    seen: List[Tuple[str, str, Dict[str, str]]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((req.method, req.url.path, dict(req.url.params)))
        return httpx.Response(
            200,
            json={
                "waiters": [
                    {
                        "id": "wait-101",
                        "run_id": RUN_ID,
                        "step_id": "wait-reply",
                        "source": "crm",
                        "event_type": "ticket.replied",
                        "correlation_key": "TKT-42",
                        "status": "waiting",
                        "expires_at": "2026-12-30T12:00:00Z",
                        "created_at": "2026-12-29T12:00:00Z",
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    res_json = _invoke(
        ["workflows", "signals", "list", "--run-id", RUN_ID, "--event", "ticket.replied", "--status", "waiting", "--json"],
        transport=transport,
        config_path=cfg,
    )
    assert res_json.exit_code == ExitCode.OK
    assert seen[0] == (
        "GET",
        "/api/workflow-signals/waiters",
        {"run_id": RUN_ID, "event_type": "ticket.replied", "status": "waiting"},
    )
    assert json.loads(res_json.stdout)["waiters"][0]["correlation_key"] == "TKT-42"

    res_quiet = _invoke(["workflows", "signals", "list", "-q"], transport=transport, config_path=cfg)
    assert res_quiet.exit_code == ExitCode.OK
    assert res_quiet.stdout.strip() == "wait-101"

    res_table = _invoke(["workflows", "signals", "list"], transport=transport, config_path=cfg, mode=OutputMode.TABLE)
    assert res_table.exit_code == ExitCode.OK
    assert "wait-101" in res_table.stdout
    assert "TKT-42" in res_table.stdout
    assert "waiting" in res_table.stdout

    res_bad_run = _invoke(["workflows", "signals", "list", "--run-id", "not-a-uuid"], transport=transport, config_path=cfg)
    assert res_bad_run.exit_code == ExitCode.AUTH_OR_USAGE
    assert "uuid" in res_bad_run.output.lower()


def test_signals_send_inline_file_and_table(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    payload_file = tmp_path / "signal.json"
    payload_file.write_text('{"approved": true, "note": "ok"}', encoding="utf-8")
    seen: List[Tuple[str, str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((req.method, req.url.path, json.loads(req.content.decode())))
        return httpx.Response(
            200,
            json={"ok": True, "matched": True, "buffered": False, "run_id": RUN_ID, "step_id": "wait-reply"},
        )

    transport = httpx.MockTransport(handler)
    res_file = _invoke(
        [
            "workflows",
            "signals",
            "send",
            "--event",
            "ticket.replied",
            "--key",
            "TKT-42",
            "--payload",
            f"@{payload_file}",
            "--source",
            "crm",
            "--json",
        ],
        transport=transport,
        config_path=cfg,
    )
    assert res_file.exit_code == ExitCode.OK
    assert seen[0] == (
        "POST",
        "/api/workflow-signals/send",
        {
            "event_type": "ticket.replied",
            "correlation_key": "TKT-42",
            "payload": {"approved": True, "note": "ok"},
            "source": "crm",
        },
    )
    assert json.loads(res_file.stdout)["matched"] is True

    res_inline = _invoke(
        ["workflows", "signals", "send", "--event", "ping", "--key", "K1", "--payload", '{"n":1}'],
        transport=transport,
        config_path=cfg,
        mode=OutputMode.TABLE,
    )
    assert res_inline.exit_code == ExitCode.OK
    assert "matched" in res_inline.stdout
    assert "wait-reply" in res_inline.stdout
    assert seen[1][2] == {"event_type": "ping", "correlation_key": "K1", "payload": {"n": 1}}

    res_blank = _invoke(
        ["workflows", "signals", "send", "--event", "   ", "--key", "K1"],
        transport=transport,
        config_path=cfg,
    )
    assert res_blank.exit_code == ExitCode.AUTH_OR_USAGE
    assert "empty" in res_blank.output.lower()
