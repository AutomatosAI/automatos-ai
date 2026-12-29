"""PRD-324 Wave 1 (US-104) CLI tests: ``automatos workflows validate`` and ``simulate``."""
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
WS_ID = "88888888-8888-4888-8888-888888888888"

SAMPLE_YAML = """name: order-triage
title: Order triage
about: "Order ${order_id}"
facts:
  order_id: text
  total: number
steps:
  - id: shape-order
    title: Compute totals
    transform:
      sets:
        is_big: "total >= 500"
    gives:
      is_big: yes/no
"""


def _save_human(config_path: Path, token: str = "ams_wf_test_secret_token") -> Path:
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
    return sess_path


def _invoke(
    args: List[str],
    *,
    transport: httpx.BaseTransport,
    config_path: Path,
    mode: OutputMode = OutputMode.JSON,
    env: Optional[Dict[str, str]] = None,
):
    runner = CliRunner()
    ctx = AppContext(
        config_path=config_path,
        env=env if env is not None else {},
        transport=transport,
        output_mode=mode,
    )
    return runner.invoke(cli, args, obj=ctx, catch_exceptions=False)


def test_validate_valid_yaml_json_and_table(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    wf_file = tmp_path / "order.yaml"
    wf_file.write_text(SAMPLE_YAML, encoding="utf-8")
    seen: List[Tuple[str, str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((req.method, req.url.path, json.loads(req.content.decode())))
        return httpx.Response(
            200,
            json={
                "picture": {
                    "head": {"name": "order-triage", "title": "Order triage"},
                    "cards": [{"id": "shape-order"}, {"id": "notify"}],
                },
                "problem": None,
            },
        )

    transport = httpx.MockTransport(handler)
    res_json = _invoke(["workflows", "validate", str(wf_file), "--json"], transport=transport, config_path=cfg)
    assert res_json.exit_code == ExitCode.OK
    data = json.loads(res_json.output)
    assert data == {
        "valid": True,
        "file": str(wf_file),
        "name": "order-triage",
        "title": "Order triage",
        "steps": 2,
        "problem": None,
    }
    assert seen[0][0] == "POST"
    assert seen[0][1] == "/api/workflow-definitions/picture"
    assert seen[0][2] == {"source": SAMPLE_YAML}

    res_table = _invoke(
        ["workflows", "validate", str(wf_file)],
        transport=transport,
        config_path=cfg,
        mode=OutputMode.TABLE,
    )
    assert res_table.exit_code == ExitCode.OK
    assert "order-triage" in res_table.output
    assert "2" in res_table.output


def test_validate_invalid_yaml_exits_nonzero_with_line_number(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    wf_file = tmp_path / "bad.yaml"
    wf_file.write_text("name: broken\nsteps: []\n", encoding="utf-8")

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "picture": None,
                "problem": {"message": "A workflow needs at least one step.", "line": 2},
            },
        )

    transport = httpx.MockTransport(handler)
    res_json = _invoke(["workflows", "validate", str(wf_file), "--json"], transport=transport, config_path=cfg)
    assert res_json.exit_code == ExitCode.ACTION_ERROR
    payload = json.loads(res_json.stdout)
    assert payload["valid"] is False
    assert payload["problem"]["line"] == 2
    assert "Line 2:" in res_json.stderr

    res_table = _invoke(
        ["workflows", "validate", str(wf_file)],
        transport=transport,
        config_path=cfg,
        mode=OutputMode.TABLE,
    )
    assert res_table.exit_code == ExitCode.ACTION_ERROR
    assert "Line 2: A workflow needs at least one step." in res_table.stderr


def test_validate_missing_and_empty_files(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    transport = httpx.MockTransport(lambda _req: httpx.Response(500))

    empty = tmp_path / "empty.yaml"
    empty.write_text("   \n", encoding="utf-8")
    res_empty = _invoke(["workflows", "validate", str(empty)], transport=transport, config_path=cfg)
    assert res_empty.exit_code == ExitCode.AUTH_OR_USAGE
    assert "empty" in res_empty.output.lower()

    res_missing = _invoke(["workflows", "validate", str(tmp_path / "nope.yaml")], transport=transport, config_path=cfg)
    assert res_missing.exit_code == ExitCode.AUTH_OR_USAGE
    assert "not found" in res_missing.output.lower()


def _simulate_handler(seen: List[Tuple[str, str, Any]]):
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode())
        seen.append((req.method, req.url.path, body))
        return httpx.Response(
            200,
            json={
                "ran": ["shape-order", "escalate"],
                "skipped": ["auto-close"],
                "transforms": {"shape-order": {"is_big": True, "grand_total": 612.5}},
                "questions": [
                    {
                        "path": "shape-order.is_big",
                        "label": "is big",
                        "values": [{"value": True, "says": "yes"}, {"value": False, "says": "no"}],
                        "taken": True,
                    }
                ],
            },
        )
    return handler


def test_simulate_local_file_json_with_facts_and_transforms(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    wf_file = tmp_path / "order.yaml"
    wf_file.write_text(SAMPLE_YAML, encoding="utf-8")
    seen: List[Tuple[str, str, Any]] = []
    transport = httpx.MockTransport(_simulate_handler(seen))
    res = _invoke(
        [
            "workflows",
            "simulate",
            str(wf_file),
            "--facts",
            '{"order_id": "ORD-1", "total": 100}',
            "--fact",
            "total:=612.5",
            "--fact",
            "note=vip",
            "--json",
        ],
        transport=transport,
        config_path=cfg,
    )
    assert res.exit_code == ExitCode.OK
    assert seen[0] == (
        "POST",
        "/api/workflow-definitions/path",
        {"source": SAMPLE_YAML, "given": {"order_id": "ORD-1", "total": 612.5, "note": "vip"}},
    )
    payload = json.loads(res.stdout)
    assert payload["ran"] == ["shape-order", "escalate"]
    assert payload["skipped"] == ["auto-close"]
    assert payload["transforms"] == {"shape-order": {"is_big": True, "grand_total": 612.5}}


def test_simulate_local_file_table_output(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    wf_file = tmp_path / "order.yaml"
    wf_file.write_text(SAMPLE_YAML, encoding="utf-8")
    seen: List[Tuple[str, str, Any]] = []
    transport = httpx.MockTransport(_simulate_handler(seen))
    res_table = _invoke(
        ["workflows", "simulate", str(wf_file), "--fact", "total:=612.5"],
        transport=transport,
        config_path=cfg,
        mode=OutputMode.TABLE,
    )
    assert res_table.exit_code == ExitCode.OK
    assert "Execution path (2): shape-order, escalate" in res_table.stdout
    assert "Skipped (1): auto-close" in res_table.stdout
    assert "Transform outputs:" in res_table.stdout
    assert '"grand_total": 612.5' in res_table.stdout


def test_simulate_by_definition_id_computes_skipped_and_quiet(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    seen: List[Tuple[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((req.method, req.url.path))
        if req.method == "GET":
            return httpx.Response(
                200,
                json={
                    "id": DEF_ID,
                    "source": SAMPLE_YAML,
                    "picture": {"cards": [{"id": "shape-order"}, {"id": "fast-lane"}, {"id": "manual-review"}]},
                },
            )
        return httpx.Response(
            200,
            json={
                "ran": ["shape-order", "fast-lane"],
                "outputs": {"shape-order": {"is_big": False}},
                "questions": [],
            },
        )

    transport = httpx.MockTransport(handler)
    res_json = _invoke(
        ["workflows", "simulate", DEF_ID, "--json"],
        transport=transport,
        config_path=cfg,
    )
    assert res_json.exit_code == ExitCode.OK
    assert seen == [
        ("GET", f"/api/workflow-definitions/{DEF_ID}"),
        ("POST", "/api/workflow-definitions/path"),
    ]
    data = json.loads(res_json.stdout)
    assert data["ran"] == ["shape-order", "fast-lane"]
    assert data["skipped"] == ["manual-review"]
    assert data["transforms"] == {"shape-order": {"is_big": False}}

    res_quiet = _invoke(
        ["workflows", "simulate", DEF_ID, "-q"],
        transport=transport,
        config_path=cfg,
    )
    assert res_quiet.exit_code == ExitCode.OK
    assert res_quiet.stdout.strip().splitlines() == ["shape-order", "fast-lane"]


def test_simulate_rejects_missing_file_and_invalid_id(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    transport = httpx.MockTransport(lambda _req: httpx.Response(500))

    res_missing = _invoke(["workflows", "simulate", "missing.yaml"], transport=transport, config_path=cfg)
    assert res_missing.exit_code == ExitCode.AUTH_OR_USAGE
    assert "not found" in res_missing.output.lower()

    res_bad_id = _invoke(["workflows", "simulate", "not-a-uuid"], transport=transport, config_path=cfg)
    assert res_bad_id.exit_code == ExitCode.AUTH_OR_USAGE
    assert "uuid" in res_bad_id.output.lower()


def test_simulate_surfaces_422_error(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    wf_file = tmp_path / "invalid.yaml"
    wf_file.write_text("bad: true\n", encoding="utf-8")

    transport = httpx.MockTransport(
        lambda _req: httpx.Response(422, json={"detail": "Line 1: Unknown field 'bad'."})
    )
    res = _invoke(["workflows", "simulate", str(wf_file)], transport=transport, config_path=cfg)
    assert res.exit_code == ExitCode.ACTION_ERROR
    assert "Line 1: Unknown field 'bad'." in res.output
