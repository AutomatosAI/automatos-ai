"""PRD-321 & v0.4.0 CLI tests: ``auth status --user`` and full ``automatos pdlc`` command tree."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs

import httpx
import pytest
from click.testing import CliRunner

from automatos_cli import __version__
from automatos_cli.context import AppContext
from automatos_cli.exit_codes import ExitCode
from automatos_cli.main import cli
from automatos_cli.output import OutputMode
from automatos_cli.session import HumanSession, save_sessions

APP_ID = "11111111-1111-4111-8111-111111111111"
RUN_ID = "22222222-2222-4222-8222-222222222222"
RELEASE_ID = "33333333-3333-4333-8333-333333333333"
PROPOSAL_ID = "44444444-4444-4444-8444-444444444444"
ROOM_ID = "55555555-5555-4555-8555-555555555555"
LINK_ID = "66666666-6666-4666-8666-666666666666"
DEF_ID = "77777777-7777-4777-8777-777777777777"
WS_ID = "88888888-8888-4888-8888-888888888888"
COMMIT_SHA = "a" * 40
DIGEST = "sha256:" + ("b" * 64)


def _save_human(config_path: Path, token: str = "ams_pdlc_test_secret_token") -> Path:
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


def _sample_change_proof(run_id: str = RUN_ID, kind: str = "prove_pr") -> Dict[str, Any]:
    return {
        "run_id": run_id,
        "workflow_kind": kind,
        "state": "done",
        "outcome": "succeeded",
        "repo": "acme/payments",
        "pull": 42,
        "commit": COMMIT_SHA,
        "branch": "main",
        "pr_url": "https://github.com/acme/payments/pull/42",
        "risk": {"tier": "standard"},
        "check": {"outcome": "passed"},
        "github_check": {"posted": True},
        "releases": [],
        "incidents": [],
    }


def _sample_release(release_id: str = RELEASE_ID, status: str = "released") -> Dict[str, Any]:
    return {
        "id": release_id,
        "app_id": APP_ID,
        "app_name": "payments-api",
        "repository": "acme/payments",
        "status": status,
        "commit_sha": COMMIT_SHA,
        "image_digest": DIGEST,
        "image_ref": f"ghcr.io/acme/payments@{DIGEST}",
        "provenance_verified": True,
        "source_run_id": RUN_ID,
        "release_run_id": RUN_ID,
        "change_proposal_id": PROPOSAL_ID,
        "rollback_proposal_id": None,
        "released_at": "2026-12-26T00:00:00Z",
        "rolled_back_at": None,
        "incidents": [],
    }


def _make_pdlc_transport(
    seen: List[Tuple[str, str, Dict[str, List[str]], Any]],
    *,
    release_409: bool = False,
) -> httpx.MockTransport:
    def _release_handler(_payload: Any) -> httpx.Response:
        if release_409:
            return httpx.Response(
                409,
                json={
                    "detail": {
                        "message": "Workflow 'release-a-build' v1 requires a second person to confirm.",
                        "needs_confirmation": True,
                        "definition_id": DEF_ID,
                        "version": 1,
                    }
                },
            )
        return httpx.Response(201, json=_sample_change_proof(kind="release_build"))

    routes = {
        ("GET", "/api/v1/auth/cli/whoami"): lambda _p: httpx.Response(
            200,
            json={"user_id": 7, "email": "operator@example.com", "workspace_id": WS_ID, "role": "owner"},
        ),
        ("GET", "/api/v1/pdlc/changes/status"): lambda _p: httpx.Response(
            200,
            json={
                "enabled": True,
                "module_id": "automatos.pdlc",
                "source": "module",
                "reason": None,
                "sandboxes_enabled": True,
                "webhook_triggers_allowed": False,
                "workflow": {"installed": True, "version": 2, "waits_for_confirmation": False},
                "ticket_workflow": {"installed": True, "version": 1, "waits_for_confirmation": True},
                "release_workflow": {"installed": False, "version": None, "waits_for_confirmation": False},
            },
        ),
        ("GET", "/api/v1/pdlc/apps"): lambda _p: httpx.Response(
            200,
            json={
                "items": [
                    {"id": APP_ID, "name": "payments-api", "repository": "acme/payments", "folder": ".", "default_branch": "main", "level": "releasable"}
                ],
                "total": 1,
            },
        ),
        ("GET", f"/api/v1/pdlc/apps/{APP_ID}"): lambda _p: httpx.Response(
            200,
            json={"id": APP_ID, "name": "payments-api", "repository": "acme/payments", "level": "releasable"},
        ),
        ("POST", "/api/v1/pdlc/apps/detect"): lambda p: httpx.Response(
            200,
            json={"repository": p["repository"], "folder": p["folder"], "branch": p["branch"], "check_command": "pytest"},
        ),
        ("GET", f"/api/v1/pdlc/apps/{APP_ID}/protection"): lambda _p: httpx.Response(
            200,
            json={"app_id": APP_ID, "protected": True, "required_checks": ["automatos/main"]},
        ),
        ("POST", f"/api/v1/pdlc/apps/{APP_ID}/verify-traceable"): lambda _p: httpx.Response(
            200,
            json={"status": "completed", "run_id": RUN_ID, "verified": True, "promoted": True, "app": {"id": APP_ID, "level": "traceable"}, "check": {"outcome": "passed"}},
        ),
        ("POST", f"/api/v1/pdlc/apps/{APP_ID}/verify-releasable"): lambda _p: httpx.Response(
            200,
            json={"verified": True, "promoted": True, "reasons": [], "checks": {"executor": True}, "app": {"id": APP_ID, "level": "releasable"}},
        ),
        ("GET", "/api/v1/pdlc/changes"): lambda _p: httpx.Response(
            200,
            json={
                "items": [
                    {"run_id": RUN_ID, "workflow_kind": "prove_pr", "state": "done", "repo": "acme/payments", "pull": 42, "risk_tier": "standard", "check_outcome": "passed"}
                ],
                "total": 1,
            },
        ),
        ("GET", f"/api/v1/pdlc/changes/{RUN_ID}"): lambda _p: httpx.Response(200, json=_sample_change_proof()),
        ("POST", "/api/v1/pdlc/changes/prove"): lambda _p: httpx.Response(201, json=_sample_change_proof()),
        ("POST", "/api/v1/pdlc/changes/from-ticket"): lambda _p: httpx.Response(201, json=_sample_change_proof(kind="ticket_to_merge")),
        ("POST", f"/api/v1/pdlc/changes/{RUN_ID}/release"): _release_handler,
        ("GET", "/api/v1/pdlc/releases"): lambda _p: httpx.Response(200, json={"items": [_sample_release()], "total": 1}),
        ("GET", f"/api/v1/pdlc/releases/{RELEASE_ID}"): lambda _p: httpx.Response(200, json=_sample_release()),
        ("POST", f"/api/v1/pdlc/releases/{RELEASE_ID}/rollback"): lambda p: httpx.Response(
            200,
            json={**_sample_release(status="rolled_back"), "rollback_proposal_id": p["rollback_proposal_id"]},
        ),
        ("GET", "/api/v1/pdlc/incidents/context"): lambda _p: httpx.Response(
            200,
            json={
                "room_id": ROOM_ID,
                "task_id": None,
                "items": [
                    {
                        "link_id": LINK_ID,
                        "run_id": RUN_ID,
                        "release_id": RELEASE_ID,
                        "app_name": "payments-api",
                        "release_status": "released",
                        "link_kind": "manual",
                        "match_reason": "latency spike",
                    }
                ],
            },
        ),
        ("POST", f"/api/v1/pdlc/releases/{RELEASE_ID}/incidents"): lambda p: httpx.Response(
            201,
            json={
                "created": True,
                "link": {
                    "link_id": LINK_ID,
                    "release_id": RELEASE_ID,
                    "link_kind": "manual",
                    "match_reason": p.get("match_reason"),
                },
            },
        ),
        ("DELETE", f"/api/v1/pdlc/releases/{RELEASE_ID}/incidents/{LINK_ID}"): lambda _p: httpx.Response(
            200,
            json={"deleted": True, "release_id": RELEASE_ID, "link_id": LINK_ID},
        ),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == "Bearer ams_pdlc_test_secret_token"
        assert request.headers.get("x-workspace-id") == WS_ID
        payload = json.loads(request.content) if request.content else None
        seen.append((request.method, request.url.path, parse_qs(request.url.query.decode("utf-8")), payload))
        fn = routes.get((request.method, request.url.path))
        return fn(payload) if fn else httpx.Response(404, json={"detail": f"Unhandled {request.method} {request.url.path}"})

    return httpx.MockTransport(handler)


def test_cli_version_matches_release():
    runner = CliRunner()
    res = runner.invoke(cli, ["--version"])
    assert res.exit_code == 0
    assert __version__ == "0.10.0"
    assert "0.10.0" in res.output


def test_auth_status_user_json_table_and_secret_redaction(tmp_path: Path):
    seen: List[Tuple[str, str, Dict[str, List[str]], Any]] = []
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    transport = _make_pdlc_transport(seen)

    res_json = _invoke(["auth", "status", "--user", "--json"], transport=transport, config_path=cfg)
    assert res_json.exit_code == 0, res_json.output
    data = json.loads(res_json.stdout)
    assert data == {
        "profile": "default",
        "url": "https://auto.example.com",
        "mode": "oidc_broker",
        "workspace_id": WS_ID,
        "email": "operator@example.com",
        "authenticated": True,
    }
    assert "ams_pdlc_test_secret_token" not in res_json.output

    res_tbl = _invoke(["auth", "status", "--user"], transport=transport, config_path=cfg, mode=OutputMode.TABLE)
    assert res_tbl.exit_code == 0
    assert "authenticated" in res_tbl.stdout and "true" in res_tbl.stdout
    assert "operator@example.com" in res_tbl.stdout

    # Error echoing bearer token must be redacted
    def leak_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"detail": "expired ams_pdlc_test_secret_token"})

    res_err = _invoke(
        ["auth", "status", "--user", "--json"],
        transport=httpx.MockTransport(leak_handler),
        config_path=cfg,
    )
    assert res_err.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert "ams_pdlc_test_secret_token" not in res_err.output


def test_pdlc_status_and_apps_commands(tmp_path: Path):
    seen: List[Tuple[str, str, Dict[str, List[str]], Any]] = []
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    transport = _make_pdlc_transport(seen)

    st_tbl = _invoke(["pdlc", "status"], transport=transport, config_path=cfg, mode=OutputMode.TABLE)
    assert st_tbl.exit_code == 0 and "automatos.pdlc" in st_tbl.stdout and "awaiting confirmation" in st_tbl.stdout

    apps_tbl = _invoke(["pdlc", "apps", "list"], transport=transport, config_path=cfg, mode=OutputMode.TABLE)
    assert apps_tbl.exit_code == 0 and "payments-api" in apps_tbl.stdout and "releasable" in apps_tbl.stdout

    got = _invoke(["pdlc", "apps", "get", APP_ID, "--json"], transport=transport, config_path=cfg)
    assert got.exit_code == 0 and json.loads(got.stdout)["id"] == APP_ID

    det = _invoke(
        ["pdlc", "apps", "detect", "acme/payments", "--folder", "services/api", "--branch", "release", "--json"],
        transport=transport,
        config_path=cfg,
    )
    assert det.exit_code == 0 and json.loads(det.stdout)["check_command"] == "pytest"
    assert seen[-1][3] == {"repository": "acme/payments", "folder": "services/api", "branch": "release"}

    prot = _invoke(["pdlc", "apps", "protection", APP_ID, "--json"], transport=transport, config_path=cfg)
    assert prot.exit_code == 0 and json.loads(prot.stdout)["protected"] is True

    vt = _invoke(
        ["pdlc", "apps", "verify-traceable", APP_ID, "--commit", COMMIT_SHA],
        transport=transport,
        config_path=cfg,
        mode=OutputMode.TABLE,
    )
    assert vt.exit_code == 0 and "traceable" in vt.stdout
    assert seen[-1][3] == {"commit": COMMIT_SHA}

    vr = _invoke(["pdlc", "apps", "verify-releasable", APP_ID, "--json"], transport=transport, config_path=cfg)
    assert vr.exit_code == 0 and json.loads(vr.stdout)["promoted"] is True

    vr_q = _invoke(["pdlc", "apps", "verify-releasable", APP_ID, "-q"], transport=transport, config_path=cfg)
    assert vr_q.exit_code == 0 and vr_q.stdout.strip() == APP_ID


def test_pdlc_changes_commands_and_409_confirmation(tmp_path: Path):
    seen: List[Tuple[str, str, Dict[str, List[str]], Any]] = []
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    transport = _make_pdlc_transport(seen)

    lst = _invoke(["pdlc", "changes", "list", "--limit", "10", "--offset", "5"], transport=transport, config_path=cfg, mode=OutputMode.TABLE)
    assert lst.exit_code == 0 and "#42" in lst.stdout
    assert seen[-1][2] == {"limit": ["10"], "offset": ["5"]}

    lst_q = _invoke(["pdlc", "changes", "list", "--quiet"], transport=transport, config_path=cfg)
    assert lst_q.exit_code == 0 and lst_q.stdout.strip() == RUN_ID

    got = _invoke(["pdlc", "changes", "get", RUN_ID], transport=transport, config_path=cfg, mode=OutputMode.TABLE)
    assert got.exit_code == 0 and "acme/payments" in got.stdout

    pr_url = _invoke(
        ["pdlc", "changes", "prove", "--pr-url", "https://github.com/acme/payments/pull/42", "--json"],
        transport=transport,
        config_path=cfg,
    )
    assert pr_url.exit_code == 0 and seen[-1][3] == {"pr_url": "https://github.com/acme/payments/pull/42"}

    pr_repo = _invoke(
        ["pdlc", "changes", "prove", "--repo", "acme/payments", "--pr", "42", "--app-id", APP_ID, "--json"],
        transport=transport,
        config_path=cfg,
    )
    assert pr_repo.exit_code == 0 and seen[-1][3] == {"repo": "acme/payments", "pull": 42, "app_id": APP_ID}

    ft = _invoke(["pdlc", "changes", "from-ticket", "42", "--app-id", APP_ID, "--json"], transport=transport, config_path=cfg)
    assert ft.exit_code == 0 and seen[-1][3] == {"app_id": APP_ID, "ticket_id": 42}

    rel = _invoke(
        ["pdlc", "changes", "release", RUN_ID, "--digest", DIGEST, "--app-id", APP_ID, "--commit", COMMIT_SHA, "--json"],
        transport=transport,
        config_path=cfg,
    )
    assert rel.exit_code == 0 and seen[-1][3] == {"digest": DIGEST, "app_id": APP_ID, "commit": COMMIT_SHA}

    # 409 WorkflowConfirmationRequiredError emits clean structured JSON + Studio guidance
    t409 = _make_pdlc_transport([], release_409=True)
    rel_409 = _invoke(["pdlc", "changes", "release", RUN_ID, "--digest", DIGEST, "--json"], transport=t409, config_path=cfg)
    assert rel_409.exit_code == int(ExitCode.ACTION_ERROR)
    err_env = json.loads(rel_409.stdout)
    assert err_env["code"] == "workflow_confirmation_required"
    assert err_env["needs_confirmation"] is True
    assert err_env["definition_id"] == DEF_ID
    assert err_env["version"] == 1
    assert "confirm" in err_env["error"].lower()


def test_pdlc_releases_and_incidents_commands(tmp_path: Path):
    seen: List[Tuple[str, str, Dict[str, List[str]], Any]] = []
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    transport = _make_pdlc_transport(seen)

    rl = _invoke(
        ["pdlc", "releases", "list", "--app-id", APP_ID, "--source-run-id", RUN_ID, "--status", "released", "--limit", "5", "--offset", "2"],
        transport=transport,
        config_path=cfg,
        mode=OutputMode.TABLE,
    )
    assert rl.exit_code == 0 and "payments-api" in rl.stdout
    assert seen[-1][2] == {"app_id": [APP_ID], "source_run_id": [RUN_ID], "status": ["released"], "limit": ["5"], "offset": ["2"]}

    rg = _invoke(["pdlc", "releases", "get", RELEASE_ID], transport=transport, config_path=cfg, mode=OutputMode.TABLE)
    assert rg.exit_code == 0 and "ghcr.io/acme/payments" in rg.stdout

    rb = _invoke(["pdlc", "releases", "rollback", RELEASE_ID, "--proposal-id", PROPOSAL_ID, "--json"], transport=transport, config_path=cfg)
    assert rb.exit_code == 0 and json.loads(rb.stdout)["rollback_proposal_id"] == PROPOSAL_ID
    assert seen[-1][3] == {"rollback_proposal_id": PROPOSAL_ID}

    ctx_room = _invoke(["pdlc", "incidents", "context", "--room-id", ROOM_ID], transport=transport, config_path=cfg, mode=OutputMode.TABLE)
    assert ctx_room.exit_code == 0 and "latency spike" in ctx_room.stdout and seen[-1][2] == {"room_id": [ROOM_ID]}

    ctx_task = _invoke(["pdlc", "incidents", "context", "--task-id", "42", "--json"], transport=transport, config_path=cfg)
    assert ctx_task.exit_code == 0 and seen[-1][2] == {"task_id": ["42"]}

    lnk_room = _invoke(
        ["pdlc", "incidents", "link", RELEASE_ID, "--room-id", ROOM_ID, "--reason", "5xx spike"],
        transport=transport,
        config_path=cfg,
        mode=OutputMode.TABLE,
    )
    assert lnk_room.exit_code == 0 and seen[-1][3] == {"incident_room_id": ROOM_ID, "match_reason": "5xx spike"}

    lnk_task = _invoke(["pdlc", "incidents", "link", RELEASE_ID, "--task-id", "42", "--json"], transport=transport, config_path=cfg)
    assert lnk_task.exit_code == 0 and seen[-1][3] == {"incident_task_id": 42}

    unlnk_tbl = _invoke(["pdlc", "incidents", "unlink", RELEASE_ID, LINK_ID], transport=transport, config_path=cfg, mode=OutputMode.TABLE)
    assert unlnk_tbl.exit_code == 0 and f"Unlinked incident {LINK_ID}" in unlnk_tbl.stdout

    unlnk_json = _invoke(["pdlc", "incidents", "unlink", RELEASE_ID, LINK_ID, "--json"], transport=transport, config_path=cfg)
    assert unlnk_json.exit_code == 0 and json.loads(unlnk_json.stdout)["deleted"] is True

    # Quiet (-q) extracts link_id (never release_id or caller task_id) and prints nothing on empty context
    lnk_q = _invoke(["pdlc", "incidents", "link", RELEASE_ID, "--task-id", "42", "-q"], transport=transport, config_path=cfg)
    assert lnk_q.exit_code == 0 and lnk_q.stdout.strip() == LINK_ID

    unlnk_q = _invoke(["pdlc", "incidents", "unlink", RELEASE_ID, LINK_ID, "-q"], transport=transport, config_path=cfg)
    assert unlnk_q.exit_code == 0 and unlnk_q.stdout.strip() == LINK_ID

    ctx_q = _invoke(["pdlc", "incidents", "context", "--task-id", "42", "-q"], transport=transport, config_path=cfg)
    assert ctx_q.exit_code == 0 and ctx_q.stdout.strip() == LINK_ID

    empty_ctx = httpx.MockTransport(lambda _r: httpx.Response(200, json={"room_id": None, "task_id": 42, "items": []}))
    ctx_empty_q = _invoke(["pdlc", "incidents", "context", "--task-id", "42", "-q"], transport=empty_ctx, config_path=cfg)
    assert ctx_empty_q.exit_code == 0 and ctx_empty_q.stdout == ""


def test_409_confirmation_redacts_secret_across_all_fields_and_avoids_double_period(tmp_path: Path):
    tok = "ams_pdlc_test_secret_token"
    cfg = tmp_path / "config.toml"
    _save_human(cfg, token=tok)

    def leaky_409(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            409,
            json={
                "detail": {
                    "code": f"leak_{tok}",
                    "message": f"Confirm needed for {tok}.",
                    "needs_confirmation": True,
                    "definition_id": f"{DEF_ID}\n{tok}\x1b[31m",
                    "version": f"ver-{tok}",
                }
            },
        )

    res = _invoke(
        ["pdlc", "changes", "release", RUN_ID, "--digest", DIGEST, "--json"],
        transport=httpx.MockTransport(leaky_409),
        config_path=cfg,
    )
    assert res.exit_code == int(ExitCode.ACTION_ERROR)
    assert tok not in res.stdout
    assert tok not in res.stderr
    env = json.loads(res.stdout)
    assert env["code"] == "workflow_confirmation_required"
    assert env["needs_confirmation"] is True
    assert "version" not in env  # non-int version dropped
    assert "\n" not in env["definition_id"] and "\x1b" not in env["definition_id"]
    assert ".." not in env["error"]


def test_409_strips_c1_and_redacts_control_split_token_before_truncation(tmp_path: Path):
    tok = "ams_pdlc_test_secret_token"
    split_tok = "ams_pdlc_\ntest_secret_token"
    cfg = tmp_path / "config.toml"
    _save_human(cfg, token=tok)

    def c1_and_split_409(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            409,
            json={
                "detail": {
                    "message": f"Confirm \x9b[31mneeded for {split_tok}\x1b[0m.",
                    "needs_confirmation": True,
                    "definition_id": ("x" * 120) + "\x9b" + split_tok,
                    "version": 2,
                }
            },
        )

    res = _invoke(
        ["pdlc", "changes", "release", RUN_ID, "--digest", DIGEST, "--json"],
        transport=httpx.MockTransport(c1_and_split_409),
        config_path=cfg,
    )
    assert res.exit_code == int(ExitCode.ACTION_ERROR)
    for stream in (res.stdout, res.stderr):
        assert tok not in stream
        assert "ams_pdlc_" not in stream
        assert "\x9b" not in stream
        assert "\x1b" not in stream
    env = json.loads(res.stdout)
    assert env["version"] == 2
    assert len(env["definition_id"]) <= 128
    assert env["definition_id"].startswith("x" * 120 + "[REDACTE")


@pytest.mark.parametrize(
    "bad_args",
    [
        ["pdlc", "apps", "get", "../../secret"],
        ["pdlc", "apps", "detect", "../evil"],
        ["pdlc", "apps", "detect", "acme/bad..repo"],
        ["pdlc", "apps", "detect", "./repo"],
        ["pdlc", "apps", "protection", "not-a-uuid"],
        ["pdlc", "apps", "verify-traceable", "bad-uuid"],
        ["pdlc", "apps", "verify-traceable", APP_ID, "--commit", "not-a-sha"],
        ["pdlc", "apps", "verify-releasable", "bad-uuid"],
        ["pdlc", "changes", "get", "../other"],
        ["pdlc", "changes", "prove"],
        ["pdlc", "changes", "prove", "--pr-url", "", "--repo", "acme/payments", "--pr", "1"],
        ["pdlc", "changes", "prove", "--repo", "../evil", "--pr", "1"],
        ["pdlc", "changes", "prove", "--pr-url", "https://github.com/a/b/pull/1", "--repo", "a/b", "--pr", "1"],
        ["pdlc", "changes", "prove", "--repo", "a/b"],
        ["pdlc", "changes", "prove", "--pr-url", "https://github.com/a/b/pull/1", "--app-id", "bad-uuid"],
        ["pdlc", "changes", "from-ticket", "42", "--app-id", "bad-uuid"],
        ["pdlc", "changes", "release", "bad-uuid", "--digest", DIGEST],
        ["pdlc", "changes", "release", RUN_ID, "--digest", "sha256:SHORT"],
        ["pdlc", "changes", "release", RUN_ID, "--digest", "sha256:" + ("A" * 64)],
        ["pdlc", "changes", "release", RUN_ID, "--digest", DIGEST, "--commit", "1234"],
        ["pdlc", "releases", "list", "--app-id", "bad-uuid"],
        ["pdlc", "releases", "list", "--source-run-id", "bad-uuid"],
        ["pdlc", "releases", "get", "../escape"],
        ["pdlc", "releases", "rollback", RELEASE_ID, "--proposal-id", "bad-uuid"],
        ["pdlc", "incidents", "context"],
        ["pdlc", "incidents", "context", "--room-id", ROOM_ID, "--task-id", "42"],
        ["pdlc", "incidents", "context", "--room-id", "bad-uuid"],
        ["pdlc", "incidents", "link", RELEASE_ID],
        ["pdlc", "incidents", "link", RELEASE_ID, "--room-id", ROOM_ID, "--task-id", "42"],
        ["pdlc", "incidents", "link", "bad-uuid", "--task-id", "42"],
        ["pdlc", "incidents", "unlink", RELEASE_ID, "../bad"],
    ],
)
def test_pdlc_validation_rejects_bad_inputs_before_network(tmp_path: Path, bad_args: List[str]):
    calls: List[str] = []

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(500)

    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    res = _invoke(bad_args, transport=httpx.MockTransport(fail_if_called), config_path=cfg)
    assert res.exit_code == int(ExitCode.AUTH_OR_USAGE), f"{bad_args} -> {res.exit_code}: {res.output}"
    assert calls == [], f"Validation failed to block HTTP call for {bad_args}: {calls}"


def test_pdlc_refuses_server_key(tmp_path: Path):
    cfg = tmp_path / "config.toml"
    res = _invoke(
        ["pdlc", "status", "--url", "https://auto.example.com"],
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={})),
        config_path=cfg,
        env={"AUTOMATOS_SESSION_TOKEN": "ak_srv_never_on_pdlc"},
    )
    assert res.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert "ak_srv_" in res.output
