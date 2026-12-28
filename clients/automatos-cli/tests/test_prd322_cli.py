"""PRD-322 & v0.5.0 CLI tests: ``connections`` registry and ``pdlc`` approval-policy / github-link commands."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple
from urllib.parse import parse_qs

import httpx
from click.testing import CliRunner

from automatos_cli import __version__
from automatos_cli.context import AppContext
from automatos_cli.exit_codes import ExitCode
from automatos_cli.main import cli
from automatos_cli.output import OutputMode
from automatos_cli.session import HumanSession, save_sessions

WS_ID = "88888888-8888-4888-8888-888888888888"
APP_ID = "11111111-1111-4111-8111-111111111111"
TOKEN = "ams_prd322_secret_session_token"


def _save_human(config_path: Path, token: str = TOKEN) -> Path:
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
):
    runner = CliRunner()
    ctx = AppContext(config_path=config_path, env={}, transport=transport, output_mode=mode)
    return runner.invoke(cli, args, obj=ctx, catch_exceptions=False)


_CONNECTIONS_PAYLOAD: Dict[str, Any] = {
    "workspace_id": WS_ID,
    "edition": "local",
    "composio_enabled": True,
    "total": 2,
    "silo_counts": {"deploy_target_credentials": 1, "managed_credentials": 1},
    "connections": [
        {
            "id": "credential:1",
            "name": "github_app",
            "display_name": "ddef-studios-github-app",
            "domain_category": "git_and_code",
            "capabilities": ["actions", "data_source"],
            "provider_kind": "automatos_native",
            "status": "active",
            "source_silo": "managed_credentials",
        },
        {
            "id": "credential:2",
            "name": "google_firebase_hosting",
            "display_name": "DDEF Firebase Free",
            "domain_category": "cloud_and_sandboxes",
            "capabilities": ["deploy_target"],
            "provider_kind": "automatos_native",
            "status": "active",
            "source_silo": "deploy_target_credentials",
        },
    ],
    "suggestions": [],
}

_STATIC_GET_RESPONSES: Dict[str, Dict[str, Any]] = {
    "/api/v1/connections": _CONNECTIONS_PAYLOAD,
    "/api/connectors/oauth/firebase/status": {"oauth_enabled": False, "scope_warning": "Use SA JSON."},
    "/api/v1/pdlc/approval-policy": {
        "policy": "flexible",
        "is_default": True,
        "org_lock": "off",
        "org_lock_enforced": False,
        "asker_may_approve_standard": True,
        "asker_may_approve_sensitive": True,
        "sensitive_approvals_needed": 1,
    },
    "/api/v1/pdlc/github-link": {
        "linked": True,
        "link": {"github_login": "daarthur", "github_user_id": 42, "verified_at": None},
    },
    "/api/v1/pdlc/apps": {
        "items": [
            {
                "id": APP_ID,
                "name": "ddef-site",
                "repository": "DDEF-Studios/site",
                "folder": ".",
                "default_branch": "main",
                "level": "connected",
                "detected_config": {"sandbox_mode": "none", "deploy_credential_id": 2},
            }
        ]
    },
}


def _make_transport(
    seen: List[Tuple[str, str, Dict[str, List[str]], Any]],
    *,
    policy_409: bool = False,
    gh_409: bool = False,
) -> httpx.MockTransport:
    def _put_policy(body: Any) -> httpx.Response:
        if policy_409:
            return httpx.Response(409, json={"detail": "Approval policy is locked by organization settings."})
        return httpx.Response(200, json={"policy": body["policy"], "org_lock": "off", "org_lock_enforced": False})

    def _put_gh(body: Any) -> httpx.Response:
        if gh_409:
            return httpx.Response(409, json={"detail": "GitHub login already linked to another member."})
        return httpx.Response(200, json={"linked": True, "link": body})

    mutations: Dict[Tuple[str, str], Callable[[Any], httpx.Response]] = {
        ("PUT", "/api/v1/pdlc/approval-policy"): _put_policy,
        ("PUT", "/api/v1/pdlc/github-link"): _put_gh,
        ("DELETE", "/api/v1/pdlc/github-link"): lambda _b: httpx.Response(200, json={"deleted": True}),
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        qs = parse_qs(request.url.query.decode("utf-8"))
        body: Any = json.loads(request.content.decode("utf-8")) if request.content else None
        seen.append((request.method, request.url.path, qs, body))
        if request.method == "GET" and request.url.path in _STATIC_GET_RESPONSES:
            return httpx.Response(200, json=_STATIC_GET_RESPONSES[request.url.path])
        fn = mutations.get((request.method, request.url.path))
        if fn is not None:
            return fn(body)
        return httpx.Response(404, json={"detail": f"Unhandled {request.method} {request.url.path}"})

    return httpx.MockTransport(_handler)


def test_version_is_0_5_0():
    assert __version__ == "0.5.0"
    res = CliRunner().invoke(cli, ["--version"])
    assert res.exit_code == 0 and "0.5.0" in res.output


def test_connections_list_filters_table_and_firebase_oauth(tmp_path: Path):
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    seen: List[Tuple[str, str, Dict[str, List[str]], Any]] = []
    tr = _make_transport(seen)

    res = _invoke(
        ["connections", "list", "--category", "cloud_and_sandboxes", "--capability", "deploy_target", "--provider", "automatos_native"],
        transport=tr,
        config_path=cfg,
    )
    assert res.exit_code == 0
    payload = json.loads(res.output)
    assert payload["total"] == 2
    assert seen[0][0] == "GET" and seen[0][1] == "/api/v1/connections"
    assert seen[0][2] == {
        "category": ["cloud_and_sandboxes"],
        "capability": ["deploy_target"],
        "provider": ["automatos_native"],
    }

    res_tbl = _invoke(["connections", "list"], transport=tr, config_path=cfg, mode=OutputMode.TABLE)
    assert res_tbl.exit_code == 0
    assert "DDEF Firebase Free" in res_tbl.output and "ddef-studios-github-app" in res_tbl.output

    res_quiet = _invoke(["connections", "list"], transport=tr, config_path=cfg, mode=OutputMode.QUIET)
    assert res_quiet.exit_code == 0
    assert res_quiet.output.splitlines() == ["credential:1", "credential:2"]

    res_fb = _invoke(["connections", "firebase-oauth-status"], transport=tr, config_path=cfg)
    assert res_fb.exit_code == 0
    assert json.loads(res_fb.output)["oauth_enabled"] is False


def test_connections_list_rejects_invalid_and_oversized_filters(tmp_path: Path):
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    seen: List[Tuple[str, str, Dict[str, List[str]], Any]] = []
    tr = _make_transport(seen)
    for bad_args in (
        ["connections", "list", "--category", "x" * 65],
        ["connections", "list", "--category", "../etc"],
        ["connections", "list", "--capability", "actions\x1b[31m"],
        ["connections", "list", "--provider", "evil_provider"],
    ):
        res = _invoke(bad_args, transport=tr, config_path=cfg)
        assert res.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert seen == []


def test_pdlc_approval_policy_and_github_link_crud_and_apps_sandbox_column(tmp_path: Path):
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    seen: List[Tuple[str, str, Dict[str, List[str]], Any]] = []
    tr = _make_transport(seen)

    r_get = _invoke(["pdlc", "approval-policy", "get"], transport=tr, config_path=cfg)
    assert r_get.exit_code == 0 and json.loads(r_get.output)["policy"] == "flexible"

    r_set = _invoke(["pdlc", "approval-policy", "set", "separate_when_sensitive"], transport=tr, config_path=cfg)
    assert r_set.exit_code == 0 and json.loads(r_set.output)["policy"] == "separate_when_sensitive"

    r_gh_get = _invoke(["pdlc", "github-link", "get"], transport=tr, config_path=cfg, mode=OutputMode.TABLE)
    assert r_gh_get.exit_code == 0 and "daarthur" in r_gh_get.output

    r_gh_set = _invoke(["pdlc", "github-link", "set", "@daarthur", "--github-user-id", "42"], transport=tr, config_path=cfg)
    assert r_gh_set.exit_code == 0
    assert seen[-1][3] == {"github_login": "daarthur", "github_user_id": 42}

    r_gh_del = _invoke(["pdlc", "github-link", "delete"], transport=tr, config_path=cfg)
    assert r_gh_del.exit_code == 0 and json.loads(r_gh_del.output)["deleted"] is True

    r_apps = _invoke(["pdlc", "apps", "list"], transport=tr, config_path=cfg, mode=OutputMode.TABLE)
    assert r_apps.exit_code == 0 and "SANDBOX" in r_apps.output and "none" in r_apps.output


def test_pdlc_approval_policy_and_github_link_errors_and_validation(tmp_path: Path):
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    seen: List[Tuple[str, str, Dict[str, List[str]], Any]] = []

    for bad_login in ("../evil", "a--b", "bad\x1b[31mlogin"):
        bad_gh = _invoke(["pdlc", "github-link", "set", bad_login], transport=_make_transport(seen), config_path=cfg)
        assert bad_gh.exit_code == int(ExitCode.AUTH_OR_USAGE)
        assert "\x1b" not in bad_gh.output
    assert seen == []

    # Defensive guard: non-dict detected_config never crashes apps list
    weird_tr = httpx.MockTransport(
        lambda _r: httpx.Response(
            200,
            json={"items": [{"id": APP_ID, "name": "odd", "repository": "a/b", "detected_config": "raw-string"}]},
        )
    )
    r_odd = _invoke(["pdlc", "apps", "list"], transport=weird_tr, config_path=cfg, mode=OutputMode.TABLE)
    assert r_odd.exit_code == 0 and "container" in r_odd.output

    locked = _invoke(["pdlc", "approval-policy", "set", "flexible"], transport=_make_transport(seen, policy_409=True), config_path=cfg)
    assert locked.exit_code == int(ExitCode.ACTION_ERROR)
    assert TOKEN not in locked.output

    conflict = _invoke(["pdlc", "github-link", "set", "daarthur"], transport=_make_transport(seen, gh_409=True), config_path=cfg)
    assert conflict.exit_code == int(ExitCode.ACTION_ERROR)
    assert TOKEN not in conflict.output
