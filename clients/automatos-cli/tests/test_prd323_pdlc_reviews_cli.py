"""PRD-323 Wave 2 CLI tests: ``automatos pdlc review*`` commands."""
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

RUN_ID = "22222222-2222-4222-8222-222222222222"
WS_ID = "88888888-8888-4888-8888-888888888888"
HEAD_SHA = "a" * 40


def _save_human(config_path: Path, token: str = "ams_rev_test_secret_token") -> None:
    sess_path = config_path.parent / "session.json"
    save_sessions(
        {
            "default": HumanSession(
                profile="default",
                url="https://auto.example.com",
                mode="oidc_broker",
                session_token=token,
                email="reviewer@example.com",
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


def _sample_run(state: str = "finished") -> Dict[str, Any]:
    return {
        "run_id": RUN_ID,
        "state": state,
        "outcome": "done" if state == "finished" else None,
        "repo": "acme/demo",
        "pull": 4,
        "commit": HEAD_SHA,
        "branch": "main",
        "started_at": "2026-12-29T08:00:00Z",
        "ended_at": "2026-12-29T08:01:00Z" if state == "finished" else None,
        "summary": "Found one auth defect",
        "blocking": True,
        "inline_count": 2,
        "demoted_count": 1,
        "resolved_stale_count": 1,
        "findings_count": 1,
        "review_url": "https://github.com/acme/demo/pull/4#pullrequestreview-1",
        "check_url": "https://github.com/acme/demo/runs/9",
        "event": "COMMENT",
        "findings": [
            {
                "path": "app/main.py",
                "line": 12,
                "side": "RIGHT",
                "severity": "major",
                "title": "Missing auth check",
                "body": "Add Depends(require_auth)",
                "fingerprint": "0123456789abcdef",
            }
        ],
    }


def test_review_start_short_and_url_targets(tmp_path: Path) -> None:
    seen: List[Tuple[str, str, Dict[str, List[str]], Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.headers.get("authorization") == "Bearer ams_rev_test_secret_token"
        body = json.loads(req.content) if req.content else None
        seen.append((req.method, req.url.path, parse_qs(req.url.query.decode("utf-8")), body))
        if req.method == "POST" and req.url.path == "/api/v1/pdlc/reviews/start":
            return httpx.Response(201, json={"run_id": RUN_ID, "repo": "acme/demo", "pull": 4, "commit": HEAD_SHA, "branch": "main", "pr_url": "https://github.com/acme/demo/pull/4", "state": "running"})
        return httpx.Response(404)

    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    transport = httpx.MockTransport(handler)

    r1 = _invoke(["pdlc", "review", "acme/demo#4", "--json"], transport=transport, config_path=cfg)
    assert r1.exit_code == 0, r1.output
    assert json.loads(r1.stdout)["run_id"] == RUN_ID
    assert seen[-1][3] == {"repo": "acme/demo", "pull": 4}

    r2 = _invoke(
        ["pdlc", "review", "https://github.com/acme/demo/pull/4", "--json"],
        transport=transport,
        config_path=cfg,
    )
    assert r2.exit_code == 0, r2.output
    assert seen[-1][3] == {"pr_url": "https://github.com/acme/demo/pull/4"}


def test_review_wait_success_failure_and_timeout(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    _save_human(cfg)

    polls = {"n": 0}

    def ok_handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(201, json={"run_id": RUN_ID, "state": "running"})
        polls["n"] += 1
        return httpx.Response(200, json=_sample_run("running" if polls["n"] == 1 else "finished"))

    ok = _invoke(
        ["pdlc", "review", "acme/demo#4", "--wait", "--timeout", "5", "--poll-interval", "0.01"],
        transport=httpx.MockTransport(ok_handler),
        config_path=cfg,
        mode=OutputMode.TABLE,
    )
    assert ok.exit_code == 0, ok.output
    assert polls["n"] == 2
    assert "Missing auth check" in ok.stdout and "app/main.py:12" in ok.stdout

    # Terminal failed state exits non-zero while still emitting structured payload
    def fail_handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(201, json={"run_id": RUN_ID, "state": "running"})
        return httpx.Response(200, json=_sample_run("failed"))

    failed = _invoke(
        ["pdlc", "review", "acme/demo#4", "--wait", "--timeout", "5", "--poll-interval", "0.01", "--json"],
        transport=httpx.MockTransport(fail_handler),
        config_path=cfg,
    )
    assert failed.exit_code == int(ExitCode.ACTION_ERROR)
    assert json.loads(failed.stdout)["state"] == "failed"

    # Stuck running exits TIMEOUT (6)
    def stuck_handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(201, json={"run_id": RUN_ID, "state": "running"})
        return httpx.Response(200, json=_sample_run("running"))

    timed_out = _invoke(
        ["pdlc", "review", "acme/demo#4", "--wait", "--timeout", "0.05", "--poll-interval", "0.02", "--json"],
        transport=httpx.MockTransport(stuck_handler),
        config_path=cfg,
    )
    assert timed_out.exit_code == int(ExitCode.TIMEOUT)


def test_review_wait_rejects_non_finite_and_late_response(tmp_path: Path) -> None:
    import time as _time

    from automatos_cli.commands.pdlc_reviews import _poll_review_run
    from automatos_cli.errors import WaitTimeoutError

    calls: List[str] = []

    def fail_if_called(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.path)
        return httpx.Response(500)

    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    for flag in ("--timeout", "--poll-interval"):
        bad = _invoke(
            ["pdlc", "review", "acme/demo#4", "--wait", flag, "nan"],
            transport=httpx.MockTransport(fail_if_called),
            config_path=cfg,
        )
        assert bad.exit_code == int(ExitCode.AUTH_OR_USAGE), f"{flag} nan -> {bad.exit_code}: {bad.output}"
    assert calls == []

    class _SlowClient:
        def __init__(self) -> None:
            self.seen_timeouts: List[float] = []

        def request_json(self, _method: str, _path: str, *, timeout: Optional[float] = None) -> Dict[str, Any]:
            assert timeout is not None
            self.seen_timeouts.append(timeout)
            _time.sleep(0.08)
            return _sample_run("finished")

    slow = _SlowClient()
    with pytest.raises(WaitTimeoutError):
        _poll_review_run(slow, RUN_ID, timeout_s=0.05, poll_interval_s=0.01)
    assert len(slow.seen_timeouts) == 1 and slow.seen_timeouts[0] <= 0.05


def test_review_runs_show_and_config_commands(tmp_path: Path) -> None:
    seen: List[Tuple[str, str, Dict[str, List[str]]]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((req.method, req.url.path, parse_qs(req.url.query.decode("utf-8"))))
        if req.url.path == "/api/v1/pdlc/reviews/runs":
            return httpx.Response(
                200,
                json={
                    "runs": [_sample_run("finished")],
                    "metrics": {"total_reviews": 1, "inline_anchor_rate": 0.6667},
                },
            )
        if req.url.path == f"/api/v1/pdlc/reviews/runs/{RUN_ID}":
            return httpx.Response(200, json=_sample_run("finished"))
        if req.url.path == "/api/v1/pdlc/reviews/config":
            return httpx.Response(
                200,
                json={
                    "repo": "acme/demo",
                    "source": "repo",
                    "config": {"enabled": True, "lenses": ["correctness"], "max_comments": 10},
                    "yaml": "enabled: true\n",
                },
            )
        return httpx.Response(404)

    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    transport = httpx.MockTransport(handler)

    runs_tbl = _invoke(
        ["pdlc", "review-runs", "--repo", "acme/demo", "--limit", "10"],
        transport=transport,
        config_path=cfg,
        mode=OutputMode.TABLE,
    )
    assert runs_tbl.exit_code == 0 and "acme/demo" in runs_tbl.stdout and "#4" in runs_tbl.stdout
    assert seen[-1][2] == {"repo": ["acme/demo"], "limit": ["10"]}

    runs_q = _invoke(["pdlc", "review-runs", "--quiet"], transport=transport, config_path=cfg)
    assert runs_q.exit_code == 0 and runs_q.stdout.strip() == RUN_ID

    show_json = _invoke(["pdlc", "review-show", RUN_ID, "--json"], transport=transport, config_path=cfg)
    assert show_json.exit_code == 0 and len(json.loads(show_json.stdout)["findings"]) == 1

    cfg_tbl = _invoke(["pdlc", "review-config", "acme/demo"], transport=transport, config_path=cfg, mode=OutputMode.TABLE)
    assert cfg_tbl.exit_code == 0 and "source" in cfg_tbl.stdout and "repo" in cfg_tbl.stdout
    assert seen[-1][2] == {"repo": ["acme/demo"]}


@pytest.mark.parametrize(
    "bad_args",
    [
        ["pdlc", "review", "not-a-pr"],
        ["pdlc", "review", "https://evil.example/acme/demo/pull/4"],
        ["pdlc", "review", "../bad#4"],
        ["pdlc", "review", "acme/demo#0"],
        ["pdlc", "review-runs", "--repo", "../bad"],
        ["pdlc", "review-show", "not-a-uuid"],
        ["pdlc", "review-config", "../bad"],
    ],
)
def test_review_cli_rejects_bad_inputs_before_network(tmp_path: Path, bad_args: List[str]) -> None:
    calls: List[str] = []

    def fail_if_called(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.path)
        return httpx.Response(500)

    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    res = _invoke(bad_args, transport=httpx.MockTransport(fail_if_called), config_path=cfg)
    assert res.exit_code == int(ExitCode.AUTH_OR_USAGE), f"{bad_args} -> {res.exit_code}: {res.output}"
    assert calls == []


def test_review_cli_refuses_server_key(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    res = _invoke(
        ["pdlc", "review-runs", "--url", "https://auto.example.com"],
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={})),
        config_path=cfg,
        env={"AUTOMATOS_SESSION_TOKEN": "ak_srv_never_on_reviews"},
    )
    assert res.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert "ak_srv_" in res.output


def test_version_is_0_8_0() -> None:
    assert __version__ == "0.10.0"
    res = CliRunner().invoke(cli, ["--version"])
    assert res.exit_code == 0 and "0.10.0" in res.output


def test_review_cli_gitlab_targets_and_attestation(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    seen: List[Tuple[str, str, Dict[str, List[str]], Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode()) if req.content else None
        seen.append((req.method, req.url.path, parse_qs(req.url.query.decode()), body))
        if req.url.path == "/api/v1/pdlc/reviews/start":
            return httpx.Response(201, json={"run_id": RUN_ID, "forge": "gitlab", "repo": "acme/sub/pay", "pull": 12, "state": "running"})
        if req.url.path == f"/api/v1/pdlc/reviews/runs/{RUN_ID}/attestation":
            return httpx.Response(200, json={
                "event_id": "evt-123", "verified": True, "signature_status": "intact", "key_id": "k1",
                "attestation": {
                    "forge": "gitlab", "repo": "acme/sub/pay", "pull": 12, "commit": HEAD_SHA,
                    "diff_sha256": "d" * 64, "config_digest": "c" * 64, "attestation_sha256": "a" * 64,
                    "resolved_stale_count": 2,
                },
            })
        if req.url.path == "/api/v1/pdlc/reviews/config":
            return httpx.Response(200, json={"forge": "gitlab", "repo": "acme/sub/pay", "source": "repo", "config": {"enabled": True}})
        return httpx.Response(404)

    tr = httpx.MockTransport(handler)
    r_mr = _invoke(["pdlc", "review", "https://gitlab.com/acme/sub/pay/-/merge_requests/12"], transport=tr, config_path=cfg)
    assert r_mr.exit_code == 0 and seen[-1][3]["forge"] == "gitlab"
    r_short = _invoke(["pdlc", "review", "acme/sub/pay!12"], transport=tr, config_path=cfg)
    assert r_short.exit_code == 0 and seen[-1][3] == {"repo": "acme/sub/pay", "pull": 12, "forge": "gitlab"}
    r_cfg = _invoke(["pdlc", "review-config", "acme/sub/pay", "--forge", "gitlab"], transport=tr, config_path=cfg)
    assert r_cfg.exit_code == 0 and seen[-1][2] == {"repo": ["acme/sub/pay"], "forge": ["gitlab"]}
    r_att = _invoke(["pdlc", "review-attestation", RUN_ID], transport=tr, config_path=cfg, mode=OutputMode.TABLE)
    assert r_att.exit_code == 0 and "evt-123" in r_att.output and "intact" in r_att.output
