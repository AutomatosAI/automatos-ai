"""PRD-325 Wave 2 CLI tests: ``automatos pdlc scorecard``."""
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

WS_ID = "88888888-8888-4888-8888-888888888888"
RUN_ID = "44444444-4444-4444-8444-444444444444"
ATT_SHA = "c" * 64
CFG_SHA = "d" * 64


def _save_human(config_path: Path, token: str = "ams_scorecard_secret_token") -> None:
    save_sessions(
        {
            "default": HumanSession(
                profile="default",
                url="https://auto.example.com",
                mode="oidc_broker",
                session_token=token,
                email="dev@example.com",
                workspace_id=WS_ID,
            )
        },
        config_path.parent / "session.json",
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
    ctx = AppContext(
        config_path=config_path,
        env=env if env is not None else {},
        transport=transport,
        output_mode=mode,
    )
    return CliRunner().invoke(cli, args, obj=ctx, catch_exceptions=False)


def _sample_scorecard(**overrides: Any) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "run_id": RUN_ID,
        "repo": "acme/api",
        "pull": 42,
        "base_sha": "a" * 40,
        "head_sha": "b" * 40,
        "check_outcome": "passed",
        "ac_coverage": {
            "expected": ["AC-01"],
            "verified": ["AC-01"],
            "failed": [],
            "missing": [],
            "coverage_ratio": 1.0,
            "complete": True,
            "warnings": [],
        },
        "test_integrity": {
            "verdict": "ALLOW",
            "passed": True,
            "escalates_to_sensitive": False,
            "base_check_cmd": "pytest -q",
            "base_config_sha256": CFG_SHA,
            "pr_attempted_harness_override": False,
            "finding_codes": [],
            "findings": [],
            "elapsed_ms": 12.4,
        },
        "review_attestation": {
            "present": True,
            "event_id": "evt_123",
            "attestation_sha256": ATT_SHA,
            "verdict_kind": "advisory",
            "blocking": False,
            "digest_valid": True,
            "signature_status": "intact",
            "verified": True,
            "commit_matches": True,
            "telemetry_present": True,
        },
        "speed_to_verified_good_seconds": 318.4,
        "cost_per_verified_task_usd": 0.4215,
        "speed": {
            "complete": True,
            "intake_to_check_seconds": 210.1,
            "intake_to_review_attestation_seconds": 318.4,
            "total_run_wall_seconds": 325.0,
            "gaps": [],
        },
        "cost": {
            "complete": True,
            "partial_cost_usd": 0.4215,
            "run_llm_cost_usd": 0.312,
            "review_llm_cost_usd": 0.098,
            "sandbox_seconds": 517.5,
            "sandbox_cost_usd": 0.0115,
            "sandbox_rate_usd_per_hour": 0.08,
            "gaps": [],
        },
        "base_risk_tier": "routine",
        "final_risk_tier": "routine",
        "escalation_reasons": [],
        "is_verified_good": True,
        "merge_blocked": False,
        "block_reasons": [],
        "routing_decision": "auto_eligible",
        "standing_rule_opted_in": True,
        "standing_rule_name": "routine-docs-auto-merge",
        "telemetry_gaps": [],
    }
    base.update(overrides)
    return base


def test_scorecard_json_yaml_and_table_happy_path(tmp_path: Path) -> None:
    seen: List[Tuple[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.headers.get("authorization") == "Bearer ams_scorecard_secret_token"
        seen.append((req.method, req.url.path))
        if req.method == "GET" and req.url.path == f"/api/v1/pdlc/changes/{RUN_ID}/scorecard":
            return httpx.Response(200, json=_sample_scorecard())
        return httpx.Response(404)

    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    tr = httpx.MockTransport(handler)

    res_json = _invoke(["pdlc", "scorecard", RUN_ID, "--json"], transport=tr, config_path=cfg)
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.stdout)
    assert payload["run_id"] == RUN_ID
    assert payload["routing_decision"] == "auto_eligible"
    assert payload["cost_per_verified_task_usd"] == 0.4215
    assert seen[-1] == ("GET", f"/api/v1/pdlc/changes/{RUN_ID}/scorecard")

    res_yaml = _invoke(["pdlc", "scorecard", RUN_ID, "--yaml"], transport=tr, config_path=cfg, mode=OutputMode.TABLE)
    assert res_yaml.exit_code == 0, res_yaml.output
    assert f"run_id: {RUN_ID}" in res_yaml.stdout
    assert "routing_decision: auto_eligible" in res_yaml.stdout
    assert "speed_to_verified_good_seconds: 318.4" in res_yaml.stdout
    assert "cost_per_verified_task_usd: 0.4215" in res_yaml.stdout
    assert "verdict: ALLOW" in res_yaml.stdout

    res_table = _invoke(["pdlc", "scorecard", RUN_ID, "--table"], transport=tr, config_path=cfg, mode=OutputMode.JSON)
    assert res_table.exit_code == 0, res_table.output
    out = res_table.stdout
    for expected in (
        RUN_ID,
        "routing_decision",
        "auto_eligible",
        "final_risk_tier",
        "routine",
        "check_outcome",
        "passed",
        "sec08_verdict",
        "ALLOW",
        "ac_coverage",
        "1/1 (100%)",
        "review_attestation",
        f"verified (sha256:{ATT_SHA[:12]})",
        "speed_to_verified_good",
        "318.4s",
        "cost_per_verified_task",
        "$0.4215",
        "standing_rule",
        "routine-docs-auto-merge",
        "telemetry_gaps",
    ):
        assert expected in out, f"Missing '{expected}' in:\n{out}"

    # Verify empty expected ACs render as 0/0 (n/a) even if unmatched verified IDs exist
    empty_ac_tr = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            json=_sample_scorecard(
                ac_coverage={"expected": [], "verified": ["AC-EXTRA"], "failed": [], "missing": [], "coverage_ratio": 1.0, "complete": True},
            ),
        )
    )
    res_empty_ac = _invoke(["pdlc", "scorecard", RUN_ID, "--table"], transport=empty_ac_tr, config_path=cfg)
    assert res_empty_ac.exit_code == 0, res_empty_ac.output
    assert "0/0 (n/a)" in res_empty_ac.stdout


def test_scorecard_null_speed_and_cost_show_unavailable_never_zero(tmp_path: Path) -> None:
    payload = _sample_scorecard(
        speed_to_verified_good_seconds=None,
        cost_per_verified_task_usd=None,
        standing_rule_opted_in=False,
        standing_rule_name=None,
        telemetry_gaps=["missing_review_attestation_ts", "missing_sandbox_cost"],
        review_attestation={
            "present": False,
            "event_id": None,
            "attestation_sha256": None,
            "verdict_kind": None,
            "blocking": False,
            "digest_valid": None,
            "signature_status": None,
            "verified": False,
            "commit_matches": None,
            "telemetry_present": False,
        },
    )

    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    tr = httpx.MockTransport(lambda _r: httpx.Response(200, json=payload))

    res_table = _invoke(["pdlc", "scorecard", RUN_ID, "--table"], transport=tr, config_path=cfg)
    assert res_table.exit_code == 0, res_table.output
    out = res_table.stdout
    assert "0.0s" not in out
    assert "$0.00" not in out
    assert out.count("unavailable") == 2
    assert "missing_review_attestation_ts" in out
    assert "missing_sandbox_cost" in out
    assert "missing" in out

    res_yaml = _invoke(["pdlc", "scorecard", RUN_ID, "--yaml"], transport=tr, config_path=cfg)
    assert res_yaml.exit_code == 0, res_yaml.output
    assert "speed_to_verified_good_seconds: null" in res_yaml.stdout
    assert "cost_per_verified_task_usd: null" in res_yaml.stdout


def test_scorecard_escalated_sec08_findings_in_table(tmp_path: Path) -> None:
    payload = _sample_scorecard(
        base_risk_tier="routine",
        final_risk_tier="sensitive",
        routing_decision="segregated_four_eyes",
        escalation_reasons=["SEC-08 test integrity escalated"],
        is_verified_good=False,
        merge_blocked=True,
        block_reasons=["Harness override detected"],
        test_integrity={
            "verdict": "ESCALATE",
            "passed": False,
            "escalates_to_sensitive": True,
            "base_check_cmd": "pytest -q",
            "base_config_sha256": CFG_SHA,
            "pr_attempted_harness_override": True,
            "finding_codes": ["TEST_DELETED", "HARNESS_OVERRIDE"],
            "findings": [
                {"code": "TEST_DELETED", "severity": "high", "path": "tests/test_a.py", "detail": "Removed test"}
            ],
            "elapsed_ms": 18.2,
        },
        ac_coverage={
            "expected": ["AC-01", "AC-02"],
            "verified": ["AC-01"],
            "failed": [],
            "missing": ["AC-02"],
            "coverage_ratio": 0.5,
            "complete": False,
            "warnings": [],
        },
    )

    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    tr = httpx.MockTransport(lambda _r: httpx.Response(200, json=payload))

    res = _invoke(["pdlc", "scorecard", RUN_ID], transport=tr, config_path=cfg, mode=OutputMode.TABLE)
    assert res.exit_code == 0, res.output
    out = res.stdout
    assert "segregated_four_eyes" in out
    assert "routine -> sensitive" in out
    assert "ESCALATE (TEST_DELETED, HARNESS_OVERRIDE)" in out
    assert "1/2 (50%) missing=AC-02" in out
    assert "Harness override detected" in out
    assert "SEC-08 test integrity escalated" in out


def test_scorecard_rejects_bad_uuid_and_conflicting_flags_before_network(tmp_path: Path) -> None:
    calls: List[str] = []

    def fail_if_called(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.path)
        return httpx.Response(500)

    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    tr = httpx.MockTransport(fail_if_called)

    bad_uuid = _invoke(["pdlc", "scorecard", "not-a-uuid"], transport=tr, config_path=cfg)
    assert bad_uuid.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert calls == []

    conflict = _invoke(["pdlc", "scorecard", RUN_ID, "--yaml", "--table"], transport=tr, config_path=cfg)
    assert conflict.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert calls == []


def test_scorecard_refuses_server_key(tmp_path: Path) -> None:
    calls: List[str] = []

    def fail_if_called(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.path)
        return httpx.Response(200, json={})

    cfg = tmp_path / "config.toml"
    res = _invoke(
        ["pdlc", "scorecard", RUN_ID, "--url", "https://auto.example.com"],
        transport=httpx.MockTransport(fail_if_called),
        config_path=cfg,
        env={"AUTOMATOS_SESSION_TOKEN": "ak_srv_never_on_scorecard"},
    )
    assert res.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert "ak_srv_" in res.output
    assert calls == []


def test_scorecard_yaml_quotes_colon_and_dash_strings(tmp_path: Path) -> None:
    payload = _sample_scorecard(
        standing_rule_name="echo a:",
        telemetry_gaps=[":", "-", "trail:"],
    )
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    tr = httpx.MockTransport(lambda _r: httpx.Response(200, json=payload))

    res = _invoke(["pdlc", "scorecard", RUN_ID, "--yaml"], transport=tr, config_path=cfg)
    assert res.exit_code == 0, res.output
    assert 'standing_rule_name: "echo a:"' in res.stdout
    assert '- ":"' in res.stdout
    assert '- "-"' in res.stdout
    assert '- "trail:"' in res.stdout


def test_scorecard_unverified_attestation_statuses_in_table(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    _save_human(cfg)

    for sig_status in ("key_unknown", "not_signed", "unsigned"):
        payload = _sample_scorecard(
            review_attestation={
                "present": True,
                "event_id": "evt_1",
                "attestation_sha256": ATT_SHA,
                "verdict_kind": "advisory",
                "blocking": False,
                "digest_valid": True,
                "signature_status": sig_status,
                "verified": False,
                "commit_matches": True,
                "telemetry_present": True,
            }
        )
        res = _invoke(
            ["pdlc", "scorecard", RUN_ID, "--table"],
            transport=httpx.MockTransport(lambda _r, p=payload: httpx.Response(200, json=p)),
            config_path=cfg,
        )
        assert res.exit_code == 0, res.output
        assert f"unverified (sha256:{ATT_SHA[:12]})" in res.stdout
        assert "tampered" not in res.stdout

    tampered = _sample_scorecard(
        review_attestation={
            "present": True,
            "event_id": "evt_2",
            "attestation_sha256": ATT_SHA,
            "verdict_kind": "advisory",
            "blocking": False,
            "digest_valid": True,
            "signature_status": "altered",
            "verified": False,
            "commit_matches": True,
            "telemetry_present": True,
        }
    )
    res_t = _invoke(
        ["pdlc", "scorecard", RUN_ID, "--table"],
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=tampered)),
        config_path=cfg,
    )
    assert res_t.exit_code == 0, res_t.output
    assert f"tampered (sha256:{ATT_SHA[:12]})" in res_t.stdout
