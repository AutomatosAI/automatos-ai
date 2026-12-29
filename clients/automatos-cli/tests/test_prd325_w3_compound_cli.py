"""PRD-325 Wave 3 CLI tests: ``automatos pdlc compound``."""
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
APP_ID = "11111111-1111-4111-8111-111111111111"
RUN_ID = "22222222-2222-4222-8222-222222222222"
LEARNING_ID = "33333333-3333-4333-8333-333333333333"
GRANT_ID = 42
PATCH_SHA = "a" * 64


def _save_human(config_path: Path, token: str = "ams_compound_secret_token") -> None:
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


def _sample_learning(**overrides: Any) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "id": LEARNING_ID,
        "workspace_id": WS_ID,
        "app_id": APP_ID,
        "source_run_id": RUN_ID,
        "fingerprint": "fp-1234",
        "kind": "invariant",
        "title": "Use explicit timeouts on outbound HTTP calls",
        "statement": "Every httpx client call must specify an explicit timeout.",
        "target_artifact": "AGENTS.md",
        "provenance": {"source": "review_finding", "run_id": RUN_ID},
        "evidence_summary": "Caught missing timeout in PR #42",
        "test_evidence_path": "tests/test_http.py",
        "confidence": 0.92,
        "severity": "medium",
        "stage_b1_decision": "CONFLICT",
        "stage_b2_nli": {
            "status": "evaluated",
            "verdicts": [{"rule_id": "rule-legacy-1", "relation": "neutral", "confidence": 0.9}],
        },
        "decision": "SUPERSEDE_REQUIRED",
        "reason_code": "CONFLICTS_EXISTING_RULE",
        "explanation": "Conflicts with legacy default-timeout rule.",
        "conflicting_rule_ids": ["rule-legacy-1"],
        "duplicate_of_rule_id": None,
        "stale_paths": ["docs/old-http.md"],
        "supersede_approval_grant_id": None,
        "status": "pending",
        "proposed_pr_url": None,
        "patch_diff_sha256": None,
        "has_academy_drill": True,
        "academy_drill": _sample_drill(),
        "created_by_user_id": 7,
        "created_at": "2026-12-29T20:00:00Z",
        "updated_at": "2026-12-29T20:05:00Z",
    }
    base.update(overrides)
    return base


def _sample_drill() -> Dict[str, Any]:
    return {
        "schema_version": "academy_drill@1",
        "drill_id": "drill-1234abcd",
        "learning_id": LEARNING_ID,
        "commit_sha": "c" * 40,
        "regression_test_path": "tests/test_http.py",
        "difficulty": "intermediate",
        "prompt_scenario": "While changing AGENTS.md, a proposed update challenges explicit HTTP timeouts.",
        "expected_decision": "Every httpx client call must specify an explicit timeout.",
        "misconception_tested": "Overlooking the verified invariant documented at commit cccccccccccc.",
    }


def _mock_transport(seen: List[Tuple[str, str, Dict[str, str], Optional[Dict[str, Any]]]]) -> httpx.MockTransport:
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.headers.get("authorization") == "Bearer ams_compound_secret_token"
        body = json.loads(req.content.decode("utf-8")) if req.content else None
        seen.append((req.method, req.url.path, dict(req.url.params), body))
        if req.method == "GET" and req.url.path == "/api/v1/pdlc/compound":
            return httpx.Response(200, json={"items": [_sample_learning()], "total": 1})
        if req.method == "GET" and req.url.path == f"/api/v1/pdlc/compound/{LEARNING_ID}":
            return httpx.Response(200, json=_sample_learning())
        if req.method == "GET" and req.url.path == f"/api/v1/pdlc/compound/{LEARNING_ID}/drill":
            return httpx.Response(200, json=_sample_drill())
        if req.method == "POST" and req.url.path == "/api/v1/pdlc/compound/extract":
            return httpx.Response(200, json={"items": [_sample_learning()], "created_count": 1, "skipped_duplicates": 2})
        if req.method == "POST" and req.url.path == f"/api/v1/pdlc/compound/{LEARNING_ID}/approve-supersede":
            return httpx.Response(200, json=_sample_learning(supersede_approval_grant_id=GRANT_ID, status="pending"))
        if req.method == "POST" and req.url.path == f"/api/v1/pdlc/compound/{LEARNING_ID}/propose-pr":
            return httpx.Response(
                200,
                json=_sample_learning(
                    status="patch_proposed",
                    patch_diff_sha256=PATCH_SHA,
                    proposed_pr_url="https://github.com/acme/api/pull/99",
                    patch_diff="--- a/AGENTS.md\n+++ b/AGENTS.md\n",
                    branch_name="compound/timeout-rule",
                ),
            )
        if req.method == "POST" and req.url.path == f"/api/v1/pdlc/compound/{LEARNING_ID}/reject":
            return httpx.Response(200, json=_sample_learning(status="rejected", decision="REJECT"))
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def test_compound_list_show_extract_json_and_table(tmp_path: Path) -> None:
    seen: List[Tuple[str, str, Dict[str, str], Optional[Dict[str, Any]]]] = []
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    tr = _mock_transport(seen)

    res_list = _invoke(
        ["pdlc", "compound", "list", "--status", "pending", "--decision", "SUPERSEDE_REQUIRED", "--kind", "invariant", "--app-id", APP_ID, "--limit", "10", "--json"],
        transport=tr,
        config_path=cfg,
    )
    assert res_list.exit_code == 0, res_list.output
    assert json.loads(res_list.stdout)["total"] == 1
    assert seen[-1][:3] == (
        "GET",
        "/api/v1/pdlc/compound",
        {"limit": "10", "offset": "0", "app_id": APP_ID, "status": "pending", "decision": "SUPERSEDE_REQUIRED", "kind": "invariant"},
    )

    res_list_tbl = _invoke(["pdlc", "compound", "list"], transport=tr, config_path=cfg, mode=OutputMode.TABLE)
    assert res_list_tbl.exit_code == 0, res_list_tbl.output
    assert "SUPERSEDE_REQUIRED" in res_list_tbl.stdout
    assert "AGENTS.md" in res_list_tbl.stdout

    res_show = _invoke(["pdlc", "compound", "show", LEARNING_ID, "--json"], transport=tr, config_path=cfg)
    assert res_show.exit_code == 0, res_show.output
    assert json.loads(res_show.stdout)["id"] == LEARNING_ID

    res_show_tbl = _invoke(["pdlc", "compound", "show", LEARNING_ID], transport=tr, config_path=cfg, mode=OutputMode.TABLE)
    assert res_show_tbl.exit_code == 0, res_show_tbl.output
    assert "B1:CONFLICT B2:neutral" in res_show_tbl.stdout
    assert "docs/old-http.md" in res_show_tbl.stdout

    res_extract = _invoke(
        ["pdlc", "compound", "extract", "--app-id", APP_ID, "--run-id", RUN_ID, "--source-type", "review_finding", "--emit-academy-drills", "--allow-capability-specs", "--require-nli", "--json"],
        transport=tr,
        config_path=cfg,
    )
    assert res_extract.exit_code == 0, res_extract.output
    assert json.loads(res_extract.stdout)["created_count"] == 1
    assert seen[-1][3] == {
        "app_id": APP_ID,
        "run_id": RUN_ID,
        "source_type": "review_finding",
        "emit_academy_drills": True,
        "allow_capability_specs": True,
        "require_nli": True,
    }

    res_extract_tbl = _invoke(["pdlc", "compound", "extract"], transport=tr, config_path=cfg, mode=OutputMode.TABLE)
    assert res_extract_tbl.exit_code == 0, res_extract_tbl.output
    assert "created=1 skipped_duplicates=2" in res_extract_tbl.stdout


def test_compound_actions_and_drill_json_and_table(tmp_path: Path) -> None:
    seen: List[Tuple[str, str, Dict[str, str], Optional[Dict[str, Any]]]] = []
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    tr = _mock_transport(seen)

    res_sup = _invoke(
        ["pdlc", "compound", "approve-supersede", LEARNING_ID, "--reason", "Replaces old rule", "--json"],
        transport=tr,
        config_path=cfg,
    )
    assert res_sup.exit_code == 0, res_sup.output
    assert json.loads(res_sup.stdout)["supersede_approval_grant_id"] == GRANT_ID
    assert seen[-1][3] == {"reason": "Replaces old rule"}

    res_sup_tbl = _invoke(
        ["pdlc", "compound", "approve-supersede", LEARNING_ID, "--reason", "Replaces old rule"],
        transport=tr,
        config_path=cfg,
        mode=OutputMode.TABLE,
    )
    assert res_sup_tbl.exit_code == 0, res_sup_tbl.output
    assert str(GRANT_ID) in res_sup_tbl.stdout

    res_pr = _invoke(
        ["pdlc", "compound", "propose-pr", LEARNING_ID, "--target-artifact", "AGENTS.md", "--base-branch", "main", "--open-draft-pr", "--apply-to-memory", "--json"],
        transport=tr,
        config_path=cfg,
    )
    assert res_pr.exit_code == 0, res_pr.output
    assert json.loads(res_pr.stdout)["proposed_pr_url"] == "https://github.com/acme/api/pull/99"
    assert seen[-1][3] == {
        "target_artifact": "AGENTS.md",
        "base_branch": "main",
        "open_draft_pr": True,
        "apply_to_memory": True,
    }

    res_pr_tbl = _invoke(
        ["pdlc", "compound", "propose-pr", LEARNING_ID],
        transport=tr,
        config_path=cfg,
        mode=OutputMode.TABLE,
    )
    assert res_pr_tbl.exit_code == 0, res_pr_tbl.output
    assert PATCH_SHA[:12] in res_pr_tbl.stdout
    assert "compound/timeout-rule" in res_pr_tbl.stdout

    res_rej = _invoke(
        ["pdlc", "compound", "reject", LEARNING_ID, "--reason", "No longer relevant", "--json"],
        transport=tr,
        config_path=cfg,
    )
    assert res_rej.exit_code == 0, res_rej.output
    assert json.loads(res_rej.stdout)["status"] == "rejected"
    assert seen[-1][3] == {"reason": "No longer relevant"}

    res_rej_tbl = _invoke(
        ["pdlc", "compound", "reject", LEARNING_ID, "--reason", "No longer relevant"],
        transport=tr,
        config_path=cfg,
        mode=OutputMode.TABLE,
    )
    assert res_rej_tbl.exit_code == 0, res_rej_tbl.output
    assert "rejected" in res_rej_tbl.stdout

    res_drill = _invoke(["pdlc", "compound", "drill", LEARNING_ID, "--json"], transport=tr, config_path=cfg)
    assert res_drill.exit_code == 0, res_drill.output
    assert json.loads(res_drill.stdout)["schema_version"] == "academy_drill@1"
    assert json.loads(res_drill.stdout)["drill_id"] == "drill-1234abcd"

    res_drill_tbl = _invoke(["pdlc", "compound", "drill", LEARNING_ID], transport=tr, config_path=cfg, mode=OutputMode.TABLE)
    assert res_drill_tbl.exit_code == 0, res_drill_tbl.output
    assert "academy_drill@1" in res_drill_tbl.stdout


def test_compound_rejects_bad_uuids_and_empty_reasons_before_network(tmp_path: Path) -> None:
    calls: List[str] = []

    def fail_if_called(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.path)
        return httpx.Response(500)

    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    tr = httpx.MockTransport(fail_if_called)

    cases = [
        ["pdlc", "compound", "list", "--app-id", "bad-uuid"],
        ["pdlc", "compound", "show", "not-a-uuid"],
        ["pdlc", "compound", "extract", "--app-id", "bad-app"],
        ["pdlc", "compound", "extract", "--run-id", "bad-run"],
        ["pdlc", "compound", "approve-supersede", "bad-id", "--reason", "valid"],
        ["pdlc", "compound", "approve-supersede", LEARNING_ID, "--reason", "   "],
        ["pdlc", "compound", "propose-pr", "bad-id"],
        ["pdlc", "compound", "reject", "bad-id", "--reason", "valid"],
        ["pdlc", "compound", "reject", LEARNING_ID, "--reason", ""],
        ["pdlc", "compound", "drill", "bad-id"],
    ]
    for argv in cases:
        res = _invoke(argv, transport=tr, config_path=cfg)
        assert res.exit_code == int(ExitCode.AUTH_OR_USAGE), f"{argv} exited {res.exit_code}: {res.output}"
    assert calls == []


def test_compound_refuses_server_key_on_all_subcommands(tmp_path: Path) -> None:
    calls: List[str] = []

    def fail_if_called(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.path)
        return httpx.Response(200, json={})

    cfg = tmp_path / "config.toml"
    env = {"AUTOMATOS_SESSION_TOKEN": "ak_srv_never_on_compound"}
    tr = httpx.MockTransport(fail_if_called)

    subcommands = [
        ["pdlc", "compound", "list"],
        ["pdlc", "compound", "show", LEARNING_ID],
        ["pdlc", "compound", "extract"],
        ["pdlc", "compound", "approve-supersede", LEARNING_ID, "--reason", "ok"],
        ["pdlc", "compound", "propose-pr", LEARNING_ID],
        ["pdlc", "compound", "reject", LEARNING_ID, "--reason", "nope"],
        ["pdlc", "compound", "drill", LEARNING_ID],
    ]
    for argv in subcommands:
        res = _invoke([*argv, "--url", "https://auto.example.com"], transport=tr, config_path=cfg, env=env)
        assert res.exit_code == int(ExitCode.AUTH_OR_USAGE), f"{argv} exited {res.exit_code}"
        assert "ak_srv_" in res.output
    assert calls == []


def test_compound_show_formats_stage_b2_nli_statuses_and_relations(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    cases = [
        ({"status": "skipped", "reason": "disabled"}, "B1:ACCEPT B2:skipped"),
        ({"status": "unavailable", "require_nli": True}, "B1:ACCEPT B2:unavailable"),
        ({"status": "invalid_response"}, "B1:ACCEPT B2:invalid_response"),
        (
            {
                "status": "evaluated",
                "verdicts": [
                    {"rule_id": "r1", "relation": "neutral", "confidence": 0.5},
                    {"rule_id": "r2", "relation": "contradicts", "confidence": 0.92},
                ],
            },
            "B1:ACCEPT B2:contradicts",
        ),
        (
            {"status": "evaluated", "verdicts": [{"rule_id": "r1", "relation": "entails", "confidence": 0.95}]},
            "B1:ACCEPT B2:entails",
        ),
    ]
    for nli_payload, expected in cases:
        item = _sample_learning(stage_b1_decision="ACCEPT", stage_b2_nli=nli_payload)
        tr = httpx.MockTransport(lambda _r, body=item: httpx.Response(200, json=body))
        res = _invoke(["pdlc", "compound", "show", LEARNING_ID], transport=tr, config_path=cfg, mode=OutputMode.TABLE)
        assert res.exit_code == 0, res.output
        assert expected in res.stdout, f"Expected '{expected}' in:\n{res.stdout}"
