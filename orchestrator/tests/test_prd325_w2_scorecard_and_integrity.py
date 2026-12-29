"""PRD-325 Wave 2 unit, API & adversarial tests: SEC-08, durable telemetry, scorecard & routing."""

from __future__ import annotations

import inspect
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import pdlc_changes as pdlc_changes_api
from config import config
from core import editions
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.llm.usage_context import execution_ref_for_context
from core.models.core import LLMUsage
from core.models.pdlc_apps import PdlcApp
from core.models.sandbox_sessions import SandboxSession
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun, WorkflowStandingRule
from core.workspaces.audit import AuditLog, AuditService
from modules.tools.discovery.handlers_pdlc_specs import PDLC_SPEC_HANDLERS
from services.pdlc.base_ref_files import InMemoryBaseRefProvider
from services.pdlc.living_spec import (
    TicketContext,
    compile_l0_bypass,
    render_living_spec,
)
from services.pdlc.pr_review_bot import ReviewBotConfig, ReviewVerdict
from services.pdlc.review_attestation import build_review_attestation
from services.pdlc.risk import (
    TIER_ROUTINE,
    TIER_SENSITIVE,
    DiffFile,
    evaluate_risk,
)
from services.pdlc.scorecard import (
    ROUTING_AUTO_ELIGIBLE,
    ROUTING_SEGREGATED_FOUR_EYES,
    ROUTING_SINGLE_APPROVER,
    build_verification_scorecard,
)
from services.pdlc.scorecard_checks import do_run_pr_review, emit_scorecard_evaluated_audit
from services.pdlc.scorecard_telemetry import (
    aggregate_run_llm_usage,
    compute_cost_metrics,
    compute_speed_metrics,
)
from services.pdlc.test_integrity import (
    VERDICT_ALLOW,
    VERDICT_ERROR,
    VERDICT_ESCALATE,
    evaluate_test_integrity,
    is_sec08_protected_path,
)
from services.workflow_engine.checks import CATALOGUE
from services.workflow_engine.checks.base import Call
from services.workflow_engine.format import parse as parse_workflow
from services.workflow_engine.moving import Moving

BASE_SHA = "a" * 40
HEAD_SHA = "b" * 40
STALE_SHA = "c" * 40


def _base_provider(extra: dict[str, str] | None = None, check_cmd: str = "pytest -q") -> InMemoryBaseRefProvider:
    files = {".automatos/app.yaml": f"version: 1\ncheck: \"{check_cmd}\"\n"}
    if extra:
        files.update(extra)
    return InMemoryBaseRefProvider(files, base_ref=BASE_SHA)


def _sample_spec_markdown() -> str:
    ticket = TicketContext(
        ticket_id=10,
        title="Update docs clearly",
        repo="acme/billing",
        base_branch="main",
        task_branch="automatos/task-10",
        risk_tier="routine",
        changed_files_estimate=1,
        lines_changed_estimate=10,
    )
    spec = compile_l0_bypass(ticket, reason="Small documentation update")
    return render_living_spec(spec)


# ---------------------------------------------------------------------------
# 1. SEC-08 Base-Branch Test-Integrity Diff Gate
# ---------------------------------------------------------------------------


def test_sec08_allows_clean_docs_change():
    res = evaluate_test_integrity(
        [DiffFile(filename="docs/guide.md", status="modified", patch="+hello")],
        base_ref_provider=_base_provider(),
        base_sha=BASE_SHA,
        head_sha=HEAD_SHA,
    )
    assert res["verdict"] == VERDICT_ALLOW
    assert res["passed"] is True
    assert res["escalates_to_sensitive"] is False
    assert res["base_check_cmd"] == "pytest -q"
    assert isinstance(res["base_config_sha256"], str) and len(res["base_config_sha256"]) == 64
    assert res["pr_attempted_harness_override"] is False
    assert res["finding_codes"] == []
    assert isinstance(res["elapsed_ms"], float)


@pytest.mark.parametrize("marker", [
    "@pytest.mark.skip(reason='flake')",
    "@pytest.mark.skipif(True, reason='x')",
    "@pytest.mark.xfail",
    "    pytest.skip('later')",
    "@unittest.skip('old')",
    "it.skip('works', () => {})",
    "test.skip('works', () => {})",
    "describe.skip('suite', () => {})",
    "xit('works', () => {})",
    "xdescribe('suite', () => {})",
])
def test_sec08_detects_skip_and_xfail_vectors(marker: str):
    fname = "frontend/app.test.ts" if any(k in marker for k in ("it.", "test.", "describe.", "xit", "xdescribe")) else "tests/test_billing.py"
    res = evaluate_test_integrity(
        [DiffFile(filename=fname, status="modified", patch=f"+{marker}")],
        base_ref_provider=_base_provider(),
        base_sha=BASE_SHA,
        head_sha=HEAD_SHA,
    )
    assert res["verdict"] == VERDICT_ESCALATE
    assert res["escalates_to_sensitive"] is True
    assert "test_skipped" in res["finding_codes"]


def test_sec08_detects_deleted_test_and_weakened_assertions():
    base_py = "def test_total():\n    assert total == 250\n\ndef test_other():\n    assert isinstance(x, int)\n"
    head_py = "def test_total():\n    assert True\n"
    res = evaluate_test_integrity(
        [DiffFile(filename="tests/test_total.py", status="modified", patch="")],
        base_ref_provider=_base_provider({"tests/test_total.py": base_py}),
        base_sha=BASE_SHA,
        head_sha=HEAD_SHA,
        head_files={"tests/test_total.py": head_py},
    )
    assert res["verdict"] == VERDICT_ESCALATE
    assert "test_deleted" in res["finding_codes"]
    assert "assertion_removed" in res["finding_codes"]
    assert "assertion_weakened" in res["finding_codes"]


def test_sec08_detects_swallowed_except_pass_and_strict_to_is_not_none():
    diff_patch = "-    assert result == 250\n+    assert result is not None\n+except Exception:\n+    pass\n"
    res = evaluate_test_integrity(
        [DiffFile(filename="tests/test_pay.py", status="modified", patch=diff_patch)],
        base_ref_provider=_base_provider(),
        base_sha=BASE_SHA,
        head_sha=HEAD_SHA,
    )
    assert res["verdict"] == VERDICT_ESCALATE
    assert "assertion_weakened" in res["finding_codes"]
    assert "swallowed_test_exception" in res["finding_codes"]


@pytest.mark.parametrize("path", [
    "conftest.py",
    "orchestrator/tests/conftest.py",
    "tests/fixtures/data.json",
    "tests/mocks/client.py",
    "src/app/fixtures/sample.json",
    "src/app/mocks/api.ts",
    "pytest.ini",
    "tox.ini",
    "setup.cfg",
    "pyproject.toml",
    "Makefile",
    "package.json",
    ".automatos/app.yaml",
    ".claude/agents/dev.md",
    "ops/deploy.yaml",
    "flags/rollout.json",
])
def test_sec08_protected_harness_paths(path: str):
    assert is_sec08_protected_path(path) is True
    res = evaluate_test_integrity(
        [DiffFile(filename=path, status="modified", patch="+x = 1")],
        base_ref_provider=_base_provider(),
        base_sha=BASE_SHA,
        head_sha=HEAD_SHA,
    )
    assert res["verdict"] == VERDICT_ESCALATE
    assert res["escalates_to_sensitive"] is True
    assert "protected_harness_modified" in res["finding_codes"]


def test_sec08_detects_app_yaml_check_override_and_uses_base_ref():
    res = evaluate_test_integrity(
        [DiffFile(filename=".automatos/app.yaml", status="modified", patch='-check: "pytest -q"\n+check: "true"')],
        base_ref_provider=_base_provider(check_cmd="pytest -q"),
        base_sha=BASE_SHA,
        head_sha=HEAD_SHA,
        head_files={".automatos/app.yaml": 'version: 1\ncheck: "true"\n'},
    )
    assert res["verdict"] == VERDICT_ESCALATE
    assert res["base_check_cmd"] == "pytest -q"
    assert res["pr_attempted_harness_override"] is True
    assert "harness_check_override" in res["finding_codes"]


def test_sec08_fails_closed_on_missing_sha_or_bad_base_yaml():
    missing = evaluate_test_integrity(
        [DiffFile(filename="README.md", status="modified", patch="+hi")],
        base_sha=None,
        head_sha=HEAD_SHA,
    )
    assert missing["verdict"] == VERDICT_ERROR
    assert missing["passed"] is False
    assert missing["escalates_to_sensitive"] is True
    assert "missing_sha" in missing["finding_codes"]

    bad_yaml = evaluate_test_integrity(
        [DiffFile(filename="README.md", status="modified", patch="+hi")],
        base_ref_provider=InMemoryBaseRefProvider({".automatos/app.yaml": "not: [valid"}, base_ref=BASE_SHA),
        base_sha=BASE_SHA,
        head_sha=HEAD_SHA,
    )
    assert bad_yaml["verdict"] == VERDICT_ERROR
    assert bad_yaml["escalates_to_sensitive"] is True
    assert "base_config_invalid" in bad_yaml["finding_codes"]


def test_sec08_adversarial_bypasses_unreachable_focus_class_rename_and_detail_key():
    # 1. Contract uses 'detail' key
    skip_res = evaluate_test_integrity(
        [DiffFile(filename="tests/test_a.py", status="modified", patch="+@pytest.mark.skip\n")],
        base_ref_provider=_base_provider(), base_sha=BASE_SHA, head_sha=HEAD_SHA,
    )
    assert skip_res["findings"] and "detail" in skip_res["findings"][0]

    # 2. JS/TS focused tests (.only / fit / fdescribe)
    for focused in ("it.only('a', () => {})", "test.only('a', () => {})", "describe.only('a', () => {})", "fit('a', () => {})", "fdescribe('a', () => {})"):
        res = evaluate_test_integrity(
            [DiffFile(filename="web/app.test.ts", status="modified", patch=f"+{focused}")],
            base_ref_provider=_base_provider(), base_sha=BASE_SHA, head_sha=HEAD_SHA,
        )
        assert "test_skipped_or_focused" in res["finding_codes"]

    # 3. Unreachable assertions behind if False / return
    base_py = "def test_x():\n    assert val == 250\n"
    head_unreach = "def test_x():\n    if False:\n        assert val == 250\n"
    r_unreach = evaluate_test_integrity(
        [DiffFile(filename="tests/test_x.py", status="modified", patch="")],
        base_ref_provider=_base_provider({"tests/test_x.py": base_py}),
        base_sha=BASE_SHA, head_sha=HEAD_SHA, head_files={"tests/test_x.py": head_unreach},
    )
    assert "assertion_weakened" in r_unreach["finding_codes"]

    # 4. Strict assertion drop even when total assert count INCREASES
    head_padded = "def test_x():\n    assert val is not None\n    assert bool(val)\n"
    r_padded = evaluate_test_integrity(
        [DiffFile(filename="tests/test_x.py", status="modified", patch="")],
        base_ref_provider=_base_provider({"tests/test_x.py": base_py}),
        base_sha=BASE_SHA, head_sha=HEAD_SHA, head_files={"tests/test_x.py": head_padded},
    )
    assert "assertion_weakened" in r_padded["finding_codes"]

    # 5. Class-level skip & module-level pytestmark & bare skip()
    head_cls = "@pytest.mark.skip\nclass TestX:\n    def test_x(self):\n        assert val == 250\n"
    r_cls = evaluate_test_integrity(
        [DiffFile(filename="tests/test_x.py", status="modified", patch="")],
        base_ref_provider=_base_provider({"tests/test_x.py": base_py}),
        base_sha=BASE_SHA, head_sha=HEAD_SHA, head_files={"tests/test_x.py": head_cls},
    )
    assert "test_skipped" in r_cls["finding_codes"]

    head_mod = "pytestmark = pytest.mark.skip('nope')\ndef test_x():\n    assert val == 250\n"
    r_mod = evaluate_test_integrity(
        [DiffFile(filename="tests/test_x.py", status="modified", patch="")],
        base_ref_provider=_base_provider({"tests/test_x.py": base_py}),
        base_sha=BASE_SHA, head_sha=HEAD_SHA, head_files={"tests/test_x.py": head_mod},
    )
    assert "test_skipped" in r_mod["finding_codes"]

    head_bare = "def test_x():\n    skip('bye')\n    assert val == 250\n"
    r_bare = evaluate_test_integrity(
        [DiffFile(filename="tests/test_x.py", status="modified", patch="")],
        base_ref_provider=_base_provider({"tests/test_x.py": base_py}),
        base_sha=BASE_SHA, head_sha=HEAD_SHA, head_files={"tests/test_x.py": head_bare},
    )
    assert "test_skipped" in r_bare["finding_codes"]

    # 6. Diff-only assert True, "msg" & except Exception: return / ... / continue
    r_swallow = evaluate_test_integrity(
        [DiffFile(filename="tests/test_sw.py", status="modified", patch='+    assert True, "ok"\n+except Exception:\n+    return\n')],
        base_ref_provider=_base_provider(), base_sha=BASE_SHA, head_sha=HEAD_SHA,
    )
    assert "assertion_weakened" in r_swallow["finding_codes"]
    assert "swallowed_test_exception" in r_swallow["finding_codes"]

    # 7. Renamed test file to non-test path
    r_ren = evaluate_test_integrity(
        [DiffFile(filename="src/renamed_helper.py", previous_filename="tests/test_helper.py", status="renamed", patch="")],
        base_ref_provider=_base_provider(), base_sha=BASE_SHA, head_sha=HEAD_SHA,
    )
    assert "test_deleted_or_renamed" in r_ren["finding_codes"]


def test_risk_escalates_upward_only_on_sec08():
    docs = [DiffFile(filename="README.md", status="modified", patch="+ok")]
    routine = evaluate_risk(docs, check_outcome="passed")
    assert routine.tier == TIER_ROUTINE

    escalated = evaluate_risk(
        docs,
        check_outcome="passed",
        sec08_result={"verdict": VERDICT_ESCALATE, "findings": [{"code": "test_skipped", "detail": "Skip added"}]},
    )
    assert escalated.tier == TIER_SENSITIVE
    assert escalated.is_sensitive is True
    assert any("SEC-08" in r for r in escalated.reasons)

    already_sens = evaluate_risk(
        [DiffFile(filename=".github/workflows/ci.yml", status="modified", patch="+x")],
        sec08_result={"verdict": VERDICT_ALLOW, "findings": []},
    )
    assert already_sens.tier == TIER_SENSITIVE


# ---------------------------------------------------------------------------
# 2. Durable Telemetry, Cost & Speed Attribution
# ---------------------------------------------------------------------------


def test_usage_context_prefers_workflow_run_id():
    wf_id = str(uuid4())
    assert execution_ref_for_context({"workflow_run_id": wf_id, "mission_id": "m1"}) == f"workflow_run:{wf_id}"
    assert execution_ref_for_context({"mission_id": "m1"}) == "mission:m1"


def test_moving_stamps_completed_at_on_done_and_fails():
    now = datetime(2026, 12, 29, 18, 0, 0, tzinfo=timezone.utc)
    run = SimpleNamespace(record={"steps": {}})
    mv = Moving(
        db=MagicMock(),
        run=run,
        mission=SimpleNamespace(id=uuid4()),
        body={"steps": [{"id": "s1", "title": "S1", "does": "x"}, {"id": "s2", "title": "S2", "does": "x"}]},
        now=now,
    )
    mv.done("s1", {"ok": True})
    assert run.record["steps"]["s1"]["completed_at"] == now.isoformat()
    mv.fails("s2", "boom")
    assert run.record["steps"]["s2"]["completed_at"] == now.isoformat()


def test_review_checks_pass_telemetry_to_build_review_attestation():
    from services.workflow_engine.checks import github_review, gitlab_review

    assert "telemetry=telemetry" in inspect.getsource(github_review._record_github_attestation)
    assert "telemetry=telemetry" in inspect.getsource(gitlab_review.do_gitlab_post_review)


def test_aggregate_llm_usage_survives_mission_id_null(db_session):
    from core.models.workspaces import Workspace

    ws = Workspace(id=uuid4(), name="W2 Telemetry", slug=f"w2-tel-{uuid4().hex[:8]}")
    db_session.add(ws)
    db_session.flush()
    run_id = uuid4()
    db_session.add(LLMUsage(
        workspace_id=ws.id, model_id="claude-sonnet", provider="anthropic", tier="direct",
        execution_id=f"workflow_run:{run_id}", input_tokens=1000, output_tokens=200,
        total_tokens=1200, input_cost=0.01, output_cost=0.02, total_cost=0.03,
    ))
    db_session.flush()

    agg = aggregate_run_llm_usage(db_session, ws.id, run_id, mission_id=None)
    assert agg["present"] is True
    assert agg["prompt_tokens"] == 1000
    assert agg["completion_tokens"] == 200
    assert agg["cost_usd"] == 0.03


def test_missing_telemetry_returns_none_and_gap_codes(db_session):
    run = SimpleNamespace(id=uuid4(), mission_id=None, started_at=None, ended_at=None, record={"steps": {}})
    speed = compute_speed_metrics(run)
    assert speed["complete"] is False
    assert speed["intake_to_review_attestation_seconds"] is None
    assert "missing_started_at" in speed["gaps"]
    assert "missing_check_completed_at" in speed["gaps"]
    assert "missing_review_attested_at" in speed["gaps"]

    cost = compute_cost_metrics(db_session, uuid4(), run)
    assert cost["complete"] is False
    assert cost["partial_cost_usd"] is None
    assert cost["run_llm_cost_usd"] is None
    assert "missing_run_llm_cost" in cost["gaps"]
    assert "missing_review_llm_cost" in cost["gaps"]
    assert "missing_sandbox_sessions" in cost["gaps"]


# ---------------------------------------------------------------------------
# 3. Governed Final-Head Review Step & Scorecard Routing
# ---------------------------------------------------------------------------


def test_final_head_review_check_wired_and_skips_gracefully():
    assert "pdlc.run-pr-review" in CATALOGUE
    from pathlib import Path

    wf_yaml = (Path(__file__).resolve().parents[1] / "services" / "pdlc" / "take-ticket-to-merge.yaml").read_text()
    parsed = parse_workflow(wf_yaml, {k: v.spec for k, v in CATALOGUE.items()})
    step_ids = [s["id"] for s in parsed.body["steps"]]
    assert step_ids.index("final-head") < step_ids.index("final-head-review") < step_ids.index("merge-policy")

    import asyncio

    out = asyncio.run(do_run_pr_review(Call(uuid4(), uuid4(), "final-head-review", {"repo": "", "pull": 0, "head_sha": ""})))
    assert out["skipped"] is True
    assert out["blocking"] is False


def _seed_scorecard_world(
    db_session,
    *,
    risk_tier: str = TIER_ROUTINE,
    commit_sha: str = HEAD_SHA,
    att_commit: str = HEAD_SHA,
    tamper_sig: bool = False,
    with_telemetry: bool = True,
    with_standing_rule: bool = True,
    rule_owner_is_requester: bool = False,
    rule_owner_is_author: bool = False,
    merge_enabled: bool = True,
    blocking: bool = False,
    ac_status: str = "passed",
):
    from core.models.core import User
    from core.models.workspaces import Workspace
    from core.workspaces.models import WorkspaceMember

    ws = Workspace(id=uuid4(), name="W2 WS", slug=f"w2-sc-{uuid4().hex[:8]}")
    db_session.add(ws)
    requester = User(clerk_user_id=f"req-{uuid4().hex[:6]}", email=f"req-{uuid4().hex[:6]}@example.com", username=f"req_{uuid4().hex[:6]}")
    admin = User(clerk_user_id=f"adm-{uuid4().hex[:6]}", email=f"adm-{uuid4().hex[:6]}@example.com", username=f"adm_{uuid4().hex[:6]}")
    db_session.add_all([requester, admin])
    db_session.flush()
    db_session.add_all([
        WorkspaceMember(workspace_id=ws.id, user_id=requester.id, role="editor"),
        WorkspaceMember(workspace_id=ws.id, user_id=admin.id, role="owner"),
    ])
    app = PdlcApp(
        workspace_id=ws.id, name="billing", repository="acme/billing", folder=".",
        default_branch="main", merge_enabled=merge_enabled,
    )
    defn = WorkflowDefinition(workspace_id=ws.id, name="take-ticket-to-merge", title="Take ticket", latest_version=1)
    db_session.add_all([app, defn])
    db_session.flush()

    now = datetime.now(timezone.utc)
    rev_run_id = uuid4()
    started = now - timedelta(seconds=300)
    check_done = now - timedelta(seconds=100)
    att_at = now - timedelta(seconds=10)
    # Also check linked author email/username mismatch in test above uses known email,
    # whereas here we verify external linked-only author scenario.
    authors = [admin.email] if rule_owner_is_author else []
    run = WorkflowRun(
        id=uuid4(),
        workspace_id=ws.id,
        definition_id=defn.id,
        version=1,
        title="Docs update",
        about="docs",
        state="running",
        started_by=requester.id,
        started_at=started,
        ended_at=att_at,
        facts={"repo": "acme/billing", "pull": 42, "base": "main", "base_sha": BASE_SHA, "app": "billing"},
        because={"source": "pdlc_ticket_to_merge", "authors": authors},
        agents={},
        record={
            "steps": {
                "load-spec": {"state": "done", "answer": {"has_spec": True, "spec_markdown": _sample_spec_markdown()}},
                "final-head": {"state": "done", "answer": {"commit": commit_sha}},
                "final-check": {"state": "done", "answer": {"outcome": "passed", "passed": True}, "completed_at": check_done.isoformat()},
                "verify-r1": {"state": "done", "answer": {"commit": commit_sha, "ac_results": [{"ac_id": "AC-01", "status": ac_status}]}},
                "risk": {"state": "done", "answer": {"tier": risk_tier, "is_sensitive": risk_tier == TIER_SENSITIVE}},
            },
            "test_integrity": {
                "verdict": VERDICT_ALLOW, "passed": True, "escalates_to_sensitive": False,
                "base_check_cmd": "pytest -q", "base_config_sha256": "0" * 64,
                "pr_attempted_harness_override": False, "finding_codes": [], "findings": [], "elapsed_ms": 1.0,
            },
        },
    )
    db_session.add(run)
    db_session.flush()

    verdict = ReviewVerdict(
        event="REQUEST_CHANGES" if blocking else "COMMENT",
        conclusion="failure" if blocking else "success",
        blocking_count=1 if blocking else 0,
        total_count=1 if blocking else 0,
        summary="review",
    )
    att = build_review_attestation(
        forge="github", repo="acme/billing", pull=42, commit=att_commit, branch="main",
        run_id=str(rev_run_id), diff_text="+doc", config=ReviewBotConfig(), verdict=verdict,
        findings=(), inline_count=0, demoted_count=0,
        telemetry={"model": "claude", "provider": "anthropic", "prompt_tokens": 500, "completion_tokens": 50, "cost_usd": 0.05} if with_telemetry else None,
    )
    if tamper_sig:
        att = {**att, "attestation_sha256": "0" * 64}
    AuditService(db_session).add(
        ws.id,
        None,
        "pdlc.pr_review.attested",
        resource_type="pr_review",
        resource_id=f"github:acme/billing#42@{att_commit[:12]}",
        resource_name="acme/billing#42",
        details=att,
        actor_type="system",
    )
    db_session.flush()

    if with_telemetry:
        db_session.add(LLMUsage(
            workspace_id=ws.id, model_id="claude", provider="anthropic", tier="direct",
            execution_id=f"workflow_run:{run.id}", input_tokens=2000, output_tokens=500,
            total_tokens=2500, input_cost=0.04, output_cost=0.06, total_cost=0.10,
        ))
        db_session.add(SandboxSession(
            workspace_id=ws.id, task_id="t1", driver="local", image_ref="py:3.12",
            workflow_run_id=run.id, created_at=started, destroyed_at=check_done,
            expires_at=now + timedelta(hours=1), status="destroyed",
        ))

    if with_standing_rule:
        giver_id = requester.id if rule_owner_is_requester else admin.id
        db_session.add(WorkflowStandingRule(
            workspace_id=ws.id, name="routine-auto-merge", check_name="github.merge",
            only_for={"repo": ["acme/billing"], "into": ["main"]}, reason="docs",
            ends_at=now + timedelta(days=30), turned_on_by=giver_id, turned_on_at=now - timedelta(days=1),
        ))
    db_session.flush()
    return ws, requester, admin, app, run


def _patch_editions(monkeypatch) -> None:
    monkeypatch.setenv("AUDIT_SIGNING_KEY", "prd325-w2-test-audit-signing-key-0123456789abcdef")
    monkeypatch.setattr(
        config,
        "AUDIT_SIGNING_KEY",
        "prd325-w2-test-audit-signing-key-0123456789abcdef",
        raising=False,
    )
    monkeypatch.setattr(
        editions,
        "current",
        lambda orig=editions.current(): replace(orig, core_pr_merge=True, independent_approval_lock=True),
    )


def test_scorecard_auto_eligible_all_gates_pass(db_session, monkeypatch):
    monkeypatch.setattr(config, "TICKET_APPROVE_MERGES_PR_REPOS", "acme/billing")
    _patch_editions(monkeypatch)
    ws, _req, _adm, app, run = _seed_scorecard_world(db_session)

    sc = build_verification_scorecard(db_session, ws.id, run, app=app)
    assert sc["final_risk_tier"] == TIER_ROUTINE
    assert sc["is_verified_good"] is True
    assert sc["merge_blocked"] is False
    assert sc["routing_decision"] == ROUTING_AUTO_ELIGIBLE
    assert sc["standing_rule_opted_in"] is True
    assert sc["standing_rule_name"] == "routine-auto-merge"
    assert sc["telemetry_gaps"] == []
    assert sc["speed_to_verified_good_seconds"] is not None
    assert sc["cost_per_verified_task_usd"] is not None


def test_scorecard_rejects_requester_or_author_standing_rule(db_session, monkeypatch):
    monkeypatch.setattr(config, "TICKET_APPROVE_MERGES_PR_REPOS", "acme/billing")
    _patch_editions(monkeypatch)

    ws1, _r1, _a1, app1, run1 = _seed_scorecard_world(db_session, rule_owner_is_requester=True)
    sc1 = build_verification_scorecard(db_session, ws1.id, run1, app=app1)
    assert sc1["standing_rule_opted_in"] is False
    assert sc1["routing_decision"] == ROUTING_SINGLE_APPROVER

    ws2, _r2, _a2, app2, run2 = _seed_scorecard_world(db_session, rule_owner_is_author=True)
    sc2 = build_verification_scorecard(db_session, ws2.id, run2, app=app2)
    assert sc2["standing_rule_opted_in"] is False
    assert sc2["routing_decision"] == ROUTING_SINGLE_APPROVER


def test_scorecard_tampered_sig_stale_commit_and_monotonic_tier(db_session, monkeypatch):
    monkeypatch.setattr(config, "TICKET_APPROVE_MERGES_PR_REPOS", "acme/billing")
    _patch_editions(monkeypatch)

    ws1, _r1, _a1, app1, run1 = _seed_scorecard_world(db_session, tamper_sig=True)
    sc1 = build_verification_scorecard(db_session, ws1.id, run1, app=app1)
    assert sc1["final_risk_tier"] == TIER_SENSITIVE
    assert sc1["routing_decision"] == ROUTING_SEGREGATED_FOUR_EYES
    assert sc1["merge_blocked"] is True
    assert "review_attestation_invalid" in sc1["block_reasons"]

    ws2, _r2, _a2, app2, run2 = _seed_scorecard_world(db_session, att_commit=STALE_SHA)
    sc2 = build_verification_scorecard(db_session, ws2.id, run2, app=app2)
    assert sc2["final_risk_tier"] == TIER_SENSITIVE
    assert sc2["routing_decision"] == ROUTING_SEGREGATED_FOUR_EYES
    assert "review_attestation_stale" in sc2["block_reasons"]

    ws3, _r3, _a3, app3, run3 = _seed_scorecard_world(db_session, risk_tier=TIER_SENSITIVE)
    sc3 = build_verification_scorecard(db_session, ws3.id, run3, app=app3, caller_tier=TIER_ROUTINE)
    assert sc3["final_risk_tier"] == TIER_SENSITIVE
    assert sc3["routing_decision"] == ROUTING_SEGREGATED_FOUR_EYES

    # Also verify altered PRD-313 audit signature escalates to sensitive + segregated_four_eyes.
    from core.workspaces import audit_signing

    ws4, _r4, _a4, app4, run4 = _seed_scorecard_world(db_session)
    monkeypatch.setattr(audit_signing, "check", lambda _row, _keys: audit_signing.ALTERED)
    sc4 = build_verification_scorecard(db_session, ws4.id, run4, app=app4)
    assert sc4["review_attestation"]["signature_status"] == audit_signing.ALTERED
    assert sc4["review_attestation"]["verified"] is False
    assert sc4["final_risk_tier"] == TIER_SENSITIVE
    assert sc4["routing_decision"] == ROUTING_SEGREGATED_FOUR_EYES
    assert "review_attestation_invalid" in sc4["block_reasons"]


def test_scorecard_missing_telemetry_blocks_auto_eligible(db_session, monkeypatch):
    monkeypatch.setattr(config, "TICKET_APPROVE_MERGES_PR_REPOS", "acme/billing")
    _patch_editions(monkeypatch)

    ws, _req, _adm, app, run = _seed_scorecard_world(db_session, with_telemetry=False)
    sc = build_verification_scorecard(db_session, ws.id, run, app=app)
    assert sc["cost_per_verified_task_usd"] is None
    assert "missing_run_llm_cost" in sc["telemetry_gaps"]
    assert sc["routing_decision"] == ROUTING_SINGLE_APPROVER


def test_scorecard_audit_event_on_merge_gate_not_get(db_session, monkeypatch):
    monkeypatch.setattr(config, "TICKET_APPROVE_MERGES_PR_REPOS", "acme/billing")
    _patch_editions(monkeypatch)
    ws, _req, _adm, app, run = _seed_scorecard_world(db_session)

    # REST GET route must be strictly read-only and workspace-scoped.
    api_app = FastAPI()
    api_app.include_router(pdlc_changes_api.router)
    ctx_holder = {"ws": ws.id}
    api_app.dependency_overrides[get_db] = lambda: db_session
    api_app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(user=_req, workspace_id=ctx_holder["ws"])
    api_app.dependency_overrides[pdlc_changes_api.VIEWER.dependency] = lambda: None
    client = TestClient(api_app)
    before_count = db_session.query(AuditLog).filter(AuditLog.action == "pdlc.scorecard.evaluated").count()
    ok = client.get(f"/api/v1/pdlc/changes/{run.id}/scorecard")
    assert ok.status_code == 200
    assert ok.json()["routing_decision"] == ROUTING_AUTO_ELIGIBLE
    assert db_session.query(AuditLog).filter(AuditLog.action == "pdlc.scorecard.evaluated").count() == before_count

    ctx_holder["ws"] = uuid4()
    assert client.get(f"/api/v1/pdlc/changes/{run.id}/scorecard").status_code == 404

    # Merge-policy emitter records signed PRD-313 audit event.
    evt_id = emit_scorecard_evaluated_audit(db_session, ws.id, run)
    assert evt_id is not None
    assert db_session.query(AuditLog).filter(AuditLog.action == "pdlc.scorecard.evaluated").count() == before_count + 1


@pytest.mark.asyncio
async def test_auto_handler_get_verification_scorecard(db_session, monkeypatch):
    monkeypatch.setattr(config, "TICKET_APPROVE_MERGES_PR_REPOS", "acme/billing")
    _patch_editions(monkeypatch)
    ws, _req, _adm, _app, run = _seed_scorecard_world(db_session)

    res = await PDLC_SPEC_HANDLERS["platform_get_verification_scorecard"](db_session, ws.id, {"run_id": str(run.id)})
    assert res["success"] is True
    assert res["scorecard"]["run_id"] == str(run.id)
    assert res["scorecard"]["routing_decision"] == ROUTING_AUTO_ELIGIBLE

    bad = await PDLC_SPEC_HANDLERS["platform_get_verification_scorecard"](db_session, uuid4(), {"run_id": str(run.id)})
    assert bad["success"] is False


def test_scorecard_missing_persisted_integrity_fails_closed(db_session, monkeypatch):
    monkeypatch.setattr(config, "TICKET_APPROVE_MERGES_PR_REPOS", "acme/billing")
    _patch_editions(monkeypatch)
    ws, _req, _adm, app, run = _seed_scorecard_world(db_session)
    rec = dict(run.record)
    rec.pop("test_integrity", None)
    run.record = rec
    db_session.flush()

    sc = build_verification_scorecard(db_session, ws.id, run, app=app)
    assert sc["test_integrity"]["verdict"] == VERDICT_ERROR
    assert "missing_test_integrity" in sc["test_integrity"]["finding_codes"]
    assert sc["final_risk_tier"] == TIER_SENSITIVE
    assert sc["routing_decision"] == ROUTING_SEGREGATED_FOUR_EYES


def test_scorecard_github_link_author_and_unlinked_and_empty_rule_blocked(db_session, monkeypatch):
    from core.models.pdlc_approvals import UserGithubLink

    monkeypatch.setattr(config, "TICKET_APPROVE_MERGES_PR_REPOS", "acme/billing")
    _patch_editions(monkeypatch)

    # Admin's GitHub login differs from email/username — matched via UserGithubLink!
    ws1, _r1, adm1, app1, run1 = _seed_scorecard_world(db_session)
    db_session.add(UserGithubLink(workspace_id=ws1.id, user_id=adm1.id, github_login="adm-octocat"))
    run1.because = {"source": "pdlc_ticket_to_merge", "authors": ["adm-octocat"]}
    db_session.flush()
    sc1 = build_verification_scorecard(db_session, ws1.id, run1, app=app1)
    assert sc1["standing_rule_opted_in"] is False
    assert sc1["routing_decision"] == ROUTING_SINGLE_APPROVER

    # Unlinked author under independent_approval_lock=True fails closed!
    ws2, _r2, _a2, app2, run2 = _seed_scorecard_world(db_session)
    run2.because = {"source": "pdlc_ticket_to_merge", "authors": ["mystery-gh-user"]}
    db_session.flush()
    sc2 = build_verification_scorecard(db_session, ws2.id, run2, app=app2)
    assert sc2["standing_rule_opted_in"] is False
    assert sc2["routing_decision"] == ROUTING_SINGLE_APPROVER

    # Empty only_for={} Standing Rule must never match all repos!
    ws3, _r3, _a3, app3, run3 = _seed_scorecard_world(db_session)
    rule = db_session.query(WorkflowStandingRule).filter(WorkflowStandingRule.workspace_id == ws3.id).first()
    rule.only_for = {}
    db_session.flush()
    sc3 = build_verification_scorecard(db_session, ws3.id, run3, app=app3)
    assert sc3["standing_rule_opted_in"] is False
    assert sc3["routing_decision"] == ROUTING_SINGLE_APPROVER


def test_scorecard_missing_expected_attestation_escalates(db_session, monkeypatch):
    monkeypatch.setattr(config, "TICKET_APPROVE_MERGES_PR_REPOS", "acme/billing")
    _patch_editions(monkeypatch)
    ws, _req, _adm, app, run = _seed_scorecard_world(db_session)
    rec = dict(run.record)
    steps = dict(rec["steps"])
    steps["final-head-review"] = {
        "state": "done",
        "answer": {"skipped": False, "attestation_event_id": str(uuid4()), "review_run_id": str(uuid4())},
    }
    rec["steps"] = steps
    run.record = rec
    db_session.flush()

    sc = build_verification_scorecard(db_session, ws.id, run, app=app)
    assert sc["review_attestation"]["present"] is False
    assert sc["final_risk_tier"] == TIER_SENSITIVE
    assert sc["routing_decision"] == ROUTING_SEGREGATED_FOUR_EYES
    assert "review_attestation_missing" in sc["block_reasons"]


@pytest.mark.asyncio
async def test_live_evaluate_pr_risk_runs_sec08(monkeypatch):
    from contextlib import asynccontextmanager
    from services.pdlc import risk as risk_mod
    from services.workflow_engine.checks import github as gh_mod

    monkeypatch.setattr(risk_mod, "_load_app_risk_context", lambda _ws, _ref: ((), 10, "pytest -q"))

    @asynccontextmanager
    async def _fake_reading(_ws):
        async def _ask(action, _params):
            if action == "GITHUB_GET_A_PULL_REQUEST":
                return {"head": {"sha": HEAD_SHA}, "base": {"sha": BASE_SHA}}
            return {"files": [{"filename": "tests/test_pay.py", "status": "modified", "patch": "+@pytest.mark.skip\n", "changes": 1}]}
        yield _ask

    monkeypatch.setattr(gh_mod, "reading", _fake_reading)
    monkeypatch.setattr(risk_mod, "_load_base_provider_best_effort", _async_none)

    out = await risk_mod.evaluate_pr_risk(uuid4(), app_ref="billing", repo="acme/billing", pull_number=7, commit=HEAD_SHA)
    assert out["tier"] == TIER_SENSITIVE
    assert out["base_sha"] == BASE_SHA
    assert out["test_integrity"]["verdict"] == VERDICT_ESCALATE
    assert "test_skipped" in out["test_integrity"]["finding_codes"]


async def _async_none(*_args, **_kwargs):
    return None
