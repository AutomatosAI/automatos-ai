"""PRD-325 Wave 1 unit & API tests: Living Spec Compiler, BaseRefFileProvider, Context Packets, Workflows & Tools."""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import pdlc_specs as pdlc_specs_api
from core.auth.a_person import require_a_person
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.context_guard import count_tokens
from core.database.database import get_db
from modules.context.budget import RenderedSection, TokenBudget, TokenBudgetManager
from modules.tools.discovery.handlers_pdlc_specs import PDLC_SPEC_HANDLERS
from modules.tools.execution.grill_me_answers import OTHER_FRAME, OWN_WORDS_ON_THE_CARD
from modules.tools.untrusted_output import BEGIN_MARKER, END_MARKER
from services.pdlc.app_yaml import AppYamlError, parse_app_yaml
from services.pdlc.base_ref_files import (
    BaseRefError,
    InMemoryBaseRefProvider,
    LocalGitBaseRefProvider,
    validate_protected_ref,
)
from services.pdlc.change_proof_spec import (
    extract_agreement_with_spec_fallback,
    extract_context_manifests,
    extract_spec_projection,
)
from services.pdlc.context_packet import (
    TIER_COMPOUND_LEARNINGS,
    TIER_NEIGHBORS_1HOP,
    TIER_PATH_STANDARDS,
    TIER_SPEC_SLICE,
    TIER_TOUCHED_FILES,
    CompoundLearningRef,
    ContextItem,
    build_packet_from_provider,
    compile_context_packet,
)
from services.pdlc.living_spec import (
    AcceptanceCriterion,
    LivingSpec,
    Requirement,
    SpecCompileError,
    SpecParseError,
    SpecVersionConflictError,
    TicketContext,
    amend_spec,
    compile_l0_bypass,
    compile_living_spec,
    derive_ceremony_tier,
    load_ephemeral_own_words,
    parse_living_spec,
    project_change_proof_block,
    project_coding_agent_brief,
    project_pr_review_rubric,
    project_verifier_checklist,
    render_living_spec,
    validate_traceability,
)
from services.pdlc.pr_review_bot import ReviewConfigError, parse_review_config
from services.pdlc.spec_checks import do_load_living_spec
from services.pdlc.yaml12 import load_yaml12
from services.workflow_engine.checks import CATALOGUE
from services.workflow_engine.checks.base import Call, CheckFailed
from services.workflow_engine.format import parse as parse_workflow

SECRET_OWN_WORDS = "NEVER_LEAK_THIS_PERSONAL_NOTE_XYZ987"
SECRET_API_KEY = "sk-abcdefghijklmnopqrstuvwxyz123456"
ACTOR_IDENTITY = "user:42-secret-actor"


def _sample_card(*, with_other: bool = True, skipped_second: bool = False) -> Dict[str, Any]:
    ans1: Dict[str, Any] = {"question_id": "q_scope", "selected_option_ids": ["opt_strict"], "skipped": False}
    if with_other:
        ans1["other_text"] = SECRET_OWN_WORDS
    ans2: Dict[str, Any] = (
        {"question_id": "q_log", "selected_option_ids": [], "skipped": True}
        if skipped_second
        else {"question_id": "q_log", "selected_option_ids": ["opt_redact"], "skipped": False}
    )
    return {
        "type": "grill_me_card@1",
        "card_id": "gm_a1b2c3d4",
        "title": "Webhook replay protection",
        "context": "Ensure deliveries are workspace-scoped.",
        "locked": True,
        "answered_by": ACTOR_IDENTITY,
        "answered_at": "2026-12-29T18:00:00+00:00",
        "questions": [
            {
                "id": "q_scope",
                "prompt": "Replay endpoint scoping",
                "allow_other": True,
                "multi_select": False,
                "options": [
                    {"id": "opt_strict", "label": "Strict workspace match", "recommended": True, "rationale": "Tenant isolation"},
                    {"id": "opt_admin", "label": "Allow cross-workspace admin replay", "rationale": "Risky"},
                ],
            },
            {
                "id": "q_log",
                "prompt": "401 logging behavior",
                "allow_other": False,
                "multi_select": False,
                "options": [
                    {"id": "opt_redact", "label": "Zero raw body on 401", "recommended": True},
                    {"id": "opt_store", "label": "Store raw body"},
                ],
            },
        ],
        "answers": [ans1, ans2],
    }


def _sample_ticket(**overrides: Any) -> TicketContext:
    base = {
        "ticket_id": 42,
        "title": "Enforce workspace-scoped webhook replay checks",
        "repo": "AutomatosAI/automatos-ai",
        "base_branch": "main",
        "task_branch": "automatos/task-42-abcd1234",
        "risk_tier": "standard",
    }
    base.update(overrides)
    return TicketContext(**base)


# ---------------------------------------------------------------------------
# 1. Shared strict YAML 1.2 loader
# ---------------------------------------------------------------------------

def test_yaml12_rejects_anchors_aliases_duplicates_and_yes_no_bools():
    with pytest.raises(ValueError, match="anchors|aliases"):
        load_yaml12("a: &x 1\nb: *x\n")
    with pytest.raises(ValueError, match="Duplicate key"):
        load_yaml12("a: 1\na: 2\n")
    with pytest.raises(ValueError, match="Unhashable"):
        load_yaml12("{[1, 2]: 3}\n")
    parsed = load_yaml12("flag: yes\noff_flag: off\nreal_true: true\n")
    assert parsed["flag"] == "yes" and not isinstance(parsed["flag"], bool)
    assert parsed["off_flag"] == "off" and not isinstance(parsed["off_flag"], bool)
    assert parsed["real_true"] is True
    with pytest.raises(ReviewConfigError):
        parse_review_config("enabled: yes\n")


# ---------------------------------------------------------------------------
# 2. Living Spec compiler, round-trip, tamper detection & GDPR invariant
# ---------------------------------------------------------------------------

def test_living_spec_round_trip_and_tamper_detection():
    spec = compile_living_spec(_sample_card(skipped_second=True), _sample_ticket(), source_message_id=str(uuid4()))
    doc = render_living_spec(spec)
    reparsed = parse_living_spec(doc, verify_digest=True)
    assert reparsed.spec_id == spec.spec_id
    assert reparsed.digest_sha256 == spec.digest_sha256
    assert reparsed.ceremony_tier == "L1"
    assert len(reparsed.open_questions) == 1
    assert validate_traceability(reparsed).ok is True

    tampered = doc.replace("Strict workspace match", "Loosened match", 1)
    with pytest.raises(SpecParseError, match="digest mismatch"):
        parse_living_spec(tampered, verify_digest=True)


def test_gdpr_omits_other_text_and_answered_by_from_all_persisted_surfaces():
    spec = compile_living_spec(_sample_card(with_other=True), _sample_ticket(), source_message_id=str(uuid4()))
    assert "answered_by" not in spec.to_dict()
    assert spec.answered_at == "2026-12-29T18:00:00+00:00"

    rendered = render_living_spec(spec)
    verifier = project_verifier_checklist(spec)
    rubric = project_pr_review_rubric(spec)
    cp_block = project_change_proof_block(spec)
    default_brief = project_coding_agent_brief(spec, include_own_words=False)

    for surface in (json.dumps(spec.to_dict()), rendered, json.dumps(verifier), json.dumps(rubric), json.dumps(cp_block), json.dumps(default_brief)):
        assert SECRET_OWN_WORDS not in surface
        assert ACTOR_IDENTITY not in surface
        assert "answered_by" not in surface
    assert OWN_WORDS_ON_THE_CARD in rendered

    ephemeral_brief = project_coding_agent_brief(spec, include_own_words=True)
    assert ephemeral_brief["includes_own_words"] is True
    assert OTHER_FRAME in ephemeral_brief["prompt_markdown"]
    assert f"> {SECRET_OWN_WORDS}" in ephemeral_brief["prompt_markdown"]


def test_living_spec_rejects_answered_by_in_persisted_frontmatter():
    spec = compile_living_spec(_sample_card(with_other=False), _sample_ticket())
    raw = spec.to_dict()
    raw["answered_by"] = ACTOR_IDENTITY
    with pytest.raises(SpecParseError, match="answered_by"):
        LivingSpec.from_dict(raw, verify_digest=False)


# ---------------------------------------------------------------------------
# 3. L0 bypass, monotonic amendments & orphan detection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("overrides,reason", [
    ({"risk_tier": "sensitive", "changed_files_estimate": 1, "lines_changed_estimate": 5}, "Fix typo"),
    ({"risk_tier": "standard", "changed_files_estimate": 1, "lines_changed_estimate": 5}, "Fix typo"),
    ({"risk_tier": "routine"}, "Missing both estimates"),
    ({"risk_tier": "routine", "changed_files_estimate": 1}, "Missing lines estimate"),
    ({"risk_tier": "routine", "lines_changed_estimate": 5}, "Missing files estimate"),
    ({"risk_tier": "routine", "changed_files_estimate": 4, "lines_changed_estimate": 5}, "Fix typo"),
    ({"risk_tier": "routine", "changed_files_estimate": 1, "lines_changed_estimate": 41}, "Fix typo"),
    ({"risk_tier": "routine", "changed_files_estimate": 1, "lines_changed_estimate": 5}, "   "),
])
def test_l0_bypass_fails_closed(overrides: Dict[str, Any], reason: str):
    with pytest.raises(SpecCompileError):
        compile_l0_bypass(_sample_ticket(**overrides), reason=reason)


def test_explicit_l0_ceremony_requires_estimates():
    with pytest.raises(SpecCompileError, match="estimate"):
        derive_ceremony_tier(_sample_ticket(risk_tier="routine"), explicit_tier="L0")
    with pytest.raises(SpecCompileError, match="estimate"):
        compile_living_spec(_sample_card(with_other=False), _sample_ticket(risk_tier="routine"), ceremony_tier="L0")


def test_l0_bypass_accepts_small_routine_fix():
    spec = compile_l0_bypass(
        _sample_ticket(risk_tier="routine", changed_files_estimate=1, lines_changed_estimate=5),
        reason="Fix doc typo",
    )
    assert spec.ceremony_tier == "L0"
    assert spec.l0_bypass is True
    assert validate_traceability(spec).ok is True


def test_monotonic_amendments_no_downgrade_no_id_reuse():
    spec = compile_living_spec(_sample_card(with_other=False), _sample_ticket(risk_tier="standard"))
    with pytest.raises(SpecCompileError, match="cannot be lowered"):
        amend_spec(spec, amended_by="user:1", amended_at="2026-12-29T19:00:00Z", reason="Try downgrade", new_risk_tier="routine")

    v2 = amend_spec(
        spec, amended_by="user:1", amended_at="2026-12-29T19:00:00Z", reason="Escalate and replace REQ-02",
        remove_req_ids=("REQ-02",), remove_ac_ids=("AC-02",),
        add_requirements=({"statement": "Add replay nonce check", "ac_statement": "Nonce replay returns 409"},),
        new_risk_tier="sensitive",
    )
    assert v2.version == 2
    assert v2.risk_tier == "sensitive"
    assert v2.ceremony_tier == "L2"
    assert "REQ-03" in [r.id for r in v2.requirements]
    assert "AC-03" in [a.id for a in v2.acceptance_criteria]
    assert validate_traceability(v2).ok is True


def test_orphan_req_ac_and_dangling_detection():
    spec = compile_living_spec(_sample_card(with_other=False), _sample_ticket())
    orphan_req = replace(
        spec,
        requirements=(*spec.requirements, Requirement(id="REQ-99", statement="Orphan", source_question_id=None)),
        acceptance_criteria=(*spec.acceptance_criteria, AcceptanceCriterion(id="AC-99", req_ids=(), statement="Unlinked")),
    )
    report = validate_traceability(orphan_req)
    assert report.ok is False
    assert "REQ-99" in report.orphan_req_ids
    assert "AC-99" in report.orphan_ac_ids

    dangling = replace(
        spec,
        acceptance_criteria=(*spec.acceptance_criteria, AcceptanceCriterion(id="AC-98", req_ids=("REQ-77",), statement="Bad ref")),
    )
    d_rep = validate_traceability(dangling)
    assert d_rep.ok is False
    assert "AC-98->REQ-77(missing)" in d_rep.dangling_req_refs


# ---------------------------------------------------------------------------
# 4. BaseRefFileProvider & TokenBudgetManager hard ceiling
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_ref", ["", "-foo", "--upload-pack=evil", "refs/pull/42/head", "pull/10/merge", "refs/merge-requests/1/head", "../evil"])
def test_base_ref_rejects_untrusted_refs(bad_ref: str):
    with pytest.raises(BaseRefError):
        validate_protected_ref(bad_ref)


def test_app_yaml_rejects_leading_dash_branch():
    from services.pdlc.app_yaml import validate_branch_name

    with pytest.raises(AppYamlError):
        validate_branch_name("-bad-branch")


def test_local_git_base_ref_provider_reads_pinned_commit_not_working_tree(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "AGENTS.md").write_text("## Hard rules\nBase rule.\n", encoding="utf-8")
    (repo / "escape_link.md").symlink_to("/etc/hosts")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True, capture_output=True)
    base_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    # Untrusted local working tree / PR head mutation must NOT be visible via BaseRefFileProvider.
    (repo / "AGENTS.md").write_text("## Hard rules\nPOISONED PR HEAD RULE\n", encoding="utf-8")
    with LocalGitBaseRefProvider(repo, base_sha) as provider:
        listed = provider.list_files()
        assert "AGENTS.md" in listed
        assert "escape_link.md" not in listed
        content = provider.read_text("AGENTS.md")
        assert content is not None and "Base rule." in content
        assert "POISONED" not in content


def test_token_budget_manager_hard_ceiling_and_legacy_compat():
    mgr = TokenBudgetManager()
    big = "word " * 200
    secs = [
        RenderedSection(name="s1", priority=1, content=big, token_estimate=count_tokens(big)),
        RenderedSection(name="s2", priority=2, content=big, token_estimate=count_tokens(big)),
        RenderedSection(name="s3", priority=4, content=big, token_estimate=count_tokens(big)),
    ]
    budget = TokenBudget(total=100, reserved_for_response=0, reserved_for_messages=0)

    legacy_inc, legacy_trim = mgr.allocate(secs, budget)
    assert "s3" in legacy_trim
    assert sum(s.token_estimate for s in legacy_inc) > 100  # legacy P1-P2 never dropped

    hard_inc, _hard_trim, manifest = mgr.allocate_with_manifest(secs, budget, hard_ceiling=True)
    assert manifest.total_tokens <= 100
    assert sum(s.token_estimate for s in hard_inc) <= 100
    assert len(manifest.packet_sha256) == 64


# ---------------------------------------------------------------------------
# 5. Context Packet compiler: hard ceiling, 35% cap, standards protection, redaction & determinism
# ---------------------------------------------------------------------------

def test_context_packet_neighbor_cap_protects_standards_and_emits_fanout_manifest():
    files: Dict[str, str] = {
        "AGENTS.md": "## Hard rules\nAlways enforce workspace scoping.\n\n## Code shape\nMax 800 lines.\n",
        "orchestrator/services/pdlc/target.py": "EXPECTED_HEAD = 'abc123def'\ndef do_work():\n    return EXPECTED_HEAD\n",
    }
    for i in range(20):
        files[f"orchestrator/tests/test_head_pin_{i:02d}.py"] = (
            f"EXPECTED_HEAD = 'abc123def'\ndef test_pin_{i:02d}():\n    assert EXPECTED_HEAD == 'abc123def'\n"
            + ("# filler line for token pressure\n" * 30)
        )
    provider = InMemoryBaseRefProvider(files, base_ref="main")
    pkt = build_packet_from_provider(
        task_id="t-fanout",
        base_ref_provider=provider,
        spec_text="Update EXPECTED_HEAD safely.",
        touched_files=["orchestrator/services/pdlc/target.py"],
        token_budget=2500,
        focus_terms=["EXPECTED_HEAD"],
        compound_learnings=[CompoundLearningRef("cl1", ("orchestrator/**",), ("pin",), "Update all head pins.")],
    )
    assert pkt.manifest.total_tokens <= 2500
    assert pkt.manifest.budget_by_tier[TIER_NEIGHBORS_1HOP] <= int(2500 * 0.35) + 50
    for item in pkt.items:
        if item.tier == TIER_NEIGHBORS_1HOP:
            assert count_tokens(item.content) <= 350
    assert pkt.manifest.budget_by_tier[TIER_PATH_STANDARDS] > 0
    assert len(pkt.manifest.mechanical_fanout_refs) > 0
    assert BEGIN_MARKER in pkt.fenced_rendered and END_MARKER in pkt.fenced_rendered


def test_context_packet_redacts_secrets_and_is_deterministic():
    c1 = ContextItem("spec:1", TIER_SPEC_SLICE, "task:spec", f"Use key {SECRET_API_KEY}", score=1.0)
    c2 = ContextItem("touched:a", TIER_TOUCHED_FILES, "a.py", "def f(): return 1\n", score=0.9)
    c3 = ContextItem("std:1", TIER_PATH_STANDARDS, "AGENTS.md#hard", "## Hard rules\nNo secrets.\n", score=0.8)
    c4 = ContextItem("learn:1", TIER_COMPOUND_LEARNINGS, "learnings/1", "Check timeouts.", score=0.5)

    p1 = compile_context_packet(task_id="det", candidates=[c4, c2, c3, c1], token_budget=1200, git_ref="main")
    p2 = compile_context_packet(task_id="det", candidates=[c1, c3, c2, c4], token_budget=1200, git_ref="main")
    assert p1.manifest.packet_sha256 == p2.manifest.packet_sha256
    assert p1.rendered == p2.rendered
    assert SECRET_API_KEY not in p1.rendered
    assert "[REDACTED]" in p1.rendered


# ---------------------------------------------------------------------------
# 6. app_yaml.py extensions
# ---------------------------------------------------------------------------

def test_app_yaml_living_spec_and_context_packet_validation():
    cfg = parse_app_yaml("""
version: 1
check: "pytest -q"
living_spec:
  commit_to_repo: true
  default_ceremony: "L2"
context_packet:
  mode: "packet"
  budget_tokens: 16000
  max_neighbors_share: 0.30
  max_neighbor_tokens: 300
""")
    assert cfg.living_spec_commit_to_repo is True
    assert cfg.living_spec_default_ceremony == "L2"
    assert cfg.context_packet_mode == "packet"
    assert cfg.context_packet_budget_tokens == 16000
    assert cfg.context_packet_max_neighbors_share == 0.30
    assert cfg.context_packet_max_neighbor_tokens == 300

    with pytest.raises(AppYamlError):
        parse_app_yaml("version: 1\ncontext_packet:\n  mode: invalid\n")
    with pytest.raises(AppYamlError):
        parse_app_yaml("version: 1\ncontext_packet:\n  budget_tokens: 500\n")


# ---------------------------------------------------------------------------
# 7. change_proof_spec.py & workflow YAMLs & pdlc.load-living-spec
# ---------------------------------------------------------------------------

def test_change_proof_spec_and_manifest_projection():
    spec = compile_living_spec(_sample_card(with_other=True), _sample_ticket())
    doc = render_living_spec(spec)
    pkt = compile_context_packet(
        task_id="r1", candidates=[ContextItem("s", TIER_SPEC_SLICE, "spec", "hello", score=1.0)],
        token_budget=500, git_ref="main",
    )
    run = MagicMock()
    run.facts = {"spec_deliverable_id": "deliv-1"}
    run.record = {
        "steps": {
            "load-spec": {"state": "done", "gave": {"ok": True, "spec_markdown": doc, "deliverable_id": "deliv-1", "acceptance-criteria": "AC-01", "plan": "REQ-01"}},
            "verify-r1": {"state": "done", "gave": {"ac_results": [{"ac_id": "AC-01", "status": "passed", "evidence": "ok"}]}},
            "review": {"state": "done", "gave": {"findings-json": json.dumps({"findings": [{"title": "[AC-02] missing check", "fingerprint": "deadbeef12345678"}]})}},
            "change-r1": {"state": "done", "gave": {"context_manifest": pkt.manifest.to_dict()}},
        }
    }
    proj = extract_spec_projection(run)
    assert proj is not None and proj["digest_valid"] is True
    assert SECRET_OWN_WORDS not in json.dumps(proj)
    assert "answered_by" not in json.dumps(proj)
    assert proj["traceability_summary"]["passed"] == 1
    assert proj["matrix"][1]["review_finding_refs"] == ["deadbeef12345678"]

    manifests = extract_context_manifests(run)
    assert len(manifests) == 1 and manifests[0]["packet_sha256"] == pkt.manifest.packet_sha256

    agree = extract_agreement_with_spec_fallback({}, {}, {"state": "done"}, {"ok": True, "acceptance-criteria": "AC-01", "plan": "REQ-01"})
    assert agree["acceptance_criteria"] == "AC-01" and agree["plan"] == "REQ-01"
    # Unclear agree step must never be overwritten by an empty load-spec step.
    unclear = extract_agreement_with_spec_fallback(
        {"state": "done"}, {"clear": False, "cannot-do": False, "question": "Clarify?", "acceptance-criteria": "", "plan": ""},
        {"state": "done"}, {"has_spec": False, "ok": True, "acceptance-criteria": "", "plan": ""},
    )
    assert unclear["clear"] is False and unclear["question"] == "Clarify?"


@pytest.mark.asyncio
async def test_workflow_load_living_spec_check_and_yaml_validity():
    from services.workflow_engine.start import _facts as start_check_facts

    specs = {k: v.spec for k, v in CATALOGUE.items()}
    root = Path(__file__).resolve().parents[1] / "services" / "pdlc"
    for name in ("take-ticket-to-merge.yaml", "review-pull-request.yaml", "review-merge-request.yaml"):
        parsed = parse_workflow((root / name).read_text(encoding="utf-8"), specs)
        if name == "take-ticket-to-merge.yaml":
            checked = start_check_facts(parsed.body, {"ticket": 42, "app": "app-1", "repo": "acme/demo", "branch": "automatos/task-42-ab12", "base": "main"})
            assert checked["ticket"] == 42
        else:
            checked = start_check_facts(parsed.body, {"repo": "acme/demo", "pull": 7, "commit": "a" * 40, "branch": "main"})
            assert checked["pull"] == 7

    empty_call = Call(workspace_id=uuid4(), run_id=uuid4(), step="load-spec", inputs={})
    with patch("services.pdlc.spec_checks._read_run_spec_refs", return_value=("", "")):
        assert (await do_load_living_spec(empty_call))["has_spec"] is False

    spec = compile_living_spec(_sample_card(with_other=False), _sample_ticket())
    doc = render_living_spec(spec)
    with patch("services.pdlc.spec_checks.SessionLocal", return_value=MagicMock()), patch(
        "services.pdlc.spec_checks.load_living_spec_deliverable", new=AsyncMock(return_value=(spec, {"file_path": "specs/x.md"})),
    ):
        ans = await do_load_living_spec(Call(workspace_id=uuid4(), run_id=uuid4(), step="load-spec", inputs={"deliverable_id": str(uuid4())}))
        assert ans["has_spec"] is True and ans["spec_id"] == spec.spec_id
        assert "REQ-01" in ans["plan"] and "AC-01" in ans["acceptance-criteria"]

    with patch("services.pdlc.spec_checks.SessionLocal", return_value=MagicMock()), patch(
        "services.pdlc.spec_checks.load_living_spec_deliverable", new=AsyncMock(side_effect=SpecParseError("tampered")),
    ):
        with pytest.raises(CheckFailed, match="integrity"):
            await do_load_living_spec(Call(workspace_id=uuid4(), run_id=uuid4(), step="load-spec", inputs={"deliverable_id": str(uuid4())}))
    assert doc  # keep lint happy


# ---------------------------------------------------------------------------
# 8. REST API routes & Auto tools
# ---------------------------------------------------------------------------

def _make_test_app(ws_id, user_id: int = 7):
    app = FastAPI()
    app.include_router(pdlc_specs_api.router)
    ctx = RequestContext(user=MagicMock(id=user_id, clerk_user_id="u_7", email="u7@example.com"), workspace_id=ws_id)
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[get_db] = lambda: MagicMock()
    app.dependency_overrides[require_a_person] = lambda: user_id
    for route in app.routes:
        for dep in getattr(route, "dependant", MagicMock(dependencies=[])).dependencies:
            fn = dep.call
            if fn in (require_a_person,):
                app.dependency_overrides[fn] = lambda: user_id
    return TestClient(app)


def test_api_pdlc_specs_compile_l0_get_amend_and_preview():
    ws_id = uuid4()
    stored: Dict[str, tuple[LivingSpec, Dict[str, Any]]] = {}
    app = FastAPI()
    app.include_router(pdlc_specs_api.router)
    ctx = RequestContext(user=MagicMock(id=7, clerk_user_id="u_7", email="u7@example.com"), workspace_id=ws_id)
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[get_db] = lambda: MagicMock()
    app.dependency_overrides[require_a_person] = lambda: 7
    app.dependency_overrides[pdlc_specs_api.VIEWER.dependency] = lambda: ctx
    app.dependency_overrides[pdlc_specs_api.EDITOR_CREATE.dependency] = lambda: ctx
    app.dependency_overrides[pdlc_specs_api.HUMAN.dependency] = lambda: 7

    async def fake_write(_ws, spec):
        return f"specs/{spec.spec_id}_v{spec.version}.md"

    def fake_register(_db, _ws, spec, path, **_kw):
        did = str(uuid4())
        stored[did] = (spec, {"file_path": path})
        return did

    async def fake_load(_db, _ws, did, **_kw):
        return stored.get(str(did))

    client = TestClient(app)
    written_versions: Dict[tuple[str, int], str] = {}

    def fake_assert_avail(_db, _ws, spec_id, version):
        existing_max = max((v for (sid, v) in written_versions if sid == spec_id), default=0)
        if (spec_id, version) in written_versions or existing_max >= version:
            raise SpecVersionConflictError(f"{spec_id} v{version} conflict")

    def fake_register_ver(_db, _ws, spec, path, **_kw):
        did = str(uuid4())
        stored[did] = (spec, {"file_path": path})
        written_versions[(spec.spec_id, spec.version)] = did
        return did

    with patch.object(pdlc_specs_api, "write_living_spec_file", side_effect=fake_write), \
         patch.object(pdlc_specs_api, "register_living_spec_deliverable", side_effect=fake_register_ver), \
         patch.object(pdlc_specs_api, "load_living_spec_deliverable", side_effect=fake_load), \
         patch.object(pdlc_specs_api, "assert_spec_version_available", side_effect=fake_assert_avail), \
         patch.object(pdlc_specs_api, "_emit_spec_audit"):
        # Compile (including string ticket_id slug)
        r = client.post("/api/v1/pdlc/specs/compile", json={
            "ticket_id": "PROJ-42", "title": "Replay checks", "repo": "acme/demo", "card": _sample_card(with_other=True),
        })
        assert r.status_code == 200, r.text
        did = r.json()["deliverable_id"]
        assert SECRET_OWN_WORDS not in r.text
        assert ACTOR_IDENTITY not in r.text

        # Duplicate compile of v1 refused (immutable)
        r_dup = client.post("/api/v1/pdlc/specs/compile", json={
            "ticket_id": "PROJ-42", "title": "Replay checks", "repo": "acme/demo", "card": _sample_card(with_other=True),
        })
        assert r_dup.status_code == 409

        # Inline card + source_message_id refused (422)
        r_mix = client.post("/api/v1/pdlc/specs/compile", json={
            "ticket_id": 42, "title": "Mix", "repo": "acme/demo",
            "card": _sample_card(with_other=False), "source_message_id": str(uuid4()),
        })
        assert r_mix.status_code == 422

        # L0 fail-closed on sensitive and missing estimates
        r_bad_l0 = client.post("/api/v1/pdlc/specs/l0-bypass", json={
            "ticket_id": 43, "title": "Auth tweak", "repo": "acme/demo", "risk_tier": "sensitive",
            "changed_files_estimate": 1, "lines_changed_estimate": 2, "reason": "small",
        })
        assert r_bad_l0.status_code == 422
        r_no_est = client.post("/api/v1/pdlc/specs/l0-bypass", json={
            "ticket_id": 46, "title": "No est", "repo": "acme/demo", "risk_tier": "routine", "reason": "small",
        })
        assert r_no_est.status_code == 422

        # L0 ok on routine with explicit estimates
        r_ok_l0 = client.post("/api/v1/pdlc/specs/l0-bypass", json={
            "ticket_id": 44, "title": "Typo fix", "repo": "acme/demo", "risk_tier": "routine",
            "changed_files_estimate": 1, "lines_changed_estimate": 2, "reason": "typo",
        })
        assert r_ok_l0.status_code == 200 and r_ok_l0.json()["spec"]["ceremony_tier"] == "L0"

        # GET read-only
        r_get = client.get(f"/api/v1/pdlc/specs/{did}")
        assert r_get.status_code == 200 and r_get.json()["traceability"]["ok"] is True
        assert client.get(f"/api/v1/pdlc/specs/{uuid4()}").status_code == 404

        # Amend downgrade rejected; escalation accepted; amending superseded v1 returns 409
        r_down = client.post(f"/api/v1/pdlc/specs/{did}/amend", json={"reason": "lower", "new_risk_tier": "routine"})
        assert r_down.status_code == 422
        r_up = client.post(f"/api/v1/pdlc/specs/{did}/amend", json={
            "reason": "escalate", "risk_tier": "sensitive",
            "add_requirements": ["Reject unsigned webhooks"],
        })
        assert r_up.status_code == 200 and r_up.json()["spec"]["version"] == 2 and r_up.json()["version"] == 2
        r_stale = client.post(f"/api/v1/pdlc/specs/{did}/amend", json={"reason": "overwrite v2", "new_risk_tier": "standard"})
        assert r_stale.status_code == 409

        # L0 CLI alias payload (summary / files_count / lines_count)
        r_cli_l0 = client.post("/api/v1/pdlc/specs/l0-bypass", json={
            "ticket_id": 45, "summary": "Fix typo in error message",
            "risk_tier": "routine", "files_count": 1, "lines_count": 4,
        })
        assert r_cli_l0.status_code == 200 and r_cli_l0.json()["l0_bypass"] is True

        # Preview context packet (canonical + CLI budget_tokens alias + step_id="preview")
        r_pkt = client.post("/api/v1/pdlc/context-packets/preview", json={
            "spec_text": "Fix bug", "touched_files": ["a.py"],
            "files": {"a.py": "def f(): return 1\n", "AGENTS.md": "## Hard rules\nBe safe.\n"},
            "budget_tokens": 1000,
        })
        assert r_pkt.status_code == 200
        assert r_pkt.json()["manifest"]["total_tokens"] <= 1000
        assert r_pkt.json()["manifest"]["step_id"] == "preview"
        assert r_pkt.json()["packet_sha256"] == r_pkt.json()["manifest"]["packet_sha256"]
        assert r_pkt.json()["included_count"] == len(r_pkt.json()["included"])
    assert require_workspace_permission and fake_register  # keep references used


@pytest.mark.asyncio
async def test_auto_tools_pdlc_specs_handlers():
    ws_id = uuid4()
    bad = await PDLC_SPEC_HANDLERS["platform_get_living_spec"](MagicMock(), ws_id, {"deliverable_id": "not-a-uuid"})
    assert bad["success"] is False

    spec = compile_living_spec(_sample_card(with_other=True), _sample_ticket())
    did = str(uuid4())
    with patch("modules.tools.discovery.handlers_pdlc_specs.load_living_spec_deliverable", new=AsyncMock(return_value=(spec, {"file_path": "specs/s.md"}))):
        res = await PDLC_SPEC_HANDLERS["platform_get_living_spec"](MagicMock(), ws_id, {"deliverable_id": did})
        assert res["success"] is True and SECRET_OWN_WORDS not in json.dumps(res)

    pkt_res = await PDLC_SPEC_HANDLERS["platform_preview_context_packet"](MagicMock(), ws_id, {
        "touched_files": ["a.py"], "files": {"a.py": "def f(): return 1\n"}, "token_budget": 500,
    })
    assert pkt_res["success"] is True and pkt_res["manifest"]["total_tokens"] <= 500
    assert "rendered" not in pkt_res
    assert pkt_res["external_untrusted_source"] is True
    assert BEGIN_MARKER in pkt_res["fenced_rendered"] and END_MARKER in pkt_res["fenced_rendered"]
    bad_ref = await PDLC_SPEC_HANDLERS["platform_preview_context_packet"](MagicMock(), ws_id, {
        "base_ref": "refs/pull/1/head", "touched_files": ["a.py"],
    })
    assert bad_ref["success"] is False


def test_ephemeral_own_words_blocks_unauthorized_chat_access():
    ws_id = uuid4()
    msg_id = uuid4()
    spec = compile_living_spec(_sample_card(with_other=True), _sample_ticket(), source_message_id=str(msg_id))
    fake_msg = MagicMock(id=msg_id, chat_id=uuid4(), workspace_id=ws_id, parts=[_sample_card(with_other=True)])
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = fake_msg
    ctx = RequestContext(user=MagicMock(id=99, clerk_user_id="u_99", email="u99@example.com"), workspace_id=ws_id)

    with patch("services.pdlc.living_spec.caller_can_read_message", return_value=False):
        assert load_ephemeral_own_words(db, ws_id, spec, ctx=ctx, actor_id=99) == {}
    with patch("services.pdlc.living_spec.caller_can_read_message", return_value=True):
        own = load_ephemeral_own_words(db, ws_id, spec, ctx=ctx, actor_id=99)
        assert own == {"q_scope": SECRET_OWN_WORDS}
    # Without ctx/actor_id, never leaks own words.
    assert load_ephemeral_own_words(db, ws_id, spec) == {}


def test_cli_and_frontend_payload_models_and_app_id_workspace_isolation():
    ws_id, app_id, msg_id = uuid4(), uuid4(), uuid4()
    c = pdlc_specs_api.CompileSpecRequest(
        message_id=msg_id, card_id="gm_a1b2c3d4", app_id=app_id, ticket_id=42, commit_to_repo=True,
    )
    assert c.message_id == msg_id and c.card_id == "gm_a1b2c3d4" and c.app_id == app_id and c.commit_to_repo is True
    p = pdlc_specs_api.ContextPacketPreviewRequest(
        app_id=app_id, touched_files=["src/a.py"], spec_id="spec_t42_gm_a1b2c3d4", budget_tokens=10000,
    )
    assert p.app_id == app_id and p.budget_tokens == 10000

    # Cross-workspace or missing app_id fails closed with HTTP 404.
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = None
    with pytest.raises(pdlc_specs_api.HTTPException) as exc:
        pdlc_specs_api._resolve_workspace_app(db, ws_id, app_id)
    assert exc.value.status_code == 404
