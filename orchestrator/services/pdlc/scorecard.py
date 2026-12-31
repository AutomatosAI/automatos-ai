"""PRD-325 Wave 2 (`US-203`): Strictly read-only ``VerificationScorecard`` aggregator.

Unifies:
- ``AC-XX`` coverage against the run's ``living_spec@1``
- ``SEC-08`` Base-Branch Test-Integrity Diff Gate verdict
- Cryptographically verified ``PRD-323`` / ``PRD-313`` review attestation
- Non-fabricated Speed to Verified Good (seconds) and Cost per Verified Task (USD)
- Upward-only risk tier monotonicity
- Strict ``auto_eligible`` routing gated on active ``PRD-320`` Standing Rule + merge policy

Performs ZERO database writes (no ``commit``, ``flush``, or ``add``).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple
from uuid import UUID

from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from core import editions
from core.models.core import User
from core.models.pdlc_apps import PdlcApp
from core.models.workflow_definitions import WorkflowRun, WorkflowStandingRule
from core.workspaces import audit_signing
from core.workspaces.audit import AuditLog
from services.pdlc.app_check import OUTCOME_PASSED, find_pdlc_app
from services.pdlc.approvals import resolve_github_authors
from services.pdlc.change_proof_spec import (
    _extract_ac_results_from_findings,
    _parse_json_list,
    extract_spec_projection,
)
from services.pdlc.ha_guardrails import evaluate_app_multi_replica_advisories
from services.pdlc.merge_policy import _repo_is_listed
from services.pdlc.review_attestation import (
    ATTESTATION_ACTION,
    ATTESTATION_RESOURCE_TYPE,
    project_attestation_row,
)
from services.pdlc.risk import TIER_ROUTINE, TIER_SENSITIVE, TIER_STANDARD
from services.pdlc.scorecard_telemetry import compute_cost_metrics, compute_speed_metrics
from services.pdlc.test_integrity import VERDICT_ALLOW, VERDICT_ERROR
from services.workflow_engine import people
from services.workflow_engine.format import rules as wf_rules

_STANDING_PERMISSION = "workspace:manage"

ROUTING_AUTO_ELIGIBLE = "auto_eligible"
ROUTING_SINGLE_APPROVER = "single_approver"
ROUTING_SEGREGATED_FOUR_EYES = "segregated_four_eyes"

_TIER_RANK = {TIER_ROUTINE: 0, TIER_STANDARD: 1, TIER_SENSITIVE: 2}
_COMMIT_STEPS = ("final-head", "head-v3", "head-rv3", "head-v2", "head-rv2", "head-v1", "head-check", "head-r2", "head-r1", "open-pr")
_CHECK_STEPS = ("final-check", "check", "check-v3", "check-rv3", "check-v2", "check-rv2", "check-v1", "check-r2", "check-r1")
_VERIFY_STEPS = ("verify-r3", "verify-r2", "verify-r1")


def _step_entry(run: WorkflowRun, step_id: str) -> Mapping[str, Any]:
    record = run.record if isinstance(run.record, Mapping) else {}
    steps = record.get("steps") if isinstance(record.get("steps"), Mapping) else {}
    entry = steps.get(step_id)
    return entry if isinstance(entry, Mapping) else {}


def _step_answer(run: WorkflowRun, step_id: str) -> Mapping[str, Any]:
    entry = _step_entry(run, step_id)
    for key in ("answer", "gave", "so_far"):
        val = entry.get(key)
        if isinstance(val, Mapping) and val:
            return val
    return {}


def _max_tier(*tiers: Optional[str]) -> str:
    best = TIER_ROUTINE
    best_rank = 0
    for raw in tiers:
        clean = str(raw or "").strip().lower()
        rank = _TIER_RANK.get(clean, -1)
        if rank > best_rank:
            best = clean
            best_rank = rank
    return best


def _resolve_repo_pull_shas(run: WorkflowRun) -> Tuple[str, Optional[int], Optional[str], Optional[str], Optional[str]]:
    facts = run.facts if isinstance(run.facts, Mapping) else {}
    record = run.record if isinstance(run.record, Mapping) else {}
    repo = str(facts.get("repo") or "").strip()
    raw_pull = facts.get("pull")
    if raw_pull is None:
        raw_pull = _step_answer(run, "open-pr").get("pull")
    pull = int(raw_pull) if raw_pull is not None and str(raw_pull).isdigit() else None
    base_sha = str(facts.get("base_sha") or record.get("base_sha") or "").strip() or None
    head_sha: Optional[str] = None
    for sid in _COMMIT_STEPS:
        entry = _step_entry(run, sid)
        if entry.get("state") in (None, "off"):
            continue
        sha = str(_step_answer(run, sid).get("commit") or "").strip()
        if sha:
            head_sha = sha
            break
    if not head_sha:
        head_sha = str(facts.get("head_sha") or facts.get("commit") or "").strip() or None
    base_branch = str(facts.get("base") or facts.get("branch") or "").strip() or None
    return repo, pull, base_sha, head_sha, base_branch


def _resolve_check_outcome(run: WorkflowRun) -> Optional[str]:
    for sid in _CHECK_STEPS:
        entry = _step_entry(run, sid)
        if entry.get("state") in (None, "off"):
            continue
        outcome = _step_answer(run, sid).get("outcome")
        if outcome:
            return str(outcome)
    return None


def _compute_ac_coverage(run: WorkflowRun, head_sha: Optional[str]) -> Dict[str, Any]:
    spec = extract_spec_projection(run)
    expected: List[str] = []
    if isinstance(spec, Mapping):
        for ac in spec.get("acceptance_criteria") or ():
            if isinstance(ac, Mapping) and ac.get("status", "active") == "active" and ac.get("id"):
                expected.append(str(ac["id"]))
    results = _select_ac_results(run, head_sha)
    by_id: Dict[str, str] = {}
    for item in results:
        ac_id = str(item.get("ac_id") or item.get("id") or "").strip()
        status = str(item.get("status") or "").strip().lower()
        if ac_id:
            by_id[ac_id] = status
    if not expected:
        return {
            "expected": [],
            "verified": sorted(k for k, v in by_id.items() if v in ("pass", "passed", "verified")),
            "failed": sorted(k for k, v in by_id.items() if v in ("fail", "failed")),
            "missing": [],
            "coverage_ratio": 1.0,
            "complete": len([v for v in by_id.values() if v in ("fail", "failed")]) == 0,
            "warnings": ["no_living_spec"],
        }
    verified = [aid for aid in expected if by_id.get(aid) in ("pass", "passed", "verified")]
    failed = [aid for aid in expected if by_id.get(aid) in ("fail", "failed")]
    missing = [aid for aid in expected if aid not in verified and aid not in failed]
    ratio = round(len(verified) / len(expected), 4)
    return {
        "expected": expected,
        "verified": verified,
        "failed": failed,
        "missing": missing,
        "coverage_ratio": ratio,
        "complete": not failed and not missing,
        "warnings": [],
    }


_VERIFY_ROUND_COMMIT_STEPS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("verify-r3", ("head-v3", "head-rv3")),
    ("verify-r2", ("head-v2", "head-rv2")),
    ("verify-r1", ("head-v1", "head-check")),
)


def _paired_round_commit(run: WorkflowRun, head_steps: Tuple[str, ...], ans: Mapping[str, Any]) -> str:
    for hsid in head_steps:
        entry = _step_entry(run, hsid)
        if entry.get("state") in (None, "off"):
            continue
        sha = str(_step_answer(run, hsid).get("commit") or "").strip()
        if sha:
            return sha.lower()
    return str(ans.get("commit") or "").strip().lower()


def _select_ac_results(run: WorkflowRun, head_sha: Optional[str]) -> List[Mapping[str, Any]]:
    if not head_sha:
        return []
    target = head_sha.lower()
    for sid, head_steps in _VERIFY_ROUND_COMMIT_STEPS:
        ans = _step_answer(run, sid)
        items = _parse_json_list(ans.get("ac_results") or ans.get("ac-results"))
        if not items:
            items = _extract_ac_results_from_findings(ans.get("findings"))
        if not items:
            continue
        if _paired_round_commit(run, head_steps, ans) == target:
            return items
    return []


def _resolve_test_integrity(
    run: WorkflowRun,
    base_sha: Optional[str],
    head_sha: Optional[str],
    override: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    if isinstance(override, Mapping) and "verdict" in override:
        return dict(override)
    record = run.record if isinstance(run.record, Mapping) else {}
    stored = record.get("test_integrity") or _step_answer(run, "risk").get("test_integrity")
    if isinstance(stored, Mapping) and "verdict" in stored:
        return dict(stored)
    code = "missing_sha" if (not base_sha or not head_sha) else "missing_test_integrity"
    detail = (
        "Missing base_sha or head_sha; SEC-08 fails closed."
        if code == "missing_sha"
        else "No persisted SEC-08 test-integrity verdict found; failing closed."
    )
    return {
        "verdict": VERDICT_ERROR,
        "passed": False,
        "escalates_to_sensitive": True,
        "base_check_cmd": None,
        "base_config_sha256": None,
        "pr_attempted_harness_override": False,
        "finding_codes": [code],
        "findings": [{"code": code, "severity": "error", "path": "", "detail": detail}],
        "elapsed_ms": 0.0,
    }


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _find_attestation_row(
    db: Session,
    workspace_id: UUID,
    run: WorkflowRun,
    repo: str,
    pull: Optional[int],
) -> Optional[AuditLog]:
    rev_ans = _step_answer(run, "final-head-review")
    evt_id = str(rev_ans.get("attestation_event_id") or "").strip()
    base = db.query(AuditLog).filter(
        AuditLog.workspace_id == workspace_id,
        AuditLog.action == ATTESTATION_ACTION,
        AuditLog.resource_type == ATTESTATION_RESOURCE_TYPE,
    )
    if evt_id:
        try:
            return base.filter(AuditLog.event_id == UUID(evt_id)).first()
        except ValueError:
            return None
    rev_run_id = str(rev_ans.get("review_run_id") or "").strip()
    if rev_run_id:
        return (
            base.filter(AuditLog.details["run_id"].astext == rev_run_id)
            .order_by(AuditLog.created_at.desc(), AuditLog.id.desc())
            .first()
        )
    if repo and pull is not None:
        esc = _escape_like(repo)
        return (
            base.filter(
                or_(
                    AuditLog.resource_id.like(f"github:{esc}#{pull}@%", escape="\\"),
                    AuditLog.resource_id.like(f"gitlab:{esc}#{pull}@%", escape="\\"),
                )
            )
            .order_by(AuditLog.created_at.desc(), AuditLog.id.desc())
            .first()
        )
    return None


def _evaluate_review_attestation(
    db: Session,
    workspace_id: UUID,
    run: WorkflowRun,
    repo: str,
    pull: Optional[int],
    head_sha: Optional[str],
) -> Tuple[Dict[str, Any], Optional[str], Optional[UUID], Optional[Mapping[str, Any]]]:
    return _review_summary(_find_attestation_row(db, workspace_id, run, repo, pull), run, head_sha)


def _review_summary(
    row: Optional[AuditLog], run: WorkflowRun, head_sha: Optional[str],
) -> Tuple[Dict[str, Any], Optional[str], Optional[UUID], Optional[Mapping[str, Any]]]:
    if row is None:
        empty = {
            "present": False,
            "event_id": None,
            "attestation_sha256": None,
            "verdict_kind": None,
            "blocking": False,
            "digest_valid": False,
            "signature_status": "missing",
            "verified": False,
            "commit_matches": False,
            "telemetry_present": False,
        }
        return empty, None, _optional_uuid(_step_answer(run, "final-head-review").get("review_run_id")), None
    proj = project_attestation_row(row)
    att = proj["attestation"]
    verdict = att.get("verdict") if isinstance(att.get("verdict"), Mapping) else {}
    att_commit = str(att.get("commit") or "").strip().lower()
    commit_matches = bool(head_sha and att_commit and att_commit == head_sha.lower())
    blocking = bool(verdict.get("blocking"))
    tel = att.get("telemetry") if isinstance(att.get("telemetry"), Mapping) else {}
    tel_present = tel.get("cost_usd") is not None
    summary = {
        "present": True,
        "event_id": proj["event_id"],
        "attestation_sha256": att.get("attestation_sha256"),
        "verdict_kind": "blocking" if blocking else "advisory",
        "blocking": blocking,
        "digest_valid": bool(proj["digest_valid"]),
        "signature_status": str(proj["signature_status"]),
        "verified": bool(proj["verified"]),
        "commit_matches": commit_matches,
        "telemetry_present": tel_present,
    }
    return summary, proj.get("recorded_at"), _optional_uuid(att.get("run_id")), att


def _optional_uuid(raw: Any) -> Optional[UUID]:
    if not raw:
        return None
    try:
        return UUID(str(raw).strip())
    except (TypeError, ValueError):
        return None


def _match_member_emails_or_users(
    db: Session, workspace_id: UUID, unlinked: List[str], ids: Set[int],
) -> List[str]:
    lower_unlinked = [a.lower() for a in unlinked]
    members = people.members_of(db, workspace_id)
    if not lower_unlinked or not members.roles:
        return unlinked
    matched: Set[str] = set()
    rows = (
        db.query(User.id, func.lower(User.email), func.lower(User.username))
        .filter(User.id.in_(list(members.roles)))
        .all()
    )
    for uid, email, username in rows:
        if email and email in lower_unlinked:
            ids.add(int(uid))
            matched.add(email)
        if username and username in lower_unlinked:
            ids.add(int(uid))
            matched.add(username)
    return [a for a in unlinked if a.lower() not in matched]


def _run_author_user_ids(db: Session, workspace_id: UUID, run: WorkflowRun) -> Tuple[Set[int], List[str]]:
    ids: Set[int] = set()
    if run.started_by is not None:
        ids.add(int(run.started_by))
    because = run.because if isinstance(run.because, Mapping) else {}
    raw_authors = [str(a).strip() for a in (because.get("authors") or ()) if str(a).strip()]
    if not raw_authors:
        return ids, []
    linked_ids, unlinked = resolve_github_authors(db, workspace_id, raw_authors)
    ids.update(linked_ids)
    return ids, _match_member_emails_or_users(db, workspace_id, unlinked, ids)


def _find_standing_rule(
    db: Session,
    workspace_id: UUID,
    repo: str,
    base_branch: Optional[str],
    run: WorkflowRun,
    now: datetime,
) -> Tuple[bool, Optional[str]]:
    if not repo:
        return False, None
    rules_q = (
        db.query(WorkflowStandingRule)
        .filter(
            WorkflowStandingRule.workspace_id == workspace_id,
            WorkflowStandingRule.check_name == "github.merge",
            WorkflowStandingRule.turned_off_at.is_(None),
            WorkflowStandingRule.ends_at > now,
        )
        .order_by(WorkflowStandingRule.turned_on_at.desc())
        .all()
    )
    if not rules_q:
        return False, None
    blocked_ids, unlinked_authors = _run_author_user_ids(db, workspace_id, run)
    if editions.current().independent_approval_lock != editions.LOCK_OFF and unlinked_authors:
        return False, None
    actor = people.People(people.members_of(db, workspace_id), {})
    inputs = {"repo": repo, **({"into": base_branch} if base_branch else {})}
    for rule in rules_q:
        only_for = rule.only_for if isinstance(rule.only_for, Mapping) else {}
        if not only_for:
            continue
        if not all(k in inputs and wf_rules.COMPARE["in"](inputs[k], vals) for k, vals in only_for.items()):
            continue
        giver = rule.turned_on_by
        if giver is None or int(giver) in blocked_ids:
            continue
        if actor.may(int(giver), _STANDING_PERMISSION):
            return True, str(rule.name)
    return False, None


def _merge_policy_allows_sync(app: Optional[PdlcApp], repo: str) -> bool:
    if not bool(editions.current().core_pr_merge):
        return False
    if app is None or not bool(app.merge_enabled):
        return False
    return _repo_is_listed(str(app.repository or repo))


def _compute_routing(
    *,
    final_risk_tier: str,
    check_outcome: Optional[str],
    ac_coverage: Mapping[str, Any],
    test_integrity: Mapping[str, Any],
    review_att: Mapping[str, Any],
    speed: Mapping[str, Any],
    cost: Mapping[str, Any],
    telemetry_gaps: List[str],
    merge_policy_ok: bool,
    rule_opted_in: bool,
) -> str:
    if final_risk_tier == TIER_SENSITIVE:
        return ROUTING_SEGREGATED_FOUR_EYES
    auto_ok = all((
        final_risk_tier == TIER_ROUTINE,
        check_outcome == OUTCOME_PASSED,
        bool(ac_coverage.get("complete")),
        str(test_integrity.get("verdict") or "") == VERDICT_ALLOW,
        bool(review_att.get("present")),
        bool(review_att.get("verified")),
        bool(review_att.get("commit_matches")),
        not bool(review_att.get("blocking")),
        bool(speed.get("complete")),
        bool(cost.get("complete")),
        len(telemetry_gaps) == 0,
        merge_policy_ok,
        rule_opted_in,
    ))
    return ROUTING_AUTO_ELIGIBLE if auto_ok else ROUTING_SINGLE_APPROVER


def _assess_attestation_and_blocks(
    run: WorkflowRun,
    integrity: Mapping[str, Any],
    review_att: Mapping[str, Any],
    check_outcome: Optional[str],
    ac_coverage: Mapping[str, Any],
    escalation_reasons: List[str],
    block_reasons: List[str],
) -> str:
    att_tier = TIER_ROUTINE
    if integrity.get("verdict") != VERDICT_ALLOW:
        escalation_reasons.append(f"SEC-08 test-integrity verdict: {integrity.get('verdict')}")
        block_reasons.append(f"test_integrity_{str(integrity.get('verdict') or 'error').lower()}")
    rev_ans = _step_answer(run, "final-head-review")
    review_expected = bool(rev_ans) and (rev_ans.get("skipped") is False or bool(rev_ans.get("attestation_event_id")))
    if review_expected and not review_att["present"]:
        att_tier = TIER_SENSITIVE
        escalation_reasons.append("Review attestation row is missing from AuditLog.")
        block_reasons.append("review_attestation_missing")
    if review_att["present"] and (not review_att["verified"] or review_att["signature_status"] != audit_signing.INTACT):
        att_tier = TIER_SENSITIVE
        escalation_reasons.append("Review attestation signature or digest verification failed.")
        block_reasons.append("review_attestation_invalid")
    if review_att["present"] and not review_att["commit_matches"]:
        att_tier = TIER_SENSITIVE
        escalation_reasons.append("Review attestation commit SHA does not match final head commit.")
        block_reasons.append("review_attestation_stale")
    if review_att["blocking"]:
        block_reasons.append("review_blocking")
    if check_outcome != OUTCOME_PASSED:
        block_reasons.append(f"check_{check_outcome or 'missing'}")
    if not ac_coverage["complete"]:
        block_reasons.append("ac_coverage_incomplete")
    return att_tier


def _is_verified_good(
    check_outcome: Optional[str],
    ac_coverage: Mapping[str, Any],
    integrity: Mapping[str, Any],
    review_att: Mapping[str, Any],
) -> bool:
    return (
        check_outcome == OUTCOME_PASSED
        and bool(ac_coverage["complete"])
        and str(integrity.get("verdict") or "") == VERDICT_ALLOW
        and bool(review_att["present"])
        and bool(review_att["verified"])
        and bool(review_att["commit_matches"])
        and not bool(review_att["blocking"])
    )


def _assemble_scorecard_payload(
    *,
    run: WorkflowRun,
    repo: str,
    pull: Optional[int],
    base_sha: Optional[str],
    head_sha: Optional[str],
    check_outcome: Optional[str],
    ac_coverage: Dict[str, Any],
    integrity: Dict[str, Any],
    review_att: Dict[str, Any],
    speed: Dict[str, Any],
    cost: Dict[str, Any],
    base_tier: str,
    final_tier: str,
    escalation_reasons: List[str],
    block_reasons: List[str],
    routing: str,
    rule_opted_in: bool,
    rule_name: Optional[str],
    telemetry_gaps: List[str],
    advisories: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "run_id": str(run.id), "repo": repo or None, "pull": pull,
        "base_sha": base_sha, "head_sha": head_sha, "check_outcome": check_outcome,
        "ac_coverage": ac_coverage, "test_integrity": integrity, "review_attestation": review_att,
        "speed_to_verified_good_seconds": speed["intake_to_review_attestation_seconds"] if speed["complete"] else None,
        "cost_per_verified_task_usd": cost["partial_cost_usd"] if cost["complete"] else None,
        "speed": speed, "cost": cost, "base_risk_tier": base_tier, "final_risk_tier": final_tier,
        "escalation_reasons": escalation_reasons,
        "is_verified_good": _is_verified_good(check_outcome, ac_coverage, integrity, review_att),
        "merge_blocked": bool(block_reasons), "block_reasons": block_reasons,
        "routing_decision": routing, "standing_rule_opted_in": rule_opted_in,
        "standing_rule_name": rule_name, "telemetry_gaps": telemetry_gaps,
        "advisories": advisories,
        "warnings": [str(a["code"]) for a in advisories if isinstance(a, Mapping) and a.get("code")],
    }


def read_blocks(run: WorkflowRun, review_row: Optional[AuditLog]) -> Dict[str, Any]:
    """What stands against a run, as the scorecard reads it, without asking the database: a list of runs loads its rows once."""
    repo, pull, base_sha, head_sha, _branch = _resolve_repo_pull_shas(run)
    outcome, coverage = _resolve_check_outcome(run), _compute_ac_coverage(run, head_sha)
    integrity = _resolve_test_integrity(run, base_sha, head_sha, None)
    review, _at, _run_id, body = _review_summary(review_row, run, head_sha)
    blocks: List[str] = []
    _assess_attestation_and_blocks(run, integrity, review, outcome, coverage, [], blocks)
    return {
        "repo": repo or None, "pull": pull, "commit": head_sha, "outcome": outcome, "coverage": coverage,
        "integrity": str(integrity.get("verdict") or ""), "review": review,
        "review_found": body.get("verdict") if isinstance(body, Mapping) else None, "blocks": blocks,
    }


def build_verification_scorecard(
    db: Session,
    workspace_id: UUID,
    run: WorkflowRun,
    *,
    test_integrity: Optional[Mapping[str, Any]] = None,
    app: Optional[PdlcApp] = None,
    caller_tier: Optional[str] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Build the strictly read-only ``VerificationScorecard`` dict for ``run``."""
    cur_now = now or datetime.now(timezone.utc)
    repo, pull, base_sha, head_sha, base_branch = _resolve_repo_pull_shas(run)
    if app is None:
        app_ref = str((run.facts or {}).get("app") or repo or "")
        app = find_pdlc_app(db, workspace_id, app_ref) if app_ref else None
    check_outcome, ac_coverage = _resolve_check_outcome(run), _compute_ac_coverage(run, head_sha)
    integrity = _resolve_test_integrity(run, base_sha, head_sha, test_integrity)
    review_att, att_at, rev_run_id, att_body = _evaluate_review_attestation(db, workspace_id, run, repo, pull, head_sha)
    speed = compute_speed_metrics(run, attestation_recorded_at=att_at)
    cost = compute_cost_metrics(db, workspace_id, run, review_run_id=rev_run_id, attestation=att_body)
    telemetry_gaps = list(dict.fromkeys([*speed["gaps"], *cost["gaps"]]))
    raw_base = str(_step_answer(run, "risk").get("tier") or TIER_STANDARD).strip().lower()
    base_tier = raw_base if raw_base in _TIER_RANK else TIER_STANDARD
    sec08_tier = TIER_SENSITIVE if integrity.get("escalates_to_sensitive") else TIER_ROUTINE
    escalation_reasons: List[str] = []
    block_reasons: List[str] = []
    att_tier = _assess_attestation_and_blocks(
        run, integrity, review_att, check_outcome, ac_coverage, escalation_reasons, block_reasons,
    )
    final_tier = _max_tier(base_tier, caller_tier, sec08_tier, att_tier)
    rule_opted_in, rule_name = _find_standing_rule(db, workspace_id, repo, base_branch, run, cur_now)
    routing = _compute_routing(
        final_risk_tier=final_tier, check_outcome=check_outcome, ac_coverage=ac_coverage, test_integrity=integrity,
        review_att=review_att, speed=speed, cost=cost, telemetry_gaps=telemetry_gaps,
        merge_policy_ok=_merge_policy_allows_sync(app, repo), rule_opted_in=rule_opted_in,
    )
    advisories = evaluate_app_multi_replica_advisories(db, workspace_id, app, spec_extra=extract_spec_projection(run))
    return _assemble_scorecard_payload(
        run=run, repo=repo, pull=pull, base_sha=base_sha, head_sha=head_sha, check_outcome=check_outcome,
        ac_coverage=ac_coverage, integrity=integrity, review_att=review_att, speed=speed, cost=cost,
        base_tier=base_tier, final_tier=final_tier, escalation_reasons=escalation_reasons,
        block_reasons=block_reasons, routing=routing, rule_opted_in=rule_opted_in, rule_name=rule_name,
        telemetry_gaps=telemetry_gaps, advisories=advisories,
    )


__all__ = [
    "ROUTING_AUTO_ELIGIBLE",
    "ROUTING_SEGREGATED_FOUR_EYES",
    "ROUTING_SINGLE_APPROVER",
    "build_verification_scorecard",
    "read_blocks",
]
