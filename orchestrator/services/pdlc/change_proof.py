"""PRD-321 ("One record, not two"): Unified Change Proof read model for Prove PR and Ticket-to-Merge runs."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.approval_grants import ApprovalGrant, GrantStatus
from core.models.pdlc_apps import PdlcApp
from core.models.workflow_definitions import OPEN_STATES, WorkflowDefinition, WorkflowRun
from core.workspaces.audit import AuditLog
from services.pdlc.app_check import find_pdlc_app
from services.pdlc.approvals import policy_rules
from services.pdlc.change_proof_spec import (
    extract_agreement_with_spec_fallback,
    extract_context_manifests,
    extract_spec_projection,
)
from services.pdlc.github_checks import commit_check_name
from services.pdlc.incident_links import serialize_incident_links_for_releases
from services.pdlc.prove_pr import PROVE_PR_WORKFLOW_NAME
from services.pdlc.release_build import RELEASE_BUILD_NAME, RELEASE_BUILD_SOURCE
from services.pdlc.release_state import load_run_releases, read_release_live_state, serialize_release
from services.pdlc.ticket_to_merge import TICKET_TO_MERGE_NAME, TICKET_TO_MERGE_SOURCE
from services.ticket_pull_request import GITHUB_HOST
from services.workflow_engine import answers, cards, people, words
from services.workflow_engine.people import Members

APPROVAL_STEP_IDS = (
    "approve-sensitive-separate",
    "approve-standard-separate",
    "approve-flexible",
)
PDLC_WORKFLOW_NAMES = (PROVE_PR_WORKFLOW_NAME, TICKET_TO_MERGE_NAME, RELEASE_BUILD_NAME)
_COMMIT_STEP_PRIORITY = (
    "final-head",
    "head-v3",
    "head-rv3",
    "head-v2",
    "head-rv2",
    "head-v1",
    "head-check",
    "head-r2",
    "head-r1",
    "open-pr",
)
_CHECK_STEP_PRIORITY = (
    "check",
    "final-check",
    "check-v3",
    "check-rv3",
    "check-v2",
    "check-rv2",
    "check-v1",
    "check-r2",
    "check-r1",
)
AUDIT_LIMIT = 200
_TERMINAL_FAILURE_STATES = frozenset({"failed", "stopped", "error", "timed_out"})


def _split_lines(raw: Any) -> List[str]:
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if not raw:
        return []
    return [ln.strip() for ln in str(raw).splitlines() if ln.strip()]


def _step_entry(run: WorkflowRun, step_id: str) -> Mapping[str, Any]:
    record = run.record if isinstance(run.record, Mapping) else {}
    steps = record.get("steps") if isinstance(record.get("steps"), Mapping) else {}
    entry = steps.get(step_id)
    return entry if isinstance(entry, Mapping) else {}


def _step_answer(entry: Mapping[str, Any]) -> Mapping[str, Any]:
    for key in ("answer", "gave", "so_far"):
        val = entry.get(key)
        if isinstance(val, Mapping) and val:
            return val
    return {}


def _workflow_kind(run: WorkflowRun) -> str:
    because = run.because if isinstance(run.because, Mapping) else {}
    if because.get("source") == RELEASE_BUILD_SOURCE:
        return "release_build"
    if because.get("source") == TICKET_TO_MERGE_SOURCE:
        return "ticket_to_merge"
    facts = run.facts if isinstance(run.facts, Mapping) else {}
    if "digest" in facts and "source-run" in facts:
        return "release_build"
    if "ticket" in facts and "base" in facts:
        return "ticket_to_merge"
    if _step_entry(run, "verify-build"):
        return "release_build"
    if _step_entry(run, "agree") or _step_entry(run, "read-ticket"):
        return "ticket_to_merge"
    return "prove_pr"


def _resolve_commit(run: WorkflowRun, facts: Mapping[str, Any]) -> Optional[str]:
    for sid in _COMMIT_STEP_PRIORITY:
        entry = _step_entry(run, sid)
        if entry.get("state") in (None, "off"):
            continue
        ans = _step_answer(entry)
        commit = str(ans.get("commit") or "").strip()
        if commit:
            return commit
    raw = str(facts.get("commit") or "").strip()
    return raw or None


def _resolve_pull(run: WorkflowRun, facts: Mapping[str, Any]) -> Optional[int]:
    if facts.get("pull") is not None:
        return int(facts["pull"])
    ans = _step_answer(_step_entry(run, "open-pr"))
    return int(ans["pull"]) if ans.get("pull") is not None else None


def _resolve_target_branch(facts: Mapping[str, Any]) -> Optional[str]:
    raw = facts.get("base") or facts.get("branch")
    return str(raw) if raw else None


def _extract_risk(run: WorkflowRun) -> Dict[str, Any]:
    entry = _step_entry(run, "risk")
    ans = _step_answer(entry)
    return {
        "state": entry.get("state"),
        "tier": ans.get("tier"),
        "is_sensitive": bool(ans.get("is_sensitive")) if "is_sensitive" in ans else None,
        "reasons": _split_lines(ans.get("reasons")),
        "changed_tests": _split_lines(ans.get("changed_tests")),
        "error": entry.get("error"),
    }


def _select_check_entry(run: WorkflowRun) -> Mapping[str, Any]:
    for sid in _CHECK_STEP_PRIORITY:
        entry = _step_entry(run, sid)
        if entry and entry.get("state") not in (None, "off"):
            return entry
    return _step_entry(run, "check") or _step_entry(run, "final-check")


def _extract_check(run: WorkflowRun) -> Dict[str, Any]:
    facts = run.facts if isinstance(run.facts, Mapping) else {}
    entry = _select_check_entry(run)
    ans = _step_answer(entry)
    return {
        "state": entry.get("state"),
        "outcome": ans.get("outcome"),
        "passed": ans.get("passed"),
        "counted": ans.get("counted"),
        "commit": ans.get("commit") or _resolve_commit(run, facts),
        "tests_run": ans.get("tests_run"),
        "failed_count": ans.get("failed_count"),
        "failed_tests": _split_lines(ans.get("failed_tests")),
        "main_failed_tests": _split_lines(ans.get("main_failed_tests")),
        "new_failed_tests": _split_lines(ans.get("new_failed_tests")),
        "log": str(ans.get("log") or ""),
        "why": entry.get("why"),
        "error": entry.get("error"),
    }


def _extract_policy(run: WorkflowRun) -> Dict[str, Any]:
    entry = _step_entry(run, "policy")
    ans = _step_answer(entry)
    record = run.record if isinstance(run.record, Mapping) else {}
    pol = str(ans.get("policy") or record.get("approval_policy") or "")
    if not pol:
        return {
            "policy": None,
            "asker_may_approve_standard": None,
            "asker_may_approve_sensitive": None,
            "sensitive_approvals_needed": None,
        }
    from core import editions
    from services.workflow_engine.approval_independence import stricter_org_lock

    snap = record.get("approval_policy_snapshot") if isinstance(record, Mapping) else None
    snap_lock = snap.get("org_lock") if isinstance(snap, Mapping) else None
    effective_lock = stricter_org_lock(snap_lock, editions.current().independent_approval_lock)
    rules = policy_rules(pol, org_lock=effective_lock)
    return {"policy": rules["policy"], **rules}


def _extract_github_check(run: WorkflowRun) -> Dict[str, Any]:
    facts = run.facts if isinstance(run.facts, Mapping) else {}
    entry = _step_entry(run, "github-check")
    ans = _step_answer(entry)
    target_branch = _resolve_target_branch(facts) or ""
    expected_name = commit_check_name(target_branch) if target_branch else None
    posted = bool(ans.get("check_run_id")) and ans.get("conclusion") == "success"
    return {
        "posted": posted,
        "state": entry.get("state"),
        "name": ans.get("name") or expected_name,
        "check_run_id": ans.get("check_run_id"),
        "commit": ans.get("commit") or _resolve_commit(run, facts),
        "branch": ans.get("branch") or target_branch or None,
        "conclusion": ans.get("conclusion"),
        "html_url": ans.get("html_url") or "",
        "why": entry.get("why"),
        "error": entry.get("error"),
    }


def _extract_ticket(run: WorkflowRun, kind: str) -> Optional[Dict[str, Any]]:
    if kind != "ticket_to_merge":
        return None
    facts = run.facts if isinstance(run.facts, Mapping) else {}
    because = run.because if isinstance(run.because, Mapping) else {}
    read_ans = _step_answer(_step_entry(run, "read-ticket"))
    ticket_id = because.get("ticket_id") or facts.get("ticket")
    ticket_num = because.get("ticket_number") or (f"#{facts['ticket']}" if facts.get("ticket") else None)
    return {
        "id": int(ticket_id) if ticket_id is not None else None,
        "number": str(ticket_num) if ticket_num else None,
        "title": str(read_ans.get("title") or "") or None,
        "status": str(read_ans.get("status") or "") or None,
    }


def _open_people_card(
    db: Session,
    run: WorkflowRun,
    step_ids: Sequence[str],
    members: Members,
    reader: Optional[int],
) -> Optional[Dict[str, Any]]:
    if run.state not in OPEN_STATES:
        return None
    open_cards = [c for c in cards.cards_of(db, run, step_ids) if cards.is_open(c)]
    if not open_cards:
        return None
    card = open_cards[-1]
    details = card.details if isinstance(card.details, Mapping) else {}
    everyone = cards.people_for(members, card)
    why_not = (
        cards.refusal(everyone, card, reader, ())
        if reader is not None
        else "Sign in as a workspace member to respond."
    )
    return {
        "card_id": card.id,
        "step": details.get("step"),
        "from": words.some(details.get("from") or ()),
        "yours": why_not is None,
        "why_not": why_not,
        "does": str(details.get("does") or ""),
        "opened": details.get("opened"),
    }


def _active_state(*entries: Mapping[str, Any]) -> Optional[str]:
    for entry in entries:
        st = entry.get("state")
        if st not in (None, "off"):
            return str(st)
    for entry in entries:
        if entry.get("state") is not None:
            return str(entry["state"])
    return None


def _extract_agreement(
    db: Session, run: WorkflowRun, kind: str, members: Members, reader: Optional[int],
) -> Optional[Dict[str, Any]]:
    if kind != "ticket_to_merge":
        return None
    agree_entry = _step_entry(run, "agree")
    spec_entry = _step_entry(run, "load-spec")
    appr_entry = _step_entry(run, "agree-approval")
    base = extract_agreement_with_spec_fallback(agree_entry, _step_answer(agree_entry), spec_entry, _step_answer(spec_entry))
    return {
        **base,
        "approved": appr_entry.get("state") == "done",
        "approval_state": appr_entry.get("state"),
        "pending_card": _open_people_card(db, run, ("agree-approval",), members, reader),
    }


def _check_round_item(
    run: WorkflowRun, round_num: int, coder_id: str, head_id: str, check_id: str,
) -> Optional[Dict[str, Any]]:
    coder_entry = _step_entry(run, coder_id)
    check_entry = _step_entry(run, check_id)
    if coder_entry.get("state") in (None, "off") and check_entry.get("state") in (None, "off"):
        return None
    coder_ans = _step_answer(coder_entry)
    head_ans = _step_answer(_step_entry(run, head_id))
    check_ans = _step_answer(check_entry)
    return {
        "round": round_num,
        "state": _active_state(check_entry, coder_entry),
        "commit": str(head_ans.get("commit") or check_ans.get("commit") or "") or None,
        "outcome": check_ans.get("outcome"),
        "passed": check_ans.get("passed"),
        "cannot_do": coder_ans.get("cannot-do"),
        "summary": str(coder_ans.get("summary") or ""),
    }


def _review_round_item(
    run: WorkflowRun,
    round_num: int,
    verify_id: str,
    vcheck_id: str,
    fix_id: Optional[str],
    fix_check_id: Optional[str],
) -> Optional[Dict[str, Any]]:
    v_entry = _step_entry(run, verify_id)
    f_entry = _step_entry(run, fix_id) if fix_id else {}
    fc_entry = _step_entry(run, fix_check_id) if fix_check_id else {}
    if all(e.get("state") in (None, "off") for e in (v_entry, f_entry, fc_entry)):
        return None
    v_ans = _step_answer(v_entry)
    c_ans = _step_answer(_step_entry(run, vcheck_id))
    fc_ans = _step_answer(fc_entry)
    return {
        "round": round_num,
        "state": _active_state(v_entry, fc_entry, f_entry),
        "passed": v_ans.get("passed"),
        "tests_added": v_ans.get("tests-added"),
        "findings": str(v_ans.get("findings") or ""),
        "check_outcome": c_ans.get("outcome"),
        "check_passed": c_ans.get("passed"),
        "fix_check_outcome": fc_ans.get("outcome"),
        "fix_check_passed": fc_ans.get("passed"),
    }


def _extract_rounds(
    db: Session, run: WorkflowRun, kind: str, members: Members, reader: Optional[int],
) -> Optional[Dict[str, Any]]:
    if kind != "ticket_to_merge":
        return None
    check_rounds = [
        item
        for item in (
            _check_round_item(run, 1, "change-r1", "head-r1", "check-r1"),
            _check_round_item(run, 2, "fix-check-r2", "head-r2", "check-r2"),
        )
        if item is not None
    ]
    review_rounds = [
        item
        for item in (
            _review_round_item(run, 1, "verify-r1", "check-v1", None, None),
            _review_round_item(run, 2, "verify-r2", "check-v2", "fix-review-r2", "check-rv2"),
            _review_round_item(run, 3, "verify-r3", "check-v3", "fix-review-r3", "check-rv3"),
        )
        if item is not None
    ]
    esc_checks = _step_entry(run, "escalate-checks").get("state") not in (None, "off")
    esc_review = _step_entry(run, "escalate-review").get("state") not in (None, "off")
    reason: Optional[str] = None
    if esc_checks:
        reason = "Escalated after 2 check rounds without a passing build (Rule 8)."
    elif esc_review:
        reason = "Escalated during blind verification/review rounds (Rule 8)."
    return {
        "check_rounds": check_rounds,
        "review_rounds": review_rounds,
        "escalated": bool(esc_checks or esc_review),
        "reason": reason,
        "escalation_card": _open_people_card(
            db, run, ("ask-escalate-checks", "ask-escalate-review"), members, reader,
        ),
    }


def _extract_container_build(run: WorkflowRun, kind: str) -> Optional[Dict[str, Any]]:
    entry = _step_entry(run, "build")
    if kind != "ticket_to_merge" and not entry:
        return None
    ans = _step_answer(entry)
    return {
        "state": entry.get("state"),
        "outcome": ans.get("outcome"),
        "passed": ans.get("passed"),
        "skipped": ans.get("skipped"),
        "digest": str(ans.get("digest") or ""),
        "oci_tar_sha256": str(ans.get("oci_tar_sha256") or ""),
        "dockerfile": str(ans.get("dockerfile") or ""),
        "context": str(ans.get("context") or ""),
        "log": str(ans.get("log") or ""),
        "error": entry.get("error"),
    }


def _extract_alert_rules(run: WorkflowRun, kind: str) -> Optional[Dict[str, Any]]:
    entry = _step_entry(run, "alert-rules-check")
    if kind != "ticket_to_merge" and not entry:
        return None
    ans = _step_answer(entry)
    return {
        "state": entry.get("state"),
        "outcome": ans.get("outcome"),
        "passed": ans.get("passed"),
        "skipped": ans.get("skipped"),
        "rules_checked": ans.get("rules_checked"),
        "tests_run": ans.get("tests_run"),
        "runbook_found": ans.get("runbook_found"),
        "log": str(ans.get("log") or ""),
        "why": str(ans.get("why") or entry.get("why") or ""),
        "error": entry.get("error"),
    }


def _terminal_step_error(entry: Mapping[str, Any]) -> Optional[str]:
    err = entry.get("error")
    if err:
        return str(err)
    if entry.get("state") in _TERMINAL_FAILURE_STATES and entry.get("why"):
        return str(entry["why"])
    return None


def _extract_merge(run: WorkflowRun, kind: str) -> Optional[Dict[str, Any]]:
    if kind != "ticket_to_merge":
        return None
    allowed_ans = _step_answer(_step_entry(run, "merge-allowed"))
    pol_ans = allowed_ans if "allowed" in allowed_ans else _step_answer(_step_entry(run, "merge-policy"))
    ready_entry = _step_entry(run, "mark-ready")
    ready_ans = _step_answer(ready_entry)
    merge_entry = _step_entry(run, "merge")
    merge_ans = _step_answer(merge_entry)
    sha = str(merge_ans.get("merged_as") or "") or None
    return {
        "allowed": pol_ans.get("allowed"),
        "reason": str(pol_ans.get("reason") or ""),
        "ready": bool(ready_ans.get("ready")) if "ready" in ready_ans else (ready_entry.get("state") == "done"),
        "ready_state": ready_entry.get("state"),
        "merged": bool(sha),
        "merge_state": merge_entry.get("state"),
        "sha": sha,
        "error": _terminal_step_error(merge_entry) or _terminal_step_error(ready_entry),
    }


def _all_run_approval_cards(db: Session, run: WorkflowRun) -> List[ApprovalGrant]:
    step_ids = list(APPROVAL_STEP_IDS)
    record = run.record if isinstance(run.record, Mapping) else {}
    steps = record.get("steps") if isinstance(record.get("steps"), Mapping) else {}
    for sid in steps:
        if sid not in step_ids and "approve" in str(sid):
            step_ids.append(str(sid))
    return cards.cards_of(db, run, step_ids)


def _serialize_completed_card(card: ApprovalGrant, names: Mapping[int, str]) -> Dict[str, Any]:
    by_id = cards.answered_by(card)
    details = card.details if isinstance(card.details, Mapping) else {}
    return {
        "card_id": card.id,
        "step": details.get("step"),
        "by_id": by_id,
        "by_name": names.get(by_id, "Workspace member") if by_id is not None else "Unknown",
        "at": card.granted_at.isoformat() if card.granted_at else None,
        "reason": details.get("reason"),
        "self_approved": bool(details.get("self_approved")),
        "policy_at_time": details.get("policy_at_time"),
        "confirmed_not_author": bool(details.get("confirmed_not_author")),
    }


def _serialize_pending_group(
    db: Session,
    run: WorkflowRun,
    members: Members,
    group: Sequence[ApprovalGrant],
    reader: Optional[int],
) -> Dict[str, Any]:
    first = group[0]
    details = first.details if isinstance(first.details, Mapping) else {}
    everyone = cards.people_for(members, first)
    already = answers.said_yes(db, run, first)
    why_not = None if reader is not None and cards.refusal(everyone, first, reader, already) is None else (
        cards.refusal(everyone, first, reader, already) if reader is not None else "Sign in as a workspace member to approve."
    )
    unlinked = [str(a) for a in (details.get("unlinked_authors") or ()) if str(a).strip()]
    return {
        "card_id": first.id,
        "step": details.get("step"),
        "from": words.some(details.get("from") or ()),
        "yours": why_not is None,
        "why_not": why_not,
        "still_needed": len(group),
        "asker_may": bool(details.get("asker_may")),
        "unlinked_authors": unlinked,
        "policy_at_time": details.get("policy_at_time"),
        "opened": details.get("opened"),
    }


def _extract_approvals(
    db: Session,
    run: WorkflowRun,
    run_cards: Sequence[ApprovalGrant],
    names: Mapping[int, str],
    members: Members,
    reader: Optional[int],
) -> Dict[str, Any]:
    completed: List[Dict[str, Any]] = []
    pending_groups: Dict[Tuple[str, str], List[ApprovalGrant]] = {}
    unlinked_all: List[str] = []
    is_open = run.state in OPEN_STATES

    for card in run_cards:
        details = card.details if isinstance(card.details, Mapping) else {}
        for author in details.get("unlinked_authors") or ():
            clean = str(author).strip()
            if clean and clean not in unlinked_all:
                unlinked_all.append(clean)
        if card.status == GrantStatus.GRANTED.value:
            completed.append(_serialize_completed_card(card, names))
        elif is_open and cards.is_open(card):
            key = (str(details.get("step") or ""), str(details.get("part") or card.id))
            pending_groups.setdefault(key, []).append(card)

    pending = [
        _serialize_pending_group(db, run, members, grp, reader)
        for grp in pending_groups.values()
    ]
    return {
        "completed": completed,
        "pending": pending,
        "unlinked_authors": unlinked_all,
    }


def _load_audit_rows(db: Session, workspace_id: UUID, run_id: UUID) -> List[AuditLog]:
    return (
        db.query(AuditLog)
        .filter(
            AuditLog.workspace_id == workspace_id,
            AuditLog.resource_type.in_(("workflow_run", "pdlc_change")),
            AuditLog.resource_id == str(run_id),
        )
        .order_by(AuditLog.created_at.asc(), AuditLog.id.asc())
        .limit(AUDIT_LIMIT)
        .all()
    )


def _app_summary(app: Optional[PdlcApp]) -> Optional[Dict[str, Any]]:
    if app is None:
        return None
    return {
        "id": str(app.id),
        "name": app.name,
        "repository": app.repository,
        "folder": app.folder,
        "default_branch": app.default_branch,
        "level": app.level,
    }


def _pr_url_for(run: WorkflowRun) -> Optional[str]:
    because = run.because if isinstance(run.because, Mapping) else {}
    if because.get("pr_url"):
        return str(because["pr_url"])
    pr_ans = _step_answer(_step_entry(run, "open-pr"))
    if pr_ans.get("pr_url"):
        return str(pr_ans["pr_url"])
    facts = run.facts if isinstance(run.facts, Mapping) else {}
    repo = facts.get("repo")
    pull = _resolve_pull(run, facts)
    if repo and pull:
        return f"https://{GITHUB_HOST}/{repo}/pull/{pull}"
    return None


def _collect_person_ids(
    run: WorkflowRun, run_cards: Sequence[ApprovalGrant], audit_rows: Sequence[AuditLog],
) -> Set[int]:
    ids: Set[int] = set()
    if run.started_by is not None:
        ids.add(int(run.started_by))
    for card in run_cards:
        by = cards.answered_by(card)
        if by is not None:
            ids.add(by)
    for row in audit_rows:
        if row.user_id is not None:
            ids.add(int(row.user_id))
    return ids


def _serialize_audit_trail(
    audit_rows: Sequence[AuditLog], names: Mapping[int, str],
) -> List[Dict[str, Any]]:
    return [
        {
            "id": row.id,
            "action": row.action,
            "actor_type": row.actor_type,
            "actor_id": row.user_id,
            "actor_name": names.get(row.user_id) if row.user_id is not None else None,
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "details": row.details or {},
        }
        for row in audit_rows
    ]


def _run_header_fields(
    run: WorkflowRun,
    facts: Mapping[str, Any],
    names: Mapping[int, str],
    current_pr_head: Optional[str],
    kind: str,
) -> Dict[str, Any]:
    commit = _resolve_commit(run, facts) or ""
    newer_available = bool(current_pr_head and commit and current_pr_head.lower() != commit.lower())
    return {
        "run_id": str(run.id),
        "definition_id": str(run.definition_id),
        "version": run.version,
        "workflow_kind": kind,
        "title": run.title,
        "about": run.about,
        "state": run.state,
        "outcome": run.outcome,
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "ended_at": run.ended_at.isoformat() if run.ended_at else None,
        "started_by": names.get(run.started_by) if run.started_by is not None else None,
        "pr_url": _pr_url_for(run),
        "repo": facts.get("repo"),
        "pull": _resolve_pull(run, facts),
        "commit": commit or None,
        "branch": _resolve_target_branch(facts),
        "head_branch": facts.get("branch") if kind == "ticket_to_merge" else None,
        "is_fork": bool(facts.get("is-fork")),
        "newer_commit_available": newer_available,
        "latest_pr_commit": current_pr_head,
    }


def _extract_provenance(run: WorkflowRun, releases: Sequence[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    entry = _step_entry(run, "verify-build")
    if entry:
        ans = _step_answer(entry)
        return {
            "state": entry.get("state"),
            "verified": ans.get("verified"),
            "mode": ans.get("mode"),
            "repository": ans.get("repository"),
            "commit": ans.get("commit"),
            "digest": ans.get("digest"),
            "image_ref": ans.get("image_ref"),
            "workflow_ref": ans.get("workflow_ref"),
            "issuer": ans.get("issuer"),
            "why": str(ans.get("why") or entry.get("why") or ""),
            "error": entry.get("error"),
        }
    for rel in releases:
        summary = rel.get("provenance_summary")
        if isinstance(summary, Mapping) and summary:
            return {"state": "done", **dict(summary)}
    return None


def _extract_releases_and_incidents(
    db: Session, workspace_id: UUID, run_id: UUID, names: Mapping[int, str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows = load_run_releases(db, workspace_id, run_id)
    if not rows:
        return [], []
    app_ids = {r.app_id for r in rows}
    apps = {
        a.id: a
        for a in db.query(PdlcApp).filter(PdlcApp.workspace_id == workspace_id, PdlcApp.id.in_(app_ids)).all()
    }
    rel_names = dict(names)
    missing_uids = {int(r.released_by) for r in rows if r.released_by is not None and int(r.released_by) not in rel_names}
    if missing_uids:
        rel_names.update(people.names(db, missing_uids))
    by_release, deduped_incidents = serialize_incident_links_for_releases(db, workspace_id, [r.id for r in rows])
    items: List[Dict[str, Any]] = []
    for rel in rows:
        proposal, rollback, eff_status, eff_released_at, eff_rolled_back_at = read_release_live_state(db, rel)
        items.append(
            serialize_release(
                rel,
                app=apps.get(rel.app_id),
                proposal=proposal,
                rollback=rollback,
                incidents=by_release.get(rel.id, ()),
                names=rel_names,
                status_override=eff_status,
                released_at_override=eff_released_at,
                rolled_back_at_override=eff_rolled_back_at,
            )
        )
    return items, deduped_incidents


def build_change_proof(
    db: Session,
    workspace_id: UUID,
    run: WorkflowRun,
    *,
    reader: Optional[int],
    current_pr_head: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble the unified Change Proof record directly from WorkflowRun, ApprovalGrants, AuditLog, and PdlcApp."""
    facts = run.facts if isinstance(run.facts, Mapping) else {}
    kind = _workflow_kind(run)
    app_ref = str(facts.get("app") or facts.get("repo") or "")
    app = find_pdlc_app(db, workspace_id, app_ref) if app_ref else None
    run_cards = _all_run_approval_cards(db, run)
    audit_rows = _load_audit_rows(db, workspace_id, run.id)
    names = people.names(db, _collect_person_ids(run, run_cards, audit_rows))
    members = people.members_of(db, workspace_id)
    releases, incidents = _extract_releases_and_incidents(db, workspace_id, run.id, names)

    return {
        **_run_header_fields(run, facts, names, current_pr_head, kind),
        "app": _app_summary(app),
        "ticket": _extract_ticket(run, kind),
        "agreement": _extract_agreement(db, run, kind, members, reader),
        "rounds": _extract_rounds(db, run, kind, members, reader),
        "container_build": _extract_container_build(run, kind),
        "alert_rules": _extract_alert_rules(run, kind),
        "merge": _extract_merge(run, kind),
        "provenance": _extract_provenance(run, releases),
        "releases": releases,
        "incidents": incidents,
        "risk": _extract_risk(run),
        "check": _extract_check(run),
        "policy": _extract_policy(run),
        "approvals": _extract_approvals(db, run, run_cards, names, members, reader),
        "github_check": _extract_github_check(run),
        "spec": extract_spec_projection(run),
        "context_manifests": extract_context_manifests(run),
        "audit_trail": _serialize_audit_trail(audit_rows, names),
    }


def _summarize_run(run: WorkflowRun) -> Dict[str, Any]:
    facts = run.facts if isinstance(run.facts, Mapping) else {}
    because = run.because if isinstance(run.because, Mapping) else {}
    kind = _workflow_kind(run)
    risk = _extract_risk(run)
    check = _extract_check(run)
    gh = _extract_github_check(run)
    ticket_id = because.get("ticket_id") or (facts.get("ticket") if kind == "ticket_to_merge" else None)
    return {
        "run_id": str(run.id),
        "workflow_kind": kind,
        "ticket_id": int(ticket_id) if ticket_id is not None else None,
        "title": run.title,
        "about": run.about,
        "state": run.state,
        "outcome": run.outcome,
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "ended_at": run.ended_at.isoformat() if run.ended_at else None,
        "pr_url": _pr_url_for(run),
        "repo": facts.get("repo"),
        "pull": _resolve_pull(run, facts),
        "commit": _resolve_commit(run, facts),
        "branch": _resolve_target_branch(facts),
        "risk_tier": risk["tier"],
        "check_outcome": check["outcome"],
        "github_check_posted": gh["posted"],
    }


def list_change_proofs(
    db: Session, workspace_id: UUID, *, limit: int = 20, offset: int = 0,
) -> Dict[str, Any]:
    """List recent PDLC runs (Prove PR and Take a ticket to a merge) directly from ``workflow_runs``."""
    defn_ids = [
        row.id
        for row in db.query(WorkflowDefinition.id).filter(
            WorkflowDefinition.workspace_id == workspace_id,
            WorkflowDefinition.name.in_(PDLC_WORKFLOW_NAMES),
        )
    ]
    if not defn_ids:
        return {"items": [], "total": 0}

    base = db.query(WorkflowRun).filter(
        WorkflowRun.workspace_id == workspace_id,
        WorkflowRun.definition_id.in_(defn_ids),
    )
    total = base.count()
    rows = base.order_by(WorkflowRun.started_at.desc(), WorkflowRun.id.desc()).offset(offset).limit(limit).all()
    return {"items": [_summarize_run(r) for r in rows], "total": total}
