"""PRD-321 Wave 1C ("One record, not two"): Change Proof read model derived from WorkflowRun + ApprovalGrant + AuditLog."""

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
from services.pdlc.github_checks import commit_check_name
from services.pdlc.prove_pr import PROVE_PR_WORKFLOW_NAME
from services.ticket_pull_request import GITHUB_HOST
from services.workflow_engine import answers, cards, people, words
from services.workflow_engine.people import Members

APPROVAL_STEP_IDS = (
    "approve-sensitive-separate",
    "approve-standard-separate",
    "approve-flexible",
)
AUDIT_LIMIT = 200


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


def _extract_check(run: WorkflowRun) -> Dict[str, Any]:
    entry = _step_entry(run, "check")
    ans = _step_answer(entry)
    return {
        "state": entry.get("state"),
        "outcome": ans.get("outcome"),
        "passed": ans.get("passed"),
        "counted": ans.get("counted"),
        "commit": ans.get("commit") or (run.facts or {}).get("commit"),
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
        return {"policy": None, "asker_may_approve_standard": None, "asker_may_approve_sensitive": None, "sensitive_approvals_needed": None}
    rules = policy_rules(pol)
    return {"policy": pol, **rules}


def _extract_github_check(run: WorkflowRun) -> Dict[str, Any]:
    entry = _step_entry(run, "github-check")
    ans = _step_answer(entry)
    branch = str((run.facts or {}).get("branch") or "")
    expected_name = commit_check_name(branch) if branch else None
    posted = bool(ans.get("check_run_id")) and ans.get("conclusion") == "success"
    return {
        "posted": posted,
        "state": entry.get("state"),
        "name": ans.get("name") or expected_name,
        "check_run_id": ans.get("check_run_id"),
        "commit": ans.get("commit") or (run.facts or {}).get("commit"),
        "branch": ans.get("branch") or branch or None,
        "conclusion": ans.get("conclusion"),
        "html_url": ans.get("html_url") or "",
        "why": entry.get("why"),
        "error": entry.get("error"),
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
    facts = run.facts if isinstance(run.facts, Mapping) else {}
    repo = facts.get("repo")
    pull = facts.get("pull")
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
) -> Dict[str, Any]:
    commit = str(facts.get("commit") or "")
    newer_available = bool(current_pr_head and commit and current_pr_head.lower() != commit.lower())
    return {
        "run_id": str(run.id),
        "definition_id": str(run.definition_id),
        "version": run.version,
        "title": run.title,
        "about": run.about,
        "state": run.state,
        "outcome": run.outcome,
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "ended_at": run.ended_at.isoformat() if run.ended_at else None,
        "started_by": names.get(run.started_by) if run.started_by is not None else None,
        "pr_url": _pr_url_for(run),
        "repo": facts.get("repo"),
        "pull": facts.get("pull"),
        "commit": commit or None,
        "branch": facts.get("branch"),
        "is_fork": bool(facts.get("is-fork")),
        "newer_commit_available": newer_available,
        "latest_pr_commit": current_pr_head,
    }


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
    app_ref = str(facts.get("app") or facts.get("repo") or "")
    app = find_pdlc_app(db, workspace_id, app_ref) if app_ref else None
    run_cards = _all_run_approval_cards(db, run)
    audit_rows = _load_audit_rows(db, workspace_id, run.id)
    names = people.names(db, _collect_person_ids(run, run_cards, audit_rows))
    members = people.members_of(db, workspace_id)

    return {
        **_run_header_fields(run, facts, names, current_pr_head),
        "app": _app_summary(app),
        "risk": _extract_risk(run),
        "check": _extract_check(run),
        "policy": _extract_policy(run),
        "approvals": _extract_approvals(db, run, run_cards, names, members, reader),
        "github_check": _extract_github_check(run),
        "audit_trail": _serialize_audit_trail(audit_rows, names),
    }


def _summarize_run(run: WorkflowRun) -> Dict[str, Any]:
    facts = run.facts if isinstance(run.facts, Mapping) else {}
    risk = _extract_risk(run)
    check = _extract_check(run)
    gh = _extract_github_check(run)
    return {
        "run_id": str(run.id),
        "title": run.title,
        "about": run.about,
        "state": run.state,
        "outcome": run.outcome,
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "ended_at": run.ended_at.isoformat() if run.ended_at else None,
        "pr_url": _pr_url_for(run),
        "repo": facts.get("repo"),
        "pull": facts.get("pull"),
        "commit": facts.get("commit"),
        "branch": facts.get("branch"),
        "risk_tier": risk["tier"],
        "check_outcome": check["outcome"],
        "github_check_posted": gh["posted"],
    }


def list_change_proofs(
    db: Session, workspace_id: UUID, *, limit: int = 20, offset: int = 0,
) -> Dict[str, Any]:
    """List recent ``prove-pull-request`` runs for ``workspace_id`` directly from ``workflow_runs``."""
    defn_ids = [
        row.id
        for row in db.query(WorkflowDefinition.id).filter(
            WorkflowDefinition.workspace_id == workspace_id,
            WorkflowDefinition.name == PROVE_PR_WORKFLOW_NAME,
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
