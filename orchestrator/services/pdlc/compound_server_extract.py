"""PRD-325 Wave 3: Server-side Stage A extraction helpers (strictly workspace-scoped)."""

from __future__ import annotations

import hashlib
import re
from typing import List, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.pdlc_compound import COMPOUND_KIND_INVARIANT
from core.models.pdlc_releases import PdlcIncidentLink
from core.models.workflow_definitions import WorkflowRun
from core.models.workspace_prompts import WorkspacePromptVersion
from services.pdlc.compound_extract import (
    MAX_TITLE_CHARS,
    LearningProposal,
    Provenance,
    extract_from_incident_link,
    extract_from_pr_review,
    sanitize_statement,
)

_MAX_SCAN = 25
_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9._-]+")


def _safe_slug(raw: str) -> str:
    cleaned = _SLUG_CLEAN_RE.sub("-", str(raw or "").strip().lower()).strip("-._")
    return (cleaned or "workspace-prompt")[:64]


def _extract_pr_reviews(
    db: Session,
    workspace_id: UUID,
    run_id: Optional[UUID],
) -> List[LearningProposal]:
    query = db.query(WorkflowRun).filter(WorkflowRun.workspace_id == workspace_id)
    if run_id is not None:
        query = query.filter(WorkflowRun.id == run_id)
    runs = query.order_by(WorkflowRun.started_at.desc()).limit(_MAX_SCAN).all()
    out: List[LearningProposal] = []
    for run in runs:
        out.extend(extract_from_pr_review(db, workspace_id, run))
    return out


def _extract_paths_from_run(db: Session, workspace_id: UUID, run_id: Optional[UUID]) -> Tuple[str, ...]:
    if run_id is None:
        return ()
    run = db.query(WorkflowRun).filter(WorkflowRun.id == run_id, WorkflowRun.workspace_id == workspace_id).first()
    if run is None or not isinstance(run.record, Mapping):
        return ()
    steps = run.record.get("steps")
    if not isinstance(steps, Mapping):
        return ()
    paths: List[str] = []
    for key in ("risk", "diff-r1", "diff-r2", "diff-r3", "change-r1"):
        step = steps.get(key)
        gave = step.get("gave") if isinstance(step, Mapping) and isinstance(step.get("gave"), Mapping) else step
        if not isinstance(gave, Mapping):
            continue
        raw = gave.get("changed_files") or gave.get("changed-files") or gave.get("files")
        if isinstance(raw, list):
            paths.extend(str(p).strip() for p in raw if str(p).strip())
    return tuple(dict.fromkeys(paths))


def _extract_incidents(
    db: Session,
    workspace_id: UUID,
    run_id: Optional[UUID],
) -> List[LearningProposal]:
    query = db.query(PdlcIncidentLink).filter(PdlcIncidentLink.workspace_id == workspace_id)
    if run_id is not None:
        query = query.filter(PdlcIncidentLink.source_run_id == run_id)
    links = query.order_by(PdlcIncidentLink.created_at.desc()).limit(_MAX_SCAN).all()
    out: List[LearningProposal] = []
    for link in links:
        touched = _extract_paths_from_run(db, workspace_id, link.source_run_id)
        prop = extract_from_incident_link(db, workspace_id, link, touched_paths=touched)
        if prop is not None:
            out.append(prop)
    return out


def _proposal_from_workspace_prompt(ver: WorkspacePromptVersion) -> Optional[LearningProposal]:
    note = str(ver.change_note or "").strip()
    reason = str(ver.reason or "").strip()
    raw_text = f"{reason} — {note}".strip(" —") if (reason and note) else (reason or note)
    if not raw_text:
        return None
    slug = _safe_slug(f"{ver.target_kind}-{ver.target_id}")
    target = f"workspace_memory/{slug}.md"
    statement, stmt_sec = sanitize_statement(raw_text)
    title, title_sec = sanitize_statement(f"Prompt note ({slug} v{ver.version_number})", max_chars=MAX_TITLE_CHARS)
    ev_summary, ev_sec = sanitize_statement(f"WorkspacePromptVersion v{ver.version_number} for {ver.target_kind}:{ver.target_id}.")
    prompt_sha = hashlib.sha256(f"{ver.id}|{ver.version_number}|{ver.content or ''}".encode("utf-8")).hexdigest()
    return LearningProposal(
        kind=COMPOUND_KIND_INVARIANT,
        title=title,
        statement=statement,
        target_artifact=target,
        provenance=Provenance(
            source_type="prompt_version",
            source_ref=f"workspace_prompt_version:{ver.id}",
            commit_sha="",
            touched_paths=(target,),
            actor=f"user:{ver.created_by}" if ver.created_by else "system",
            prompt_sha256=prompt_sha,
        ),
        evidence_summary=ev_summary,
        confidence=0.75,
        severity="major",
        had_secret=stmt_sec or title_sec or ev_sec,
    )


def _extract_prompts(db: Session, workspace_id: UUID) -> List[LearningProposal]:
    """Query strictly tenant-scoped ``WorkspacePromptVersion`` (never global ``SystemPromptVersion``)."""
    versions = (
        db.query(WorkspacePromptVersion)
        .filter(WorkspacePromptVersion.workspace_id == workspace_id)
        .order_by(WorkspacePromptVersion.created_at.desc())
        .limit(_MAX_SCAN)
        .all()
    )
    out: List[LearningProposal] = []
    for ver in versions:
        prop = _proposal_from_workspace_prompt(ver)
        if prop is not None:
            out.append(prop)
    return out


def run_server_side_extraction(
    db: Session,
    workspace_id: UUID,
    *,
    run_id: Optional[UUID] = None,
    source_type: Optional[str] = None,
) -> List[LearningProposal]:
    """Run server-side Stage A extractors against workspace-scoped DB records."""
    st = (source_type or "").strip().lower()
    if st in ("", "all"):
        proposals = _extract_pr_reviews(db, workspace_id, run_id)
        proposals.extend(_extract_incidents(db, workspace_id, run_id))
        if run_id is None:
            proposals.extend(_extract_prompts(db, workspace_id))
        return proposals
    if st in ("pr_review", "review_finding"):
        return _extract_pr_reviews(db, workspace_id, run_id)
    if st in ("incident", "incident_link"):
        return _extract_incidents(db, workspace_id, run_id)
    if st == "prompt_version":
        return _extract_prompts(db, workspace_id)
    return []


__all__ = ["run_server_side_extraction"]
