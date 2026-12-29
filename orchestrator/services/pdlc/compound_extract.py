"""PRD-325 Wave 3 — Stage A: Typed Compound Learning Extractors & Apprenticeship Drill Sidecar.

Extracts structured ``LearningProposal`` candidates from:
  1. Merged ``PRD-323`` PR reviews (``WorkflowRun.record["steps"]["review"]["gave"]["findings-json"]``
     joined with verified ``AuditLog(action="pdlc.pr_review.attested")``).
  2. ``PRD-321`` incident links (``pdlc_incident_links`` joined with ``pdlc_releases``).
  3. ``PRD-317`` harness prompt versions (``SystemPromptVersion.aim`` / ``change_note``) —
     strictly targeting ``workspace_memory/<slug>.md`` (NEVER ``AGENTS.md`` / ``CLAUDE.md``).

Also provides the opt-in ``academy_drill@1`` JSON sidecar builder (Decision D5).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.pdlc_compound import COMPOUND_KIND_INVARIANT, COMPOUND_KIND_PITFALL, PDLC_COMPOUND_KINDS
from core.models.pdlc_releases import PdlcIncidentLink, PdlcRelease
from core.models.system_prompts import SystemPromptVersion
from core.models.workflow_definitions import WorkflowRun
from core.workspaces import audit_signing
from modules.tools.untrusted_output import fence_external_tool_output
from services.pdlc.app_check import redact_secrets
from services.pdlc.review_attestation import find_review_attestation_row, project_attestation_row

MAX_STATEMENT_CHARS = 600
MAX_TITLE_CHARS = 240
ACADEMY_DRILL_SCHEMA = "academy_drill@1"
_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9._-]+")
_ALLOWED_DRILL_KINDS = frozenset({COMPOUND_KIND_INVARIANT, COMPOUND_KIND_PITFALL})
_MERGED_TOKENS = frozenset({"merged", "passed", "ok", "true", "done", "succeeded"})


@dataclass(frozen=True)
class Provenance:
    """Mandatory verifiable origin metadata for every Compound Learning proposal."""

    source_type: str  # pr_review | incident_link | prompt_version | manual
    source_ref: str
    commit_sha: str
    touched_paths: Tuple[str, ...]
    actor: str = "system"
    prompt_sha256: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "source_type": self.source_type,
            "source_ref": self.source_ref,
            "commit_sha": self.commit_sha,
            "touched_paths": list(self.touched_paths),
            "actor": self.actor,
        }
        if self.prompt_sha256:
            data["prompt_sha256"] = self.prompt_sha256
        return data


@dataclass(frozen=True)
class LearningProposal:
    """Typed Stage A output fed into Stage B contradiction, provenance, and staleness gates."""

    kind: str
    title: str
    statement: str
    target_artifact: str
    provenance: Provenance
    evidence_summary: str
    confidence: float
    severity: str
    test_evidence_path: Optional[str] = None
    source_run_id: Optional[UUID] = None
    fingerprint: str = ""
    had_secret: bool = False
    fenced_context: str = ""

    def __post_init__(self) -> None:
        if not self.fingerprint:
            fp = compute_learning_fingerprint(self.kind, self.target_artifact, self.statement)
            object.__setattr__(self, "fingerprint", fp)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["provenance"] = self.provenance.to_dict()
        data["source_run_id"] = str(self.source_run_id) if self.source_run_id else None
        return data


def _collapse_ws(text: str) -> str:
    return " ".join(str(text or "").split())


def compute_learning_fingerprint(kind: str, target_artifact: str, statement: str) -> str:
    """Deterministic SHA-256 fingerprint over normalized kind, target artifact, and statement."""
    norm_stmt = _collapse_ws(statement).lower()
    canonical = f"{kind.strip().lower()}|{target_artifact.strip()}|{norm_stmt}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def sanitize_statement(raw: str, *, max_chars: int = MAX_STATEMENT_CHARS) -> Tuple[str, bool]:
    """Scrub secrets, collapse whitespace, and cap length at ``max_chars``."""
    text = str(raw or "")
    redacted = redact_secrets(text)
    had_secret = redacted != text
    cleaned = _collapse_ws(redacted)
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned, had_secret


def fence_untrusted_evidence(raw: str, *, source: str, tool_name: str) -> Tuple[str, bool]:
    """Redact secrets before wrapping external prose in a Rule 10 untrusted boundary fence."""
    text = str(raw or "")
    redacted = redact_secrets(text)
    fenced = fence_external_tool_output(redacted, source=source, tool_name=tool_name)
    return fenced, redacted != text


def _safe_slug(raw: str, fallback: str = "harness-note") -> str:
    cleaned = _SLUG_CLEAN_RE.sub("-", str(raw or "").strip().lower()).strip("-._")
    return (cleaned or fallback)[:64]


def _step_payload(run: WorkflowRun, step_id: str) -> Mapping[str, Any]:
    record = run.record if isinstance(run.record, Mapping) else {}
    steps = record.get("steps") if isinstance(record.get("steps"), Mapping) else {}
    entry = steps.get(step_id)
    if not isinstance(entry, Mapping):
        return {}
    for key in ("gave", "answer", "so_far"):
        val = entry.get(key)
        if isinstance(val, Mapping) and val:
            return val
    return {}


def _merge_step_succeeded(run: WorkflowRun) -> bool:
    record = run.record if isinstance(run.record, Mapping) else {}
    steps = record.get("steps") if isinstance(record.get("steps"), Mapping) else {}
    merge_step = steps.get("merge")
    if not isinstance(merge_step, Mapping):
        return False
    for key in ("merged", "status", "outcome"):
        val = merge_step.get(key)
        if val is True or (isinstance(val, str) and val.strip().lower() in _MERGED_TOKENS):
            return True
    gave = merge_step.get("gave")
    return isinstance(gave, Mapping) and (gave.get("merged") is True or str(gave.get("status") or "").lower() in _MERGED_TOKENS)


def _sibling_run_merged(
    db: Optional[Session],
    workspace_id: Optional[UUID],
    attestation: Optional[Mapping[str, Any]],
) -> bool:
    if db is None or workspace_id is None or not isinstance(attestation, Mapping):
        return False
    repo = str(attestation.get("repo") or "").strip().lower()
    pull = attestation.get("pull")
    commit = str(attestation.get("commit") or "").strip().lower()
    if not repo or pull in (None, "") or not commit:
        return False
    siblings = (
        db.query(WorkflowRun)
        .filter(WorkflowRun.workspace_id == workspace_id)
        .order_by(WorkflowRun.started_at.desc())
        .limit(50)
        .all()
    )
    for sib in siblings:
        facts = sib.facts if isinstance(sib.facts, Mapping) else {}
        s_repo = str(facts.get("repo") or facts.get("repository") or "").strip().lower()
        s_pull = facts.get("pull") or facts.get("pull_number")
        s_commit = str(facts.get("commit") or facts.get("head_sha") or "").strip().lower()
        if s_repo == repo and str(s_pull) == str(pull) and s_commit == commit and _merge_step_succeeded(sib):
            return True
    return False


def _is_pr_confirmed_merged(
    run: WorkflowRun,
    pr_merged: Optional[bool],
    *,
    db: Optional[Session] = None,
    workspace_id: Optional[UUID] = None,
    attestation: Optional[Mapping[str, Any]] = None,
) -> bool:
    if pr_merged is not None:
        return bool(pr_merged)
    if _merge_step_succeeded(run):
        return True
    return _sibling_run_merged(db, workspace_id, attestation)


def _parse_findings_json(raw: Any) -> List[Mapping[str, Any]]:
    if isinstance(raw, str) and raw.strip():
        try:
            raw = json.loads(raw)
        except ValueError:
            return []
    if isinstance(raw, Mapping):
        items = raw.get("findings")
        return [x for x in items if isinstance(x, Mapping)] if isinstance(items, list) else []
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, Mapping)]
    return []


def _find_verified_attestation(db: Session, workspace_id: UUID, run_id: UUID) -> Optional[Mapping[str, Any]]:
    row = find_review_attestation_row(db, workspace_id, run_id)
    if row is None:
        return None
    proj = project_attestation_row(row)
    if not proj.get("digest_valid") or proj.get("signature_status") == audit_signing.ALTERED:
        return None
    if proj.get("signature_present") and not proj.get("verified"):
        return None
    if audit_signing.known_keys() and not proj.get("verified"):
        return None
    att = proj.get("attestation")
    return att if isinstance(att, Mapping) else None


def _review_evidence_and_meta(
    item: Mapping[str, Any],
    attestation: Mapping[str, Any],
) -> Tuple[str, str, str, str, float, Tuple[str, ...]]:
    sev = str(item.get("severity") or "major").strip().lower()
    raw_title = str(item.get("title") or "").strip()
    raw_body = str(item.get("body") or "").strip()
    diff_path = str(item.get("path") or "").strip()
    commit_sha = str(attestation.get("commit") or "").strip().lower()
    repo = str(attestation.get("repo") or "unknown")
    pull = attestation.get("pull")
    combined = f"{raw_title}: {raw_body}" if (raw_title and raw_body) else (raw_body or raw_title)
    kind = COMPOUND_KIND_INVARIANT if sev == "blocker" else COMPOUND_KIND_PITFALL
    conf = 0.85 if sev == "blocker" else 0.72
    ev = f"Verified merged PR review {repo}#{pull} at {commit_sha[:12]} ({sev}) on {diff_path or 'unknown'}."
    return sev, raw_title or raw_body, combined, ev, conf, (kind, repo, str(pull), commit_sha, diff_path)


def _build_review_proposal(
    item: Mapping[str, Any],
    *,
    run: WorkflowRun,
    attestation: Mapping[str, Any],
    target_artifact: str,
    test_evidence_path: Optional[str],
) -> Optional[LearningProposal]:
    if not str(item.get("title") or "").strip() and not str(item.get("body") or "").strip():
        return None
    sev, raw_title, combined, ev_raw, conf, meta = _review_evidence_and_meta(item, attestation)
    kind, repo, pull_s, commit_sha, diff_path = meta
    title, title_sec = sanitize_statement(raw_title, max_chars=MAX_TITLE_CHARS)
    statement, stmt_sec = sanitize_statement(combined)
    ev_summary, ev_sec = sanitize_statement(ev_raw)
    fenced, _ = fence_untrusted_evidence(combined, source=f"pr_review:{repo}#{pull_s}", tool_name="pdlc:pr_review_bot")
    return LearningProposal(
        kind=kind, title=title, statement=statement, target_artifact=target_artifact,
        provenance=Provenance(
            source_type="pr_review", source_ref=f"{repo}#{pull_s}", commit_sha=commit_sha,
            touched_paths=(diff_path,) if diff_path else (), actor="pdlc_pr_review_bot",
        ),
        evidence_summary=ev_summary, confidence=conf, severity=sev,
        test_evidence_path=test_evidence_path, source_run_id=run.id,
        had_secret=title_sec or stmt_sec or ev_sec, fenced_context=fenced,
    )


def extract_from_pr_review(
    db: Session,
    workspace_id: UUID,
    run: WorkflowRun,
    *,
    pr_merged: Optional[bool] = None,
    target_artifact: str = "AGENTS.md",
    test_evidence_path: Optional[str] = None,
    severities: Sequence[str] = ("blocker", "major"),
) -> List[LearningProposal]:
    """Extract typed learnings from a merged PR review joined with a verified PRD-313 attestation."""
    attestation = _find_verified_attestation(db, workspace_id, run.id)
    if attestation is None:
        return []
    if not _is_pr_confirmed_merged(run, pr_merged, db=db, workspace_id=workspace_id, attestation=attestation):
        return []
    review_gave = _step_payload(run, "review")
    findings = _parse_findings_json(review_gave.get("findings-json") or review_gave.get("findings_json"))
    allowed_sev = frozenset(s.strip().lower() for s in severities)
    proposals: List[LearningProposal] = []
    for item in findings:
        sev = str(item.get("severity") or "").strip().lower()
        if allowed_sev and sev not in allowed_sev:
            continue
        proposal = _build_review_proposal(
            item,
            run=run,
            attestation=attestation,
            target_artifact=target_artifact,
            test_evidence_path=test_evidence_path,
        )
        if proposal is not None:
            proposals.append(proposal)
    return proposals


def _build_incident_proposal(
    link: PdlcIncidentLink,
    release: PdlcRelease,
    raw_stmt: str,
    summary: str,
    touched_paths: Sequence[str],
    target_artifact: str,
    test_evidence_path: Optional[str],
    severity: str,
    confidence: float,
) -> LearningProposal:
    statement, stmt_sec = sanitize_statement(raw_stmt)
    title, title_sec = sanitize_statement(summary or raw_stmt, max_chars=MAX_TITLE_CHARS)
    fenced, _ = fence_untrusted_evidence(raw_stmt, source=f"incident_link:{link.id}", tool_name="pdlc:incident_link")
    ev_summary, ev_sec = sanitize_statement(
        f"Incident link {link.id} tied to release {release.id} at {str(release.commit_sha)[:12]}. {summary}".strip()
    )
    paths = tuple(str(p).strip() for p in touched_paths if str(p).strip())
    return LearningProposal(
        kind=COMPOUND_KIND_PITFALL, title=title, statement=statement, target_artifact=target_artifact,
        provenance=Provenance(
            source_type="incident_link", source_ref=f"incident_link:{link.id}",
            commit_sha=str(release.commit_sha or "").strip().lower(), touched_paths=paths,
            actor=f"user:{link.linked_by}" if link.linked_by else "system",
        ),
        evidence_summary=ev_summary, confidence=max(0.0, min(1.0, float(confidence))),
        severity=str(severity or "major").strip().lower(), test_evidence_path=test_evidence_path,
        source_run_id=link.source_run_id or release.source_run_id,
        had_secret=stmt_sec or title_sec or ev_sec, fenced_context=fenced,
    )


def extract_from_incident_link(
    db: Session,
    workspace_id: UUID,
    link: PdlcIncidentLink,
    *,
    root_cause: str = "",
    summary: str = "",
    touched_paths: Sequence[str] = (),
    target_artifact: str = "AGENTS.md",
    test_evidence_path: Optional[str] = None,
    severity: str = "blocker",
    confidence: float = 0.85,
) -> Optional[LearningProposal]:
    """Project a resolved ``pdlc_incident_links`` row anchored to its release ``commit_sha``."""
    release = (
        db.query(PdlcRelease)
        .filter(PdlcRelease.id == link.release_id, PdlcRelease.workspace_id == workspace_id)
        .first()
    )
    raw_stmt = (root_cause or summary or link.match_reason or "").strip()
    if release is None or not raw_stmt:
        return None
    return _build_incident_proposal(
        link, release, raw_stmt, summary, touched_paths, target_artifact, test_evidence_path, severity, confidence,
    )


def extract_from_prompt_version(
    version: SystemPromptVersion,
    *,
    slug: Optional[str] = None,
    commit_sha: str = "",
    touched_paths: Sequence[str] = (),
    evidence_summary: str = "",
    test_evidence_path: Optional[str] = None,
    confidence: float = 0.75,
) -> Optional[LearningProposal]:
    """Project a PRD-317 ``SystemPromptVersion`` strictly into ``workspace_memory/<slug>.md``.

    Hard separation invariant (PRD-317): harness prompt notes NEVER target ``AGENTS.md``
    or ``CLAUDE.md``; they are always routed to ``workspace_memory/<slug>.md``.
    """
    aim = version.aim if isinstance(version.aim, Mapping) else {}
    problem = str(aim.get("problem") or "").strip()
    note = str(version.change_note or "").strip()
    raw_text = f"{problem} — {note}".strip(" —") if (problem and note) else (problem or note)
    if not raw_text:
        return None
    prompt_slug = _safe_slug(slug or getattr(getattr(version, "prompt", None), "slug", "") or f"prompt-{version.version_number}")
    target = f"workspace_memory/{prompt_slug}.md"
    statement, stmt_sec = sanitize_statement(raw_text)
    title, title_sec = sanitize_statement(f"Harness note ({prompt_slug} v{version.version_number})", max_chars=MAX_TITLE_CHARS)
    ev_raw = evidence_summary.strip() or f"SystemPromptVersion v{version.version_number} change_note for {prompt_slug}."
    ev_summary, ev_sec = sanitize_statement(ev_raw)
    paths = tuple(str(p).strip() for p in touched_paths if str(p).strip()) or (target,)
    return LearningProposal(
        kind=COMPOUND_KIND_INVARIANT,
        title=title,
        statement=statement,
        target_artifact=target,
        provenance=Provenance(
            source_type="prompt_version",
            source_ref=f"system_prompt_version:{version.id}",
            commit_sha=str(commit_sha or "").strip().lower(),
            touched_paths=paths,
            actor=str(version.created_by or "system"),
        ),
        evidence_summary=ev_summary,
        confidence=max(0.0, min(1.0, float(confidence))),
        severity="major",
        test_evidence_path=test_evidence_path,
        had_secret=stmt_sec or title_sec or ev_sec,
    )


def build_academy_drill(
    proposal: LearningProposal,
    *,
    learning_id: str,
    decision: str,
    emit_academy_drills: bool = False,
    difficulty: str = "intermediate",
) -> Optional[Dict[str, Any]]:
    """Build an opt-in ``academy_drill@1`` JSON sidecar (Decision D5).

    Emitted ONLY when ``emit_academy_drills=True``, ``kind in ('invariant', 'pitfall')``,
    ``decision == 'ACCEPT'``, valid 7-40 hex ``commit_sha``, and non-empty ``test_evidence_path``.
    """
    if not emit_academy_drills:
        return None
    if proposal.kind not in _ALLOWED_DRILL_KINDS or decision != "ACCEPT":
        return None
    commit = str(proposal.provenance.commit_sha or "").strip().lower()
    test_path = str(proposal.test_evidence_path or "").strip()
    if not _HEX_SHA_RE.fullmatch(commit) or not test_path:
        return None
    target = ", ".join(proposal.provenance.touched_paths[:3]) or proposal.target_artifact
    short_id = hashlib.sha256(f"{learning_id}:{commit}".encode("utf-8")).hexdigest()[:8]
    safe_diff = difficulty if difficulty in ("beginner", "intermediate", "advanced") else "intermediate"
    return {
        "schema_version": ACADEMY_DRILL_SCHEMA,
        "drill_id": f"drill-{short_id}",
        "learning_id": str(learning_id),
        "commit_sha": commit,
        "regression_test_path": test_path,
        "difficulty": safe_diff,
        "prompt_scenario": (
            f"While changing {target}, a proposed update challenges the rule '{proposal.title}'. "
            "What is the required engineering safeguard?"
        ),
        "expected_decision": proposal.statement,
        "misconception_tested": (
            f"Overlooking the verified {proposal.kind} documented at commit {commit[:12]} "
            f"and covered by {test_path}."
        ),
    }


__all__ = [
    "ACADEMY_DRILL_SCHEMA",
    "MAX_STATEMENT_CHARS",
    "MAX_TITLE_CHARS",
    "PDLC_COMPOUND_KINDS",
    "LearningProposal",
    "Provenance",
    "build_academy_drill",
    "compute_learning_fingerprint",
    "extract_from_incident_link",
    "extract_from_pr_review",
    "extract_from_prompt_version",
    "fence_untrusted_evidence",
    "sanitize_statement",
]
