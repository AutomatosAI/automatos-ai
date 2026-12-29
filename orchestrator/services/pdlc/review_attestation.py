"""PRD-323 Wave 3: PRD-313 Evidence Plane attestation for Sovereign PR/MR reviews.

Records a canonical, tamper-evident ``AuditLog`` row (``action="pdlc.pr_review.attested"``)
for every posted GitHub PR or GitLab MR review, linking:
- forge (``github`` | ``gitlab``), repository, PR/MR number, head commit SHA, target branch
- deterministic SHA-256 digest of the reviewed unified diff (``diff_sha256``)
- normalized ``ReviewBotConfig`` digest (``config_digest``)
- structured ``ReviewVerdict`` summary (event, conclusion, blocking, severity counts,
  inline/demoted counts, inline anchor rate)
- resolved stale bot thread/discussion IDs (bounded)
- optional model/token/cost telemetry extracted from workflow run facts/steps
- canonical ``attestation_sha256`` over the payload, signed at rest by PRD-313 ``AuditLog``
  (HMAC-SHA256 ``event_id``, ``actor_digest``, ``content_digest``, ``key_id``, ``signature``).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core.workspaces import audit_signing
from core.workspaces.audit import AuditLog, AuditService
from core.workspaces.audit_actor import ACTOR_SYSTEM
from services.pdlc.pr_diff_mapper import _strip_outer_fences
from services.pdlc.pr_review_bot import ReviewBotConfig, ReviewFinding, ReviewVerdict, serialize_review_config

logger = logging.getLogger(__name__)

ATTESTATION_SCHEMA = "prd323.review-attestation/v1"
ATTESTATION_ACTION = "pdlc.pr_review.attested"
ATTESTATION_RESOURCE_TYPE = "pr_review"
MAX_ATTESTED_THREAD_IDS = 100
_SUPPORTED_FORGES = frozenset({"github", "gitlab"})


def canonical_json(payload: Mapping[str, Any]) -> str:
    """Deterministic UTF-8 JSON encoding for SHA-256 attestation digests."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def compute_config_digest(cfg: ReviewBotConfig) -> str:
    """SHA-256 digest of the normalized ``ReviewBotConfig`` YAML."""
    _, normalized_yaml = serialize_review_config(cfg)
    return sha256_text(normalized_yaml)


def _severity_counts(findings: Sequence[ReviewFinding]) -> Dict[str, int]:
    counts = {"blocker": 0, "major": 0, "minor": 0, "nit": 0}
    for item in findings:
        sev = str(getattr(item, "severity", "") or "").lower()
        if sev in counts:
            counts[sev] += 1
    return counts


def _clean_telemetry(telemetry: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if not isinstance(telemetry, Mapping):
        return {"model": None, "provider": None, "prompt_tokens": None, "completion_tokens": None, "cost_usd": None}
    out: Dict[str, Any] = {
        "model": str(telemetry.get("model") or "").strip()[:120] or None,
        "provider": str(telemetry.get("provider") or "").strip()[:80] or None,
        "prompt_tokens": _opt_nonneg_int(telemetry.get("prompt_tokens")),
        "completion_tokens": _opt_nonneg_int(telemetry.get("completion_tokens")),
        "cost_usd": _opt_nonneg_float(telemetry.get("cost_usd")),
    }
    return out


def _opt_nonneg_int(raw: Any) -> Optional[int]:
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val >= 0 else None


def _opt_nonneg_float(raw: Any) -> Optional[float]:
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return round(val, 6) if val >= 0 else None


def _normalize_thread_ids(thread_ids: Sequence[str]) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in thread_ids:
        tid = str(raw or "").strip()[:128]
        if tid and tid not in seen:
            seen.add(tid)
            cleaned.append(tid)
        if len(cleaned) >= MAX_ATTESTED_THREAD_IDS:
            break
    return cleaned


def _build_verdict_section(
    verdict: ReviewVerdict, findings: Sequence[ReviewFinding], inline_count: int, demoted_count: int,
) -> Dict[str, Any]:
    inline_n, demoted_n = max(0, int(inline_count)), max(0, int(demoted_count))
    total = inline_n + demoted_n
    return {
        "event": verdict.event,
        "conclusion": verdict.conclusion,
        "blocking": verdict.blocking_count > 0,
        "blocking_count": int(verdict.blocking_count),
        "findings_count": len(findings),
        "severity_counts": _severity_counts(findings),
        "inline_count": inline_n,
        "demoted_count": demoted_n,
        "inline_anchor_rate": round(inline_n / total, 4) if total > 0 else None,
    }


def build_review_attestation(
    *,
    forge: str,
    repo: str,
    pull: int,
    commit: str,
    branch: str,
    run_id: str,
    diff_text: str,
    config: ReviewBotConfig,
    verdict: ReviewVerdict,
    findings: Sequence[ReviewFinding],
    inline_count: int,
    demoted_count: int,
    resolved_thread_ids: Sequence[str] = (),
    review_id: Optional[str] = None,
    review_url: str = "",
    check_name: Optional[str] = None,
    telemetry: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a canonical PRD-323 review attestation payload with ``attestation_sha256``."""
    clean_forge = (forge or "github").strip().lower()
    if clean_forge not in _SUPPORTED_FORGES:
        raise ValueError(f"Unsupported forge '{forge}' for review attestation.")
    clean_threads = _normalize_thread_ids(resolved_thread_ids)
    body: Dict[str, Any] = {
        "schema_version": ATTESTATION_SCHEMA,
        "forge": clean_forge,
        "repo": str(repo or "").strip(),
        "pull": int(pull),
        "commit": str(commit or "").strip().lower(),
        "branch": str(branch or "").strip(),
        "run_id": str(run_id or "").strip(),
        "diff_sha256": sha256_text(_strip_outer_fences(diff_text)),
        "config_digest": compute_config_digest(config),
        "check_name": (check_name or config.check_name or "automatos/pr-review").strip(),
        "review_id": str(review_id).strip() if review_id not in (None, "") else None,
        "review_url": str(review_url or "").strip()[:500],
        "verdict": _build_verdict_section(verdict, findings, inline_count, demoted_count),
        "resolved_thread_ids": clean_threads,
        "resolved_stale_count": len(clean_threads),
        "telemetry": _clean_telemetry(telemetry),
    }
    return {**body, "attestation_sha256": sha256_text(canonical_json(body))}


def verify_attestation_digest(details: Mapping[str, Any]) -> bool:
    """Recompute ``attestation_sha256`` over the canonical body and compare in constant time."""
    recorded = str(details.get("attestation_sha256") or "").strip().lower()
    if len(recorded) != 64:
        return False
    body = {k: v for k, v in details.items() if k != "attestation_sha256"}
    expected = sha256_text(canonical_json(body))
    return hmac.compare_digest(recorded, expected)


def record_review_attestation(
    db: Session,
    workspace_id: UUID,
    attestation: Mapping[str, Any],
) -> Optional[Tuple[str, str]]:
    """Persist ``attestation`` into PRD-313 ``AuditLog`` via ``AuditService.log`` (signed at rest).

    Returns ``(event_id, attestation_sha256)`` or ``None`` if the audit write could not complete.
    """
    forge = str(attestation.get("forge") or "github")
    repo = str(attestation.get("repo") or "")
    pull = attestation.get("pull")
    commit = str(attestation.get("commit") or "")
    resource_id = f"{forge}:{repo}#{pull}@{commit[:12]}"
    resource_name = f"{repo}#{pull}"
    row = AuditService(db).log(
        workspace_id=workspace_id,
        user_id=None,
        action=ATTESTATION_ACTION,
        resource_type=ATTESTATION_RESOURCE_TYPE,
        resource_id=resource_id,
        resource_name=resource_name,
        details=dict(attestation),
        actor_type=ACTOR_SYSTEM,
    )
    if row is None or getattr(row, "event_id", None) is None:
        return None
    return str(row.event_id), str(attestation.get("attestation_sha256") or "")


def _resolve_run_branch_if_missing(db: Session, workspace_id: UUID, run_id_str: str, branch: str) -> str:
    clean = str(branch or "").strip()
    if clean:
        return clean
    try:
        from core.models.workflow_definitions import WorkflowRun

        run = (
            db.query(WorkflowRun)
            .filter(WorkflowRun.id == UUID(run_id_str), WorkflowRun.workspace_id == workspace_id)
            .first()
        )
        if run is not None and isinstance(run.facts, Mapping):
            found = str(run.facts.get("branch") or "").strip()
            if found:
                return found
    except (ValueError, TypeError):
        pass
    return "main"


def record_review_attestation_best_effort(
    workspace_id: UUID,
    attestation: Mapping[str, Any],
) -> Optional[Tuple[str, str]]:
    """Open a short DB session and record the attestation without failing a completed review."""
    try:
        from core.database.database import SessionLocal

        payload = dict(attestation)
        with SessionLocal() as db:
            if not str(payload.get("branch") or "").strip():
                payload["branch"] = _resolve_run_branch_if_missing(
                    db, workspace_id, str(payload.get("run_id") or ""), "",
                )
                body = {k: v for k, v in payload.items() if k != "attestation_sha256"}
                payload["attestation_sha256"] = sha256_text(canonical_json(body))
            return record_review_attestation(db, workspace_id, payload)
    except Exception as exc:  # noqa: BLE001 — never fail a posted forge review if audit DB is unavailable
        logger.warning("PR review attestation write skipped: %s", type(exc).__name__)
        return None


def find_review_attestation_event_id_best_effort(workspace_id: UUID, run_id: UUID) -> str:
    """Best-effort lookup of an already-persisted attestation ``event_id`` for crash/resume idempotency."""
    try:
        from core.database.database import SessionLocal

        with SessionLocal() as db:
            row = find_review_attestation_row(db, workspace_id, run_id)
            return str(row.event_id) if (row is not None and row.event_id is not None) else ""
    except Exception:  # noqa: BLE001
        return ""


def attestation_resource_id(forge: str, repo: str, pull: int, commit: str) -> str:
    return f"{(forge or 'github').strip().lower()}:{str(repo or '').strip()}#{int(pull)}@{str(commit or '').strip().lower()[:12]}"


def find_review_attestation_row(
    db: Session,
    workspace_id: UUID,
    run_id: UUID,
    *,
    event_id: Optional[str] = None,
    resource_id: Optional[str] = None,
) -> Optional[AuditLog]:
    """Find the newest PRD-313 ``AuditLog`` attestation row using indexed ``event_id``/``resource_id`` when available."""
    base = db.query(AuditLog).filter(
        AuditLog.workspace_id == workspace_id,
        AuditLog.action == ATTESTATION_ACTION,
        AuditLog.resource_type == ATTESTATION_RESOURCE_TYPE,
    )
    if event_id:
        try:
            by_evt = base.filter(AuditLog.event_id == UUID(str(event_id).strip())).first()
            if by_evt is not None and str((by_evt.details or {}).get("run_id") or "") == str(run_id):
                return by_evt
        except (ValueError, TypeError):
            pass
    if resource_id:
        by_res = (
            base.filter(
                AuditLog.resource_id == resource_id,
                AuditLog.details["run_id"].astext == str(run_id),
            )
            .order_by(AuditLog.created_at.desc(), AuditLog.id.desc())
            .first()
        )
        if by_res is not None:
            return by_res
    return (
        base.filter(AuditLog.details["run_id"].astext == str(run_id))
        .order_by(AuditLog.created_at.desc(), AuditLog.id.desc())
        .first()
    )


def project_attestation_row(row: AuditLog) -> Dict[str, Any]:
    """Return a verifiable Evidence Plane attestation payload from a PRD-313 ``AuditLog`` row."""
    details = row.details if isinstance(row.details, Mapping) else {}
    row_dict = audit_signing.values(row)
    sig_status = audit_signing.check(row_dict, audit_signing.known_keys())
    digest_valid = verify_attestation_digest(details)
    return {
        "event_id": str(row.event_id) if row.event_id else None,
        "audit_log_id": row.id,
        "action": row.action,
        "resource_id": row.resource_id,
        "recorded_at": row.created_at.isoformat() if row.created_at else None,
        "key_id": row.key_id,
        "signature_status": sig_status,
        "signature_present": bool(row.signature),
        "content_digest": row.content_digest,
        "digest_valid": digest_valid,
        "verified": bool(digest_valid and sig_status == audit_signing.INTACT),
        "attestation": dict(details),
    }


def get_review_attestation(
    db: Session,
    workspace_id: UUID,
    run_id: UUID,
    *,
    event_id: Optional[str] = None,
    resource_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Load and cryptographically check the PRD-313 attestation for ``run_id``."""
    row = find_review_attestation_row(db, workspace_id, run_id, event_id=event_id, resource_id=resource_id)
    if row is None:
        return None
    return project_attestation_row(row)


__all__ = [
    "ATTESTATION_ACTION",
    "ATTESTATION_RESOURCE_TYPE",
    "ATTESTATION_SCHEMA",
    "attestation_resource_id",
    "build_review_attestation",
    "canonical_json",
    "compute_config_digest",
    "find_review_attestation_event_id_best_effort",
    "find_review_attestation_row",
    "get_review_attestation",
    "project_attestation_row",
    "record_review_attestation",
    "record_review_attestation_best_effort",
    "sha256_text",
    "verify_attestation_digest",
]
