"""PRD-325 Wave 2 (`US-202`): Durable cost, sandbox, and speed telemetry helpers.

Never fabricates ``$0.00`` or ``0.0s`` when inputs are missing: returns ``None``
with explicit machine-readable gap codes so ``VerificationScorecard`` disqualifies
``auto_eligible`` honestly.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from config import config
from core.models.core import LLMUsage
from core.models.sandbox_sessions import SandboxSession
from core.models.workflow_definitions import WorkflowRun

logger = logging.getLogger(__name__)

_CHECK_STEPS = ("final-check", "check", "check-v3", "check-v2", "check-v1", "check-r2", "check-r1")


def _parse_iso(raw: Any) -> Optional[datetime]:
    if isinstance(raw, datetime):
        return raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _seconds_between(start: Optional[datetime], end: Optional[datetime]) -> Optional[float]:
    if start is None or end is None:
        return None
    diff = (end - start).total_seconds()
    return round(diff, 3) if diff >= 0 else None


def _step_completed_at(run: WorkflowRun, step_ids: Tuple[str, ...]) -> Optional[datetime]:
    record = run.record if isinstance(run.record, Mapping) else {}
    steps = record.get("steps") if isinstance(record.get("steps"), Mapping) else {}
    for sid in step_ids:
        entry = steps.get(sid)
        if not isinstance(entry, Mapping) or entry.get("state") in (None, "off"):
            continue
        ts = _parse_iso(entry.get("completed_at") or entry.get("ended"))
        if ts is not None:
            return ts
    return None


def compute_speed_metrics(
    run: WorkflowRun,
    *,
    attestation_recorded_at: Optional[Any] = None,
) -> Dict[str, Any]:
    """Compute non-fabricated speed metrics and explicit gap codes for ``run``."""
    gaps: List[str] = []
    started = _parse_iso(run.started_at)
    ended = _parse_iso(run.ended_at)
    check_done = _step_completed_at(run, _CHECK_STEPS)
    att_at = _parse_iso(attestation_recorded_at)

    if started is None:
        gaps.append("missing_started_at")
    if check_done is None:
        gaps.append("missing_check_completed_at")
    if att_at is None:
        gaps.append("missing_review_attested_at")

    intake_to_check = _seconds_between(started, check_done)
    intake_to_att = _seconds_between(started, att_at)
    wall = _seconds_between(started, ended)
    return {
        "complete": len(gaps) == 0 and intake_to_check is not None and intake_to_att is not None,
        "intake_to_check_seconds": intake_to_check,
        "intake_to_review_attestation_seconds": intake_to_att,
        "total_run_wall_seconds": wall,
        "gaps": gaps,
    }


def _execution_refs(run_id: UUID, mission_id: Optional[UUID]) -> List[str]:
    refs = [f"workflow_run:{run_id}"]
    if mission_id is not None:
        refs.append(f"mission:{mission_id}")
    return refs


def aggregate_run_llm_usage(
    db: Session,
    workspace_id: UUID,
    run_id: UUID,
    *,
    mission_id: Optional[UUID] = None,
) -> Dict[str, Any]:
    """Aggregate deduplicated workspace-scoped ``llm_usage`` rows for ``workflow_run:<id>`` and ``mission:<id>``."""
    refs = _execution_refs(run_id, mission_id)
    rows = (
        db.query(LLMUsage)
        .filter(LLMUsage.workspace_id == workspace_id, LLMUsage.execution_id.in_(refs))
        .order_by(LLMUsage.created_at.desc(), LLMUsage.id.desc())
        .all()
    )
    if not rows:
        return {
            "present": False,
            "model": None,
            "provider": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "cost_usd": None,
            "row_count": 0,
        }
    latest = rows[0]
    prompt_tokens = sum(int(r.input_tokens or 0) for r in rows)
    completion_tokens = sum(int(r.output_tokens or 0) for r in rows)
    total_cost = round(sum(float(r.total_cost or 0.0) for r in rows), 6)
    return {
        "present": True,
        "model": str(latest.model_id or "").strip()[:120] or None,
        "provider": str(latest.provider or "").strip()[:80] or None,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_usd": total_cost,
        "row_count": len(rows),
    }


def aggregate_review_telemetry_best_effort(
    workspace_id: UUID,
    run_id: UUID,
) -> Optional[Dict[str, Any]]:
    """Return real review-run LLM telemetry dict for ``build_review_attestation(...)``, or ``None``."""
    try:
        from core.database.database import SessionLocal

        with SessionLocal() as db:
            mission_id = (
                db.query(WorkflowRun.mission_id)
                .filter(WorkflowRun.id == run_id, WorkflowRun.workspace_id == workspace_id)
                .scalar()
            )
            agg = aggregate_run_llm_usage(db, workspace_id, run_id, mission_id=mission_id)
            if not agg["present"]:
                return None
            return {
                "model": agg["model"],
                "provider": agg["provider"],
                "prompt_tokens": agg["prompt_tokens"],
                "completion_tokens": agg["completion_tokens"],
                "cost_usd": agg["cost_usd"],
            }
    except Exception as exc:  # noqa: BLE001 — never fail a posted review if telemetry query errors
        logger.warning("Review telemetry aggregation skipped: %s", type(exc).__name__)
        return None


def _resolve_sandbox_rate(rate_usd_per_hour: Optional[float]) -> Optional[float]:
    raw_rate = (
        rate_usd_per_hour
        if rate_usd_per_hour is not None
        else getattr(config, "PDLC_DEFAULT_SANDBOX_USD_PER_HOUR", 0.08)
    )
    try:
        rate = float(raw_rate)
    except (TypeError, ValueError):
        return None
    return rate if (math.isfinite(rate) and rate >= 0) else None


def aggregate_sandbox_usage(
    db: Session,
    workspace_id: UUID,
    run_id: UUID,
    *,
    rate_usd_per_hour: Optional[float] = None,
) -> Dict[str, Any]:
    """Sum completed sandbox runtime seconds and cost for ``run_id`` strictly within ``workspace_id``."""
    rate = _resolve_sandbox_rate(rate_usd_per_hour)
    if rate is None:
        return {"present": False, "seconds": None, "cost_usd": None, "rate_usd_per_hour": None, "gaps": ["invalid_sandbox_rate"]}
    sessions = (
        db.query(SandboxSession)
        .filter(SandboxSession.workspace_id == workspace_id, SandboxSession.workflow_run_id == run_id)
        .all()
    )
    if not sessions:
        return {"present": False, "seconds": None, "cost_usd": None, "rate_usd_per_hour": rate, "gaps": ["missing_sandbox_sessions"]}
    total_seconds = 0.0
    gaps: List[str] = []
    for sess in sessions:
        started = _parse_iso(sess.created_at)
        stopped = _parse_iso(sess.destroyed_at)
        if started is None or stopped is None:
            gaps.append("missing_sandbox_destroyed_at")
            continue
        delta = (stopped - started).total_seconds()
        if delta < 0:
            gaps.append("invalid_sandbox_timestamps")
            continue
        total_seconds += delta
    if gaps:
        return {
            "present": True,
            "seconds": None,
            "cost_usd": None,
            "rate_usd_per_hour": rate,
            "gaps": sorted(set(gaps)),
        }
    rounded_sec = round(total_seconds, 3)
    return {
        "present": True,
        "seconds": rounded_sec,
        "cost_usd": round((rounded_sec / 3600.0) * rate, 6),
        "rate_usd_per_hour": rate,
        "gaps": [],
    }


def _resolve_review_cost(
    db: Session,
    workspace_id: UUID,
    review_run_id: Optional[UUID],
    attestation: Optional[Mapping[str, Any]],
) -> Optional[float]:
    if isinstance(attestation, Mapping):
        att_tel = attestation.get("telemetry")
        if isinstance(att_tel, Mapping) and att_tel.get("cost_usd") is not None:
            try:
                val = float(att_tel["cost_usd"])
                if val >= 0:
                    return round(val, 6)
            except (TypeError, ValueError):
                pass
    if review_run_id is None:
        return None
    mission_id = (
        db.query(WorkflowRun.mission_id)
        .filter(WorkflowRun.id == review_run_id, WorkflowRun.workspace_id == workspace_id)
        .scalar()
    )
    agg = aggregate_run_llm_usage(db, workspace_id, review_run_id, mission_id=mission_id)
    return agg["cost_usd"] if agg["present"] else None


def compute_cost_metrics(
    db: Session,
    workspace_id: UUID,
    run: WorkflowRun,
    *,
    review_run_id: Optional[UUID] = None,
    attestation: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute non-fabricated cost attribution and explicit gap codes for ``run``."""
    gaps: List[str] = []
    run_agg = aggregate_run_llm_usage(db, workspace_id, run.id, mission_id=run.mission_id)
    run_cost: Optional[float] = run_agg["cost_usd"] if run_agg["present"] else None
    if run_cost is None:
        gaps.append("missing_run_llm_cost")

    review_cost = _resolve_review_cost(db, workspace_id, review_run_id, attestation)
    if review_cost is None:
        gaps.append("missing_review_llm_cost")

    sbx = aggregate_sandbox_usage(db, workspace_id, run.id)
    sbx_seconds = sbx["seconds"]
    sbx_cost = sbx["cost_usd"]
    gaps.extend(sbx["gaps"])

    known_parts = [v for v in (run_cost, review_cost, sbx_cost) if v is not None]
    partial_cost = round(sum(known_parts), 6) if known_parts else None
    complete = len(gaps) == 0 and run_cost is not None and review_cost is not None and sbx_cost is not None
    return {
        "complete": complete,
        "partial_cost_usd": partial_cost,
        "run_llm_cost_usd": run_cost,
        "review_llm_cost_usd": review_cost,
        "sandbox_seconds": sbx_seconds,
        "sandbox_cost_usd": sbx_cost,
        "sandbox_rate_usd_per_hour": sbx["rate_usd_per_hour"],
        "gaps": gaps,
    }


__all__ = [
    "aggregate_review_telemetry_best_effort",
    "aggregate_run_llm_usage",
    "aggregate_sandbox_usage",
    "compute_cost_metrics",
    "compute_speed_metrics",
]
