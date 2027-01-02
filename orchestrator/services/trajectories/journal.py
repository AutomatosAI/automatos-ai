"""PRD-328 US-203: Crash-safe .atif-e.jsonl torn-line repair & reaper consolidation."""
from __future__ import annotations

import json
import logging
from typing import Any, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.trajectories import TrajectoryRecord
from services.trajectories.atif_v2 import (
    ATIF_SCHEMA_VERSION,
    consolidate_events,
    dump_atif_jsonl,
    validate_atif_jsonl,
)
from services.trajectories.normalizer import AutomatosActionNormalizer, normalize_document_actions
from services.trajectories.redaction import redact_jsonl_lines, scrub_text_bounded
from services.trajectories.repository import create_trajectory_record

logger = logging.getLogger(__name__)


def repair_torn_trailing_line(raw_events_jsonl: str) -> Tuple[str, int]:
    """Drop any truncated/unparseable trailing JSON line caused by mid-write SIGKILL/OOM.

    Returns ``(repaired_jsonl, dropped_count)``. Only trailing invalid lines are
    discarded; valid prior lines remain intact.
    """
    lines = [ln for ln in raw_events_jsonl.splitlines() if ln.strip()]
    dropped = 0
    while lines:
        try:
            parsed = json.loads(lines[-1])
            if isinstance(parsed, dict) and "type" in parsed:
                break
        except json.JSONDecodeError:
            pass
        lines.pop()
        dropped += 1
    if not lines:
        return "", dropped
    return "\n".join(lines) + "\n", dropped


def _ensure_meta_header(repaired_jsonl: str) -> str:
    lines = [ln for ln in repaired_jsonl.splitlines() if ln.strip()]
    if not lines:
        return ""
    first = json.loads(lines[0])
    if first.get("type") == "meta":
        return "\n".join(lines) + "\n"
    meta = json.dumps({"type": "meta", "meta": {"schema_version": ATIF_SCHEMA_VERSION, "document_type": "events"}}, separators=(",", ":"))
    return meta + "\n" + "\n".join(lines) + "\n"


def _persist_consolidated_doc(
    db: Session, workspace_id: UUID, doc: Any, final_jsonl: str, interrupted: Any, *,
    source_kind: str, source_id: Optional[str], source_runtime: str, status_val: str, title: str, created_by: Optional[str],
) -> TrajectoryRecord:
    all_steps = [s for t in doc.trajectories for s in t.steps]
    all_actions = [a for s in all_steps for a in (s.actions or [])]
    fm = doc.final_metrics
    return create_trajectory_record(
        db, workspace_id=workspace_id, jsonl_text=final_jsonl, source_kind=source_kind,
        source_id=source_id, source_runtime=source_runtime, status=status_val,
        title=scrub_text_bounded(title or doc.trajectories[0].title or "Sandbox execution", redact_pii=True),
        step_count=len(all_steps), action_count=len(all_actions),
        failed_action_count=sum(1 for a in all_actions if a.errored),
        canonical_action_count=sum(1 for a in all_actions if a.canonical is not None),
        input_tokens=fm.total_input_tokens if fm else 0, output_tokens=fm.total_output_tokens if fm else 0,
        estimated_cost_usd=fm.total_cost_usd if fm else 0.0, interrupted_actions=interrupted, created_by=created_by,
    )


def consolidate_journal_to_record(
    db: Session,
    workspace_id: UUID,
    raw_journal: str,
    *,
    source_kind: str = "sandbox",
    source_id: Optional[str] = None,
    source_runtime: str = "automatos",
    title: str = "Sandbox execution",
    final_status: Optional[str] = None,
    created_by: Optional[str] = None,
) -> Optional[TrajectoryRecord]:
    """Repair torn lines, redact (secrets + PII), consolidate, validate & persist a journal."""
    repaired, dropped_torn = repair_torn_trailing_line(raw_journal)
    if not repaired:
        return None
    with_meta = _ensure_meta_header(repaired)
    # Defense-in-depth: scrub secrets + PII unconditionally BEFORE consolidation & storage
    scrubbed_events = "\n".join(redact_jsonl_lines(with_meta.splitlines(), redact_pii=True)) + "\n"
    doc, interrupted = consolidate_events(scrubbed_events)
    if not doc.trajectories:
        return None

    normalize_document_actions(doc, AutomatosActionNormalizer(), overwrite=False)
    status_val = final_status or ("crashed" if interrupted or dropped_torn else "completed")
    if interrupted:
        status_val = "crashed"
    for traj in doc.trajectories:
        if interrupted and traj.status == "running":
            traj.status = "running"

    doc.extensions.append({
        "session_id": doc.session_id,
        "trajectory_id": doc.trajectories[0].trajectory_id,
        "namespace": "app.automatos.redaction",
        "data": {"secrets_scrubbed": True, "pii_redacted": True, "torn_lines_dropped": dropped_torn},
    })
    dumped = dump_atif_jsonl(doc)
    final_jsonl = "\n".join(redact_jsonl_lines(dumped.splitlines(), redact_pii=True)) + "\n"
    errors = [f for f in validate_atif_jsonl(final_jsonl) if f.severity == "ERROR"]
    if errors:
        logger.warning("Consolidated journal failed ATIF v2.0 validation: %s", errors[0])
        return None

    return _persist_consolidated_doc(
        db, workspace_id, doc, final_jsonl, interrupted,
        source_kind=source_kind, source_id=source_id, source_runtime=source_runtime,
        status_val=status_val, title=title, created_by=created_by,
    )


def journal_enabled() -> bool:
    try:
        from config import config

        return bool(getattr(config, "ATIF_JOURNAL_ENABLED", True))
    except (ImportError, AttributeError):
        return True


async def harvest_driver_journal_safely(
    db: Session,
    *,
    driver: Any,
    workspace_id: UUID,
    session_id: str,
    remote_session_id: Optional[str],
    title: str = "Sandbox session",
) -> Optional[TrajectoryRecord]:
    """Optional fail-safe reaper hook: harvests `.atif-e.jsonl` without ever blocking teardown."""
    if not journal_enabled():
        return None
    read_fn = getattr(driver, "read_journal", None)
    if read_fn is None:
        return None
    target_id = remote_session_id or session_id
    try:
        raw_journal = await read_fn(target_id)
        if not raw_journal:
            return None
        return consolidate_journal_to_record(
            db,
            workspace_id=workspace_id,
            raw_journal=raw_journal,
            source_kind="sandbox",
            source_id=session_id,
            title=title,
        )
    except Exception as exc:  # noqa: BLE001 — fail-safe reaper boundary must never block container cleanup
        db.rollback()
        logger.warning("Fail-safe journal harvest skipped for sandbox %s: %s", session_id, exc)
        return None
