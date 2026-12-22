"""PRD-196 S5 (P2-15, governance J.9 / appendix §2.3) — audit-log retention.

``audit_logs`` grows unboundedly — nothing ever deleted a row — while EU-AI-Act
Art.12 mandates a >= 6-month floor and GDPR data-minimisation forbids forever.
This is the retention policy: a config-driven window with a HARD 180-day legal
floor enforced at read (a configured value below it is clamped up, never honoured),
a bounded batched delete, a receipt of which rows went, and one summary audit row
per affected workspace so the deletion is itself Art.12-traceable.

Hard-delete only — no soft-delete column, no archive table (the requirement is
deletion; CLAUDE.md §4). The S7 export path already produces a bundle if an
export-before-delete is ever wanted.
"""
from __future__ import annotations

import logging
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, Iterator, List, Optional

from sqlalchemy import text

from core.workspaces.audit_maintenance import RETENTION, maintenance
from core.workspaces.audit_receipts import ROWS_EXPIRED, give_receipt
from services.audit_sealing import drop_expired_seals
from services.audit_vouching import Vouching

logger = logging.getLogger(__name__)

# EU-AI-Act Art.12: >= 6 months. The hard legal floor a config can never dip
# under — enforced at read, not just documented.
AUDIT_RETENTION_FLOOR_DAYS = 180

# Delete in bounded batches so a large backlog never locks the table.
_DEFAULT_BATCH = 5000

_EXPIRED = text("SELECT * FROM audit_logs WHERE created_at < :cutoff AND id > :after ORDER BY id LIMIT :size")
_DELETE = text("DELETE FROM audit_logs WHERE id = ANY(CAST(:ids AS integer[])) RETURNING id, workspace_id")


def effective_retention_days(configured: Optional[int] = None) -> int:
    """The retention window in days, floor-enforced.

    A configured value below the 180-day Art.12 floor is CLAMPED UP to 180 — the
    floor binds no matter what the config says. Reads ``config.AUDIT_RETENTION_DAYS``
    when no explicit value is given; fail-safe to the 365 default on a bad read.
    """
    if configured is None:
        try:
            from config import config

            configured = int(config.AUDIT_RETENTION_DAYS)
        except Exception:
            logger.warning("[audit_retention] config read failed — 365-day default", exc_info=True)
            configured = 365
    return max(int(configured), AUDIT_RETENTION_FLOOR_DAYS)


def compute_cutoff(now: datetime, retention_days: int) -> datetime:
    """Rows with ``created_at < cutoff`` are eligible for deletion (pure).

    The floor is re-applied here too, so no caller can compute a cutoff younger
    than the Art.12 minimum even by passing a small ``retention_days``.
    """
    days = max(int(retention_days), AUDIT_RETENTION_FLOOR_DAYS)
    return now - timedelta(days=days)


def _expired(db: Any, cutoff: datetime, size: int) -> Iterator[List[int]]:
    """The expired rows, up to ``size`` at a time. Not one that is no longer what its seal lists: its date may be
    what was changed, and a receipt would then hide that. It stays, and the check reports it (PRD-313 §4.6)."""
    after, vouching = 0, Vouching(db)
    while found := db.execute(_EXPIRED, {"cutoff": cutoff, "size": size, "after": after}).mappings().all():
        after = found[-1]["id"]
        as_written = vouching.rows(found)
        if changed := [row_id for row_id, good in as_written.items() if not good]:
            logger.error("[audit_retention] %d expired row(s) are not what their seal lists, so they stay; check the "
                         "audit log. The first: %s", len(changed), changed[:10])
        yield [row_id for row_id, good in as_written.items() if good]


def _delete(db: Any, ids: List[int], cutoff: datetime) -> Dict[Any, List[int]]:
    """Delete them and commit, with a receipt for each workspace that says which: a check of the log can then tell a
    row that expired from one that somebody removed (PRD-313 §4.8)."""
    removed: Dict[Any, List[int]] = {}
    with maintenance(db, RETENTION):
        for row_id, workspace_id in db.execute(_DELETE, {"ids": ids}):
            removed.setdefault(workspace_id, []).append(row_id)
    for workspace_id, ids in removed.items():
        give_receipt(db, ROWS_EXPIRED, workspace_id, cutoff=cutoff.isoformat(), rows=len(ids), ids=as_ranges(ids))
    db.commit()
    return removed


def as_ranges(ids: Iterable[int]) -> List[List[int]]:
    """``[1, 2, 3, 7]`` as ``[[1, 3], [7, 7]]``."""
    ranges: List[List[int]] = []
    for each in sorted(ids):
        if ranges and each == ranges[-1][1] + 1:
            ranges[-1][1] = each
        else:
            ranges.append([each, each])
    return ranges


def sweep_expired_audit_logs(
    db: Any,
    *,
    now: Optional[datetime] = None,
    batch_size: int = _DEFAULT_BATCH,
) -> Dict[str, Any]:
    """Delete ``audit_logs`` rows older than the retention cutoff, in bounded batches.

    Writes ONE ``audit:retention_sweep`` summary row per affected workspace
    (system actor; rows with ``workspace_id IS NULL`` such as post-erasure
    governance receipts record a NULL-workspace summary row). Returns counts.
    """
    from core.workspaces.audit import AuditService

    now = now or datetime.now(timezone.utc)
    retention_days = effective_retention_days()
    cutoff = compute_cutoff(now, retention_days)

    counts: Counter = Counter()
    for expired in _expired(db, cutoff, batch_size):
        counts.update({workspace_id: len(ids) for workspace_id, ids in _delete(db, expired, cutoff).items()})
    total_deleted = counts.total()
    drop_expired_seals(db, cutoff)

    audit = AuditService(db)
    for workspace_id, cnt in counts.items():
        if not cnt:
            continue
        try:
            audit.log(
                workspace_id=str(workspace_id) if workspace_id is not None else None,
                user_id=None,
                actor_type="system",
                action="audit:retention_sweep",
                resource_type="audit_logs",
                details={
                    "cutoff": cutoff.isoformat(),
                    "rows_deleted": int(cnt),
                    "retention_days": retention_days,
                },
            )
        except Exception:
            logger.warning(
                "[audit_retention] summary row failed for ws=%s", workspace_id, exc_info=True
            )

    logger.info(
        "[audit_retention] swept %d row(s) older than %s across %d workspace(s)",
        total_deleted, cutoff.isoformat(), len(counts),
    )
    return {
        "cutoff": cutoff.isoformat(),
        "retention_days": retention_days,
        "total_deleted": total_deleted,
        "workspaces_affected": len(counts),
    }
