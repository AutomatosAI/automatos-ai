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
from core.workspaces.legal_holds import AuditWindow
from services.audit_sealing import drop_expired_seals
from services.audit_vouching import Vouching
from services.legal_holds import in_force, no_new_holds

logger = logging.getLogger(__name__)

# EU-AI-Act Art.12: >= 6 months. The hard legal floor a config can never dip
# under — enforced at read, not just documented.
AUDIT_RETENTION_FLOOR_DAYS = 180
# A workspace may keep its log for longer than the install does, with a reason, and never for good (GDPR Art. 5(1)(e)).
LONGEST_WINDOW_DAYS = 3650
WINDOW_CHANGED = "audit:window_changed"

# Delete in bounded batches so a large backlog never locks the table.
_DEFAULT_BATCH = 5000

# Older than both windows, the install's and the workspace's own, and not of a workspace under a legal hold.
_EXPIRED = text("""
    SELECT a.* FROM audit_logs a LEFT JOIN audit_windows w ON w.workspace_id = a.workspace_id
    WHERE a.created_at < :cutoff AND (w.days IS NULL OR a.created_at < :now - make_interval(days => w.days))
      AND NOT EXISTS (SELECT 1 FROM legal_holds h WHERE h.workspace_id = a.workspace_id AND h.covers = 'workspace'
                      AND h.lifted_at IS NULL)
      AND a.id > :after ORDER BY a.id LIMIT :size
""")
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


class Windows:
    """How long each workspace keeps its rows: as long as the install does, or longer when it says so."""

    def __init__(self, db: Any, now: datetime) -> None:
        self.now, self.days = now, effective_retention_days()
        self._longer = {str(each.workspace_id): each.days for each in db.query(AuditWindow)}

    def of(self, workspace_id: Optional[Any]) -> int:
        return max(self.days, self._longer.get(str(workspace_id), 0))

    def cutoff(self, workspace_id: Optional[Any]) -> datetime:
        return compute_cutoff(self.now, self.of(workspace_id))


def set_window(db: Any, workspace_id: Any, days: Optional[int], *, reason: str, set_by: Optional[int]) -> None:
    """Keep the workspace's log for longer than the install does, or no longer than that. Commits, with an audit row."""
    from core.workspaces.audit import AuditService

    window = db.query(AuditWindow).filter_by(workspace_id=workspace_id).with_for_update().first()
    before = window.days if window else None
    if days is None:
        if window:
            db.delete(window)
    else:
        window = window or AuditWindow(workspace_id=workspace_id)
        window.days, window.reason, window.set_by, window.set_at = days, reason, set_by, datetime.now(timezone.utc)
        db.add(window)
    AuditService(db).add(workspace_id, None, WINDOW_CHANGED, resource_type="audit_log", details={"from": before, "to": days})
    db.commit()


def _expired(db: Any, windows: Windows, size: int) -> Iterator[List[int]]:
    """The expired rows, up to ``size`` at a time, and in one transaction with their deletion. Not one that a legal hold
    keeps, nor one that is no longer what its seal lists: its date may be what was changed, and a receipt would then
    hide that. It stays, and the check reports it (PRD-313 §4.6)."""
    after, vouching, known = 0, Vouching(db), {}
    while True:
        no_new_holds(db)
        found = db.execute(_EXPIRED, {"cutoff": windows.cutoff(None), "now": windows.now, "size": size,
                                      "after": after}).mappings().all()
        if not found:
            return
        after, force = found[-1]["id"], in_force(db, known=known)
        as_written = vouching.rows([row for row in found if not force.covers(row)])
        if changed := [row_id for row_id, good in as_written.items() if not good]:
            logger.error("[audit_retention] %d expired row(s) are not what their seal lists, so they stay; check the "
                         "audit log. The first: %s", len(changed), changed[:10])
        yield [row_id for row_id, good in as_written.items() if good]


def _delete(db: Any, ids: List[int], windows: Windows) -> Dict[Any, List[int]]:
    """Delete them and commit, with a receipt for each workspace that says which: a check of the log can then tell a
    row that expired from one that somebody removed (PRD-313 §4.8)."""
    removed: Dict[Any, List[int]] = {}
    with maintenance(db, RETENTION):
        for row_id, workspace_id in db.execute(_DELETE, {"ids": ids}):
            removed.setdefault(workspace_id, []).append(row_id)
    for workspace_id, ids in removed.items():
        give_receipt(db, ROWS_EXPIRED, workspace_id, cutoff=windows.cutoff(workspace_id).isoformat(), rows=len(ids),
                     ids=as_ranges(ids))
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
    """Delete ``audit_logs`` rows older than the retention cutoff, in bounded batches. A workspace's own longer window
    and its legal holds keep rows for longer (PRD-313 US-303).

    Writes ONE ``audit:retention_sweep`` summary row per affected workspace
    (system actor; rows with ``workspace_id IS NULL`` such as post-erasure
    governance receipts record a NULL-workspace summary row). Returns counts.
    """
    from core.workspaces.audit import AuditService

    windows = Windows(db, now or datetime.now(timezone.utc))
    cutoff = windows.cutoff(None)

    counts: Counter = Counter()
    for expired in _expired(db, windows, batch_size):
        counts.update({workspace_id: len(ids) for workspace_id, ids in _delete(db, expired, windows).items()})
    total_deleted = counts.total()
    drop_expired_seals(db, cutoff, windows.cutoff)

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
                    "cutoff": windows.cutoff(workspace_id).isoformat(),
                    "rows_deleted": int(cnt),
                    "retention_days": windows.of(workspace_id),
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
        "retention_days": windows.days,
        "total_deleted": total_deleted,
        "workspaces_affected": len(counts),
    }
