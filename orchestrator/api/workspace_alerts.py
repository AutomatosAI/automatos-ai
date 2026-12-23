"""PRD-308 §5.4 (Wave 3): workspace-scoped alert history endpoint.

``GET /api/workspaces/current/alerts``:
* Requires ``workspace:manage`` + ``NO_KEY`` (refuses server keys).
* Answers a page (``limit``, 50 unless asked, at most 200, from ``offset``, 0 unless asked) with the counts of the
  whole beside it, ``total`` and ``firing`` (PRD-300 dashboards review, FE-18), so the alerts page can load past a
  page and say how many fire.
* Strictly filters ``WHERE workspace_id = :workspace_id`` so platform rows
  (``workspace_id IS NULL``) remain super-admin only on ``GET /api/alerts`` and
  foreign workspace alerts are never exposed.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import text
from sqlalchemy.orm import Session

from api.dashboards_common import MANAGE, NO_KEY
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db

router = APIRouter(
    prefix="/api/workspaces",
    tags=["alerts"],
    dependencies=[NO_KEY, Depends(require_workspace_permission(MANAGE))],
)

ALLOWED_STATUSES = frozenset({"firing", "resolved"})
ALLOWED_SEVERITIES = frozenset({"warn", "warning", "critical", "info", "unknown"})
# The furthest a page may start: far past any workspace's alert history, and a bound on the database's skip.
MAX_OFFSET = 100_000


def _serialize_alert(r: Any) -> Dict[str, Any]:
    return {
        "id": r.id,
        "fingerprint": r.fingerprint,
        "alertname": r.alertname,
        "severity": r.severity,
        "status": r.status,
        "service": r.service,
        "instance": r.instance,
        "labels": r.labels if isinstance(r.labels, dict) else {},
        "annotations": r.annotations if isinstance(r.annotations, dict) else {},
        "starts_at": r.starts_at.isoformat() if r.starts_at else None,
        "ends_at": r.ends_at.isoformat() if r.ends_at else None,
        "generator_url": r.generator_url,
        "created_at": r.created_at.isoformat() if r.created_at else None,
        "updated_at": r.updated_at.isoformat() if r.updated_at else None,
        "resolved_at": r.resolved_at.isoformat() if r.resolved_at else None,
    }


_PAGE_SQL = text(
    """
    SELECT id, fingerprint, alertname, severity, status, service, instance,
           labels, annotations, starts_at, ends_at, generator_url,
           created_at, updated_at, resolved_at
    FROM infrastructure_alerts
    WHERE workspace_id = CAST(:workspace_id AS uuid)
      AND (CAST(:status AS varchar) IS NULL OR status = CAST(:status AS varchar))
      AND (:match_warn_group = FALSE OR severity IN ('warn', 'warning'))
      AND (CAST(:exact_severity AS varchar) IS NULL OR severity = CAST(:exact_severity AS varchar))
    ORDER BY created_at DESC, id DESC
    LIMIT :limit OFFSET :offset
    """
)
# The page's whole: how many match the filters, and how many of the severity asked for fire, whatever the status.
_COUNT_SQL = text(
    """
    SELECT COUNT(*) FILTER (WHERE CAST(:status AS varchar) IS NULL OR status = CAST(:status AS varchar)) AS total,
           COUNT(*) FILTER (WHERE status = 'firing') AS firing
    FROM infrastructure_alerts
    WHERE workspace_id = CAST(:workspace_id AS uuid)
      AND (:match_warn_group = FALSE OR severity IN ('warn', 'warning'))
      AND (CAST(:exact_severity AS varchar) IS NULL OR severity = CAST(:exact_severity AS varchar))
    """
)


def _checked_filters(status_filter: Optional[str], severity: Optional[str]) -> None:
    """Refuse a status or severity the table never holds (422)."""
    if status_filter is not None and status_filter not in ALLOWED_STATUSES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid status filter {status_filter!r}; use firing or resolved.",
        )
    if severity is not None and severity not in ALLOWED_SEVERITIES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid severity filter {severity!r}.",
        )


def _bound(workspace_id: Any, status_filter: Optional[str], severity: Optional[str]) -> Dict[str, Any]:
    """The filters' bound parameters: the workspace, the status, and the severity (``warn`` and ``warning`` as one)."""
    warn_group = severity in ("warn", "warning")
    return {
        "workspace_id": str(workspace_id),
        "status": status_filter,
        "match_warn_group": warn_group,
        "exact_severity": severity if severity and not warn_group else None,
    }


@router.get("/current/alerts")
def list_workspace_alerts(
    status_filter: Optional[str] = Query(None, alias="status"),
    severity: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0, le=MAX_OFFSET),
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
) -> Dict[str, Any]:
    """List threshold and infrastructure alerts scoped strictly to the caller's current workspace, newest first, a
    page at a time (``limit`` from ``offset``). ``count`` is the page's length; ``total`` how many match the filters
    in all, and ``firing`` how many of the severity asked for fire now, whatever the status asked for, so a page
    never stands for the whole (PRD-300 dashboards review, FE-18)."""
    _checked_filters(status_filter, severity)
    bound = _bound(ctx.workspace_id, status_filter, severity)
    rows = db.execute(_PAGE_SQL, {**bound, "limit": int(limit), "offset": int(offset)}).fetchall()
    counted = db.execute(_COUNT_SQL, bound).fetchone()
    alerts: List[Dict[str, Any]] = [_serialize_alert(r) for r in rows]
    return {"alerts": alerts, "count": len(alerts), "total": int(counted.total or 0), "firing": int(counted.firing or 0)}
