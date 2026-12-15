"""PRD-308 §5.4 (Wave 3): workspace-scoped alert history endpoint.

``GET /api/workspaces/current/alerts``:
* Requires ``workspace:manage`` + ``NO_KEY`` (refuses server keys).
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


@router.get("/current/alerts")
def list_workspace_alerts(
    status_filter: Optional[str] = Query(None, alias="status"),
    severity: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
) -> Dict[str, Any]:
    """List threshold and infrastructure alerts scoped strictly to the caller's current workspace."""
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
    severity_norm = severity if severity in ALLOWED_SEVERITIES else None
    severity_values = ("warn", "warning") if severity_norm in ("warn", "warning") else ((severity_norm,) if severity_norm else None)
    rows = db.execute(
        text(
            """
            SELECT id, fingerprint, alertname, severity, status, service, instance,
                   labels, annotations, starts_at, ends_at, generator_url,
                   created_at, updated_at, resolved_at
            FROM infrastructure_alerts
            WHERE workspace_id = CAST(:workspace_id AS uuid)
              AND (CAST(:status AS varchar) IS NULL OR status = CAST(:status AS varchar))
              AND (:match_warn_group = FALSE OR severity IN ('warn', 'warning'))
              AND (CAST(:exact_severity AS varchar) IS NULL OR severity = CAST(:exact_severity AS varchar))
            ORDER BY created_at DESC
            LIMIT :limit
            """
        ),
        {
            "workspace_id": str(ctx.workspace_id),
            "status": status_filter if status_filter in ALLOWED_STATUSES else None,
            "match_warn_group": bool(severity_values == ("warn", "warning")),
            "exact_severity": severity_norm if severity_norm and severity_norm not in ("warn", "warning") else None,
            "limit": int(limit),
        },
    ).fetchall()
    alerts: List[Dict[str, Any]] = [_serialize_alert(r) for r in rows]
    return {"alerts": alerts, "count": len(alerts)}
