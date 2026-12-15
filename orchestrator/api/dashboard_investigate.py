"""PRD-308 §5.4 (Wave 4): on-demand tile investigation endpoint.

``POST /api/dashboards/{dashboard_id}/tiles/{feed_key}/investigate``:
* Gated by ``DASHBOARDS_ENABLED && DASHBOARD_TELEMETRY_ENABLED`` (404 when off).
* Enforces ``NO_KEY`` (403 on server keys) + ``missions:create`` (403 for viewers; allowed for
  owner/admin/editor) + dashboard ``audience`` (404 on foreign or manager-only dashboard).
* When opening a war room incident (``mode="war_room"``), additionally requires ``rooms:create``.
* Atomically creates or reuses an open ``BoardTask`` (via ``uq_board_tasks_open_alert_fingerprint``)
  or ``automatos.war-room/incident`` room carrying strict D7/D8 structured telemetry context.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from api.dashboard_datasources import telemetry_enabled
from api.dashboards_common import NO_KEY, caller_of
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from core.models.dashboards import DashboardFeedValue
from modules.policy.roles import workspace_has_permission
from services.dashboards.access import opened_dashboard
from services.dashboards.feeds.definition import ALERT_DEFAULT_TOKEN_BUDGET_CAP, KIND_DATASOURCE
from services.dashboards.shown import feeds_by_key, shown_documents
from services.dashboards.telemetry.alert_handoff import (
    build_alert_handoff_payload,
    open_or_reuse_alert_task,
    open_or_reuse_war_room_incident,
)
from services.dashboards.telemetry.threshold_alerts import (
    ThresholdRule,
    extract_observed_value,
)
from services.module_host.module_pages import NOT_FOUND, PageProblem

router = APIRouter(
    prefix="/api/dashboards",
    tags=["dashboards"],
    dependencies=[
        Depends(telemetry_enabled),
        NO_KEY,
        Depends(require_workspace_permission("missions:create")),
    ],
)


class InvestigateRequest(BaseModel):
    mode: Literal["auto", "task", "war_room"] = "auto"


def _rule_for_investigation(dashboard, feed) -> ThresholdRule:
    existing = ThresholdRule.from_feed(dashboard.workspace_id, dashboard.id, feed)
    if existing is not None:
        return existing
    return ThresholdRule(
        workspace_id=dashboard.workspace_id,
        dashboard_id=dashboard.id,
        feed_key=feed.key,
        op="gt",
        value=0.0,
        for_seconds=0,
        severity="warn",
        on_fire="create_task",
        token_budget_cap=ALERT_DEFAULT_TOKEN_BUDGET_CAP,
        summary=f"On-demand investigation of dashboard feed '{feed.key}'",
        query=str(feed.source.get("query") or ""),
    )


def _handoff_response(res) -> Dict[str, Any]:
    return {
        "kind": res.kind,
        "reused": res.reused,
        "fingerprint": res.fingerprint,
        "task_id": res.task_id,
        "room_id": res.room_id,
        "url": res.url,
    }


def _resolve_tile_and_handoff(db: Session, dashboard, feed_key: str):
    docs = shown_documents(db, [dashboard.id])
    feeds = feeds_by_key(docs.get((dashboard.workspace_id, str(dashboard.id))))
    feed = feeds.get(feed_key)
    if feed is None or isinstance(feed, str) or feed.kind != KIND_DATASOURCE:
        raise HTTPException(status_code=NOT_FOUND, detail="Telemetry feed not found on dashboard.")
    feed_row = (
        db.query(DashboardFeedValue)
        .filter(
            DashboardFeedValue.workspace_id == dashboard.workspace_id,
            DashboardFeedValue.dashboard_id == dashboard.id,
            DashboardFeedValue.feed_key == feed_key,
        )
        .first()
    )
    rule = _rule_for_investigation(dashboard, feed)
    now = datetime.now(timezone.utc)
    observed = extract_observed_value(feed_row.data, op=rule.op) if feed_row is not None else None
    window_start = (
        feed_row.alert_active_fired_at
        if feed_row and feed_row.alert_active_fired_at
        else now - timedelta(minutes=15)
    )
    handoff = build_alert_handoff_payload(rule, observed=observed, window_start=window_start, window_end=now)
    return feed_row, rule, handoff


@router.post("/{dashboard_id}/tiles/{feed_key}/investigate")
def investigate_dashboard_tile(
    dashboard_id: str,
    feed_key: str,
    body: Optional[InvestigateRequest] = None,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
) -> Dict[str, Any]:
    """Start or reuse an agent investigation for a live telemetry tile on a dashboard."""
    req = body or InvestigateRequest()
    caller = caller_of(db, ctx)
    try:
        dashboard = opened_dashboard(db, caller, dashboard_id)
    except PageProblem as problem:
        raise HTTPException(status_code=problem.status, detail=problem.message) from None

    feed_row, rule, handoff = _resolve_tile_and_handoff(db, dashboard, feed_key)
    want_room = req.mode == "war_room" or (req.mode == "auto" and rule.on_fire == "open_war_room")
    if want_room:
        can_open_room = workspace_has_permission(caller.role or "", "rooms:create")
        if not can_open_room:
            if req.mode == "war_room":
                raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Missing permission: rooms:create")
        else:
            from services.rooms.audit import RoomNotSaved
            from services.rooms.eligibility import JoinRefused
            from services.rooms.kinds import KindRefused

            try:
                wr = open_or_reuse_war_room_incident(
                    db,
                    workspace_id=dashboard.workspace_id,
                    dashboard=dashboard,
                    feed_row=feed_row,
                    rule=rule,
                    handoff=handoff,
                    creator_override=caller.user_id,
                )
            except (KindRefused, JoinRefused, RoomNotSaved):
                wr = None
            if wr is not None and wr.kind == "war_room":
                return _handoff_response(wr)
            if req.mode == "war_room":
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="War room investigation is unavailable for this tile.",
                )

    res = open_or_reuse_alert_task(
        db, workspace_id=dashboard.workspace_id, feed_row=feed_row, rule=rule, handoff=handoff
    )
    db.commit()
    return _handoff_response(res)
