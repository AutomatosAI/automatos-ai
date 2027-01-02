"""PRD-328 Wave 3 (US-303): Handlers for ``platform_trajectory_*`` Auto actions."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from services.trajectories.analytics import compute_workspace_trajectory_analytics
from services.trajectories.harness_bridge import diagnose_trajectory_record
from services.trajectories.redaction import scrub_text_bounded
from services.trajectories.repository import (
    get_trajectory_record,
    list_trajectories,
    read_trajectory_jsonl,
    serialize_trajectory_summary,
)

_MAX_LIMIT = 50
_DEFAULT_LIMIT = 20
_MAX_STEPS = 100
_DEFAULT_STEPS = 25


def _parse_uuid(raw: Any) -> Optional[UUID]:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return UUID(raw.strip())
    except ValueError:
        return None


def _extract_step_preview(step: Dict[str, Any]) -> str:
    content = step.get("content")
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                return scrub_text_bounded(part["text"], redact_pii=True)[:200]
    return ""


def _summarize_step(step: Dict[str, Any]) -> Dict[str, Any]:
    actions = []
    for action in (step.get("actions") or [])[:12]:
        if not isinstance(action, dict):
            continue
        canonical = action.get("canonical")
        actions.append({
            "id": str(action.get("action_id") or "")[:64],
            "name": str(action.get("name") or "")[:80],
            "canonical_kind": str(canonical.get("type") or canonical.get("kind") or "other") if isinstance(canonical, dict) else "other",
            "errored": bool(action.get("errored")),
        })
    return {
        "step_id": step.get("step_id"),
        "source": str(step.get("source") or ""),
        "preview": _extract_step_preview(step),
        "actions": actions,
    }


def _summarize_steps(jsonl_text: Optional[str], max_steps: int) -> List[Dict[str, Any]]:
    if not jsonl_text:
        return []
    steps: List[Dict[str, Any]] = []
    for raw_line in jsonl_text.splitlines():
        if len(steps) >= max_steps:
            break
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("type") == "step" and isinstance(obj.get("step"), dict):
            steps.append(_summarize_step(obj["step"]))
    return steps


async def trajectories_list(
    db: Session,
    workspace_id: UUID,
    params: Dict[str, Any],
    **_kwargs: Any,
) -> Dict[str, Any]:
    raw_limit = params.get("limit", _DEFAULT_LIMIT)
    limit = max(1, min(int(raw_limit) if isinstance(raw_limit, int) and not isinstance(raw_limit, bool) else _DEFAULT_LIMIT, _MAX_LIMIT))
    rows = list_trajectories(
        db,
        workspace_id,
        source_kind=params.get("source_kind") or None,
        source_runtime=params.get("source_runtime") or None,
        status=params.get("status") or None,
        limit=limit,
        offset=0,
    )
    items = [serialize_trajectory_summary(r) for r in rows]
    return {"success": True, "count": len(items), "trajectories": items}


async def trajectory_inspect(
    db: Session,
    workspace_id: UUID,
    params: Dict[str, Any],
    **_kwargs: Any,
) -> Dict[str, Any]:
    traj_id = _parse_uuid(params.get("trajectory_id"))
    if traj_id is None:
        return {"success": False, "error": "Invalid or missing trajectory_id UUID."}
    row = get_trajectory_record(db, workspace_id, traj_id)
    if row is None:
        return {"success": False, "error": "Trajectory not found in this workspace."}
    raw_max = params.get("max_steps", _DEFAULT_STEPS)
    max_steps = max(1, min(int(raw_max) if isinstance(raw_max, int) and not isinstance(raw_max, bool) else _DEFAULT_STEPS, _MAX_STEPS))
    jsonl = read_trajectory_jsonl(row)
    return {
        "success": True,
        "trajectory": serialize_trajectory_summary(row),
        "steps": _summarize_steps(jsonl, max_steps),
    }


async def trajectory_diagnose(
    db: Session,
    workspace_id: UUID,
    params: Dict[str, Any],
    **_kwargs: Any,
) -> Dict[str, Any]:
    raw_id = params.get("trajectory_id")
    if raw_id:
        traj_id = _parse_uuid(raw_id)
        if traj_id is None:
            return {"success": False, "error": "Invalid trajectory_id UUID."}
        row = get_trajectory_record(db, workspace_id, traj_id)
        if row is None:
            return {"success": False, "error": "Trajectory not found in this workspace."}
        return {"success": True, "mode": "single", "diagnostics": diagnose_trajectory_record(row).to_dict()}

    raw_days = params.get("days")
    days = max(1, min(int(raw_days), 365)) if isinstance(raw_days, int) and not isinstance(raw_days, bool) and raw_days > 0 else None
    analytics = compute_workspace_trajectory_analytics(
        db,
        workspace_id,
        source_runtime=params.get("source_runtime") or None,
        days=days,
    )
    return {"success": True, "mode": "workspace_analytics", "analytics": analytics}
