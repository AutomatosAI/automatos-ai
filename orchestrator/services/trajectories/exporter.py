"""PRD-328 US-103: Deterministic ATIF v2.0 exporters for Missions, Workflows & PDLC Change Proofs."""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.approval_grants import ApprovalGrant, GrantStatus
from core.models.core import LLMUsage
from core.models.orchestration import OrchestrationRun, OrchestrationTask
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun
from services.trajectories.atif_v2 import (
    Action,
    ActionError,
    AgentInfo,
    ApprovalInfo,
    Metrics,
    Step,
    StepContentPart,
    Trajectory,
    TrajectoryDocument,
    compute_final_metrics,
    dump_atif_jsonl,
    utc_iso,
    validate_atif_jsonl,
)
from services.trajectories.normalizer import AutomatosActionNormalizer, normalize_document_actions
from services.trajectories.redaction import redact_json_value, redact_jsonl_lines, scrub_text_bounded
from services.trajectories.storage import BlobOffloadTracker

logger = logging.getLogger(__name__)

_EPOCH_ISO = "1970-01-01T00:00:00Z"


def _deterministic_iso(dt: Optional[datetime], fallback: str = _EPOCH_ISO) -> str:
    return utc_iso(dt) if dt is not None else fallback


@dataclass
class ExportedTrajectory:
    jsonl: str
    sha256: str
    source_kind: str
    source_id: str
    step_count: int
    action_count: int
    failed_action_count: int
    canonical_action_count: int
    blob_digests: List[str] = field(default_factory=list)
    truncated_outputs: int = 0
    pii_redacted: bool = True


def _map_grant_to_approval(grant: ApprovalGrant, *, redact_pii: bool = True) -> ApprovalInfo:
    raw_status = grant.status.value if hasattr(grant.status, "value") else str(grant.status)
    decision_map = {
        GrantStatus.GRANTED.value: "approved",
        GrantStatus.DENIED.value: "denied",
        GrantStatus.EXPIRED.value: "timed_out",
        GrantStatus.REVOKED.value: "denied",
    }
    decision = decision_map.get(raw_status, "denied")
    reason = getattr(grant, "reason", None) or getattr(grant, "answer_text", None)
    return ApprovalInfo(
        decision=decision,
        authority="user",
        reason=scrub_text_bounded(str(reason), redact_pii=redact_pii) if reason else None,
    )


def _map_run_status(state: Optional[str]) -> str:
    low = (state or "").strip().lower()
    if low in ("completed", "done", "succeeded", "finished"):
        return "completed"
    if low in ("failed", "error", "errored"):
        return "failed"
    if low in ("cancelled", "canceled", "stopped"):
        return "cancelled"
    return "running"


def _finalize_document(
    doc: TrajectoryDocument,
    *,
    source_kind: str,
    source_id: str,
    tracker: BlobOffloadTracker,
    redact_pii: bool,
) -> ExportedTrajectory:
    normalize_document_actions(doc, AutomatosActionNormalizer(), overwrite=False)

    doc.extensions.append({
        "session_id": doc.session_id,
        "trajectory_id": doc.trajectories[0].trajectory_id if doc.trajectories else None,
        "namespace": "app.automatos.redaction",
        "data": {
            "secrets_scrubbed": True,
            "pii_redacted": bool(redact_pii),
            "blobs_offloaded": len(tracker.offloaded_digests),
            "truncated_outputs": tracker.truncated_count,
        },
    })

    raw_jsonl = dump_atif_jsonl(doc)
    scrubbed_lines = redact_jsonl_lines(raw_jsonl.splitlines(), redact_pii=redact_pii)
    final_jsonl = "\n".join(scrubbed_lines) + "\n"

    findings = validate_atif_jsonl(final_jsonl)
    errors = [f for f in findings if f.severity == "ERROR"]
    if errors:
        raise ValueError(f"ATIF v2.0 validation failed with {len(errors)} error(s): {errors[0].code}: {errors[0].message}")

    all_steps = [s for t in doc.trajectories for s in t.steps]
    all_actions = [a for s in all_steps for a in (s.actions or [])]
    failed_actions = sum(1 for a in all_actions if a.errored)
    canonical_actions = sum(1 for a in all_actions if a.canonical is not None)
    sha256 = hashlib.sha256(final_jsonl.encode("utf-8")).hexdigest()

    return ExportedTrajectory(
        jsonl=final_jsonl,
        sha256=sha256,
        source_kind=source_kind,
        source_id=source_id,
        step_count=len(all_steps),
        action_count=len(all_actions),
        failed_action_count=failed_actions,
        canonical_action_count=canonical_actions,
        blob_digests=list(tracker.offloaded_digests),
        truncated_outputs=tracker.truncated_count,
        pii_redacted=bool(redact_pii),
    )


def _fetch_llm_usage_totals(db: Session, workspace_id: UUID, execution_id: str) -> Tuple[int, int, float]:
    rows = (
        db.query(LLMUsage)
        .filter(LLMUsage.workspace_id == workspace_id, LLMUsage.execution_id == execution_id)
        .all()
    )
    in_tok = sum(int(getattr(r, "input_tokens", 0) or 0) for r in rows)
    out_tok = sum(int(getattr(r, "output_tokens", 0) or 0) for r in rows)
    cost = round(sum(float(getattr(r, "total_cost", 0.0) or 0.0) for r in rows), 6)
    return in_tok, out_tok, cost


def _build_final_metrics_with_usage(
    steps: List[Step],
    start_ts: str,
    end_ts: str,
    in_tok: int,
    out_tok: int,
    total_cost: float,
):
    fm = compute_final_metrics(steps, start_ts, end_ts)
    if in_tok > fm.total_input_tokens:
        fm.total_input_tokens = in_tok
    if out_tok > fm.total_output_tokens:
        fm.total_output_tokens = out_tok
    if total_cost > fm.total_cost_usd:
        fm.total_cost_usd = total_cost
    return fm


def export_mission_trajectory(
    db: Session,
    workspace_id: UUID,
    mission_id: UUID,
    *,
    redact_pii: bool = True,
    offload_blobs: bool = True,
) -> Optional[ExportedTrajectory]:
    """Export one workspace-scoped Mission (``OrchestrationRun``) to redacted ATIF v2.0 JSONL."""
    run = (
        db.query(OrchestrationRun)
        .filter(OrchestrationRun.id == mission_id, OrchestrationRun.workspace_id == workspace_id)
        .first()
    )
    if run is None:
        return None

    tasks = (
        db.query(OrchestrationTask)
        .filter(OrchestrationTask.run_id == run.id)
        .order_by(OrchestrationTask.sequence_number.asc(), OrchestrationTask.id.asc())
        .all()
    )
    grants = (
        db.query(ApprovalGrant)
        .filter(ApprovalGrant.workspace_id == workspace_id, ApprovalGrant.subject_id == str(run.id))
        .order_by(ApprovalGrant.id.asc())
        .all()
    )
    grant_by_tool: Dict[str, ApprovalGrant] = {
        str(g.tool_name or ""): g for g in grants if getattr(g, "tool_name", None)
    }

    tracker = BlobOffloadTracker(workspace_id=workspace_id, redact_pii=redact_pii, offload_enabled=offload_blobs)
    session_id = f"amts-mission-{run.id}"
    main_traj_id = f"traj-mission-{run.id}"
    start_ts = _deterministic_iso(run.started_at or run.created_at)
    end_ts = _deterministic_iso(run.completed_at or run.updated_at or run.created_at, fallback=start_ts)

    steps: List[Step] = [
        Step(
            step_id=1,
            source="user",
            start_time=start_ts,
            end_time=start_ts,
            content=[StepContentPart(type="text", text=scrub_text_bounded(run.goal or "", redact_pii=redact_pii))],
        )
    ]
    subagent_trajs: List[Trajectory] = []

    in_tok, out_tok, total_cost = _fetch_llm_usage_totals(db, workspace_id, str(run.id))
    budget_spent = run.budget_spent if isinstance(run.budget_spent, Mapping) else {}
    if total_cost == 0.0 and isinstance(budget_spent.get("cost"), (int, float)):
        total_cost = round(float(budget_spent["cost"]), 6)

    for idx, task in enumerate(tasks, start=2):
        t_start = _deterministic_iso(task.started_at or run.started_at or run.created_at, fallback=start_ts)
        t_end = _deterministic_iso(task.completed_at or task.started_at or run.updated_at, fallback=t_start)
        action_id = f"act-task-{task.id}"
        tool_name = "invoke_subagent" if task.assigned_agent_id else (task.task_type or "workspace_exec")
        is_err = _map_run_status(task.state) == "failed" or bool(task.failure_reason_code)

        raw_output = task.output or ""
        out_parts, _ = tracker.process_text_output(raw_output, filename=f"task-{task.sequence_number}.log")
        action_args = redact_json_value(
            {
                "title": task.title or "",
                "role": task.agent_role or "worker",
                "attempt": task.attempt_number or 1,
                **(task.input_context if isinstance(task.input_context, Mapping) else {}),
            },
            redact_pii=redact_pii,
        )
        grant = grant_by_tool.get(tool_name)
        act = Action(
            action_id=action_id,
            type="subagent" if task.assigned_agent_id else "tool",
            name=tool_name,
            arguments=action_args if isinstance(action_args, dict) else {},
            errored=is_err,
            error=(
                ActionError(
                    code=str(task.failure_reason_code or "TASK_FAILED"),
                    message=scrub_text_bounded(str(task.failure_detail or "Task failed"), redact_pii=redact_pii),
                )
                if is_err
                else None
            ),
            output=out_parts,
            approval=_map_grant_to_approval(grant, redact_pii=redact_pii) if grant else None,
            start_time=t_start,
            end_time=t_end if task.completed_at or is_err else None,
        )
        step_metrics = Metrics(output_tokens=int(task.tokens_used), cost_source="reported") if task.tokens_used else None
        steps.append(
            Step(
                step_id=idx,
                source="agent",
                start_time=t_start,
                end_time=t_end,
                content=[
                    StepContentPart(type="text", text=scrub_text_bounded(task.title or "", redact_pii=redact_pii)),
                    StepContentPart(type="action", action_id=action_id),
                ],
                actions=[act],
                stop_reason="tools",
                metrics=step_metrics,
            )
        )

        if task.assigned_agent_id:
            sub_tid = f"traj-subagent-{task.id}"
            sub_out_parts, _ = tracker.process_text_output(raw_output, filename=f"subagent-{task.sequence_number}.log")
            subagent_trajs.append(
                Trajectory(
                    trajectory_id=sub_tid,
                    session_id=session_id,
                    parent_trajectory_id=main_traj_id,
                    parent_reason="subagent",
                    parent_action_id=action_id,
                    parent_step_id=idx,
                    title=scrub_text_bounded(task.title or "Subagent task", redact_pii=redact_pii),
                    status=_map_run_status(task.state),
                    start_time=t_start,
                    end_time=t_end,
                    agent=AgentInfo(name=f"automatos-agent-{task.assigned_agent_id}"),
                    steps=[
                        Step(
                            step_id=1,
                            source="agent",
                            start_time=t_start,
                            end_time=t_end,
                            content=[
                                StepContentPart(
                                    type="text",
                                    text=(sub_out_parts[0].text or "") if sub_out_parts else "",
                                )
                            ],
                            stop_reason="completed" if not is_err else "error",
                        )
                    ],
                )
            )

    main_fm = _build_final_metrics_with_usage(steps, start_ts, end_ts, in_tok, out_tok, total_cost)
    main_traj = Trajectory(
        trajectory_id=main_traj_id,
        session_id=session_id,
        title=scrub_text_bounded((run.goal or "Mission")[:200], redact_pii=redact_pii),
        status=_map_run_status(run.state),
        start_time=start_ts,
        end_time=end_ts,
        agent=AgentInfo(name="automatos-mission-coordinator"),
        final_metrics=main_fm,
        tags=["mission"],
        extensions={
            "app.automatos.otel": {
                "workspace_id": str(workspace_id),
                "source_kind": "mission",
                "source_id": str(run.id),
            }
        },
        steps=steps,
    )

    all_steps = steps + [s for st in subagent_trajs for s in st.steps]
    sess_fm = _build_final_metrics_with_usage(all_steps, start_ts, end_ts, in_tok, out_tok, total_cost)
    doc = TrajectoryDocument(
        session_id=session_id,
        start_time=start_ts,
        end_time=end_ts,
        final_metrics=sess_fm,
        trajectories=[main_traj, *subagent_trajs],
    )
    return _finalize_document(doc, source_kind="mission", source_id=str(run.id), tracker=tracker, redact_pii=redact_pii)


def _iter_workflow_record_steps(record: Any) -> List[Tuple[str, Mapping[str, Any]]]:
    if not isinstance(record, Mapping):
        return []
    raw_steps = record.get("steps")
    if isinstance(raw_steps, Mapping):
        return [(str(k), v if isinstance(v, Mapping) else {"value": v}) for k, v in raw_steps.items()]
    if isinstance(raw_steps, list):
        out: List[Tuple[str, Mapping[str, Any]]] = []
        for idx, item in enumerate(raw_steps, 1):
            if isinstance(item, Mapping):
                out.append((str(item.get("step_id") or item.get("id") or idx), item))
            else:
                out.append((str(idx), {"value": item}))
        return out
    return []


def _extract_step_payload(entry: Mapping[str, Any]) -> Any:
    if "gave" in entry and entry["gave"] is not None:
        return entry["gave"]
    if "answer" in entry and entry["answer"] is not None:
        return entry["answer"]
    return entry


def _build_workflow_doc(
    db: Session,
    workspace_id: UUID,
    run: WorkflowRun,
    *,
    source_kind: str,
    redact_pii: bool,
    offload_blobs: bool,
) -> Tuple[TrajectoryDocument, BlobOffloadTracker]:
    tracker = BlobOffloadTracker(workspace_id=workspace_id, redact_pii=redact_pii, offload_enabled=offload_blobs)
    session_id = f"amts-workflow-{run.id}"
    main_traj_id = f"traj-workflow-{run.id}"
    start_ts = _deterministic_iso(run.started_at)
    end_ts = _deterministic_iso(run.ended_at or run.started_at, fallback=start_ts)

    grants = (
        db.query(ApprovalGrant)
        .filter(ApprovalGrant.workspace_id == workspace_id, ApprovalGrant.subject_id == str(run.id))
        .order_by(ApprovalGrant.id.asc())
        .all()
    )
    grant_by_step: Dict[str, ApprovalGrant] = {}
    for g in grants:
        details = g.details if isinstance(g.details, Mapping) else {}
        sid = str(details.get("step_id") or g.tool_name or "")
        if sid:
            grant_by_step[sid] = g

    in_tok, out_tok, total_cost = _fetch_llm_usage_totals(db, workspace_id, f"workflow_run:{run.id}")

    steps: List[Step] = [
        Step(
            step_id=1,
            source="user",
            start_time=start_ts,
            end_time=start_ts,
            content=[
                StepContentPart(
                    type="text",
                    text=scrub_text_bounded(f"{run.title}: {run.about}", redact_pii=redact_pii),
                )
            ],
        )
    ]

    for step_key, entry in _iter_workflow_record_steps(run.record):
        step_num = len(steps) + 1
        aid = f"act-wf-{step_key}"
        state_str = str(entry.get("state") or entry.get("status") or "done").lower()
        errored = state_str in ("failed", "error", "errored", "denied", "timed_out")
        raw_out = json.dumps(_extract_step_payload(entry), default=str)
        out_parts, _ = tracker.process_text_output(raw_out, filename=f"step-{step_key}.json", media_type="application/json")
        tool_name = str(entry.get("check") or entry.get("tool") or entry.get("kind") or step_key)
        grant = grant_by_step.get(step_key) or grant_by_step.get(tool_name)

        act = Action(
            action_id=aid,
            type="tool",
            name=tool_name,
            arguments=redact_json_value({"step_id": step_key}, redact_pii=redact_pii),
            errored=errored,
            error=(
                ActionError(
                    code="WORKFLOW_STEP_FAILED",
                    message=scrub_text_bounded(str(entry.get("error") or entry.get("why") or "Step failed"), redact_pii=redact_pii),
                )
                if errored
                else None
            ),
            output=out_parts,
            approval=_map_grant_to_approval(grant, redact_pii=redact_pii) if grant else None,
            start_time=str(entry.get("started_at") or start_ts),
            end_time=str(entry.get("ended_at") or end_ts) if state_str != "running" else None,
        )
        steps.append(
            Step(
                step_id=step_num,
                source="agent",
                start_time=str(entry.get("started_at") or start_ts),
                end_time=str(entry.get("ended_at") or end_ts),
                content=[
                    StepContentPart(type="text", text=scrub_text_bounded(f"Workflow step {step_key}", redact_pii=redact_pii)),
                    StepContentPart(type="action", action_id=aid),
                ],
                actions=[act],
                stop_reason="tools",
            )
        )

    fm = _build_final_metrics_with_usage(steps, start_ts, end_ts, in_tok, out_tok, total_cost)
    main_traj = Trajectory(
        trajectory_id=main_traj_id,
        session_id=session_id,
        title=scrub_text_bounded((run.title or "Workflow run")[:200], redact_pii=redact_pii),
        status=_map_run_status(run.state),
        start_time=start_ts,
        end_time=end_ts,
        agent=AgentInfo(name="automatos-workflow-engine"),
        final_metrics=fm,
        tags=[source_kind],
        extensions={
            "app.automatos.otel": {
                "workspace_id": str(workspace_id),
                "source_kind": source_kind,
                "source_id": str(run.id),
            }
        },
        steps=steps,
    )
    doc = TrajectoryDocument(
        session_id=session_id,
        start_time=start_ts,
        end_time=end_ts,
        final_metrics=fm,
        trajectories=[main_traj],
    )
    return doc, tracker


def export_workflow_run_trajectory(
    db: Session,
    workspace_id: UUID,
    run_id: UUID,
    *,
    redact_pii: bool = True,
    offload_blobs: bool = True,
) -> Optional[ExportedTrajectory]:
    """Export one workspace-scoped ``WorkflowRun`` to redacted ATIF v2.0 JSONL."""
    run = (
        db.query(WorkflowRun)
        .filter(WorkflowRun.id == run_id, WorkflowRun.workspace_id == workspace_id)
        .first()
    )
    if run is None:
        return None
    doc, tracker = _build_workflow_doc(
        db, workspace_id, run, source_kind="workflow", redact_pii=redact_pii, offload_blobs=offload_blobs
    )
    return _finalize_document(doc, source_kind="workflow", source_id=str(run.id), tracker=tracker, redact_pii=redact_pii)


def _is_pdlc_workflow_run(db: Session, run: WorkflowRun) -> bool:
    def_id = getattr(run, "definition_id", None)
    if def_id is None:
        return True
    defn = db.query(WorkflowDefinition).filter(WorkflowDefinition.id == def_id).first()
    if defn is None:
        return True
    from services.pdlc.change_proof import PDLC_WORKFLOW_NAMES

    return str(getattr(defn, "name", "") or "") in PDLC_WORKFLOW_NAMES


def export_pdlc_change_trajectory(
    db: Session,
    workspace_id: UUID,
    run_id: UUID,
    *,
    redact_pii: bool = True,
    offload_blobs: bool = True,
) -> Optional[ExportedTrajectory]:
    """Export one workspace-scoped PDLC Change Proof (``WorkflowRun`` + scorecard extension)."""
    run = (
        db.query(WorkflowRun)
        .filter(WorkflowRun.id == run_id, WorkflowRun.workspace_id == workspace_id)
        .first()
    )
    if run is None or not _is_pdlc_workflow_run(db, run):
        return None
    doc, tracker = _build_workflow_doc(
        db, workspace_id, run, source_kind="pdlc_change", redact_pii=redact_pii, offload_blobs=offload_blobs
    )

    scorecard_data: Dict[str, Any] = {
        "run_id": str(run.id),
        "state": run.state,
        "outcome": run.outcome,
    }
    try:
        from services.pdlc.scorecard import build_verification_scorecard

        sc = build_verification_scorecard(db, run)
        if isinstance(sc, Mapping):
            scorecard_data.update(redact_json_value(dict(sc), redact_pii=redact_pii))
    except (ImportError, LookupError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("Optional PDLC scorecard enrichment skipped for %s: %s", run.id, exc)

    doc.extensions.append({
        "session_id": doc.session_id,
        "trajectory_id": doc.trajectories[0].trajectory_id,
        "namespace": "app.automatos.pdlc.scorecard",
        "data": scorecard_data,
    })
    return _finalize_document(doc, source_kind="pdlc_change", source_id=str(run.id), tracker=tracker, redact_pii=redact_pii)
