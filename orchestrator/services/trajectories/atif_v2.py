"""PRD-328 US-101: Python 3.11+ Pydantic v2 ATIF v2.0 wire-format codec, validator & consolidator."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Literal, Mapping, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

ATIF_SCHEMA_VERSION = "ATIF-v2.0"
SHA256_URN_RE = re.compile(r"^urn:sha256:[0-9a-f]{64}$")
VALID_OUTPUT_PART_TYPES = frozenset({"audio", "data", "document", "image", "reasoning", "text", "video"})
VALID_STEP_SOURCES = frozenset({"user", "agent", "system"})
VALID_APPROVAL_DECISIONS = frozenset({"approved", "denied", "timed_out", "auto_approved"})
VALID_APPROVAL_AUTHORITIES = frozenset({"user", "policy", "admin", "system"})


def utc_iso(dt: Optional[datetime] = None) -> str:
    val = dt or datetime.now(timezone.utc)
    if val.tzinfo is None:
        val = val.replace(tzinfo=timezone.utc)
    return val.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class _AtifModel(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


class ModelInfo(_AtifModel):
    name: str
    provider: Optional[str] = None


class AgentInfo(_AtifModel):
    name: str
    version: Optional[str] = None
    model: Optional[ModelInfo] = None


class MediaSource(_AtifModel):
    digest: str
    uri: Optional[str] = None
    media_type: Optional[str] = None
    size_bytes: Optional[int] = None
    filename: Optional[str] = None


class OutputContentPart(_AtifModel):
    type: str = "text"
    text: Optional[str] = None
    source: Optional[MediaSource] = None
    data: Optional[Any] = None


class StepContentPart(_AtifModel):
    type: str = "text"
    text: Optional[str] = None
    reasoning: Optional[Dict[str, Any]] = None
    action_id: Optional[str] = None


class ActionError(_AtifModel):
    code: Optional[str] = None
    message: str


class ApprovalInfo(_AtifModel):
    decision: str
    authority: str = "user"
    reason: Optional[str] = None


class CanonicalAction(_AtifModel):
    type: str
    shell_command: Optional[Dict[str, Any]] = None
    file_read: Optional[Dict[str, Any]] = None
    file_write: Optional[Dict[str, Any]] = None
    search: Optional[Dict[str, Any]] = None
    web_fetch: Optional[Dict[str, Any]] = None
    subagent: Optional[Dict[str, Any]] = None
    message_send: Optional[Dict[str, Any]] = None


class Action(_AtifModel):
    action_id: str
    event_ids: Optional[List[str]] = None
    type: str = "tool"
    name: str
    arguments: Optional[Dict[str, Any]] = None
    errored: bool = False
    error: Optional[ActionError] = None
    output: Optional[List[OutputContentPart]] = None
    canonical: Optional[CanonicalAction] = None
    approval: Optional[ApprovalInfo] = None
    start_time: Optional[str] = None
    end_time: Optional[str] = None


class Metrics(_AtifModel):
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cost_usd: Optional[float] = None
    cost_source: Optional[str] = None
    response_id: Optional[str] = None


class Step(_AtifModel):
    step_id: int
    event_ids: Optional[List[str]] = None
    source: str
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    content: List[StepContentPart] = Field(default_factory=list)
    actions: Optional[List[Action]] = None
    stop_reason: Optional[str] = None
    metrics: Optional[Metrics] = None


class FinalMetrics(_AtifModel):
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    cost_source: str = "reported"
    total_steps: int = 0
    total_llm_calls: int = 0
    total_duration_ms: Optional[float] = None


class Trajectory(_AtifModel):
    trajectory_id: str
    session_id: str
    parent_trajectory_id: Optional[str] = None
    parent_reason: Optional[str] = None
    parent_action_id: Optional[str] = None
    parent_step_id: Optional[int] = None
    ancestor_trajectory_ids: List[str] = Field(default_factory=list)
    child_trajectory_ids: List[str] = Field(default_factory=list)
    trajectory_depth: int = 0
    title: Optional[str] = None
    status: str = "completed"
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    agent: Optional[AgentInfo] = None
    environments: Optional[List[Dict[str, Any]]] = None
    step_count: int = 0
    first_step_id: Optional[int] = None
    final_metrics: Optional[FinalMetrics] = None
    tags: Optional[List[str]] = None
    extensions: Optional[Dict[str, Any]] = None
    steps: List[Step] = Field(default_factory=list)


class TrajectoryDocument(_AtifModel):
    schema_version: str = ATIF_SCHEMA_VERSION
    session_id: str
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    final_metrics: Optional[FinalMetrics] = None
    trajectories: List[Trajectory] = Field(default_factory=list)
    extensions: List[Dict[str, Any]] = Field(default_factory=list)


@dataclass(frozen=True)
class ValidationFinding:
    severity: Literal["ERROR", "WARNING"]
    code: str
    message: str
    line: Optional[int] = None


def _parse_iso(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def compute_final_metrics(steps: List[Step], start_time: Optional[str], end_time: Optional[str]) -> FinalMetrics:
    in_tok = sum((s.metrics.input_tokens or 0) for s in steps if s.metrics)
    out_tok = sum((s.metrics.output_tokens or 0) for s in steps if s.metrics)
    cost = round(sum((s.metrics.cost_usd or 0.0) for s in steps if s.metrics), 6)
    llm_calls = sum(1 for s in steps if s.source == "agent")
    dur_ms: Optional[float] = None
    t0, t1 = _parse_iso(start_time), _parse_iso(end_time)
    if t0 and t1:
        dur_ms = max(0.0, round((t1 - t0).total_seconds() * 1000.0, 2))
    return FinalMetrics(
        total_input_tokens=in_tok,
        total_output_tokens=out_tok,
        total_cost_usd=cost,
        cost_source="reported",
        total_steps=len(steps),
        total_llm_calls=llm_calls,
        total_duration_ms=dur_ms,
    )


def _dump_clean(model: BaseModel, exclude: Optional[set] = None) -> Dict[str, Any]:
    return model.model_dump(exclude_none=True, exclude=exclude or set())


def _refresh_lineage(doc: TrajectoryDocument) -> None:
    by_id = {t.trajectory_id: t for t in doc.trajectories}
    for traj in doc.trajectories:
        traj.child_trajectory_ids = [
            c.trajectory_id for c in doc.trajectories if c.parent_trajectory_id == traj.trajectory_id
        ]
        ancestors: List[str] = []
        cur = traj.parent_trajectory_id
        seen = {traj.trajectory_id}
        while cur and cur not in seen and cur in by_id:
            seen.add(cur)
            ancestors.append(cur)
            cur = by_id[cur].parent_trajectory_id
        ancestors.reverse()
        traj.ancestor_trajectory_ids = ancestors
        traj.trajectory_depth = len(ancestors)
        traj.step_count = len(traj.steps)
        traj.first_step_id = traj.steps[0].step_id if traj.steps else None
        if traj.final_metrics is None:
            traj.final_metrics = compute_final_metrics(traj.steps, traj.start_time, traj.end_time)


def dump_atif_jsonl(doc: TrajectoryDocument) -> str:
    """Serialize a ``TrajectoryDocument`` into official ATIF v2.0 JSONL records."""
    _refresh_lineage(doc)
    all_steps = [s for t in doc.trajectories for s in t.steps]
    all_starts = [t.start_time for t in doc.trajectories if t.start_time] + [s.start_time for s in all_steps if s.start_time]
    all_ends = [t.end_time for t in doc.trajectories if t.end_time] + [s.end_time for s in all_steps if s.end_time]
    sess_start = doc.start_time or (min(all_starts) if all_starts else utc_iso())
    sess_end = doc.end_time or (max(all_ends) if all_ends else sess_start)
    sess_metrics = doc.final_metrics or compute_final_metrics(all_steps, sess_start, sess_end)

    session_rec = {
        "type": "session",
        "session_id": doc.session_id,
        "session": {"start_time": sess_start, "end_time": sess_end, "final_metrics": _dump_clean(sess_metrics)},
    }
    meta_rec = {
        "type": "meta",
        "meta": {"schema_version": ATIF_SCHEMA_VERSION, "document_type": "trajectories", "manifest": {"sessions": [session_rec]}},
    }

    records: List[Dict[str, Any]] = [meta_rec, session_rec]
    for traj in doc.trajectories:
        traj_payload = _dump_clean(traj, exclude={"trajectory_id", "session_id", "steps"})
        if not traj.child_trajectory_ids:
            traj_payload.pop("child_trajectory_ids", None)
        records.append({"type": "trajectory", "session_id": traj.session_id, "trajectory_id": traj.trajectory_id, "trajectory": traj_payload})
        for step in traj.steps:
            records.append({"type": "step", "session_id": traj.session_id, "trajectory_id": traj.trajectory_id, "step": _dump_clean(step)})

    for ext in doc.extensions:
        ext_rec: Dict[str, Any] = {
            "type": "extension",
            "session_id": ext.get("session_id", doc.session_id),
            "extension": {"namespace": ext["namespace"], "data": ext["data"]},
        }
        if ext.get("trajectory_id"):
            ext_rec["trajectory_id"] = ext["trajectory_id"]
        records.append(ext_rec)

    return "\n".join(json.dumps(r, separators=(",", ":"), ensure_ascii=False) for r in records) + "\n"


def _ingest_loaded_record(
    rec: Mapping[str, Any],
    state: Dict[str, Any],
    trajs_by_id: Dict[str, Trajectory],
    traj_order: List[str],
    extensions: List[Dict[str, Any]],
) -> None:
    rtype = rec.get("type")
    if rtype == "session":
        state["session_id"] = rec.get("session_id", state["session_id"])
        sdata = rec.get("session") or {}
        state["start_time"], state["end_time"] = sdata.get("start_time"), sdata.get("end_time")
        if sdata.get("final_metrics"):
            state["final_metrics"] = FinalMetrics.model_validate(sdata["final_metrics"])
        return
    if rtype == "trajectory":
        tid, sid = rec["trajectory_id"], rec.get("session_id", state["session_id"])
        state["session_id"] = sid
        if tid not in trajs_by_id:
            traj_order.append(tid)
        trajs_by_id[tid] = Trajectory.model_validate({**(rec.get("trajectory") or {}), "trajectory_id": tid, "session_id": sid})
        return
    if rtype == "step":
        tid, sid = rec["trajectory_id"], rec.get("session_id", state["session_id"])
        if tid not in trajs_by_id:
            trajs_by_id[tid] = Trajectory(trajectory_id=tid, session_id=sid)
            traj_order.append(tid)
        trajs_by_id[tid].steps.append(Step.model_validate(rec["step"]))
        return
    if rtype == "extension":
        ext = rec.get("extension") or {}
        extensions.append({"session_id": rec.get("session_id", state["session_id"]), "trajectory_id": rec.get("trajectory_id"), "namespace": ext.get("namespace", ""), "data": ext.get("data", {})})


def load_atif_jsonl(raw_jsonl: str) -> TrajectoryDocument:
    """Parse an ATIF v2.0 trajectories JSONL document into a ``TrajectoryDocument``."""
    state: Dict[str, Any] = {"session_id": "session-unknown", "start_time": None, "end_time": None, "final_metrics": None}
    trajs_by_id: Dict[str, Trajectory] = {}
    traj_order: List[str] = []
    extensions: List[Dict[str, Any]] = []
    for line in raw_jsonl.splitlines():
        stripped = line.strip()
        if stripped:
            _ingest_loaded_record(json.loads(stripped), state, trajs_by_id, traj_order, extensions)
    return TrajectoryDocument(
        schema_version=ATIF_SCHEMA_VERSION,
        session_id=state["session_id"],
        start_time=state["start_time"],
        end_time=state["end_time"],
        final_metrics=state["final_metrics"],
        trajectories=[trajs_by_id[tid] for tid in traj_order],
        extensions=extensions,
    )


def _validate_meta_header(rec: Mapping[str, Any], findings: List[ValidationFinding]) -> Optional[str]:
    if rec.get("type") != "meta":
        findings.append(ValidationFinding("ERROR", "missing-meta-header", "First line must be a meta record.", 1))
        return None
    meta = rec.get("meta") or {}
    if meta.get("schema_version") != ATIF_SCHEMA_VERSION:
        findings.append(ValidationFinding("ERROR", "invalid-schema-version", f"Expected {ATIF_SCHEMA_VERSION}.", 1))
    doc_type = meta.get("document_type")
    if doc_type not in ("events", "trajectories"):
        findings.append(ValidationFinding("ERROR", "invalid-document-type", f"Unexpected document_type={doc_type!r}.", 1))
        return None
    return str(doc_type)


def _validate_event_line(rec: Mapping[str, Any], idx: int, findings: List[ValidationFinding]) -> None:
    if rec.get("type") != "event":
        findings.append(ValidationFinding("ERROR", "invalid-event-record", f"Unexpected record type {rec.get('type')!r}.", idx))
        return
    ev = rec.get("event") or {}
    if not ev.get("event_id") or not ev.get("timestamp"):
        findings.append(ValidationFinding("ERROR", "missing-event-fields", "Event requires event_id and timestamp.", idx))
    _validate_action_outputs_in_event(ev, idx, findings)


def _validate_step_line(
    rec: Mapping[str, Any],
    idx: int,
    seen_trajs: set,
    step_ids_by_traj: Dict[str, List[int]],
    findings: List[ValidationFinding],
) -> None:
    tid = rec.get("trajectory_id")
    step = rec.get("step") or {}
    if tid not in seen_trajs:
        findings.append(ValidationFinding("ERROR", "unknown-trajectory", f"Step references undeclared trajectory {tid!r}.", idx))
    if step.get("source") not in VALID_STEP_SOURCES:
        findings.append(ValidationFinding("ERROR", "invalid-step-source", f"Invalid step source {step.get('source')!r}.", idx))
    sid = step.get("step_id")
    if isinstance(sid, bool) or not isinstance(sid, int) or sid < 1:
        findings.append(ValidationFinding("ERROR", "invalid-step-id", f"step_id must be >= 1, got {sid!r}.", idx))
    elif tid:
        prev = step_ids_by_traj.setdefault(tid, [])
        if prev and sid <= prev[-1]:
            findings.append(ValidationFinding("ERROR", "non-monotonic-step-id", f"step_id {sid} <= {prev[-1]}.", idx))
        prev.append(sid)
    for act in step.get("actions") or []:
        _validate_action_dict(act, idx, findings)


def validate_atif_jsonl(raw_jsonl: str) -> List[ValidationFinding]:
    """Validate an ATIF v2.0 .atif.jsonl or .atif-e.jsonl string against v2.0 rules."""
    findings: List[ValidationFinding] = []
    lines = [ln for ln in raw_jsonl.splitlines() if ln.strip()]
    if not lines:
        return [ValidationFinding("ERROR", "empty-document", "ATIF document is empty.", 1)]

    doc_type: Optional[str] = None
    seen_trajs: set = set()
    step_ids_by_traj: Dict[str, List[int]] = {}

    for idx, line in enumerate(lines, 1):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            findings.append(ValidationFinding("ERROR", "invalid-json", f"Invalid JSON: {exc}", idx))
            continue
        if not isinstance(rec, dict) or "type" not in rec:
            findings.append(ValidationFinding("ERROR", "missing-record-type", "Record must be an object with type.", idx))
            continue
        if idx == 1:
            doc_type = _validate_meta_header(rec, findings)
            continue
        if doc_type == "events":
            _validate_event_line(rec, idx, findings)
        elif rec["type"] == "trajectory":
            tid = rec.get("trajectory_id")
            if not tid:
                findings.append(ValidationFinding("ERROR", "missing-trajectory-id", "Trajectory record missing trajectory_id.", idx))
            else:
                seen_trajs.add(tid)
        elif rec["type"] == "step":
            _validate_step_line(rec, idx, seen_trajs, step_ids_by_traj, findings)

    return findings


def _validate_action_outputs_in_event(ev: Mapping[str, Any], line: int, findings: List[ValidationFinding]) -> None:
    if isinstance(ev.get("action"), Mapping):
        _validate_output_parts(ev["action"].get("output") or [], line, findings)
    step = ev.get("step")
    if isinstance(step, Mapping):
        for act in step.get("actions") or []:
            _validate_action_dict(act, line, findings)


def _validate_action_dict(act: Any, line: int, findings: List[ValidationFinding]) -> None:
    if not isinstance(act, Mapping):
        findings.append(ValidationFinding("ERROR", "invalid-action", "Action must be an object.", line))
        return
    if not act.get("action_id") or not act.get("name"):
        findings.append(ValidationFinding("ERROR", "missing-action-fields", "Action requires action_id and name.", line))
    approval = act.get("approval")
    if isinstance(approval, Mapping):
        if approval.get("decision") not in VALID_APPROVAL_DECISIONS:
            findings.append(ValidationFinding("ERROR", "invalid-approval-decision", f"Invalid approval decision {approval.get('decision')!r}.", line))
        if approval.get("authority") and approval.get("authority") not in VALID_APPROVAL_AUTHORITIES:
            findings.append(ValidationFinding("ERROR", "invalid-approval-authority", f"Invalid approval authority {approval.get('authority')!r}.", line))
    _validate_output_parts(act.get("output") or [], line, findings)


def _validate_output_parts(parts: Iterable[Any], line: int, findings: List[ValidationFinding]) -> None:
    for part in parts:
        if not isinstance(part, Mapping):
            continue
        ptype = part.get("type", "text")
        if ptype not in VALID_OUTPUT_PART_TYPES:
            findings.append(ValidationFinding("ERROR", "invalid-output-part-type", f"Invalid output part type {ptype!r}.", line))
        src = part.get("source")
        if isinstance(src, Mapping):
            digest = str(src.get("digest") or "")
            if not SHA256_URN_RE.fullmatch(digest):
                findings.append(ValidationFinding("ERROR", "invalid-sha256-urn", f"MediaSource.digest must match urn:sha256:<64-hex>, got {digest!r}.", line))


def _apply_trajectory_event(traj: Trajectory, tp: Mapping[str, Any], ts: Optional[str]) -> None:
    for fname in ("title", "status", "parent_trajectory_id", "parent_reason", "parent_action_id", "parent_step_id", "tags", "environments", "extensions"):
        if fname in tp and tp[fname] is not None:
            setattr(traj, fname, tp[fname])
    if tp.get("agent"):
        traj.agent = AgentInfo.model_validate(tp["agent"])
    if tp.get("status") in ("completed", "failed", "cancelled") and ts:
        traj.end_time = ts


def _coerce_content_part(c: Mapping[str, Any]) -> Optional[StepContentPart]:
    if "type" in c:
        return StepContentPart.model_validate(c)
    if "action_id" in c:
        return StepContentPart(type="action", action_id=c["action_id"])
    if "reasoning" in c:
        return StepContentPart(type="reasoning", reasoning=c["reasoning"])
    if "text" in c:
        return StepContentPart(type="text", text=c["text"])
    return None


def _parse_step_content(raw_items: Iterable[Any]) -> List[StepContentPart]:
    parts: List[StepContentPart] = []
    for c in raw_items:
        part = _coerce_content_part(c) if isinstance(c, Mapping) else None
        if part is not None:
            parts.append(part)
    return parts


def _apply_step_event(
    traj: Trajectory,
    ev: Mapping[str, Any],
    ev_id: str,
    ts: Optional[str],
    actions_by_key: Dict[Tuple[str, str], Action],
) -> None:
    sp = dict(ev["step"])
    step_actions: Optional[List[Action]] = None
    if sp.get("actions"):
        step_actions = []
        for a_raw in sp["actions"]:
            act = Action.model_validate(a_raw)
            if ev_id:
                act.event_ids = list(dict.fromkeys([*(act.event_ids or []), ev_id]))
            if not act.start_time and ts:
                act.start_time = ts
            step_actions.append(act)
            actions_by_key[(traj.trajectory_id, act.action_id)] = act
    metrics = Metrics.model_validate(sp["metrics"]) if sp.get("metrics") else None
    if metrics and ev.get("response_id") and not metrics.response_id:
        metrics.response_id = ev["response_id"]
    traj.steps.append(
        Step(
            step_id=len(traj.steps) + 1,
            event_ids=[ev_id] if ev_id else None,
            source=sp.get("source", "agent"),
            start_time=ts,
            end_time=ts if not step_actions else None,
            content=_parse_step_content(sp.get("content") or []),
            actions=step_actions,
            stop_reason=sp.get("stop_reason"),
            metrics=metrics,
        )
    )
    if not traj.start_time and ts:
        traj.start_time = ts


def _apply_action_event(
    traj: Trajectory,
    ap: Mapping[str, Any],
    ev_id: str,
    ts: Optional[str],
    actions_by_key: Dict[Tuple[str, str], Action],
) -> None:
    aid = str(ap.get("action_id") or "")
    act = actions_by_key.get((traj.trajectory_id, aid))
    if act is None:
        return
    if ev_id:
        act.event_ids = list(dict.fromkeys([*(act.event_ids or []), ev_id]))
    if "errored" in ap:
        act.errored = bool(ap["errored"])
    if ap.get("error"):
        act.error = ActionError.model_validate(ap["error"])
    if ap.get("output"):
        act.output = [
            OutputContentPart.model_validate({**p, "type": p.get("type", "document" if "source" in p else "text")})
            for p in ap["output"]
            if isinstance(p, Mapping)
        ]
    if ap.get("canonical"):
        act.canonical = CanonicalAction.model_validate(ap["canonical"])
    if ap.get("approval"):
        act.approval = ApprovalInfo.model_validate(ap["approval"])
    act.end_time = ap.get("end_time") or ts
    for st in reversed(traj.steps):
        if st.actions and any(a.action_id == aid for a in st.actions):
            st.end_time = act.end_time
            break


def consolidate_events(raw_events_jsonl: str) -> Tuple[TrajectoryDocument, List[Dict[str, str]]]:
    """Fold an ATIF v2.0 .atif-e.jsonl stream into a consolidated TrajectoryDocument."""
    session_id = "session-unknown"
    trajs: Dict[str, Trajectory] = {}
    traj_order: List[str] = []
    actions_by_key: Dict[Tuple[str, str], Action] = {}
    extensions: List[Dict[str, Any]] = []

    for raw in raw_events_jsonl.splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        rec = json.loads(stripped)
        if rec.get("type") != "event":
            continue
        session_id = rec.get("session_id") or session_id
        tid = rec.get("trajectory_id") or "traj-main"
        ev = rec.get("event") or {}
        ev_id, ts = str(ev.get("event_id") or ""), ev.get("timestamp")
        if tid not in trajs:
            trajs[tid] = Trajectory(trajectory_id=tid, session_id=session_id, status="running", start_time=ts)
            traj_order.append(tid)
        traj = trajs[tid]
        if isinstance(ev.get("trajectory"), Mapping):
            _apply_trajectory_event(traj, ev["trajectory"], ts)
        if isinstance(ev.get("step"), Mapping):
            _apply_step_event(traj, ev, ev_id, ts, actions_by_key)
        if isinstance(ev.get("action"), Mapping):
            _apply_action_event(traj, ev["action"], ev_id, ts, actions_by_key)
        if isinstance(ev.get("extension"), Mapping):
            ep = ev["extension"]
            extensions.append({"session_id": session_id, "trajectory_id": tid, "namespace": ep.get("namespace", ""), "data": ep.get("data", {})})

    interrupted = [
        {"trajectory_id": tid, "action_id": act.action_id, "name": act.name}
        for tid in traj_order
        for st in trajs[tid].steps
        for act in (st.actions or [])
        if act.end_time is None
    ]
    return TrajectoryDocument(schema_version=ATIF_SCHEMA_VERSION, session_id=session_id, trajectories=[trajs[t] for t in traj_order], extensions=extensions), interrupted
