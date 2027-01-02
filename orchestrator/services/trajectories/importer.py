"""PRD-328 US-204: Multi-CLI & OTel transcript importer (5 external formats + ATIF v2.0).

Auto-detects and converts ``claude-code``, ``antigravity-cli``, ``codex``,
``cursor-cli``, ``otel``, and native ``atif`` / ``atif-e`` into redacted,
schema-validated ATIF v2.0 trajectories persisted via ``repository.py``.
"""
from __future__ import annotations

import gzip
import json
import zlib
from typing import Any, Dict, List, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.trajectories import TrajectoryRecord
from services.trajectories.atif_v2 import (
    Action,
    ActionError,
    AgentInfo,
    CanonicalAction,
    OutputContentPart,
    SHA256_URN_RE,
    Step,
    StepContentPart,
    Trajectory,
    TrajectoryDocument,
    consolidate_events,
    dump_atif_jsonl,
    load_atif_jsonl,
    utc_iso,
    validate_atif_jsonl,
)
from services.trajectories.journal import repair_torn_trailing_line
from services.trajectories.normalizer import AutomatosActionNormalizer, normalize_document_actions
from services.trajectories.redaction import redact_jsonl_lines, scrub_text_bounded
from services.trajectories.repository import create_trajectory_record
from services.trajectories.storage import blob_exists_in_workspace

MAX_IMPORT_DECOMPRESSED_BYTES = 10 * 1024 * 1024
SUPPORTED_IMPORT_FORMATS = frozenset({
    "claude-code",
    "antigravity-cli",
    "codex",
    "cursor-cli",
    "otel",
    "atif",
    "atif-e",
})


class PayloadTooLargeError(ValueError):
    """Raised when raw or decompressed import payload exceeds 10 MiB."""


class InvalidTrajectoryError(ValueError):
    """Raised when an imported transcript fails format detection or ATIF v2.0 validation."""


def decode_bounded_payload(raw_bytes: bytes, *, content_encoding: str = "") -> str:
    """Decompress (if gzip) with strict 10 MiB decompressed cap to defeat zip/gzip bombs."""
    enc = (content_encoding or "").strip().lower()
    if enc == "gzip" or (len(raw_bytes) >= 2 and raw_bytes[:2] == b"\x1f\x8b"):
        decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
        try:
            out = decomp.decompress(raw_bytes, MAX_IMPORT_DECOMPRESSED_BYTES + 1)
            out += decomp.flush()
        except (zlib.error, gzip.BadGzipFile, OSError) as exc:
            raise InvalidTrajectoryError(f"Invalid gzip payload: {exc}") from exc
        if len(out) > MAX_IMPORT_DECOMPRESSED_BYTES or not decomp.eof:
            raise PayloadTooLargeError(f"Decompressed payload exceeds {MAX_IMPORT_DECOMPRESSED_BYTES} bytes.")
        return out.decode("utf-8", errors="replace")

    if len(raw_bytes) > MAX_IMPORT_DECOMPRESSED_BYTES:
        raise PayloadTooLargeError(f"Payload exceeds {MAX_IMPORT_DECOMPRESSED_BYTES} bytes.")
    return raw_bytes.decode("utf-8", errors="replace")


def _parse_first_json(raw_text: str) -> Optional[Any]:
    stripped = raw_text.strip()
    if not stripped:
        return None
    if stripped.startswith("{"):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass
    for line in stripped.splitlines():
        ln = line.strip()
        if not ln:
            continue
        try:
            return json.loads(ln)
        except json.JSONDecodeError:
            return None
    return None


def detect_transcript_format(raw_text: str) -> Optional[str]:
    """Auto-detect external CLI / OTel / ATIF transcript wire format."""
    sample = _parse_first_json(raw_text)
    if not isinstance(sample, Mapping):
        return None
    if sample.get("type") == "meta" and isinstance(sample.get("meta"), Mapping):
        dt = sample["meta"].get("document_type")
        return "atif-e" if dt == "events" else "atif"
    if "resourceSpans" in sample:
        return "otel"
    if "step_index" in sample and ("source" in sample or "type" in sample):
        return "antigravity-cli"
    if "sessionId" in sample or ("message" in sample and sample.get("type") in ("user", "assistant")):
        return "claude-code"
    if sample.get("type") in ("session_meta", "response_item", "event_msg"):
        return "codex"
    if "cursor" in str(sample.get("agent") or "").lower() or "bubbleId" in sample:
        return "cursor-cli"
    return None


def _adapter_shell_canonical(tool_name: str, args: Mapping[str, Any], *, cwd: Optional[str], exit_code: Optional[int]) -> Optional[CanonicalAction]:
    if tool_name.lower() not in ("bash", "run_command", "shell", "exec_command", "workspace_exec"):
        return None
    cmd = str(args.get("command") or args.get("CommandLine") or args.get("cmd") or "")
    payload: Dict[str, Any] = {"command": cmd}
    if cwd:
        payload["cwd"] = cwd
    if isinstance(exit_code, int):
        payload["exit_code"] = exit_code
    return CanonicalAction(type="shell_command", shell_command=payload)


def _apply_claude_tool_results(blocks: List[Any], actions_by_id: Dict[str, Action], ts: str) -> None:
    for blk in blocks:
        if not isinstance(blk, Mapping) or blk.get("type") != "tool_result":
            continue
        act = actions_by_id.get(str(blk.get("tool_use_id") or ""))
        if act is not None:
            act.errored = bool(blk.get("is_error"))
            act.output = [OutputContentPart(type="text", text=str(blk.get("content") or ""))]
            act.end_time = ts


def _build_claude_assistant_step(
    step_id: int, blocks: List[Any], actions_by_id: Dict[str, Action], *, idx: int, ts: str, cwd: Optional[str]
) -> Step:
    acts: List[Action] = []
    parts: List[StepContentPart] = []
    for blk in blocks:
        if not isinstance(blk, Mapping):
            continue
        if blk.get("type") == "text":
            parts.append(StepContentPart(type="text", text=str(blk.get("text") or "")))
        elif blk.get("type") == "tool_use":
            aid = str(blk.get("id") or f"cc-{idx}")
            tname = str(blk.get("name") or "tool")
            targs = blk.get("input") if isinstance(blk.get("input"), dict) else {}
            canon = _adapter_shell_canonical(tname, targs, cwd=cwd, exit_code=targs.get("exit_code"))
            act = Action(action_id=aid, type="tool", name=tname, arguments=targs, canonical=canon, start_time=ts)
            acts.append(act)
            actions_by_id[aid] = act
            parts.append(StepContentPart(type="action", action_id=aid))
    return Step(step_id=step_id, source="agent", start_time=ts, end_time=ts, content=parts, actions=acts or None)


def _convert_claude_code(raw_text: str) -> TrajectoryDocument:
    steps: List[Step] = []
    actions_by_id: Dict[str, Action] = {}
    session_id = "claude-session"
    for idx, line in enumerate(raw_text.splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        session_id = str(rec.get("sessionId") or session_id)
        ts, cwd = str(rec.get("timestamp") or utc_iso()), rec.get("cwd")
        msg = rec.get("message") if isinstance(rec.get("message"), Mapping) else {}
        content = msg.get("content")
        if rec.get("type") == "user" and isinstance(content, list):
            _apply_claude_tool_results(content, actions_by_id, ts)
        elif rec.get("type") == "user":
            steps.append(Step(step_id=len(steps) + 1, source="user", start_time=ts, end_time=ts, content=[StepContentPart(type="text", text=str(content or ""))]))
        elif rec.get("type") == "assistant":
            steps.append(_build_claude_assistant_step(len(steps) + 1, content if isinstance(content, list) else [], actions_by_id, idx=idx, ts=ts, cwd=cwd))
    return TrajectoryDocument(session_id=session_id, trajectories=[Trajectory(trajectory_id=f"traj-{session_id}", session_id=session_id, title="Imported Claude Code session", status="completed", agent=AgentInfo(name="claude-code"), steps=steps)])


def _convert_antigravity(raw_text: str) -> TrajectoryDocument:
    steps: List[Step] = []
    session_id = "antigravity-session"
    for idx, line in enumerate(raw_text.splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        ts = str(rec.get("timestamp") or utc_iso())
        rtype = str(rec.get("type") or "").upper()
        if rtype == "USER_INPUT":
            txt = str((rec.get("userInput") or {}).get("text") or rec.get("text") or "")
            steps.append(Step(step_id=len(steps) + 1, source="user", start_time=ts, end_time=ts, content=[StepContentPart(type="text", text=txt)]))
        else:
            tool_name = rtype.lower() or "tool"
            payload = rec.get("payload") if isinstance(rec.get("payload"), Mapping) else rec
            args = dict(payload.get("arguments") or payload.get("args") or {})
            exit_code = payload.get("exit_code")
            errored = bool(payload.get("errored")) or (isinstance(exit_code, int) and exit_code != 0)
            aid = f"ag-{idx}"
            canon = _adapter_shell_canonical(tool_name, args, cwd=payload.get("cwd"), exit_code=exit_code)
            act = Action(
                action_id=aid, type="tool", name=tool_name, arguments=args, errored=errored,
                error=ActionError(code="EXIT_NONZERO", message=str(payload.get("error") or "Tool failed")) if errored else None,
                output=[OutputContentPart(type="text", text=str(payload.get("output") or ""))],
                canonical=canon, start_time=ts, end_time=ts,
            )
            steps.append(Step(step_id=len(steps) + 1, source="agent", start_time=ts, end_time=ts, content=[StepContentPart(type="action", action_id=aid)], actions=[act]))
    return TrajectoryDocument(session_id=session_id, trajectories=[Trajectory(trajectory_id="traj-antigravity", session_id=session_id, title="Imported Antigravity CLI session", status="completed", agent=AgentInfo(name="antigravity-cli"), steps=steps)])


def _otel_attr_map(attrs: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for item in (attrs if isinstance(attrs, list) else []):
        if not isinstance(item, Mapping) or "key" not in item:
            continue
        val_obj = item.get("value") if isinstance(item.get("value"), Mapping) else {}
        for vk in ("stringValue", "intValue", "doubleValue", "boolValue"):
            if vk in val_obj:
                out[str(item["key"])] = val_obj[vk]
                break
    return out


def _convert_otel(raw_text: str) -> TrajectoryDocument:
    data = json.loads(raw_text)
    actions: List[Action] = []
    trace_id: Optional[str] = None
    for rs in data.get("resourceSpans") or []:
        for ss in rs.get("scopeSpans") or []:
            for idx, span in enumerate(ss.get("spans") or [], 1):
                trace_id = trace_id or span.get("traceId")
                attrs = _otel_attr_map(span.get("attributes"))
                tname = str(attrs.get("gen_ai.tool.name") or span.get("name") or f"span-{idx}")
                raw_args = attrs.get("gen_ai.tool.call.arguments")
                args = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.startswith("{") else {"raw": str(raw_args or "")}
                status_obj = span.get("status") if isinstance(span.get("status"), Mapping) else {}
                errored = status_obj.get("code") in (2, "STATUS_CODE_ERROR")
                out_text = str(attrs.get("gen_ai.tool.call.result") or status_obj.get("message") or "")
                aid = str(span.get("spanId") or f"otel-{idx}")
                canon = _adapter_shell_canonical(tname, args, cwd=attrs.get("cwd"), exit_code=attrs.get("exit_code"))
                actions.append(Action(action_id=aid, type="tool", name=tname, arguments=args, errored=errored, output=[OutputContentPart(type="text", text=out_text)], canonical=canon, start_time=utc_iso(), end_time=utc_iso()))
    step = Step(step_id=1, source="agent", start_time=utc_iso(), end_time=utc_iso(), content=[StepContentPart(type="action", action_id=a.action_id) for a in actions], actions=actions or None)
    ext = {"app.automatos.otel": {"trace_id": trace_id}} if trace_id else None
    return TrajectoryDocument(session_id=f"otel-{trace_id or 'trace'}", trajectories=[Trajectory(trajectory_id="traj-otel", session_id=f"otel-{trace_id or 'trace'}", title="Imported OTel GenAI trace", status="completed", agent=AgentInfo(name="otel"), extensions=ext, steps=[step])])


def _convert_generic_cli(raw_text: str, runtime: str) -> TrajectoryDocument:
    steps: List[Step] = []
    for idx, line in enumerate(raw_text.splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        ts = str(rec.get("timestamp") or utc_iso())
        tool = rec.get("tool") or rec.get("name") or rec.get("type")
        if tool and isinstance(rec.get("arguments"), Mapping):
            aid = f"{runtime}-{idx}"
            args = dict(rec["arguments"])
            errored = bool(rec.get("errored"))
            canon = _adapter_shell_canonical(str(tool), args, cwd=rec.get("cwd"), exit_code=rec.get("exit_code"))
            act = Action(action_id=aid, type="tool", name=str(tool), arguments=args, errored=errored, output=[OutputContentPart(type="text", text=str(rec.get("output") or ""))], canonical=canon, start_time=ts, end_time=ts)
            steps.append(Step(step_id=len(steps) + 1, source="agent", start_time=ts, end_time=ts, content=[StepContentPart(type="action", action_id=aid)], actions=[act]))
        else:
            steps.append(Step(step_id=len(steps) + 1, source="agent", start_time=ts, end_time=ts, content=[StepContentPart(type="text", text=str(rec.get("text") or rec.get("content") or ""))]))
    return TrajectoryDocument(session_id=f"{runtime}-session", trajectories=[Trajectory(trajectory_id=f"traj-{runtime}", session_id=f"{runtime}-session", title=f"Imported {runtime} session", status="completed", agent=AgentInfo(name=runtime), steps=steps)])


def _sanitize_action_outputs(act: Action, workspace_id: UUID) -> int:
    if act.output is None:
        return 0
    stripped = 0
    cleaned_parts: List[OutputContentPart] = []
    for part in act.output:
        if part.source is None:
            cleaned_parts.append(part)
            continue
        digest = str(part.source.digest or "")
        if not SHA256_URN_RE.fullmatch(digest):
            raise InvalidTrajectoryError(f"Invalid MediaSource.digest: {digest!r}")
        if not blob_exists_in_workspace(workspace_id, digest):
            stripped += 1
            cleaned_parts.append(OutputContentPart(type="text", text="[external blob reference stripped on import]"))
            continue
        cleaned_parts.append(part)
    act.output = cleaned_parts
    return stripped


def _strip_unowned_blob_refs(doc: TrajectoryDocument, workspace_id: UUID) -> int:
    """Block cross-workspace or unowned urn:sha256 blob references on import (AppSec #5)."""
    actions = [act for traj in doc.trajectories for step in traj.steps for act in (step.actions or [])]
    return sum(_sanitize_action_outputs(act, workspace_id) for act in actions)


def _convert_by_format(raw_text: str, fmt: str) -> Tuple[TrajectoryDocument, List[Dict[str, str]]]:
    if fmt == "atif":
        return load_atif_jsonl(raw_text), []
    if fmt == "atif-e":
        repaired, _ = repair_torn_trailing_line(raw_text)
        return consolidate_events(repaired)
    if fmt == "claude-code":
        return _convert_claude_code(raw_text), []
    if fmt == "antigravity-cli":
        return _convert_antigravity(raw_text), []
    if fmt == "otel":
        return _convert_otel(raw_text), []
    if fmt in ("codex", "cursor-cli"):
        return _convert_generic_cli(raw_text, fmt), []
    raise InvalidTrajectoryError(f"Unsupported format: {fmt!r}")


def _persist_imported_doc(
    db: Session, workspace_id: UUID, doc: TrajectoryDocument, final_jsonl: str, interrupted: List[Dict[str, str]], *,
    fmt: str, title: Optional[str], created_by: Optional[str],
) -> TrajectoryRecord:
    all_steps = [s for t in doc.trajectories for s in t.steps]
    all_actions = [a for s in all_steps for a in (s.actions or [])]
    fm = doc.final_metrics
    otel_ext = (doc.trajectories[0].extensions or {}).get("app.automatos.otel") if doc.trajectories[0].extensions else None
    otel_trace_id = str(otel_ext.get("trace_id")) if isinstance(otel_ext, Mapping) and otel_ext.get("trace_id") else None
    return create_trajectory_record(
        db, workspace_id=workspace_id, jsonl_text=final_jsonl, source_kind="import", source_runtime=fmt,
        status="crashed" if interrupted else "imported",
        title=scrub_text_bounded(title or doc.trajectories[0].title or f"Imported {fmt}", redact_pii=True),
        otel_trace_id=otel_trace_id, step_count=len(all_steps), action_count=len(all_actions),
        failed_action_count=sum(1 for a in all_actions if a.errored),
        canonical_action_count=sum(1 for a in all_actions if a.canonical is not None),
        input_tokens=fm.total_input_tokens if fm else 0, output_tokens=fm.total_output_tokens if fm else 0,
        estimated_cost_usd=fm.total_cost_usd if fm else 0.0, interrupted_actions=interrupted, created_by=created_by,
    )


def import_trajectory_payload(
    db: Session,
    workspace_id: UUID,
    raw_bytes: bytes,
    *,
    format_hint: Optional[str] = None,
    content_encoding: str = "",
    title: Optional[str] = None,
    created_by: Optional[str] = None,
) -> TrajectoryRecord:
    """Auto-detect, convert, normalize, redact (secrets + PII), validate & persist an imported transcript."""
    raw_text = decode_bounded_payload(raw_bytes, content_encoding=content_encoding)
    fmt = (format_hint or "").strip().lower() or detect_transcript_format(raw_text)
    if not fmt or fmt not in SUPPORTED_IMPORT_FORMATS:
        raise InvalidTrajectoryError(f"Could not detect supported transcript format (got {fmt!r}).")

    try:
        doc, interrupted = _convert_by_format(raw_text, fmt)
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise InvalidTrajectoryError(f"Failed to parse {fmt} transcript: {exc}") from exc

    if not doc.trajectories:
        raise InvalidTrajectoryError("Transcript produced zero trajectories.")

    # Adapter canonical fields preserved first; AutomatosActionNormalizer fills missing overlays only
    normalize_document_actions(doc, AutomatosActionNormalizer(), overwrite=False)
    stripped_blobs = _strip_unowned_blob_refs(doc, workspace_id)
    doc.extensions.append({
        "session_id": doc.session_id,
        "trajectory_id": doc.trajectories[0].trajectory_id,
        "namespace": "app.automatos.redaction",
        "data": {"secrets_scrubbed": True, "pii_redacted": True, "stripped_external_blobs": stripped_blobs},
    })

    # Always enforce secrets + PII redaction on persisted imports (D2/D3)
    dumped = dump_atif_jsonl(doc)
    final_jsonl = "\n".join(redact_jsonl_lines(dumped.splitlines(), redact_pii=True)) + "\n"
    errors = [f for f in validate_atif_jsonl(final_jsonl) if f.severity == "ERROR"]
    if errors:
        raise InvalidTrajectoryError(f"ATIF v2.0 validation failed: {errors[0].code}: {errors[0].message}")

    return _persist_imported_doc(db, workspace_id, doc, final_jsonl, interrupted, fmt=fmt, title=title, created_by=created_by)
