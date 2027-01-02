"""PRD-328 Wave 3 (US-301): Hardened in-process DuckDB cross-runtime ATIF v2.0 analytics."""
from __future__ import annotations

import json
import logging
import tempfile
import threading
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.trajectories import TrajectoryRecord
from services.trajectories.repository import read_trajectory_jsonl

logger = logging.getLogger(__name__)

MAX_ANALYTICS_FILES = 100
MAX_ANALYTICS_SCAN_BYTES = 50 * 1024 * 1024  # 50 MiB
DUCKDB_MEMORY_LIMIT = "256MB"
DUCKDB_THREADS = 2
DUCKDB_TIMEOUT_SECONDS = 5.0
CANONICAL_KINDS = ("shell_command", "file_read", "file_write", "search", "web_fetch", "subagent", "message_send", "other")


def _try_import_duckdb():
    try:
        import duckdb  # type: ignore[import-not-found]
        return duckdb
    except ImportError:
        return None


def _query_workspace_records(
    db: Session,
    workspace_id: UUID,
    *,
    source_runtime: Optional[str] = None,
    source_kind: Optional[str] = None,
    days: Optional[int] = None,
    limit: int = MAX_ANALYTICS_FILES,
) -> List[TrajectoryRecord]:
    capped_limit = max(1, min(int(limit), MAX_ANALYTICS_FILES))
    query = db.query(TrajectoryRecord).filter(TrajectoryRecord.workspace_id == workspace_id)
    if source_runtime:
        query = query.filter(TrajectoryRecord.source_runtime == source_runtime)
    if source_kind:
        query = query.filter(TrajectoryRecord.source_kind == source_kind)
    if days is not None and not isinstance(days, bool) and days > 0:
        clamped_days = max(1, min(int(days), 365))
        query = query.filter(TrajectoryRecord.created_at >= datetime.now(timezone.utc) - timedelta(days=clamped_days))
    return list(query.order_by(TrajectoryRecord.created_at.desc()).limit(capped_limit).all())


def _stage_records_safely(
    records: Sequence[TrajectoryRecord],
    temp_dir: Path,
) -> Tuple[List[Tuple[TrajectoryRecord, Path]], int, bool]:
    """Write each workspace trajectory strictly to ``{temp_dir}/{uuid}.atif.jsonl`` within 50 MiB cap."""
    staged: List[Tuple[TrajectoryRecord, Path]] = []
    total_bytes = 0
    truncated = False
    for row in records:
        safe_uuid = str(UUID(str(row.id)))
        jsonl = read_trajectory_jsonl(row)
        if not jsonl:
            continue
        encoded = jsonl.encode("utf-8")
        if total_bytes + len(encoded) > MAX_ANALYTICS_SCAN_BYTES:
            truncated = True
            break
        target = temp_dir / f"{safe_uuid}.atif.jsonl"
        target.write_bytes(encoded)
        staged.append((row, target))
        total_bytes += len(encoded)
    return staged, total_bytes, truncated


def _infer_action_kind(action: Dict[str, Any]) -> str:
    canonical = action.get("canonical")
    if isinstance(canonical, dict):
        kind = str(canonical.get("type") or canonical.get("kind") or "").strip().lower()
        if kind in CANONICAL_KINDS:
            return kind
    return "other"


def _is_action_failed(action: Dict[str, Any]) -> bool:
    if action.get("errored") is True or action.get("error"):
        return True
    return str(action.get("status") or "").lower() in {"error", "failed", "interrupted"}


def _accumulate_actions(actions: Any, counts: Dict[str, List[int]]) -> None:
    if not isinstance(actions, list):
        return
    for action in actions:
        if not isinstance(action, dict):
            continue
        kind = _infer_action_kind(action)
        counts[kind][0] += 1
        if _is_action_failed(action):
            counts[kind][1] += 1


def _parse_action_stats_from_jsonl(jsonl_text: str) -> Tuple[Dict[str, List[int]], int]:
    counts: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    subagent_count = 0
    for raw_line in jsonl_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        if obj.get("type") == "trajectory":
            traj = obj.get("trajectory")
            if isinstance(traj, dict) and traj.get("parent_trajectory_id"):
                subagent_count += 1
        elif obj.get("type") == "step" and isinstance(obj.get("step"), dict):
            _accumulate_actions(obj["step"].get("actions"), counts)
    return counts, subagent_count


def _fold_duckdb_rows(traj_rows: Sequence[Any], step_rows: Sequence[Any]) -> Dict[str, Any]:
    subagent_count = 0
    for (raw_traj,) in traj_rows:
        parsed = json.loads(raw_traj) if isinstance(raw_traj, str) else raw_traj
        if isinstance(parsed, dict) and parsed.get("parent_trajectory_id"):
            subagent_count += 1
    action_counts: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    for (raw_step,) in step_rows:
        parsed = json.loads(raw_step) if isinstance(raw_step, str) else raw_step
        if isinstance(parsed, dict):
            _accumulate_actions(parsed.get("actions"), action_counts)
    return {"action_counts": action_counts, "subagent_count": subagent_count}


def _run_duckdb_staged_scan(staged_paths: Sequence[Path]) -> Dict[str, Any]:
    """Execute hardened in-memory DuckDB JSONL aggregation over UUID-staged ATIF v2.0 files."""
    duckdb = _try_import_duckdb()
    if duckdb is None or not staged_paths:
        raise RuntimeError("duckdb unavailable")
    con = duckdb.connect(database=":memory:")
    timer = threading.Timer(DUCKDB_TIMEOUT_SECONDS, con.interrupt)
    try:
        con.execute("SET disabled_filesystems='HTTP,S3,GCS'")
        con.execute(f"SET memory_limit='{DUCKDB_MEMORY_LIMIT}'")
        con.execute(f"SET threads={DUCKDB_THREADS}")
        timer.start()
        paths = [str(p) for p in staged_paths]
        traj_rows = con.execute(
            "SELECT trajectory FROM read_json(?, format='newline_delimited', "
            "columns={type: 'VARCHAR', trajectory: 'JSON'}, ignore_errors=true) "
            "WHERE type = 'trajectory' AND trajectory IS NOT NULL",
            [paths],
        ).fetchall()
        step_rows = con.execute(
            "SELECT step FROM read_json(?, format='newline_delimited', "
            "columns={type: 'VARCHAR', step: 'JSON'}, ignore_errors=true) "
            "WHERE type = 'step' AND step IS NOT NULL",
            [paths],
        ).fetchall()
        return _fold_duckdb_rows(traj_rows, step_rows)
    finally:
        timer.cancel()
        con.close()


def _accumulate_record_metrics(
    row: TrajectoryRecord,
    by_rt: Dict[str, Dict[str, Any]],
    by_source_kind: Dict[str, Dict[str, Any]],
    hotspots: Dict[Tuple[str, str], int],
    totals: Dict[str, Any],
) -> None:
    rt = row.source_runtime or "unknown"
    bucket = by_rt.setdefault(rt, {
        "source_runtime": rt, "trajectory_count": 0, "completed_count": 0, "interrupted_count": 0,
        "failed_count": 0, "total_actions": 0, "failed_actions": 0, "input_tokens": 0,
        "output_tokens": 0, "estimated_cost_usd": 0.0,
    })
    bucket["trajectory_count"] += 1
    st = (row.status or "").lower()
    if st == "completed":
        bucket["completed_count"] += 1
    elif st in {"interrupted", "crashed"}:
        bucket["interrupted_count"] += 1
        totals["interrupted"] += 1
    elif st == "failed":
        bucket["failed_count"] += 1

    acts, fails = int(row.action_count or 0), int(row.failed_action_count or 0)
    in_tok, out_tok = int(row.input_tokens or 0), int(row.output_tokens or 0)
    cost = float(row.estimated_cost_usd or 0.0)
    bucket["total_actions"] += acts
    bucket["failed_actions"] += fails
    bucket["input_tokens"] += in_tok
    bucket["output_tokens"] += out_tok
    bucket["estimated_cost_usd"] = round(bucket["estimated_cost_usd"] + cost, 6)

    totals["actions"] += acts
    totals["failed"] += fails
    totals["input_tokens"] += in_tok
    totals["output_tokens"] += out_tok
    totals["cost_usd"] = round(totals["cost_usd"] + cost, 6)

    sk_b = by_source_kind.setdefault(row.source_kind or "unknown", {"count": 0, "input_tokens": 0, "output_tokens": 0, "estimated_cost_usd": 0.0})
    sk_b["count"] += 1
    sk_b["input_tokens"] += in_tok
    sk_b["output_tokens"] += out_tok
    sk_b["estimated_cost_usd"] = round(sk_b["estimated_cost_usd"] + cost, 6)

    for item in (row.interrupted_actions or []):
        if isinstance(item, dict):
            name = str(item.get("name") or item.get("action_name") or item.get("kind") or "unknown")[:80]
            hotspots[(rt, name)] += 1


def _aggregate_runtime_and_hotspots(
    records: Sequence[TrajectoryRecord],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    by_rt: Dict[str, Dict[str, Any]] = {}
    by_source_kind: Dict[str, Dict[str, Any]] = {}
    hotspots: Dict[Tuple[str, str], int] = defaultdict(int)
    totals: Dict[str, Any] = {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "actions": 0, "failed": 0, "interrupted": 0}
    for row in records:
        _accumulate_record_metrics(row, by_rt, by_source_kind, hotspots, totals)
    runtime_rows = []
    for bucket in sorted(by_rt.values(), key=lambda x: (-x["trajectory_count"], x["source_runtime"])):
        total_a = bucket["total_actions"]
        bucket["failure_rate"] = round(bucket["failed_actions"] / total_a, 4) if total_a > 0 else 0.0
        runtime_rows.append(bucket)
    hotspot_rows = [
        {"source_runtime": rt, "action_name": name, "occurrences": count}
        for (rt, name), count in sorted(hotspots.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))[:20]
    ]
    return runtime_rows, hotspot_rows, {"totals": totals, "by_source_kind": by_source_kind}


def _scan_staged_files(
    staged_paths: Sequence[Path],
    *,
    prefer_duckdb: bool,
) -> Tuple[str, Dict[str, List[int]], int]:
    duckdb_mod = _try_import_duckdb() if prefer_duckdb and staged_paths else None
    if duckdb_mod is not None:
        try:
            res = _run_duckdb_staged_scan(staged_paths)
            return "duckdb", res["action_counts"], res["subagent_count"]
        except (duckdb_mod.Error, RuntimeError, OSError, ValueError) as exc:
            logger.warning("DuckDB trajectory analytics failed, falling back to Python: %s", exc)
    counts: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    subagent_count = 0
    for path in staged_paths:
        per_file, subs = _parse_action_stats_from_jsonl(path.read_text(encoding="utf-8"))
        subagent_count += subs
        for kind, (tot, fail) in per_file.items():
            counts[kind][0] += tot
            counts[kind][1] += fail
    return "python_fallback", counts, subagent_count


def _format_canonical_actions(action_counts: Dict[str, List[int]]) -> List[Dict[str, Any]]:
    return [
        {"kind": kind, "total_calls": total, "failed_calls": failed, "failure_rate": round(failed / total, 4) if total > 0 else 0.0}
        for kind, (total, failed) in sorted(action_counts.items(), key=lambda kv: (-kv[1][0], kv[0]))
    ]


def compute_workspace_trajectory_analytics(
    db: Session,
    workspace_id: UUID,
    *,
    source_runtime: Optional[str] = None,
    source_kind: Optional[str] = None,
    days: Optional[int] = None,
    limit: int = MAX_ANALYTICS_FILES,
    prefer_duckdb: bool = True,
) -> Dict[str, Any]:
    """Compute cross-runtime failure rates, token/cost rollups & crash hotspots for one workspace."""
    records = _query_workspace_records(
        db, workspace_id, source_runtime=source_runtime, source_kind=source_kind, days=days, limit=limit
    )
    runtime_rows, hotspot_rows, rollup_meta = _aggregate_runtime_and_hotspots(records)
    engine, action_counts, subagent_count = "python_fallback", {}, 0
    scanned_files, scanned_bytes, truncated = 0, 0, False

    if records:
        with tempfile.TemporaryDirectory(prefix="atif-analytics-") as tmp:
            staged, scanned_bytes, truncated = _stage_records_safely(records, Path(tmp))
            scanned_files = len(staged)
            engine, action_counts, subagent_count = _scan_staged_files(
                [p for _, p in staged], prefer_duckdb=prefer_duckdb
            )

    totals = rollup_meta["totals"]
    total_actions = totals["actions"]
    return {
        "engine": engine,
        "summary": {
            "total_trajectories": len(records), "scanned_files": scanned_files,
            "scanned_bytes": scanned_bytes, "truncated": truncated,
            "total_actions": total_actions, "failed_actions": totals["failed"],
            "overall_failure_rate": round(totals["failed"] / total_actions, 4) if total_actions > 0 else 0.0,
            "interrupted_trajectories": totals["interrupted"],
        },
        "by_runtime": runtime_rows,
        "by_canonical_action": _format_canonical_actions(action_counts),
        "crashed_hotspots": hotspot_rows,
        "token_cost_rollup": {
            "total_input_tokens": totals["input_tokens"], "total_output_tokens": totals["output_tokens"],
            "total_cost_usd": totals["cost_usd"],
            "parent_trajectories": max(0, len(records) - subagent_count),
            "subagent_trajectories": subagent_count,
            "by_source_kind": rollup_meta["by_source_kind"],
        },
    }
