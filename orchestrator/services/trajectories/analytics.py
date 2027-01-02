"""PRD-328 Wave 3 (US-301): Hardened in-process DuckDB cross-runtime ATIF v2.0 analytics.

Staged strictly as ``{tempdir}/{record.id}.atif.jsonl`` (validated UUID filename only) inside
an isolated ``TemporaryDirectory`` with ``disabled_filesystems="HTTP,S3,GCS"``, ``memory_limit="256MB"``,
``threads=2``, max ``100`` files, max ``50 MiB`` scan cap, and ``5s`` query timeout. Falls back
transparently to an identical pure-Python aggregator on ``:lite`` images where ``duckdb`` is omitted.
"""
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
    if days is not None and days > 0:
        cutoff = datetime.now(timezone.utc) - timedelta(days=int(days))
        query = query.filter(TrajectoryRecord.created_at >= cutoff)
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
    if action.get("errored") is True:
        return True
    if action.get("error"):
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
    """Return ``({kind: [total, failed]}, subagent_trajectory_count)`` from ATIF v2.0 JSONL."""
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
        rec_type = obj.get("type")
        if rec_type == "trajectory":
            traj = obj.get("trajectory")
            if isinstance(traj, dict) and traj.get("parent_trajectory_id"):
                subagent_count += 1
        elif rec_type == "step":
            step = obj.get("step")
            if isinstance(step, dict):
                _accumulate_actions(step.get("actions"), counts)
    return counts, subagent_count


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
        path_list = [str(p) for p in staged_paths]
        traj_rows = con.execute(
            """
            SELECT trajectory
            FROM read_json(
                ?,
                format='newline_delimited',
                columns={type: 'VARCHAR', trajectory: 'JSON'},
                ignore_errors=true
            )
            WHERE type = 'trajectory' AND trajectory IS NOT NULL
            """,
            [path_list],
        ).fetchall()
        step_rows = con.execute(
            """
            SELECT step
            FROM read_json(
                ?,
                format='newline_delimited',
                columns={type: 'VARCHAR', step: 'JSON'},
                ignore_errors=true
            )
            WHERE type = 'step' AND step IS NOT NULL
            """,
            [path_list],
        ).fetchall()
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
    finally:
        timer.cancel()
        con.close()


def _aggregate_runtime_and_hotspots(
    records: Sequence[TrajectoryRecord],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    by_rt: Dict[str, Dict[str, Any]] = {}
    hotspots: Dict[Tuple[str, str], int] = defaultdict(int)
    by_source_kind: Dict[str, Dict[str, Any]] = {}
    totals = {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "actions": 0, "failed": 0, "interrupted": 0}

    for row in records:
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
        bucket["total_actions"] += int(row.action_count or 0)
        bucket["failed_actions"] += int(row.failed_action_count or 0)
        bucket["input_tokens"] += int(row.input_tokens or 0)
        bucket["output_tokens"] += int(row.output_tokens or 0)
        bucket["estimated_cost_usd"] = round(bucket["estimated_cost_usd"] + float(row.estimated_cost_usd or 0.0), 6)

        totals["actions"] += int(row.action_count or 0)
        totals["failed"] += int(row.failed_action_count or 0)
        totals["input_tokens"] += int(row.input_tokens or 0)
        totals["output_tokens"] += int(row.output_tokens or 0)
        totals["cost_usd"] = round(totals["cost_usd"] + float(row.estimated_cost_usd or 0.0), 6)

        sk = row.source_kind or "unknown"
        sk_b = by_source_kind.setdefault(sk, {"count": 0, "input_tokens": 0, "output_tokens": 0, "estimated_cost_usd": 0.0})
        sk_b["count"] += 1
        sk_b["input_tokens"] += int(row.input_tokens or 0)
        sk_b["output_tokens"] += int(row.output_tokens or 0)
        sk_b["estimated_cost_usd"] = round(sk_b["estimated_cost_usd"] + float(row.estimated_cost_usd or 0.0), 6)

        for item in (row.interrupted_actions or []):
            if isinstance(item, dict):
                name = str(item.get("name") or item.get("action_name") or item.get("kind") or "unknown")[:80]
                hotspots[(rt, name)] += 1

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


def _format_canonical_actions(action_counts: Dict[str, List[int]]) -> List[Dict[str, Any]]:
    rows = []
    for kind, (total, failed) in sorted(action_counts.items(), key=lambda kv: (-kv[1][0], kv[0])):
        rows.append({
            "kind": kind,
            "total_calls": total,
            "failed_calls": failed,
            "failure_rate": round(failed / total, 4) if total > 0 else 0.0,
        })
    return rows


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
    action_counts: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    subagent_count = 0
    engine = "python_fallback"
    scanned_files = 0
    scanned_bytes = 0
    truncated = False

    if records:
        with tempfile.TemporaryDirectory(prefix="atif-analytics-") as tmp:
            staged, scanned_bytes, truncated = _stage_records_safely(records, Path(tmp))
            scanned_files = len(staged)
            used_duckdb = False
            if prefer_duckdb and staged and _try_import_duckdb() is not None:
                try:
                    duck_result = _run_duckdb_staged_scan([p for _, p in staged])
                    action_counts = duck_result["action_counts"]
                    subagent_count = duck_result["subagent_count"]
                    engine = "duckdb"
                    used_duckdb = True
                except (RuntimeError, OSError, ValueError) as exc:
                    logger.warning("DuckDB trajectory analytics failed, falling back to Python: %s", exc)
            if not used_duckdb:
                for _, path in staged:
                    per_file, subs = _parse_action_stats_from_jsonl(path.read_text(encoding="utf-8"))
                    subagent_count += subs
                    for kind, (tot, fail) in per_file.items():
                        action_counts[kind][0] += tot
                        action_counts[kind][1] += fail

    totals = rollup_meta["totals"]
    total_actions = totals["actions"]
    return {
        "engine": engine,
        "summary": {
            "total_trajectories": len(records),
            "scanned_files": scanned_files,
            "scanned_bytes": scanned_bytes,
            "truncated": truncated,
            "total_actions": total_actions,
            "failed_actions": totals["failed"],
            "overall_failure_rate": round(totals["failed"] / total_actions, 4) if total_actions > 0 else 0.0,
            "interrupted_trajectories": totals["interrupted"],
        },
        "by_runtime": runtime_rows,
        "by_canonical_action": _format_canonical_actions(action_counts),
        "crashed_hotspots": hotspot_rows,
        "token_cost_rollup": {
            "total_input_tokens": totals["input_tokens"],
            "total_output_tokens": totals["output_tokens"],
            "total_cost_usd": totals["cost_usd"],
            "parent_trajectories": max(0, len(records) - subagent_count),
            "subagent_trajectories": subagent_count,
            "by_source_kind": rollup_meta["by_source_kind"],
        },
    }
