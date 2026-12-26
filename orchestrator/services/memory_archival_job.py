"""
Memory Archival & Retention Job — PRD-131d Phase 4 / GDPR Art. 5(1)(e)
======================================================================
Scheduled retention sweep that purges aged L2 and L3 memories per workspace.

  • L2 (Postgres memory_short_term):
      rows that are already archived (archived_at IS NOT NULL) OR whose
      decay_score has fallen below MEMORY_ARCHIVAL_L2_DECAY_THRESHOLD.

  • L3 (durable long-term memory across all workspace namespaces):
      memories older than MEMORY_ARCHIVAL_L3_RETENTION_DAYS, streamed via
      ``DurableMemoryStore.scroll_workspace`` so every namespace (workspace,
      agent, daily, l2, end_user) and top-level ``subject_id`` payload fields
      are observed and deleted under their owning namespace.

By default (``MEMORY_ARCHIVAL_PROMOTE_TO_GRAPH=false``), expired memories are
purged cleanly without being copied into the workspace knowledge graph
(GDPR Art. 5(1)(e) storage limitation). When an operator explicitly opts into
graph promotion, subject-scoped, end-user, and raw exchange memories are still
NEVER copied into the workspace-wide graph (protecting GDPR Art. 17 erasure).
"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)

_WORKSPACE_PAGE_SIZE = 500


# ---------------------------------------------------------------------------
# Sync DB helpers (run in executor)
# ---------------------------------------------------------------------------


def _fetch_l2_archival_candidates_sync(
    workspace_id: str,
    decay_threshold: float,
    batch_size: int,
) -> List[Dict[str, Any]]:
    """Return L2 rows eligible for retention purge (archived or decayed below threshold)."""
    from core.database.database import get_db_session
    from modules.memory.models import MemoryShortTerm
    from sqlalchemy import or_

    with get_db_session() as db:
        rows = (
            db.query(MemoryShortTerm)
            .filter(
                MemoryShortTerm.workspace_id == workspace_id,
                or_(
                    MemoryShortTerm.archived_at.isnot(None),
                    MemoryShortTerm.decay_score < decay_threshold,
                ),
            )
            .order_by(MemoryShortTerm.created_at.asc())
            .limit(batch_size)
            .all()
        )
        return [
            {
                "id": str(row.id),
                "content": row.content or "",
                "content_type": row.content_type,
                "importance": float(row.importance or 0),
                "decay_score": float(row.decay_score or 0),
                "agent_id": row.agent_id,
                "created_at": row.created_at.isoformat() if row.created_at else None,
                "metadata": row.metadata_ or {},
            }
            for row in rows
        ]


def _delete_l2_rows_sync(workspace_id: str, ids: List[str]) -> int:
    """Hard-delete L2 rows by id (scoped to workspace). Returns deleted count."""
    from core.database.database import get_db_session
    from modules.memory.models import MemoryShortTerm

    if not ids:
        return 0

    with get_db_session() as db:
        deleted = (
            db.query(MemoryShortTerm)
            .filter(
                MemoryShortTerm.workspace_id == workspace_id,
                MemoryShortTerm.id.in_(ids),
            )
            .delete(synchronize_session=False)
        )
        db.commit()
        return int(deleted or 0)


def _active_workspace_ids_sync() -> List[str]:
    """Distinct workspace_ids with L2 rows or active workspaces (streamed in pages)."""
    from core.database.database import get_db_session
    from core.models.workspaces import Workspace
    from modules.memory.models import MemoryShortTerm
    from sqlalchemy import distinct

    ids: set[str] = set()
    with get_db_session() as db:
        for (ws_id,) in db.query(distinct(MemoryShortTerm.workspace_id)).yield_per(_WORKSPACE_PAGE_SIZE):
            if ws_id is not None:
                ids.add(str(ws_id))
        ws_query = (
            db.query(Workspace.id)
            .filter(Workspace.deleted_at.is_(None))
            .order_by(Workspace.id.asc())
            .yield_per(_WORKSPACE_PAGE_SIZE)
        )
        for (ws_id,) in ws_query:
            if ws_id is not None:
                ids.add(str(ws_id))
    return sorted(ids)


# ---------------------------------------------------------------------------
# L3 & subject helpers
# ---------------------------------------------------------------------------


def _parse_created_at(value: Any) -> datetime | None:
    """Normalize ISO string or unix timestamp to aware UTC datetime."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(float(value), tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _has_subject_tag(row: Dict[str, Any]) -> bool:
    """True when a memory row is personal/subject-scoped and must never enter the shared graph."""
    if row.get("subject_id"):
        return True
    namespace = str(row.get("namespace") or "")
    if ":end_user:" in namespace:
        return True
    meta = row.get("metadata")
    if isinstance(meta, dict):
        if any(meta.get(key) for key in ("subject_id", "owner", "stated_by", "end_user_id")):
            return True
    return False


def _row_from_durable_payload(point_id: Any, payload: Dict[str, Any]) -> Dict[str, Any]:
    meta = payload.get("metadata")
    meta_dict = meta if isinstance(meta, dict) else {}
    return {
        "id": str(point_id),
        "content": payload.get("content") or "",
        "created_at": payload.get("created_at"),
        "namespace": payload.get("namespace"),
        "subject_id": payload.get("subject_id") or meta_dict.get("subject_id"),
        "metadata": meta_dict,
    }


async def _fetch_l3_via_workspace_scroll(
    durable_store,
    workspace_id: str,
    cutoff: datetime,
    limit: int,
) -> List[Dict[str, Any]]:
    aged: List[Dict[str, Any]] = []
    async for page in durable_store.scroll_workspace(workspace_id):
        for point_id, payload in page:
            data = payload or {}
            created = _parse_created_at(data.get("created_at"))
            if created and created < cutoff:
                aged.append(_row_from_durable_payload(point_id, data))
                if len(aged) >= limit:
                    return aged
    return aged


async def _fetch_l3_archival_candidates(
    service,
    workspace_id: str,
    retention_days: int,
    limit: int,
) -> List[Dict[str, Any]]:
    """L3 memories older than the retention cutoff across all workspace namespaces."""
    cutoff = datetime.now(tz=timezone.utc) - timedelta(days=retention_days)
    durable = getattr(service, "_durable", None)
    if durable is not None and hasattr(durable, "scroll_workspace"):
        try:
            return await _fetch_l3_via_workspace_scroll(durable, workspace_id, cutoff, limit)
        except Exception:  # noqa: BLE001 — log and skip workspace L3 sweep on store error
            logger.warning("[archival] L3 workspace scroll failed ws=%s", workspace_id, exc_info=True)
            return []

    try:
        all_memories = await service.get_all_memories(workspace_id, limit=limit)
    except Exception:  # noqa: BLE001 — log and skip workspace L3 sweep on store error
        logger.warning("[archival] L3 fetch failed ws=%s", workspace_id, exc_info=True)
        return []

    aged: List[Dict[str, Any]] = []
    for m in all_memories or []:
        created = _parse_created_at(m.get("created_at"))
        if created and created < cutoff:
            meta = m.get("metadata") if isinstance(m.get("metadata"), dict) else {}
            aged.append(
                {
                    "id": str(m.get("id") or ""),
                    "content": m.get("memory") or m.get("content") or "",
                    "created_at": m.get("created_at"),
                    "namespace": m.get("namespace"),
                    "subject_id": m.get("subject_id") or meta.get("subject_id"),
                    "metadata": meta,
                }
            )
    return aged


# ---------------------------------------------------------------------------
# Graph payload builder (opt-in only, strictly excludes personal/exchange rows)
# ---------------------------------------------------------------------------


def _build_node_link_data(
    workspace_id: str,
    l2_items: List[Dict[str, Any]],
    l3_items: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Turn non-personal archival candidates into a NetworkX node_link_data payload."""
    nodes: List[Dict[str, Any]] = []

    for row in l2_items:
        # Never promote personal rows or raw user exchanges (whose subject_id lives on Qdrant mirrors).
        if _has_subject_tag(row) or (row.get("content_type") or "") == "exchange":
            continue
        content = row.get("content") or ""
        label = content[:80].rstrip() or row.get("content_type") or "memory"
        nodes.append(
            {
                "id": f"l2:{row['id']}",
                "label": label,
                "type": row.get("content_type") or "memory",
                "source_tier": "l2",
                "content": content,
                "importance": row.get("importance"),
                "decay_score": row.get("decay_score"),
                "created_at": row.get("created_at"),
                "agent_id": row.get("agent_id"),
                "workspace_id": workspace_id,
            }
        )

    for row in l3_items:
        if _has_subject_tag(row) or str(row.get("namespace") or "").endswith(":l2"):
            continue
        content = row.get("content") or ""
        label = content[:80].rstrip() or "fact"
        nodes.append(
            {
                "id": f"l3:{row['id']}",
                "label": label,
                "type": "fact",
                "source_tier": "l3",
                "content": content,
                "created_at": row.get("created_at"),
                "workspace_id": workspace_id,
            }
        )

    return {
        "directed": False,
        "multigraph": False,
        "graph": {"source": "memory_archival", "workspace_id": workspace_id},
        "nodes": nodes,
        "links": [],
    }


async def _purge_l3_grouped_by_namespace(
    memory_service,
    workspace_id: str,
    grouped: Dict[str, List[Tuple[str, str]]],
) -> Tuple[int, int]:
    deleted = 0
    failed = 0
    has_conditional = hasattr(memory_service, "delete_memories_scoped_if_unmodified")
    for namespace, entries in grouped.items():
        try:
            if has_conditional and all(ts for _, ts in entries):
                ok = await memory_service.delete_memories_scoped_if_unmodified(
                    entries, user_id=namespace, workspace_id=workspace_id
                )
            else:
                mem_ids = [mid for mid, _ in entries]
                ok = await memory_service.delete_memories_scoped(mem_ids, user_id=namespace, workspace_id=workspace_id)
            if ok:
                deleted += len(entries)
            else:
                failed += len(entries)
        except Exception:  # noqa: BLE001 — per-namespace delete failure is counted and logged
            failed += len(entries)
            logger.warning(
                "[archival] L3 scoped delete failed ws=%s namespace=%s count=%d",
                workspace_id, namespace, len(entries), exc_info=True,
            )
    return deleted, failed


async def _purge_l3_items(
    memory_service,
    workspace_id: str,
    l3_items: List[Dict[str, Any]],
) -> Tuple[int, int]:
    """Delete expired L3 memories under their owning namespace; returns (deleted, failed)."""
    grouped: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    unscoped_rows: List[Tuple[str, str]] = []
    has_scoped = hasattr(memory_service, "delete_memories_scoped") or hasattr(
        memory_service, "delete_memories_scoped_if_unmodified"
    )
    ws_ns = f"mem:{workspace_id}"
    for row in l3_items:
        mem_id = row.get("id")
        if not mem_id:
            continue
        created_at = str(row.get("created_at") or "")
        ns = row.get("namespace")
        if ns and has_scoped:
            grouped[str(ns)].append((str(mem_id), created_at))
        elif created_at and hasattr(memory_service, "delete_memories_scoped_if_unmodified"):
            grouped[ws_ns].append((str(mem_id), created_at))
        else:
            unscoped_rows.append((str(mem_id), created_at))

    deleted, failed = await _purge_l3_grouped_by_namespace(memory_service, workspace_id, grouped)
    for mem_id, _ in unscoped_rows:
        try:
            if await memory_service.delete_memory(mem_id, workspace_id):
                deleted += 1
            else:
                failed += 1
        except Exception:  # noqa: BLE001 — per-item delete failure is counted and logged
            failed += 1
            logger.warning("[archival] L3 delete failed ws=%s id=%s", workspace_id, mem_id, exc_info=True)
    return deleted, failed


# ---------------------------------------------------------------------------
# Main job
# ---------------------------------------------------------------------------


class MemoryArchivalJob:
    """Run a single pass of memory retention purge (and optional non-PII graph promotion)."""

    async def _process_workspace(
        self,
        loop: asyncio.AbstractEventLoop,
        memory_service,
        graph_service,
        ws_id: str,
        *,
        decay_threshold: float,
        retention_days: int,
        batch_size: int,
        promote_to_graph: bool,
        summary: Dict[str, Any],
    ) -> None:
        l2_items, l3_items = await self._collect_candidates(
            memory_service, ws_id, decay_threshold, retention_days, batch_size,
        )
        if not l2_items and not l3_items:
            return

        summary["workspaces_with_candidates"] += 1
        imported_count = 0
        if promote_to_graph and graph_service is not None:
            graph_data = _build_node_link_data(ws_id, l2_items, l3_items)
            if graph_data["nodes"]:
                await graph_service.import_graph(workspace_id=ws_id, graph_data=graph_data, merge=True)
                imported_count = len(graph_data["nodes"])
                summary["nodes_imported"] += imported_count

        l2_deleted = await loop.run_in_executor(
            None, _delete_l2_rows_sync, ws_id, [row["id"] for row in l2_items],
        )
        summary["l2_archived"] += l2_deleted

        l3_deleted, l3_failed = await _purge_l3_items(memory_service, ws_id, l3_items)
        summary["l3_archived"] += l3_deleted
        summary["errors"] += l3_failed

        logger.info(
            "[archival] ws=%s imported=%d l2_deleted=%d l3_deleted=%d l3_failed=%d",
            ws_id, imported_count, l2_deleted, l3_deleted, l3_failed,
        )

    async def run_once(self) -> Dict[str, Any]:
        from config import config as app_config
        from modules.knowledge.graph_service import get_graph_service
        from modules.memory.unified_memory_service import get_unified_memory_service

        decay_threshold = float(getattr(app_config, "MEMORY_ARCHIVAL_L2_DECAY_THRESHOLD", 0.2))
        retention_days = int(getattr(app_config, "MEMORY_ARCHIVAL_L3_RETENTION_DAYS", 180))
        batch_size = int(getattr(app_config, "MEMORY_ARCHIVAL_BATCH_SIZE", 500))
        promote_to_graph = bool(getattr(app_config, "MEMORY_ARCHIVAL_PROMOTE_TO_GRAPH", False))

        loop = asyncio.get_running_loop()
        workspace_ids = await loop.run_in_executor(None, _active_workspace_ids_sync)
        memory_service = get_unified_memory_service()
        graph_service = get_graph_service() if promote_to_graph else None

        summary = {
            "workspaces_processed": 0,
            "workspaces_with_candidates": 0,
            "l2_archived": 0,
            "l3_archived": 0,
            "nodes_imported": 0,
            "errors": 0,
        }
        for ws_id in workspace_ids:
            summary["workspaces_processed"] += 1
            try:
                await self._process_workspace(
                    loop, memory_service, graph_service, ws_id,
                    decay_threshold=decay_threshold,
                    retention_days=retention_days,
                    batch_size=batch_size,
                    promote_to_graph=promote_to_graph,
                    summary=summary,
                )
            except Exception:  # noqa: BLE001 — isolate per-workspace archival failures
                summary["errors"] += 1
                logger.error("[archival] workspace %s failed", ws_id, exc_info=True)

        logger.info(
            "[archival] complete ws=%d with_candidates=%d imported=%d "
            "l2_archived=%d l3_archived=%d errors=%d",
            summary["workspaces_processed"], summary["workspaces_with_candidates"],
            summary["nodes_imported"], summary["l2_archived"],
            summary["l3_archived"], summary["errors"],
        )
        return summary

    async def _collect_candidates(
        self,
        memory_service,
        workspace_id: str,
        decay_threshold: float,
        retention_days: int,
        batch_size: int,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        loop = asyncio.get_running_loop()
        l2_items = await loop.run_in_executor(
            None,
            _fetch_l2_archival_candidates_sync,
            workspace_id,
            decay_threshold,
            batch_size,
        )
        l3_items = await _fetch_l3_archival_candidates(
            memory_service, workspace_id, retention_days, batch_size,
        )
        return l2_items, l3_items
