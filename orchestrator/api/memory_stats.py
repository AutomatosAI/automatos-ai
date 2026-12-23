"""
Memory Stats API — durable-store-first with local L2 fallback
==============================================================
Queries the durable store (via UnifiedMemoryService) for memory data.
Falls back to the local memory_short_term table if it is unavailable.
"""

import asyncio
import logging
from typing import Dict, Any, List, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from sqlalchemy import func, desc, text
from datetime import datetime

from core.database.database import get_db
from modules.memory.health import memory_status, search_effectiveness
from modules.memory.models import MemoryShortTerm
from core.auth.hybrid import get_request_context_hybrid
from core.auth.dependencies import RequestContext
from core.auth.super_admin import require_super_admin
from api.memory_standing_rules import lists_the_viewers_rules
from core.security.memory_audience import one_audience_only, shared_audience
from core.workspaces.audit_route import records
from services.memory_reader import caller_reads

logger = logging.getLogger(__name__)

# PRD-77 Memory Explorer is a per-workspace USER feature. Every read below
# (/browse, /health, /stats/*, /layers) filters strictly on ctx.workspace_id and
# rides the shared hybrid dependency, so an authenticated member sees ONLY their
# own workspace's memory — full tenant isolation without a super-admin gate.
# (PRD-143 S7 had locked the WHOLE router to the observability super-admin tier,
# which 403'd the user-facing explorer and left the Memory tab blank.)
router = APIRouter(
    prefix="/api/v1/memory",
    tags=["Memory Explorer"],
)

# The destructive / LLM-spending verbs (delete, consolidate) stay on the PRD-143
# observability super-admin lock — admin-only, never relaxed. Same prefix, so the
# route paths are unchanged; only their auth tier differs from the reads.
admin_router = APIRouter(
    prefix="/api/v1/memory",
    tags=["Memory Admin"],
    dependencies=[Depends(require_super_admin)],
)


# ---------------------------------------------------------------------------
# UnifiedMemoryService helper (lazy, optional)
# ---------------------------------------------------------------------------

_memory_service: Optional[Any] = None
_memory_service_checked: bool = False


def _get_memory_service():
    """Return the UnifiedMemoryService singleton or None if unavailable."""
    global _memory_service, _memory_service_checked
    if _memory_service_checked:
        return _memory_service
    _memory_service_checked = True
    try:
        from modules.memory.unified_memory_service import get_unified_memory_service
        svc = get_unified_memory_service()
        if svc.is_durable_configured:
            _memory_service = svc
            logger.info("[memory_stats] Using UnifiedMemoryService")
        else:
            logger.warning("[memory_stats] durable store not configured")
    except Exception as exc:
        logger.warning("[memory_stats] UnifiedMemoryService unavailable: %s", exc)
    return _memory_service


def _get_agent_ids(workspace_id, db: Session) -> List[int]:
    """Get all agent IDs for a workspace."""
    try:
        from core.models.core import Agent
        rows = db.query(Agent.id).filter(Agent.workspace_id == workspace_id).all()
        return [aid for (aid,) in rows]
    except Exception as e:
        logger.warning("Failed to fetch agent IDs for memory stats: %s", e)
        return []


async def _fetch_all_scoped_memories(
    service,
    workspace_id: str,
    agent_ids: List[int],
    limit: int = 500,
    query: Optional[str] = None,
) -> List[Tuple[str, Dict[str, Any]]]:
    """
    Fetch memories from all scopes (workspace, agent, daily) using
    UnifiedMemoryService. Returns list of (tier_label, memory_dict) tuples,
    deduplicated by ID.
    """
    from modules.memory.unified_memory_service import MemoryNamespace

    ws = str(workspace_id)
    ns = MemoryNamespace(workspace_id=ws)

    tasks: List = []
    scope_labels: List[str] = []

    if query:
        tasks.append(service.search_long_term(ws, query, limit=limit))
        scope_labels.append("global")
        for aid in agent_ids:
            tasks.append(service.search_long_term(ws, query, agent_id=aid, limit=limit))
            scope_labels.append("agent")
        tasks.append(service.search_long_term_scoped(ns.daily(), query, limit=limit))
        scope_labels.append("daily")
    else:
        tasks.append(service.get_all_memories(ws, limit=limit))
        scope_labels.append("global")
        for aid in agent_ids:
            tasks.append(service.get_all_memories(ws, agent_id=aid, limit=limit))
            scope_labels.append("agent")
        tasks.append(service.get_all_daily_logs(ws, limit=limit))
        scope_labels.append("daily")

    results = await asyncio.gather(*tasks, return_exceptions=True)

    seen_ids: set = set()
    all_items: List[Tuple[str, Dict[str, Any]]] = []
    for label, result in zip(scope_labels, results):
        if isinstance(result, Exception):
            logger.warning("[memory_stats] Fetch for scope %s failed: %s", label, result)
            continue
        items = result if isinstance(result, list) else []
        for m in items:
            mid = str(m.get("id", ""))
            if mid and mid not in seen_ids:
                seen_ids.add(mid)
                all_items.append((label, m))

    return all_items


@router.get("/stats/real")
async def get_real_memory_stats(ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db)) -> Dict[str, Any]:
    """
    Get memory statistics — Mem0 first, local DB fallback.
    """
    service = _get_memory_service()
    mem0_total = 0
    mem0_available = False

    # Try Mem0 for total count — query ALL tiers via UnifiedMemoryService
    if service:
        try:
            agent_ids = _get_agent_ids(ctx.workspace_id, db)
            all_items = await _fetch_all_scoped_memories(
                service, str(ctx.workspace_id), agent_ids, limit=1000,
            )
            mem0_total = len(all_items)
            mem0_available = True
        except Exception as e:
            logger.warning("Memory stats query failed, falling back to local DB: %s", e, exc_info=True)

    # Local DB stats — the REAL L2 store (PRD-187 S5: the relic memory_items
    # table these used to read held 0 rows, lifetime).
    ws_filter = MemoryShortTerm.workspace_id == ctx.workspace_id
    local_total = db.query(func.count(MemoryShortTerm.id)).filter(ws_filter).scalar() or 0

    total_memories = mem0_total if mem0_available else local_total

    # Additional local DB stats
    memory_by_type = db.query(
        MemoryShortTerm.content_type,
        func.count(MemoryShortTerm.id).label('count')
    ).filter(ws_filter).group_by(MemoryShortTerm.content_type).all()

    live_count = db.query(func.count(MemoryShortTerm.id)).filter(
        ws_filter, MemoryShortTerm.promoted_to_l3.is_(False)
    ).scalar() or 0
    promoted_count = db.query(func.count(MemoryShortTerm.id)).filter(
        ws_filter, MemoryShortTerm.promoted_to_l3.is_(True)
    ).scalar() or 0
    memory_by_level = [("short_term", live_count), ("promoted_to_durable", promoted_count)]

    agents_with_memories = db.query(
        func.count(func.distinct(MemoryShortTerm.agent_id))
    ).filter(ws_filter, MemoryShortTerm.agent_id.isnot(None)).scalar() or 0

    total_accesses = db.query(
        func.sum(MemoryShortTerm.access_count)
    ).filter(ws_filter).scalar() or 0

    # Hit rate: calculated from memory_access_log (real search-based metric)
    hit_rate = 0
    total_searches = 0
    try:
        access_stats = db.execute(
            text("""
                SELECT
                    COUNT(*) as total_searches,
                    SUM(CASE WHEN had_results THEN 1 ELSE 0 END) as hits
                FROM memory_access_log
                WHERE workspace_id = :ws_id
            """),
            {"ws_id": str(ctx.workspace_id)},
        ).fetchone()
        total_searches = access_stats.total_searches or 0
        hits = access_stats.hits or 0
        hit_rate = round(hits / max(total_searches, 1), 2) if total_searches > 0 else 0
    except Exception as e:
        logger.debug(f"memory_access_log query failed (table may not exist yet): {e}")
        # Fallback to old calculation
        if total_memories > 0 and total_accesses > 0:
            hit_rate = round(min(total_accesses / max(total_memories, 1), 1.0), 2)

    return {
        "system_stats": {
            "total_memories": total_memories,
            "memory_levels": {level: count for level, count in memory_by_level},
            "memory_types": {mtype: count for mtype, count in memory_by_type},
            "agents_with_memories": agents_with_memories,
            "source": "mem0" if mem0_available else "local_db",
        },
        "access_metrics": {
            "total_accesses": total_searches,
            "hit_rate": hit_rate,
            "cache_utilization": min(100, (total_memories / 1000) * 100) if total_memories else 0,
        },
        "is_real_data": True,
        "timestamp": datetime.utcnow().isoformat(),
    }


@router.get("/stats/agents")
def get_agent_memory_stats(ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db)) -> List[Dict[str, Any]]:
    """Get memory stats per agent with type/level breakdown."""
    try:
        ws_filter = MemoryShortTerm.workspace_id == ctx.workspace_id

        agent_stats = db.query(
            MemoryShortTerm.agent_id,
            func.count(MemoryShortTerm.id).label('memory_count'),
            func.avg(MemoryShortTerm.importance).label('avg_importance'),
            func.sum(MemoryShortTerm.access_count).label('total_accesses'),
            func.max(MemoryShortTerm.created_at).label('last_memory_at'),
        ).filter(ws_filter).group_by(MemoryShortTerm.agent_id).all()

        # Memory type distribution per agent
        type_rows = db.query(
            MemoryShortTerm.agent_id, MemoryShortTerm.content_type, func.count(MemoryShortTerm.id)
        ).filter(ws_filter).group_by(MemoryShortTerm.agent_id, MemoryShortTerm.content_type).all()

        type_map: Dict[Any, Dict[str, int]] = {}
        for agent_id, mtype, cnt in type_rows:
            type_map.setdefault(agent_id, {})[mtype or "UNKNOWN"] = cnt

        # Tier distribution per agent (live L2 vs promoted to durable)
        level_rows = db.query(
            MemoryShortTerm.agent_id, MemoryShortTerm.promoted_to_l3, func.count(MemoryShortTerm.id)
        ).filter(ws_filter).group_by(MemoryShortTerm.agent_id, MemoryShortTerm.promoted_to_l3).all()

        level_map: Dict[Any, Dict[str, int]] = {}
        for agent_id, promoted, cnt in level_rows:
            key = "promoted_to_durable" if promoted else "short_term"
            level_map.setdefault(agent_id, {})[key] = cnt

        return [
            {
                "agent_id": stat.agent_id,
                "memory_count": stat.memory_count,
                "avg_importance": round(float(stat.avg_importance or 0), 2),
                "total_accesses": stat.total_accesses or 0,
                "memory_types": type_map.get(stat.agent_id, {}),
                "memory_levels": level_map.get(stat.agent_id, {}),
                "last_memory_at": stat.last_memory_at.isoformat() if stat.last_memory_at else None,
            }
            for stat in agent_stats
        ]
    except Exception as e:
        logger.error(f"Failed to get agent memory stats: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/stats/recent")
async def get_recent_memories(
    limit: int = 10,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> List[Dict[str, Any]]:
    """
    Get most recent memories — Mem0 first, local DB fallback.
    """
    # Try Mem0 — query ALL tiers via UnifiedMemoryService
    service = _get_memory_service()
    if service:
        try:
            agent_ids = _get_agent_ids(ctx.workspace_id, db)
            scoped_items = await _fetch_all_scoped_memories(service, str(ctx.workspace_id), agent_ids, limit=limit)
            may_read = await caller_reads(db, ctx)  # PRD-206 Q7: a private memory is its owner's to read

            all_items: List[Dict[str, Any]] = [
                {
                    "id": str(m.get("id", "")),
                    "agent_id": None,
                    "memory_type": tier,
                    "memory_level": "long_term",
                    "content": _truncate(m.get("content") or m.get("memory") or "", 120),
                    "importance": m.get("score"),
                    "access_count": None,
                    "created_at": m.get("created_at"),
                    "source": "mem0",
                }
                for tier, m in scoped_items if may_read(m)
            ]

            if scoped_items:  # the store answered: its readable rows, even when that is none
                # Sort by created_at descending
                all_items.sort(key=lambda x: x.get("created_at") or "", reverse=True)
                return all_items[:limit]
        except Exception as e:
            logger.warning("Memory recent fetch failed, falling back to local: %s", e, exc_info=True)

    # Fallback: the real L2 store
    recent = db.query(MemoryShortTerm).filter(
        MemoryShortTerm.workspace_id == ctx.workspace_id
    ).order_by(desc(MemoryShortTerm.created_at)).limit(limit).all()

    return [
        {
            "id": str(mem.id),
            "agent_id": mem.agent_id,
            "memory_type": mem.content_type,
            "memory_level": "promoted_to_durable" if mem.promoted_to_l3 else "short_term",
            "content": _truncate(mem.content, 120),
            "importance": mem.importance,
            "access_count": mem.access_count,
            "created_at": mem.created_at.isoformat() if mem.created_at else None,
            "source": "local_db",
        }
        for mem in recent
    ]


def _coerce_browse_sort_key(item: Dict[str, Any]) -> str:
    """Coerce created_at (ISO string or unix timestamp) into a comparable string.

    Mem0 (L3) occasionally returns unix-int timestamps while L2 always
    returns ISO strings — this makes the two sortable together.
    """
    v = item.get("created_at")
    if v is None:
        return ""
    if isinstance(v, (int, float)):
        try:
            return datetime.utcfromtimestamp(v).isoformat()
        except (ValueError, OSError, OverflowError):
            return ""
    return str(v)


async def _browse_l3_memories(
    service: Any,
    ctx: RequestContext,
    db: Session,
    tier_scope: str,
    content_type_list: Optional[List[str]],
    limit: int,
    query: Optional[str],
) -> List[Dict[str, Any]]:
    """Fetch and shape L3 (Mem0) memories for /browse, or [] when out of scope."""
    if tier_scope not in ("all", "l3") or content_type_list:
        # Mem0 has no content_type concept; if the caller explicitly asked
        # for specific content types, skip Mem0 and query L2 only.
        return []
    agent_ids = _get_agent_ids(ctx.workspace_id, db)
    logger.info("[browse] L3 scan workspace=%s", ctx.workspace_id)
    scoped_items = await _fetch_all_scoped_memories(service, str(ctx.workspace_id), agent_ids, limit=limit, query=query)
    may_read = await caller_reads(db, ctx)  # PRD-206 Q7: a private memory is its owner's to read
    return [
        {
            "id": str(m.get("id", "")),
            "content": m.get("memory") or m.get("content", ""),
            "score": m.get("score"),
            "metadata": m.get("metadata") or m.get("metadata_"),
            "created_at": m.get("created_at"),
            "updated_at": m.get("updated_at"),
            "tier": scope_tier,
            "layer": "l3",
            "content_type": None,
        }
        for scope_tier, m in scoped_items if may_read(m)
    ]


async def _browse_l2_memories(
    service: Any,
    ctx: RequestContext,
    tier_scope: str,
    content_type_list: Optional[List[str]],
    limit: int,
    query: Optional[str],
) -> List[Dict[str, Any]]:
    """Fetch and shape L2 (Postgres short-term) memories for /browse, or [] when out of scope."""
    if tier_scope not in ("all", "l2"):
        return []
    logger.info(
        "[browse] L2 scan workspace=%s content_types=%s",
        ctx.workspace_id, content_type_list,
    )
    l2_rows = await service.list_short_term_by_type(
        workspace_id=str(ctx.workspace_id),
        content_types=content_type_list,
        limit=limit,
        query=query,
    )
    return [
        {
            "id": row.get("id", ""),
            "content": row.get("content", ""),
            "score": None,
            "metadata": row.get("metadata") or {},
            "created_at": row.get("created_at"),
            "updated_at": row.get("last_accessed_at"),
            "tier": "short_term",
            "layer": "l2",
            "content_type": row.get("content_type"),
            "importance": row.get("importance"),
        }
        for row in l2_rows
    ]


def _log_browse_result(memories: List[Dict[str, Any]]) -> None:
    """Log the shape of the /browse response: the first row, or the empty case."""
    if memories:
        logger.info(
            "[browse] Returning %d memories, first: id=%s layer=%s content=%s",
            len(memories), memories[0].get("id"), memories[0].get("layer"),
            str(memories[0].get("content", ""))[:60],
        )
    else:
        logger.warning("[browse] Returning 0 memories")


@router.get("/browse")
@lists_the_viewers_rules  # P256-FIX-N14-4: the viewer's standing rules first, by the ids delete takes
async def browse_memories(
    query: Optional[str] = None,
    limit: int = 20,
    content_type: Optional[str] = None,
    tier: Optional[str] = None,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """
    Browse/search all memories — PRD-77 Memory Explorer, extended PRD-131d.

    Queries BOTH memory layers for the workspace:
      - L3 (Mem0): distilled facts across global/agent/daily tiers
      - L2 (Postgres memory_short_term): raw transcripts, mission summaries,
        task failures, retry recoveries — preserved verbatim

    Args:
        query: Optional substring/semantic search.
        limit: Max total rows returned.
        content_type: Optional CSV filter restricted to L2 (e.g.
            "transcript,mission_summary,task_failure,retry_recovery").
        tier: Optional scope filter: "l2" (short-term only), "l3" (Mem0 only),
            or None/"all" for both.
    """
    service = _get_memory_service()
    if not service:
        return {"success": False, "error": "Memory service unavailable", "memories": []}

    tier_scope = (tier or "all").lower()
    content_type_list: Optional[List[str]] = None
    if content_type:
        content_type_list = [
            ct.strip() for ct in content_type.split(",") if ct.strip()
        ]

    try:
        # L3 (Mem0) and L2 (Postgres short-term, PRD-131d) are fetched
        # independently; each helper returns [] when out of tier scope.
        all_results: List[Dict[str, Any]] = []
        all_results.extend(
            await _browse_l3_memories(service, ctx, db, tier_scope, content_type_list, limit, query)
        )
        all_results.extend(
            await _browse_l2_memories(service, ctx, tier_scope, content_type_list, limit, query)
        )
        logger.info("[browse] Collected %d memories (L2+L3)", len(all_results))

        # Sort by created_at DESC and truncate to caller's limit.
        all_results.sort(key=_coerce_browse_sort_key, reverse=True)
        memories = all_results[:limit]
        _log_browse_result(memories)

        return {
            "success": True,
            "memories": memories,
            "total": len(all_results),
            "source": "unified_l2_l3",
            "search_query": query,
        }
    except Exception as e:
        # CodeQL py/stack-trace-exposure: the exception's text stays in the server log.
        logger.error("Memory browse failed: %s", e, exc_info=True)
        return {"success": False, "error": "Memory browse failed", "memories": []}


@admin_router.delete("/{memory_id}")
@records("memory:deleted", "memory", id="memory_id")
async def delete_memory(
    memory_id: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Delete a memory by the id the page shows — PRD-77 / PRD-187 S6. P256-FIX-N14-4: wherever
    in this workspace it was stored (``modules.memory.forget`` reads the point's own namespace;
    the old check looked in the workspace namespace alone), a private memory by its owner alone."""
    from core.auth.principal import resolve_user_pk
    from modules.memory.forget import forget, subject_of

    if not _get_memory_service():
        return {"success": False, "error": "Memory service unavailable"}
    try:
        return await forget(memory_id, ctx.workspace_id, subject_of(resolve_user_pk(db, ctx)))
    except Exception as e:
        # CodeQL py/stack-trace-exposure: the exception's text stays in the server log.
        logger.error("Memory delete failed: %s", e, exc_info=True)
        return {"success": False, "error": "Memory delete failed"}


@router.get("/health")
async def get_memory_health(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """
    Memory health report — PRD-77: total count, staleness, and the status with the reason it
    is not healthy (modules/memory/health.py). Queries ALL memory tiers (global, per-agent, daily).
    """
    service = _get_memory_service()

    total = 0
    oldest_memory = None
    newest_memory = None
    mem0_available = False

    if service:
        try:
            agent_ids = _get_agent_ids(ctx.workspace_id, db)
            scoped_items = await _fetch_all_scoped_memories(
                service, str(ctx.workspace_id), agent_ids, limit=500,
            )

            total = len(scoped_items)
            mem0_available = True

            all_dates = [
                m.get("created_at")
                for _, m in scoped_items
                if m.get("created_at")
            ]
            if all_dates:
                oldest_memory = min(all_dates)
                newest_memory = max(all_dates)
        except Exception as e:
            logger.warning("Memory health check failed: %s", e, exc_info=True)

    return {
        "success": True,
        "mem0_available": mem0_available,
        "total_memories": total,
        "oldest_memory": oldest_memory,
        "newest_memory": newest_memory,
        "search_effectiveness": search_effectiveness(db, ctx.workspace_id),
        **(await memory_status(service, mem0_available, total)),
    }


@router.get("/layers")
async def get_memory_layers(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """
    Memory layer health endpoint — PRD-79 US-026.

    Returns per-layer stats across the 5-layer memory stack:
      L1 (Redis sessions), L2 (Postgres short-term), L3 (Mem0 long-term),
      L4 (org knowledge: databases + documents).
    Includes overall health status and per-layer latency.
    Result is cached for 60s (configurable via MEMORY_LAYERS_CACHE_TTL_SECONDS).
    """
    import time as _time

    from config import config as app_config

    service = _get_memory_service()
    ws_id = str(ctx.workspace_id)

    # ------------------------------------------------------------------
    # Check Redis cache first
    # ------------------------------------------------------------------
    cache_key = f"mem:layers:{ws_id}"
    cache_ttl = getattr(app_config, "MEMORY_LAYERS_CACHE_TTL_SECONDS", 60)

    if service:
        try:
            redis_client = service._get_redis()
            if redis_client:
                import json as _json

                conn = redis_client.get_redis()
                cached = conn.get(cache_key)
                if cached:
                    return _json.loads(cached)
        except Exception:
            pass  # cache miss — compute fresh

    layers: Dict[str, Any] = {}
    health_issues: List[str] = []

    # ------------------------------------------------------------------
    # L1: Redis Session Stats
    # ------------------------------------------------------------------
    l1_start = _time.monotonic()
    l1: Dict[str, Any] = {"active_sessions": 0, "responding": False, "latency_ms": 0}
    try:
        if service:
            redis_client = service._get_redis()
            if redis_client:
                conn = redis_client.get_redis()
                session_pattern = f"mem:session:{ws_id}:*"
                count = 0
                for _ in conn.scan_iter(match=session_pattern, count=100):
                    count += 1
                l1["active_sessions"] = count
                l1["responding"] = True
    except Exception as e:
        logger.warning("[layers] L1 Redis check failed: %s", e, exc_info=True)
        health_issues.append("L1 Redis unavailable")
    l1["latency_ms"] = round((_time.monotonic() - l1_start) * 1000, 1)
    layers["L1_session"] = l1

    # ------------------------------------------------------------------
    # L2: Postgres Short-term Stats
    # ------------------------------------------------------------------
    l2_start = _time.monotonic()
    l2: Dict[str, Any] = {
        "total_rows": 0,
        "avg_decay_score": 0.0,
        "pending_promotion": 0,
        "responding": False,
        "latency_ms": 0,
    }
    try:
        from modules.memory.models import MemoryShortTerm

        row_count = (
            db.query(func.count(MemoryShortTerm.id))
            .filter(
                MemoryShortTerm.workspace_id == ctx.workspace_id,
                MemoryShortTerm.archived_at.is_(None),
            )
            .scalar()
            or 0
        )
        avg_decay = (
            db.query(func.avg(MemoryShortTerm.decay_score))
            .filter(
                MemoryShortTerm.workspace_id == ctx.workspace_id,
                MemoryShortTerm.archived_at.is_(None),
            )
            .scalar()
        )
        # PRD-187 S4: the tile counts the SAME eligibility the promotion job
        # runs (shared policy) — the old copy of the dead access-count gate
        # made this permanently read 0.
        from modules.memory.promotion_policy import eligibility_conditions

        pending_promo = (
            db.query(func.count(MemoryShortTerm.id))
            .filter(*eligibility_conditions(MemoryShortTerm, ctx.workspace_id))
            .scalar()
            or 0
        )
        l2["total_rows"] = row_count
        l2["avg_decay_score"] = round(float(avg_decay or 0), 3)
        l2["pending_promotion"] = pending_promo
        l2["responding"] = True
    except Exception as e:
        logger.warning("[layers] L2 Postgres check failed: %s", e, exc_info=True)
        health_issues.append("L2 Postgres unavailable")
    l2["latency_ms"] = round((_time.monotonic() - l2_start) * 1000, 1)
    layers["L2_short_term"] = l2

    # ------------------------------------------------------------------
    # L3: Mem0 Long-term Stats
    # ------------------------------------------------------------------
    l3_start = _time.monotonic()
    l3: Dict[str, Any] = {
        "total_memories": 0,
        "responding": False,
        "latency_ms": 0,
    }
    if service and service.is_durable_configured:
        try:
            mems = await service.get_all_memories(ws_id, limit=1)
            # get_all_memories returns a list; we just need to confirm it works
            # For total count, do a broader fetch (capped at 500 to stay fast)
            all_mems = await service.get_all_memories(ws_id, limit=500)
            l3["total_memories"] = len(all_mems)
            l3["responding"] = True
        except Exception as e:
            logger.warning("[layers] L3 Mem0 check failed: %s", e, exc_info=True)
            health_issues.append("L3 Mem0 unavailable")
    else:
        health_issues.append("L3 Mem0 not configured")
    l3["latency_ms"] = round((_time.monotonic() - l3_start) * 1000, 1)
    layers["L3_long_term"] = l3

    # ------------------------------------------------------------------
    # L4: Organizational Knowledge Stats
    # ------------------------------------------------------------------
    l4_start = _time.monotonic()
    l4: Dict[str, Any] = {
        "connected_databases": 0,
        "documents": 0,
        "responding": False,
        "latency_ms": 0,
    }
    try:
        from core.models.database_knowledge import DatabaseKnowledgeSource
        from core.models.core import Document

        db_count = (
            db.query(func.count(DatabaseKnowledgeSource.id))
            .filter(
                DatabaseKnowledgeSource.workspace_id == ctx.workspace_id,
                DatabaseKnowledgeSource.is_active == True,  # noqa: E712
            )
            .scalar()
            or 0
        )
        doc_count = (
            db.query(func.count(Document.id))
            .filter(Document.workspace_id == ctx.workspace_id)
            .scalar()
            or 0
        )
        l4["connected_databases"] = db_count
        l4["documents"] = doc_count
        l4["responding"] = True
    except Exception as e:
        logger.warning("[layers] L4 knowledge check failed: %s", e, exc_info=True)
        health_issues.append("L4 knowledge query failed")
    l4["latency_ms"] = round((_time.monotonic() - l4_start) * 1000, 1)
    layers["L4_knowledge"] = l4

    # ------------------------------------------------------------------
    # Background Jobs Status
    # ------------------------------------------------------------------
    jobs_status: Dict[str, Any] = {"active": False, "jobs": {}}
    try:
        from services.memory_jobs import get_memory_job_scheduler

        jobs_status = get_memory_job_scheduler().get_status()
    except Exception as e:
        logger.debug("[layers] Job scheduler status unavailable: %s", e)

    # ------------------------------------------------------------------
    # Overall Health
    # ------------------------------------------------------------------
    responding_layers = sum(
        1
        for layer in layers.values()
        if layer.get("responding")
    )
    total_layers = len(layers)

    if responding_layers == total_layers:
        health_status = "healthy"
    elif responding_layers == 0:
        health_status = "critical"
    else:
        health_status = "degraded"

    result = {
        "health_status": health_status,
        "responding_layers": f"{responding_layers}/{total_layers}",
        "layers": layers,
        "jobs": jobs_status,
        "issues": health_issues if health_issues else None,
        "timestamp": datetime.utcnow().isoformat(),
    }

    # ------------------------------------------------------------------
    # Cache the result
    # ------------------------------------------------------------------
    if service:
        try:
            redis_client = service._get_redis()
            if redis_client:
                import json as _json

                conn = redis_client.get_redis()
                conn.setex(cache_key, cache_ttl, _json.dumps(result, default=str))
        except Exception:
            pass  # caching is non-critical

    return result


@one_audience_only  # Wave 4b: never one merged memory from memories for different audiences
async def _find_targets(service, workspace_id, db: Session, memory_ids: List[str]) -> List[Dict]:
    """The requested memories, read across every tier of the workspace."""
    agent_ids = _get_agent_ids(workspace_id, db)
    scoped_items = await _fetch_all_scoped_memories(
        service, str(workspace_id), agent_ids, limit=500,
    )
    id_set = set(memory_ids)
    return [m for _, m in scoped_items if str(m.get("id", "")) in id_set]


_SUMMARISE_PROMPT = (
    "Summarise the following memory entries into a single, concise memory. "
    "Preserve all key facts and preferences. Output only the consolidated "
    "memory text, no preamble."
)
_SUMMARY_MAX_TOKENS = 500


async def _consolidated_content(
    strategy: str, contents: List[str], workspace_id: Any = None,
) -> str:
    """'merge' joins the contents; 'summarise' asks the LLM (off the event
    loop) and falls back to a merge when that fails."""
    merged = "\n\n".join(c for c in contents if c)
    if strategy == "merge":
        return merged
    from core.llm.model_policy_install import DisallowedModelError, enforce_install_chat_model

    try:
        from config import config
        from core.observability.genai import traced_direct_llm_call
        import openai

        enforce_install_chat_model("openrouter", config.LLM_MODEL)
        client = openai.OpenAI(
            api_key=config.OPENROUTER_API_KEY,
            base_url=config.OPENROUTER_BASE_URL,
        )
        with traced_direct_llm_call(
            "openrouter",
            config.LLM_MODEL,
            request_type="memory_consolidation",
            workspace_id=workspace_id,
        ) as outcome:
            summary_resp = await asyncio.to_thread(
                client.chat.completions.create,
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": _SUMMARISE_PROMPT},
                    {"role": "user", "content": "\n---\n".join(contents)},
                ],
                max_tokens=_SUMMARY_MAX_TOKENS,
            )
            outcome["response"] = summary_resp
        return summary_resp.choices[0].message.content or merged
    except DisallowedModelError:
        raise
    except Exception as e:
        logger.warning("LLM summarisation failed, falling back to merge: %s", e, exc_info=True)
        return merged


async def _delete_originals(service, workspace_id: str, targets: List[Dict]) -> int:
    """Delete consolidated originals, each under the namespace it was read
    from (workspace, agent or daily). Items without one fall back to the
    workspace scope. Returns how many were deleted."""
    by_namespace: Dict[Optional[str], List[str]] = {}
    for m in targets:
        mid = str(m.get("id", ""))
        if mid:
            by_namespace.setdefault(m.get("namespace"), []).append(mid)

    deleted = 0
    for namespace, ids in by_namespace.items():
        if namespace:
            if await service.delete_memories_scoped(ids, namespace, workspace_id):
                deleted += len(ids)
            continue
        for mid in ids:
            if await service.delete_memory(mid, workspace_id=workspace_id):
                deleted += 1
    return deleted


class ConsolidateRequest(BaseModel):
    memory_ids: List[str]
    strategy: str = "merge"  # "merge" | "summarise"


@admin_router.post("/consolidate")
@records("memory:consolidated", "memory")
async def consolidate_memories(
    body: ConsolidateRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """
    Consolidate multiple memories into one — PRD-77 Phase 3.
    'merge' concatenates content; 'summarise' uses LLM to produce a summary.
    Deletes originals after creating the merged entry.
    """
    if len(body.memory_ids) < 2:
        return {"success": False, "error": "Need at least 2 memories to consolidate"}

    if body.strategy not in ("merge", "summarise"):
        return {"success": False, "error": "strategy must be 'merge' or 'summarise'"}

    service = _get_memory_service()
    if not service:
        return {"success": False, "error": "Memory service unavailable"}

    try:
        targets = await _find_targets(service, ctx.workspace_id, db, body.memory_ids)
    except Exception as e:
        # CodeQL py/stack-trace-exposure: the exception's text stays in the server log.
        logger.error("Failed to fetch memories for consolidation: %s", e, exc_info=True)
        return {"success": False, "error": "Failed to fetch memories for consolidation"}
    if len(targets) < 2:
        return {"success": False, "error": f"Found only {len(targets)} of {len(body.memory_ids)} memories"}

    # Build consolidated content
    contents = [
        m.get("memory") or m.get("content", "")
        for m in targets
    ]

    from core.llm.model_policy_install import DisallowedModelError

    try:
        merged_content = await _consolidated_content(
            body.strategy, contents, workspace_id=ctx.workspace_id,
        )
    except DisallowedModelError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Store the consolidated memory under global tier via UnifiedMemoryService
    try:
        await service.store_long_term(
            workspace_id=str(ctx.workspace_id),
            content=merged_content,
            metadata={"source": "consolidation", "merged_from": len(targets), **shared_audience(targets)},
        )
    except Exception as e:
        # CodeQL py/stack-trace-exposure: the exception's text stays in the server log.
        logger.error("Failed to store consolidated memory: %s", e, exc_info=True)
        return {"success": False, "error": "Failed to store consolidated memory"}

    deleted = await _delete_originals(service, str(ctx.workspace_id), targets)

    logger.info(
        "Consolidated %d memories (strategy=%s, deleted=%d) for workspace %s",
        len(targets), body.strategy, deleted, ctx.workspace_id,
    )

    return {
        "success": True,
        "deleted_count": deleted,
        "strategy": body.strategy,
        "message": f"Consolidated {len(targets)} memories into 1 ({body.strategy})",
    }


def _truncate(text: str, max_len: int = 120) -> str:
    if not text:
        return ""
    return (text[:max_len] + "...") if len(text) > max_len else text
