"""PRD-273 US-273-07 (§5.4 step 8) — import durable and field memories onto the target install.

Strict tenant isolation:
* ``rewrite_namespace`` ALWAYS replaces the workspace segment (``parts[1]``) with
  ``target_workspace_id`` regardless of what the untrusted archive claimed, and drops any
  ``:agent:<old_id>`` segment that did not map onto an imported target agent.
* Non-room field entries are ALWAYS scoped to ``workspace:{target_workspace_id}`` (never an
  arbitrary ``field_id`` from the file).
* Durable ``metadata`` is scrubbed of secret-looking keys before storage.
"""
from __future__ import annotations

import asyncio
import logging
import math
from typing import Any, Dict, Iterable, Mapping, Optional
from uuid import UUID

from services.workspace_move.memory import memory_available
from services.workspace_move.rules import scrubbed

logger = logging.getLogger(__name__)


def rewrite_namespace(
    namespace: Optional[str],
    source_workspace_id: str,  # noqa: ARG001 — kept for signature clarity; target always wins
    target_workspace_id: str,
    agent_id_map: Mapping[str, str],
    recipe_id_map: Optional[Mapping[str, str]] = None,
    workflow_id_map: Optional[Mapping[str, str]] = None,
) -> str:
    """Unconditionally bind a durable-memory namespace to ``target_workspace_id`` and remap
    known agent/recipe/workflow segments (falling back to workspace scope if unmapped)."""
    base = f"mem:{target_workspace_id}"
    if not namespace or not isinstance(namespace, str):
        return base
    parts = namespace.split(":")
    if len(parts) < 2 or parts[0] != "mem":
        return base
    segment_maps: Dict[str, Mapping[str, str]] = {
        "agent": agent_id_map,
        "recipe": recipe_id_map or {},
        "workflow": workflow_id_map or {},
    }
    out = ["mem", str(target_workspace_id)]
    idx = 2
    while idx < len(parts):
        seg = parts[idx]
        if seg in segment_maps and idx + 1 < len(parts):
            mapped = segment_maps[seg].get(parts[idx + 1])
            if mapped is None:
                return base
            out.extend([seg, str(mapped)])
            idx += 2
        else:
            out.append(seg)
            idx += 1
    return ":".join(out)


def rewrite_subject_id(subject_id: Optional[str], importer_user_id: Optional[int]) -> Optional[str]:
    """Keep end-user subject tags intact; remap source ``user:<old>`` tags to the importer."""
    if not subject_id or not isinstance(subject_id, str):
        return None
    if subject_id.startswith("user:"):
        return f"user:{importer_user_id}" if importer_user_id is not None else None
    return subject_id


def _safe_strength(raw: Any) -> float:
    try:
        val = float(1.0 if raw is None else raw)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(val):
        return 1.0
    return max(0.0, min(val, 10.0))


def _mapped_agent_int(raw_agent: Any, agent_id_map: Mapping[str, str]) -> int:
    if raw_agent is None:
        return 0
    mapped = agent_id_map.get(str(raw_agent))
    return int(mapped) if mapped and str(mapped).isdigit() else 0


def _new_durable_store() -> Any:
    from modules.memory.durable_store import DurableMemoryStore

    return DurableMemoryStore()


def _new_field_store() -> Any:
    from modules.context.adapters.vector_field import VectorFieldSharedContext

    return VectorFieldSharedContext()


async def _add_one_durable(
    store: Any, line: Mapping[str, Any], *, source_workspace_id: str,
    target_workspace_id: str, importer_user_id: Optional[int], agent_id_map: Mapping[str, str],
    recipe_id_map: Mapping[str, str], workflow_id_map: Mapping[str, str],
) -> str:
    text = line.get("text")
    if not isinstance(text, str) or not text.strip():
        return "skipped"
    ns = rewrite_namespace(
        line.get("namespace"), source_workspace_id, target_workspace_id,
        agent_id_map, recipe_id_map=recipe_id_map, workflow_id_map=workflow_id_map,
    )
    subj = rewrite_subject_id(line.get("subject_id"), importer_user_id)
    raw_meta = line.get("metadata") if isinstance(line.get("metadata"), Mapping) else {}
    meta = scrubbed(dict(raw_meta))
    try:
        res = await store.add(
            messages=[{"role": "user", "content": text}], user_id=ns, metadata=meta,
            workspace_id=str(target_workspace_id), subject_id=subj,
        )
    except Exception:  # noqa: BLE001 — per-item resilience so one memory never aborts the batch
        logger.warning("[workspace-move] durable memory import failed for ws=%s", target_workspace_id, exc_info=True)
        return "failed"
    if isinstance(res, Mapping) and res.get("success") is False:
        return "skipped" if res.get("skipped") else "failed"
    return "imported"


async def _import_durable_async(
    lines: Iterable[Mapping[str, Any]], *, source_workspace_id: str,
    target_workspace_id: str, importer_user_id: Optional[int], agent_id_map: Mapping[str, str],
    recipe_id_map: Mapping[str, str], workflow_id_map: Mapping[str, str],
) -> Dict[str, Any]:
    store = _new_durable_store()
    if not getattr(store, "enabled", True):
        return {"status": "skipped", "reason": "qdrant_disabled", "imported": 0, "skipped": 0, "failed": 0}
    counts = {"imported": 0, "skipped": 0, "failed": 0}
    for line in lines:
        bucket = await _add_one_durable(
            store, line, source_workspace_id=source_workspace_id,
            target_workspace_id=target_workspace_id, importer_user_id=importer_user_id,
            agent_id_map=agent_id_map, recipe_id_map=recipe_id_map, workflow_id_map=workflow_id_map,
        )
        counts[bucket] += 1
    return {"status": "succeeded", **counts}


async def _add_one_room_field(
    room_field: Any, line: Mapping[str, Any], *, target_workspace_id: str,
    agent_id: int, mapped_room: str,
) -> str:
    from modules.context.adapters.room_field import KIND_FINDING, RoomFieldEntry

    entry = RoomFieldEntry(
        room_id=mapped_room, workspace_id=target_workspace_id,
        key=str(line["key"]), value=str(line["value"]),
        kind=str(line.get("kind") or KIND_FINDING), agent_id=agent_id,
        strength=_safe_strength(line.get("strength")),
    )
    try:
        ready = await room_field.ready(entry)
        await room_field.put(ready)
        return "imported"
    except Exception:  # noqa: BLE001 — per-item resilience
        logger.warning("[workspace-move] room field memory import failed", exc_info=True)
        return "failed"


async def _add_one_workspace_field(
    store: Any, line: Mapping[str, Any], *, target_workspace_id: str,
    importer_user_id: Optional[int], agent_id: int,
) -> str:
    prov = {
        "workspace_id": target_workspace_id,
        "subject_id": rewrite_subject_id(line.get("subject_id"), importer_user_id),
        "mission_id": None,
        "task_id": None,
    }
    try:
        await store.inject(
            context_id=f"workspace:{target_workspace_id}", key=str(line["key"]), value=str(line["value"]),
            agent_id=agent_id, strength=_safe_strength(line.get("strength")), provenance=prov,
        )
        return "imported"
    except Exception:  # noqa: BLE001 — per-item resilience
        logger.warning("[workspace-move] field memory import failed", exc_info=True)
        return "failed"


async def _import_field_async(
    lines: Iterable[Mapping[str, Any]], *, target_workspace_id: str,
    importer_user_id: Optional[int], agent_id_map: Mapping[str, str], chat_id_map: Mapping[str, str],
) -> Dict[str, Any]:
    store = _new_field_store()
    room_field: Any = None
    counts = {"imported": 0, "skipped": 0, "failed": 0}
    for line in lines:
        if not (isinstance(line.get("key"), str) and line["key"] and isinstance(line.get("value"), str)):
            counts["skipped"] += 1
            continue
        agent_id = _mapped_agent_int(line.get("agent_id"), agent_id_map)
        room_id = line.get("room_id")
        if room_id is not None:
            mapped_room = chat_id_map.get(str(room_id))
            if not mapped_room:
                counts["skipped"] += 1
                continue
            if room_field is None:
                from modules.context.adapters.room_field import RoomField

                room_field = RoomField(store)
            bucket = await _add_one_room_field(
                room_field, line, target_workspace_id=target_workspace_id,
                agent_id=agent_id, mapped_room=str(mapped_room),
            )
        else:
            bucket = await _add_one_workspace_field(
                store, line, target_workspace_id=target_workspace_id,
                importer_user_id=importer_user_id, agent_id=agent_id,
            )
        counts[bucket] += 1
    return {"status": "succeeded", **counts}


def _run_coro(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def import_memories(
    durable_lines: Iterable[Mapping[str, Any]],
    field_lines: Iterable[Mapping[str, Any]],
    *,
    source_workspace_id: UUID | str,
    target_workspace_id: UUID | str,
    importer_user_id: Optional[int],
    agent_id_map: Mapping[str, str],
    chat_id_map: Mapping[str, str],
    recipe_id_map: Optional[Mapping[str, str]] = None,
    workflow_id_map: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Import durable and field memories from the archive; safe when Qdrant is off."""
    if not memory_available():
        return {
            "durable": {"status": "skipped", "reason": "qdrant_disabled", "imported": 0, "skipped": 0, "failed": 0},
            "field": {"status": "skipped", "reason": "qdrant_disabled", "imported": 0, "skipped": 0, "failed": 0},
        }
    durable = _run_coro(_import_durable_async(
        durable_lines, source_workspace_id=str(source_workspace_id),
        target_workspace_id=str(target_workspace_id), importer_user_id=importer_user_id,
        agent_id_map=agent_id_map, recipe_id_map=recipe_id_map or {}, workflow_id_map=workflow_id_map or {},
    ))
    field = _run_coro(_import_field_async(
        field_lines, target_workspace_id=str(target_workspace_id),
        importer_user_id=importer_user_id, agent_id_map=agent_id_map, chat_id_map=chat_id_map,
    ))
    return {"durable": durable, "field": field}


__all__ = ["import_memories", "rewrite_namespace", "rewrite_subject_id"]
