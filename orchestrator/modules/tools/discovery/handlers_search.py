"""Search handlers for PlatformActionExecutor — memory search, browse/delete memories, and how a
chat history query becomes its words (the read is chat_history_read's)."""

import asyncio
import logging
from typing import Any, Dict, List, Tuple
from uuid import UUID

from sqlalchemy import func
from sqlalchemy.orm import Session

from modules.tools.discovery.memory_key_reads import readable_by_a_key, reads_as_a_key  # PRD-299 US-103
from modules.tools.discovery.memory_off import (
    MemoryReadFailed, as_read, durable_memory_off_answer, failed_read_answer, off_when_nothing_is_found,
)
from modules.tools.discovery.memory_owner import DRIVER  # the server-injected users.id of who drives the turn
from modules.tools.discovery.room_reads import seen_in_a_room  # PRD-289 §5.6

logger = logging.getLogger(__name__)


# P256-FIX-N15-4 (night 15, F425): platform_search_chat_history found nothing all night. It read the
# chats of the workspace's active members, joined through workspace_members, and the local edition's
# operator has no such row (core/seeds/seed_local_first_run.py writes none), so on local every search
# came back empty; and the chat's own workspace was never checked. It now reads the asking person's
# own chats in this workspace (the server's _driving_user_id, as GET /api/chat/search reads the
# signed-in user's), and finds a message holding every word of the query, in any order.
# P256-FIX-N17-11 (F443): the read itself, by words or by window, and its bounds are
# chat_history_read's; how a query becomes its words stays here, where the chat search began.
CHAT_SEARCH_TERMS = 8          # words of the query matched; the rest are ignored
_TERM_EDGES = " \"'“”‘’.,;:!?()[]{}"
_LIKE_SPECIALS = str.maketrans({"\\": "\\\\", "%": "\\%", "_": "\\_"})
NO_PERSON_CHATS = ("Chat history is searched for the person in the chat, and no person is behind this call: "
                   "nothing was searched.")


def chat_search_terms(query: str) -> List[str]:
    """The query's words (quotes and stops trimmed, LIKE wildcards escaped), at most ``CHAT_SEARCH_TERMS``."""
    words = [word.strip(_TERM_EDGES) for word in query.split()]
    return [word.translate(_LIKE_SPECIALS) for word in words if word][:CHAT_SEARCH_TERMS]


# What a memory tool answers when the store fails: a fixed sentence; the store's own error goes to the log.
MEMORY_SEARCH_FAILED = "Memory search error: the memory service failed."
MEMORY_STORE_UNAVAILABLE = "Memory service unavailable."
# How much of each memory a search answer repeats; how many of the workspace's agents it reads.
MEMORY_CHARS = 150
AGENTS_SEARCHED = 5
AGENT_MEMORIES = 5
# How many memories one browse reads, as GET /api/memory caps a page.
BROWSE_DEFAULT, BROWSE_MAX = 20, 200


def _bounded(raw: Any, default: int, top: int) -> int:
    """A whole number up to ``top``; ``default`` for anything that isn't one."""
    try:
        return min(int(raw if raw is not None else default), top)
    except (TypeError, ValueError):
        return default


@off_when_nothing_is_found("total")  # no embedding provider: memory is off, not empty
async def search_memory(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Search durable memories by query: the workspace's own, then its first agents'.

    F325 (night 9b): a memory that names an agent's report or output as where a fact
    came from is left out, and the answer says how many were
    (modules/memory/agent_sources). PRD-206 Q7: a memory private to a person is read only on a turn
    that person drives (``services.memory_reader``, the rule ``GET /api/memory/search`` reads by)."""
    from modules.memory.agent_sources import agents_document_names, owners_memories
    from modules.memory.unified_memory_service import get_unified_memory_service
    from services.memory_reader import readable_by_person

    query = params.get("query", "").strip()
    if not query:
        return {"success": False, "error": "query parameter is required"}
    limit = _bounded(params.get("limit"), 10, 50)
    try:
        service = get_unified_memory_service()
        if not service.is_durable_configured:
            return durable_memory_off_answer()
        in_tiers, scanned, total_agents = await _memories_in_tiers(db, service, workspace_id, query, limit)
        found = readable_by_person(in_tiers, params.get(DRIVER))
        kept = owners_memories(found, agents_document_names(db, workspace_id))
        return _memory_search_answer(query, kept, limit, (scanned, total_agents), len(found) - len(kept))
    except MemoryReadFailed as failed:  # the service logged the store's error; this names the read
        logger.warning("[PlatformExecutor] Memory search: the store failed the read of %s", failed)
        return await failed_read_answer(service, MEMORY_SEARCH_FAILED)
    except Exception:
        logger.exception("[PlatformExecutor] Memory search failed")
        return {"success": False, "error": MEMORY_SEARCH_FAILED}


async def _memories_in_tiers(db: Session, service: Any, workspace_id: UUID, query: str,
                             limit: int) -> Tuple[List[Dict[str, Any]], int, int]:
    """The workspace's memories, then each of its first agents', each marked with its
    tier; and how many agents were read of how many there are. F189: no model-chosen
    agent_id; the search reads the workspace's own memories as it always could."""
    from core.models.core import Agent

    ws_id = str(workspace_id)
    global_results = as_read(
        await service.search_long_term(workspace_id=ws_id, query=query, limit=limit), "the workspace's memories")
    if reads_as_a_key():  # PRD-299 US-103: the workspace's tier alone, as GET /api/memory/search gives a key
        return [{**m, "_tier": "global"} for m in readable_by_a_key(global_results)], 0, 0
    agents = db.query(Agent.id).filter(Agent.workspace_id == workspace_id).limit(AGENTS_SEARCHED).all()
    total_agents = int(db.query(func.count(Agent.id)).filter(Agent.workspace_id == workspace_id).scalar() or 0)
    batches = await asyncio.gather(*[
        service.search_long_term(workspace_id=ws_id, query=query, agent_id=aid, limit=AGENT_MEMORIES)
        for (aid,) in agents
    ]) if agents else []
    found = [{**m, "_tier": "global"} for m in global_results if isinstance(m, dict)]
    for (aid,), batch in zip(agents, batches):
        found += [{**m, "_tier": f"agent-{aid}"} for m in as_read(batch, f"agent {aid}'s memories") if isinstance(m, dict)]
    return seen_in_a_room(found), len(agents), total_agents  # PRD-289 §5.6: a room's turn has no viewer


def _memory_search_answer(query: str, kept: List[Dict[str, Any]], limit: int, agents_read: Tuple[int, int],
                          left_out: int) -> Dict[str, Any]:
    """The search's answer: the memories kept, for the model and as text."""
    from modules.memory.agent_sources import left_out_note, memory_text

    shown = kept[:limit]
    lines = [f"Memory search for '{query}': {len(kept)} result(s)\n"]
    for i, m in enumerate(shown, 1):
        lines.append(f"{i}. [{m.get('_tier', 'unknown')}] {memory_text(m)[:MEMORY_CHARS]}")
        if m.get("created_at"):
            lines.append(f"   Created: {m.get('created_at')}")
    note = left_out_note(left_out)
    if note:
        lines.append(note["left_out_note"])
    scanned, total_agents = agents_read
    in_global = sum(1 for m in kept if m.get("_tier") == "global")
    return {
        "success": True, "query": query, "total": len(kept),
        "global_count": in_global, "agent_count": len(kept) - in_global,
        "partial": total_agents > scanned, "scanned_agents": scanned, "total_agents": total_agents,
        "results": [{"memory": memory_text(m)[:MEMORY_CHARS], "tier": m.get("_tier", "unknown"),
                     "created_at": m.get("created_at")} for m in shown],
        "formatted": "\n".join(lines),
        **note,
    }


async def _asking_persons_rules(workspace_id: str, params: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """P256-FIX-N14-4: the standing rules of the person the call is made for (the server's
    ``_driving_user_id``), and {} or, when they could not be read, what the answer says of it."""
    from modules.context.sections.memory import owners_rule_rows
    from modules.memory.forget import subject_of

    if reads_as_a_key():  # PRD-299 US-103: a key's turn is no person's, so it reads no one's standing rules
        return [], {}
    try:
        return await owners_rule_rows(workspace_id, subject_of(params.get("_driving_user_id"))), {}
    except Exception:  # noqa: BLE001 — logged; the browse answers without them, and says so
        logger.exception("[N14-4] standing rules not read for platform_browse_memories")
        return [], {"standing_rules_unavailable": True}


@off_when_nothing_is_found("total")  # no embedding provider: memory is off, not empty
async def browse_memories(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Browse/search durable memories. F325 (night 9b): one that names an agent's report
    or output as where a fact came from is left out, and the answer says how many were.
    P256-FIX-N14-4: with no query, the asking person's standing rules come first, each with
    the id platform_delete_memory takes (the same read the prompt's block makes). PRD-206 Q7: a
    memory private to a person is listed only on a turn that person drives (``services.memory_reader``,
    the rule ``GET /api/memory`` reads by)."""
    try:
        from modules.memory.agent_sources import agents_document_names, left_out_note, owners_memories
        from modules.memory.unified_memory_service import get_unified_memory_service
        from services.memory_reader import readable_by_person

        service = get_unified_memory_service()
        ws_id = str(workspace_id)
        limit = max(1, _bounded(params.get("limit"), BROWSE_DEFAULT, BROWSE_MAX))
        query = params.get("query")

        if query:
            results = await service.search_long_term(
                workspace_id=ws_id, query=query, limit=limit,
            )
        else:
            results = await service.get_all_memories(
                workspace_id=ws_id, limit=limit,
            )
        results = as_read(results, "the workspace's memories")
        # PRD-299 US-103: on a key's turn, what GET /api/memory gives a key; PRD-206 Q7: else the person's own
        found = readable_by_person(readable_by_a_key(results), params.get(DRIVER))
        kept = owners_memories(found, agents_document_names(db, workspace_id))
        rules, unread = ([], {}) if query else await _asking_persons_rules(ws_id, params)
        rule_ids = {str(r.get("id")) for r in rules}

        # Normalise to consistent format
        memories = [{
            "id": m.get("id"),
            "content": m.get("memory") or m.get("content", ""),
            "score": m.get("score"),
            "metadata": m.get("metadata") or m.get("metadata_"),
            "created_at": m.get("created_at"),
            **({"standing_rule": True} if str(m.get("id")) in rule_ids else {}),
        } for m in [*rules, *(m for m in kept if str(m.get("id")) not in rule_ids)]]

        return {
            "success": True,
            "memories": memories,
            "total": len(memories),
            "source": "durable_memory",
            "search_query": query,
            **left_out_note(len(found) - len(kept)),
            **unread,
        }
    except MemoryReadFailed as failed:  # the service logged the store's error; this names the read
        logger.warning("[PlatformExecutor] browse_memories: the store failed the read of %s", failed)
        return await failed_read_answer(service, MEMORY_STORE_UNAVAILABLE)
    except Exception:
        logger.exception("[PlatformExecutor] browse_memories failed")
        return {"success": False, "error": MEMORY_STORE_UNAVAILABLE}


async def delete_memory(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Delete a memory by the id platform_browse_memories (or the Memory page) shows, wherever in
    this workspace it was stored. P256-FIX-N14-4: the store reads the point's own namespace (the
    old check looked for the id among the first 500 rows and missed every newer one); a private
    memory is deleted only for its owner (the server's ``_driving_user_id``, never the model's)."""
    from modules.memory.forget import NOT_FOUND_ERROR, forget, subject_of
    from modules.tools.discovery.memory_key_writes import MEMORY_ID_REQUIRED, a_key_may_forget

    memory_id = params.get("memory_id")
    if not memory_id:
        return {"success": False, "error": MEMORY_ID_REQUIRED}
    try:
        from modules.memory.unified_memory_service import get_unified_memory_service

        if not get_unified_memory_service().is_durable_configured:
            return durable_memory_off_answer()
        if not await a_key_may_forget(memory_id, workspace_id):  # PRD-299 US-201: only what the key reads
            return {"success": False, "error": NOT_FOUND_ERROR}
        return await forget(str(memory_id), workspace_id, subject_of(params.get("_driving_user_id")))
    except Exception as e:
        logger.error("[PlatformExecutor] delete_memory failed: %s", e, exc_info=True)
        return {"success": False, "error": MEMORY_STORE_UNAVAILABLE}
