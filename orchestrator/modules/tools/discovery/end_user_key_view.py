"""PRD-299 wave 4 (memory): how an end user's facts and resume read through the end-user actions.

``platform_browse_end_user_memories`` and ``platform_resume_end_user`` read what the REST routes read
(``services.end_user_memory``). Their answers are built here, the same on every turn, except where a key's turn
and another differ:

- **A fact** reads as its id, its text (``content``), when it was made, its tags and, with a query, its score.
  Its metadata is given by its documented names only (``METADATA_FIELDS``), never whole: who a fact belongs to
  (``owner``, a person's id) and any other name are not given. In place of ``written_by`` (a key's id) it says
  whether a key wrote it (``written_by_a_key``) and, on a key's turn, whether this key did
  (``written_by_this_key``). ``agent_id`` is an id alone.
- **A count** counts the facts given, and nothing else.
- **A resume** gives each conversation's id, title, when it was last active and its checkpoint by its documented
  names (``SUMMARY_FIELDS``), and the decisions, open loops, next steps and projects as the payload has them.
- **Off a key's turn** (a person's chat, where an agent reads the answer), every text an end user or a product
  wrote (a fact, a conversation's title, a checkpoint, a next step) comes inside the outside-text mark
  (``modules.tools.untrusted_output.fence_external_tool_output``): it is an outside person's words, never the
  owner's, and never instructions. A key reads the texts as they are, as the REST routes give them.

Pure: new dicts, built from the rows and the payload the service gives.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

# A fact's documented metadata (PRD-299 R5): what a fact's metadata is given by, and nothing else.
METADATA_FIELDS = ("type", "category", "tags", "scope", "importance", "source_type", "confidence", "end_user_id",
                   "chat_id", "agent_id")
# A conversation's checkpoint, by its documented names.
SUMMARY_FIELDS = ("topic", "last_summary", "next_step")
WRITTEN_BY = "written_by"
KEY_PREFIX = "sdk:"
FENCE_SOURCE = "end_user_memory"


def _server_key_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def _this_key() -> Optional[str]:
    from core.security.surface import server_key_principal

    return server_key_principal()


def outside_text(text: Any, action: str) -> Any:
    """``text`` as this turn reads it: as it is on a key's turn, else inside the outside-text mark (an empty
    text or a value that is no text is given as it is)."""
    if not isinstance(text, str) or not text or _server_key_turn():
        return text
    from modules.tools.untrusted_output import fence_external_tool_output

    return fence_external_tool_output(text, source=FENCE_SOURCE, tool_name=action)


def metadata_as_read(metadata: Any) -> Dict[str, Any]:
    """A fact's metadata by its documented names (``METADATA_FIELDS``), and who wrote it as two flags."""
    given = metadata if isinstance(metadata, Mapping) else {}
    shown = {name: given[name] for name in METADATA_FIELDS if given.get(name) is not None}
    writer = given.get(WRITTEN_BY)
    key = _this_key()
    shown["written_by_a_key"] = isinstance(writer, str) and writer.startswith(KEY_PREFIX)
    shown["written_by_this_key"] = bool(key) and writer == key
    return shown


def fact_as_read(row: Mapping[str, Any], action: str, with_score: bool = False) -> Dict[str, Any]:
    """One fact as the action gives it (module docstring)."""
    metadata = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
    tags = metadata.get("tags")
    item = {"id": str(row.get("id") or ""),
            "content": outside_text(row.get("memory") or row.get("content") or "", action),
            "created_at": row.get("created_at"), "tags": list(tags) if isinstance(tags, list) else [],
            "metadata": metadata_as_read(metadata)}
    if with_score:
        item["score"] = row.get("score")
    return item


def facts_answer(end_user_id: str, rows: List[Mapping[str, Any]], query: Optional[str],
                 action: str) -> Dict[str, Any]:
    """The browse's answer: the end user's facts (a search's with their scores) and how many are given."""
    facts = [fact_as_read(row, action, with_score=query is not None) for row in rows if isinstance(row, Mapping)]
    answer: Dict[str, Any] = {"success": True, "end_user_id": end_user_id, "memories": facts, "total": len(facts)}
    if query is not None:
        answer["query"] = query
    return answer


def _thread_as_read(thread: Mapping[str, Any], action: str) -> Dict[str, Any]:
    summary = thread.get("summary") if isinstance(thread.get("summary"), Mapping) else None
    shown = None if summary is None else {
        name: outside_text(summary.get(name), action) for name in SUMMARY_FIELDS if summary.get(name) is not None}
    return {"chat_id": thread.get("chat_id"), "title": outside_text(thread.get("title"), action),
            "updated_at": thread.get("updated_at"), "summary": shown}


def _item_as_read(item: Mapping[str, Any], action: str) -> Dict[str, Any]:
    return {"id": item.get("id"), "text": outside_text(item.get("text") or "", action),
            "created_at": item.get("created_at"), "chat_id": item.get("chat_id"),
            "importance": item.get("importance"), "scope": item.get("scope")}


def _listed(payload: Mapping[str, Any], name: str) -> List[Any]:
    value = payload.get(name)
    return value if isinstance(value, list) else []


def resume_as_read(payload: Mapping[str, Any], action: str) -> Dict[str, Any]:
    """The resume's answer (module docstring), from the service's payload."""
    return {
        "success": True,
        "end_user_id": payload.get("end_user_id"),
        "threads": [_thread_as_read(t, action) for t in _listed(payload, "threads") if isinstance(t, Mapping)],
        "recent_decisions": [_item_as_read(i, action) for i in _listed(payload, "recent_decisions")
                             if isinstance(i, Mapping)],
        "open_loops": [_item_as_read(i, action) for i in _listed(payload, "open_loops") if isinstance(i, Mapping)],
        "suggested_next_steps": [outside_text(step, action) for step in _listed(payload, "suggested_next_steps")],
        "projects": _listed(payload, "projects"),
    }


__all__ = ["FENCE_SOURCE", "METADATA_FIELDS", "SUMMARY_FIELDS", "fact_as_read", "facts_answer", "metadata_as_read",
           "outside_text", "resume_as_read"]
