"""PRD-299 US-201 (memory): what a server key's turn writes to the workspace's memory through the memory tools.

A key holding ``memory:write`` stores and deletes the workspace's memory as ``POST /api/memory`` lets it store
(api/widget_memory.py, PRD-274 Wave 1). A key has no person and no agent, so on its turn:

- **``platform_store_memory`` stores in the workspace's shared tier only** (``mem:{ws}``). The executor never
  gives the call an owner, a chat or an agent (it strips ``_user_id``, ``_origin_chat_id``, ``_driving_user_id``
  and ``agent_id``, and a key's caller context names none), so the memory is no person's and no standing rule.
  A call asking for a person's private tier (``scope: private``) is refused with a plain sentence, and so is a
  pin (the owner's choice, which doubles a memory's weight in every recall), an ``importance`` (the owner's
  choice of what weighs more in recall: a key's memory takes the default) and a provenance that says a person
  said it or the platform checked it (``source_type: platform_verified``). An ``evidence_uri`` is at most
  ``EVIDENCE_URI_MAX`` characters. What it stores carries
  ``written_by``, the key's ``sdk:<key id>`` from the turn (``server_key_principal``), as the REST route's
  writes do: never from a parameter. It is recalled as any memory is, labelled as stored through a key
  (``modules.context.earlier_conversations``), never as the owner's words.
- **``platform_delete_memory`` deletes only a memory the key reads**: one in the workspace's shared tier, no
  audience limits and private to no person (``memory_key_reads.a_key_may_read``), not retired, and no person's
  standing rule (one shared with the workspace included: a rule is its person's to forget). Anything else (an
  agent's tier, a person's private memory or rule, another workspace's) answers exactly as a memory that does
  not exist, and is left as it is.

On a key's turn a memory's text is at most ``MEMORY_TEXT_MAX`` characters, the bound ``POST /api/memory`` sets
for the same key. When the memory service fails, a key is answered a fixed sentence (``what_a_key_is_told``:
``MEMORY_NOT_SAVED`` for a store, ``MEMORY_UNAVAILABLE`` for a browse or a delete) and the detail goes to the
log. Every other turn stores as before, and a widget's turn reaches neither tool
(``core.security.widget_scopes``).
"""
from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Dict, Optional

from sqlalchemy.orm import Session

Handler = Callable[[Session, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

# The bound POST /api/memory sets on a memory's text (MemoryCreate.content).
MEMORY_TEXT_MAX = 10_000
TOO_LONG = (f"A memory is at most {MEMORY_TEXT_MAX:,} characters. Store the fact itself, in a sentence or two; "
            "a longer text belongs in a document.")
SHARED_ONLY = ("A key stores memories in the workspace's shared memory only: leave scope out or set it to "
               "workspace. A memory private to a person is stored by that person.")
NO_PIN = "A key cannot pin a memory: pinning is the owner's choice. Store it without pinned."
NO_IMPORTANCE = ("A key does not set a memory's importance: what weighs more in recall is the owner's choice. "
                 "Store it without importance.")
# A web address longer than this is refused for a key's evidence_uri (the length browsers and servers commonly
# accept for a URL).
EVIDENCE_URI_MAX = 2_048
EVIDENCE_TOO_LONG = f"A memory's evidence_uri is at most {EVIDENCE_URI_MAX:,} characters."
NOT_VERIFIED = ("A key's memory is never recorded as checked by the platform or said by a person: leave "
                "source_type out, or use claude_reports, current_status or inference.")
MEMORY_ID_REQUIRED = "memory_id is required"
MEMORY_UNREAD = "Memory could not be read just now, so nothing was asked or deleted. Try again later."
MEMORY_NOT_SAVED = "Memory NOT saved: the memory service could not store it just now. Try again later."
MEMORY_UNAVAILABLE = "Memory is unavailable just now. Try again later."
PRIVATE_SCOPE = "private"
VERIFIED_SOURCE = "platform_verified"


def _server_key_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def beyond_the_bound(params: Dict[str, Any]) -> Optional[str]:
    """Why a memory's text is refused for its length, or None."""
    content = params.get("content")
    return TOO_LONG if content is not None and len(str(content)) > MEMORY_TEXT_MAX else None


def key_store_refusal(params: Dict[str, Any]) -> Optional[str]:
    """On a server key's turn, why the store is refused: a text or an evidence_uri past its bound, a person's
    private tier, a pin, an importance, or a provenance that says a person said it; None otherwise and on every
    other turn."""
    if not _server_key_turn():
        return None
    too_long = beyond_the_bound(params)
    if too_long:
        return too_long
    if params.get("evidence_uri") is not None and len(str(params["evidence_uri"])) > EVIDENCE_URI_MAX:
        return EVIDENCE_TOO_LONG
    if str(params.get("scope") or "").strip() == PRIVATE_SCOPE:
        return SHARED_ONLY
    if bool(params.get("pinned")):
        return NO_PIN
    if params.get("importance") is not None:
        return NO_IMPORTANCE
    if str(params.get("source_type") or "").strip() == VERIFIED_SOURCE:
        return NOT_VERIFIED
    return None


def stores_as_the_key(handler: Handler) -> Handler:
    """Wrap ``store_memory``: on a server key's turn a text or an evidence_uri past its bound, and a call naming
    another tier, a pin, an importance or a person's provenance, is refused before anything is stored. Every
    other turn passes through."""
    @functools.wraps(handler)
    async def wrapped(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        given = params or {}
        refusal = key_store_refusal(given)
        if refusal:
            return {"success": False, "error": refusal}
        return await handler(db, workspace_id, given)
    return wrapped


def what_a_key_is_told(detail: str, fixed: str) -> str:
    """What a failed memory call answers: on a server key's turn the fixed sentence ``fixed`` (the caller logs
    the detail); on any other turn ``detail``, as before."""
    return fixed if _server_key_turn() else detail


def written_by_the_key() -> Dict[str, str]:
    """The metadata that records a server key's turn's write as the key's (``written_by: sdk:<key id>``, as
    ``POST /api/memory`` records it); empty on every other turn."""
    from core.security.surface import server_key_principal
    from modules.memory.injection_filter import WRITTEN_BY_KEY

    principal = server_key_principal()
    return {WRITTEN_BY_KEY: principal} if principal else {}


async def a_key_may_forget(memory_id: Any, workspace_id: Any) -> bool:
    """Whether the delete may go on: on a server key's turn only for a memory the key reads (in the
    workspace's shared tier, no audience, private to no one, not retired) and no person's standing rule (a
    rule is its person's to forget); on any other turn always, as before. A store that cannot be read raises (the handler answers that memory is unavailable)."""
    if not _server_key_turn():
        return True
    from modules.memory.injection_filter import is_standing_rule
    from modules.memory.retired import is_retired
    from modules.memory.unified_memory_service import get_unified_memory_service
    from modules.tools.discovery.memory_key_reads import a_key_may_read

    service = get_unified_memory_service()
    shared = service.namespace(str(workspace_id)).workspace()
    row = await service._durable.get_one(str(memory_id), shared)
    return isinstance(row, dict) and not (is_retired(row) or is_standing_rule(row)) and a_key_may_read(row)


async def forget_refusal_before_the_ask(workspace_id: Any, params: Dict[str, Any]) -> Optional[str]:
    """On a server key's turn, why a delete is refused before a person is asked about it: it names no memory,
    or one the key may not forget (answered as a memory that does not exist), or the store could not be read
    (logged; the key is told only that). None when the delete may go on to its approval."""
    import logging

    from modules.memory.forget import NOT_FOUND_ERROR

    memory_id = params.get("memory_id")
    if not memory_id:
        return MEMORY_ID_REQUIRED
    try:
        return None if await a_key_may_forget(memory_id, workspace_id) else NOT_FOUND_ERROR
    except Exception:  # noqa: BLE001 — logged; fails closed: nothing is asked about a memory that was not read
        logging.getLogger(__name__).exception("[memory] a key's delete could not read the memory it names")
        return MEMORY_UNREAD


__all__ = ["EVIDENCE_TOO_LONG", "EVIDENCE_URI_MAX", "MEMORY_ID_REQUIRED", "MEMORY_NOT_SAVED", "MEMORY_TEXT_MAX",
           "MEMORY_UNAVAILABLE", "MEMORY_UNREAD", "NOT_VERIFIED", "NO_IMPORTANCE", "NO_PIN", "SHARED_ONLY",
           "TOO_LONG", "a_key_may_forget", "beyond_the_bound", "forget_refusal_before_the_ask", "key_store_refusal",
           "stores_as_the_key", "what_a_key_is_told", "written_by_the_key"]
