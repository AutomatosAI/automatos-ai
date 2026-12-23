"""PRD-299 wave 4 (memory): what a server key's turn writes and deletes through the end-user actions.

A key holding ``memory:write`` records an end user's consent and stores, deletes and erases their memories, as
``/api/memory/end-users`` lets it (``services.end_user_memory``). On a server key's turn:

- **What a key records is the key's** (W1): a stored fact carries ``written_by``, the turn's ``sdk:<key id>``
  (``written_by``), and a consent record names the key (``api_key_id``, ``the_keys_id``), each from the
  turn's own key, never from a parameter. The platform's own metadata names (``owner``, ``stated_by``,
  ``written_by``) are taken off what the call sends (``without_server_keys``).
- **A key's fact weighs no more than any other, and every agent may read it** (W2): a fact private to a person
  (``metadata.scope: private``), a pin, an importance, a provenance that says the platform checked it
  (``source_type: platform_verified``) and an audience are each refused by name (``key_store_refusal``), as
  ``platform_store_memory`` refuses them for a key. Pins and importance are the owner's choice of what weighs
  more in recall, and an audience the owner's choice of which agents read a fact. A key can read back every fact
  it stores.
- **A delete and an erase wait for a person** (W3: they cannot be undone): each asks for confirmation in the
  registry. Before anybody is asked, the call is put to ``key_rule``
  (``modules.tools.execution.key_pre_ask``): the end user must be one of the key's workspace, and a delete must
  name a fact the key may delete (``services.end_user_memory.forgettable_fact``: in their namespace, no audience,
  private to no one but them). A store that cannot be read refuses with ``RULE_UNREAD``, and nobody is asked.
  An end user whose erase has already started may be asked about again: the erase finishes it. The handler
  holds the same rule again on the run after the yes (the service checks it).
- **The card names what will go** (``card_targets``), on every turn: for a delete, the fact's text (cut to the
  card's length) and its end user; for an erase, the end user and how many of their conversations go with them.
  On a turn ``key_rule`` did not read the fact for (a person's chat), the card reads it itself, from the end
  user's own memory in this workspace and only when this turn may read it (``readable``); a read that fails
  names the ids alone.

Every other turn records nothing as a key's.
"""
from __future__ import annotations

import logging
from contextvars import ContextVar
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from modules.tools.discovery.end_user_callers import DELETE, ERASE
from modules.tools.discovery.end_user_params import END_USER_ID, MEMORY_ID, METADATA, end_user_id_refusal, \
    memory_id_refusal

logger = logging.getLogger(__name__)

NO_AUDIENCE = ("A key does not set a fact's audience: which agents read a fact is the owner's choice. Store it "
               "without metadata.audience.")
NOT_PRIVATE = ("A key does not store an end user's fact as private: what a key stores is read as every other fact "
               "of theirs is. Store it without metadata.scope private.")
RULE_UNREAD = "The end user's memory could not be read just now, so nobody was asked. Try again later."
ERASE_CARD = "all their memories, their {chats} conversation(s) and their consent record (cannot be undone)"
FACT_NOUN, END_USER_NOUN = "memory", "end user"
PINNED, IMPORTANCE, SOURCE_TYPE, AUDIENCE, SCOPE = "pinned", "importance", "source_type", "audience", "scope"
VERIFIED_SOURCE = "platform_verified"

# The text of the fact a key's delete names, read by ``key_rule`` before the ask, for the card the gate makes
# next in the same call (``card_targets``): (end user, memory id, text).
_fact_read_for_the_card: ContextVar[Optional[Tuple[str, str, str]]] = ContextVar("end_user_fact_card", default=None)


def _server_key_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def written_by() -> Optional[str]:
    """The key a server key's turn stores as (``sdk:<key id>``); None on every other turn."""
    from core.security.surface import server_key_principal

    return server_key_principal()


def the_keys_id() -> Optional[UUID]:
    """The id of the key a server key's turn is made by, for the consent record; None on every other turn."""
    from modules.tools.execution.key_asks import key_id_of

    principal = written_by()
    return key_id_of(principal) if principal else None


def key_store_refusal(params: Dict[str, Any]) -> Optional[str]:
    """On a server key's turn, why a store is refused: its metadata makes the fact private to a person, pins it,
    gives it an importance, says the platform checked it or names an audience (module docstring); None otherwise
    and on every other turn."""
    from modules.tools.discovery.memory_key_writes import NO_IMPORTANCE, NO_PIN, NOT_VERIFIED, PRIVATE_SCOPE

    metadata = params.get(METADATA)
    if not _server_key_turn() or not isinstance(metadata, dict):
        return None
    if str(metadata.get(SCOPE) or "").strip() == PRIVATE_SCOPE:
        return NOT_PRIVATE
    if bool(metadata.get(PINNED)):
        return NO_PIN
    if metadata.get(IMPORTANCE) is not None:
        return NO_IMPORTANCE
    if str(metadata.get(SOURCE_TYPE) or "").strip() == VERIFIED_SOURCE:
        return NOT_VERIFIED
    return NO_AUDIENCE if metadata.get(AUDIENCE) is not None else None


def _text_of(fact: Dict[str, Any]) -> str:
    return str(fact.get("memory") or fact.get("content") or "")


async def _delete_refusal(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Optional[str]:
    """Why a key's delete is refused before the ask (the service's sentences), else None; keeps the fact's text
    for the card."""
    from starlette.concurrency import run_in_threadpool

    from modules.memory.durable_store import _is_point_id
    from services import end_user_memory as service

    said = memory_id_refusal(params)
    if said:
        return said
    end_user_id, memory_id = params[END_USER_ID], str(params[MEMORY_ID])
    if await run_in_threadpool(service.find, db, workspace_id, end_user_id) is None:
        return service.NO_SUCH_END_USER
    if not _is_point_id(memory_id):
        return service.NOT_THIS_KEYS
    fact = await service.forgettable_fact(service.memory_service(), end_user_id,
                                          service.namespace(workspace_id, end_user_id), memory_id)
    if fact is None:
        return service.NOT_THIS_KEYS
    _fact_read_for_the_card.set((end_user_id, memory_id, _text_of(fact)))
    return None


async def _erase_refusal(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Optional[str]:
    from starlette.concurrency import run_in_threadpool

    from services import end_user_memory as service

    said = end_user_id_refusal(params)
    if said:
        return said
    found = await run_in_threadpool(service.find, db, workspace_id, params[END_USER_ID])
    return None if found is not None else service.NO_SUCH_END_USER


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule ``key_pre_ask`` puts a key's delete or erase to before anybody is asked: None when it may be
    asked about, else the refusal that is the call's answer. Fails closed."""
    from api.widget_memory import _MESSAGES
    from services.end_user_memory import EndUserRefused

    try:
        said = await (_delete_refusal if action == DELETE else _erase_refusal)(db, workspace_id, params)
    except EndUserRefused as refused:  # the store is off on this install: its fixed sentence, nobody asked
        return _failed(_MESSAGES.get(refused.said, RULE_UNREAD))
    except Exception:  # noqa: BLE001 — logged; fails closed: nobody is asked about what was not read
        logger.exception("[end-users] a key's %s could not read what it names", action)
        return _failed(RULE_UNREAD)
    return _failed(said) if said else None


def _fact_read_here(workspace_id: Any, end_user_id: str, memory_id: str) -> Optional[str]:
    """The text of the fact a card names when ``key_rule`` did not read it on this call: read from the end user's
    own namespace in this workspace, on the event loop (the gate runs in a route's threadpool thread), and given
    only when this turn may read it (``readable``). None when there is no such fact, or when it cannot be read
    (logged: the card names the ids alone)."""
    from anyio import from_thread

    from modules.memory.durable_store import _is_point_id
    from services import end_user_memory as service

    if not _is_point_id(memory_id):
        return None
    try:
        row = from_thread.run(service.memory_service()._durable.get_one, memory_id,
                              service.namespace(workspace_id, end_user_id))
    except Exception:  # noqa: BLE001 — logged; the card names the fact's id and end user alone
        logger.exception("[end-users] the fact a delete card names could not be read")
        return None
    shown = service.readable([row], _server_key_turn()) if row else []
    return _text_of(shown[0]) if shown else None


def _fact_target(workspace_id: Any, params: Dict[str, Any]) -> List[Any]:
    from modules.tools.execution.subject_targets import NAME_CHARS, Target

    end_user_id, memory_id = params.get(END_USER_ID), str(params.get(MEMORY_ID) or "")
    read = _fact_read_for_the_card.get()
    if read and read[:2] == (end_user_id, memory_id):
        text = read[2]
    else:
        text = _fact_read_here(workspace_id, end_user_id, memory_id)
    return [Target(MEMORY_ID, memory_id, FACT_NOUN, (text or "")[:NAME_CHARS] or None,
                   f"a memory of end user {end_user_id}")]


def _erase_target(db: Any, workspace_id: Any, params: Dict[str, Any]) -> List[Any]:
    from modules.tools.execution.subject_targets import Target
    from services.end_user_memory import their_chat_count

    end_user_id = params.get(END_USER_ID)
    chats = their_chat_count(db, workspace_id, end_user_id)
    return [Target(END_USER_ID, end_user_id, END_USER_NOUN, ERASE_CARD.format(chats=chats),
                   f"end user {end_user_id}")]


def card_targets(db: Any, workspace_id: Any, params: Any, action: Optional[str]) -> List[Any]:
    """What the card of a delete or an erase names (module docstring), as found ``subject_targets.Target``s;
    nothing for any other action, for a call whose end user is not well formed, or when the lookup fails
    (logged: the card is still raised, naming what its parameters say)."""
    if action not in (DELETE, ERASE) or not isinstance(params, dict) or end_user_id_refusal(params):
        return []
    try:
        return _fact_target(workspace_id, params) if action == DELETE else _erase_target(db, workspace_id, params)
    except Exception:  # noqa: BLE001 — logged; the card names the call's own parameters instead
        logger.exception("[end-users] what a %s card names could not be looked up", action)
        return []


__all__ = ["ERASE_CARD", "NOT_PRIVATE", "NO_AUDIENCE", "RULE_UNREAD", "card_targets", "key_rule", "key_store_refusal",
           "the_keys_id", "written_by"]
