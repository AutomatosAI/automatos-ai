"""PRD-289 Wave 1 (§5.6, US-106): a platform call made in a room's turn reads as the room and acts for the asker.

An agent answers a mention in front of everyone in the room. Its turn is marked (``core.security.room_turn``),
and the platform executor reads the mark, never a parameter the model can write:

* **Kept out of a room** (``kept_to_the_room`` on ``PlatformActionExecutor.execute``), refused with a sentence
  before any gate or card: the calls that write memory (what is said in a room stays in the room) and the
  calls that read or act on one person's own things, which the room has no one to read for: their memories
  and standing rules, the resume of their recent work, what Auto did for them, their brief, their follow-ups.
* **Read as no one** (``read_as_the_room`` in ``_server_params``): a call that reads more for the person
  driving the turn than for anyone else (a card's send-backs, ``platform_get_task``; the chat history,
  ``platform_search_chat_history``, which reads the room itself by the mark) is handed no person.
* **A memory search** sees no private memory (``seen_in_a_room``): a room turn has no viewer, so a private
  row is visible to no one in it (``modules.memory.injection_filter.visible_to_viewer``).
* **Actions follow the asker.** Every other call keeps the person the turn was run for, the asker, as its
  driving user with their super-admin flag: the admin gates judge the asker, never the room's creator or
  another member. A watch or a scheduled task made in a room's turn records the room as its chat and the
  answering agent as its owner (``_carried_from_the_chat``, ``exec_platform``'s ``_agent_id``).
* **The owner's words are the asker's.** The rules that judge a call by what the person it is made for said in
  the chat (``handlers_board_task_review.owner_words``: the owner's review, the calls that follow the owner's
  words) read the asker's own messages in the room, never another member's (``the_askers_words``).
"""
from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Tuple

from core.security.room_turn import current_room_turn, in_a_room_turn

KEPT_OUT_OF_A_ROOM = frozenset({
    # memory writes: what is said in a room stays in the room
    "platform_store_memory", "platform_delete_memory", "platform_checkpoint_thread",
    # one person's own things: no one in the room is the person they belong to
    "platform_browse_memories", "platform_resume_context", "platform_my_actions", "platform_get_brief",
    "platform_schedule_follow_up", "platform_list_follow_ups", "platform_cancel_follow_up",
})
# The graph's communities: their titles and summaries describe documents a room may not read.
NOT_READ_IN_A_ROOM = frozenset({"platform_graph_communities"})
READ_AS_NO_ONE = frozenset({"platform_get_task", "platform_search_chat_history"})
PERSON_PARAMS = ("_driving_user_id", "_driving_super_admin", "_user_id")
NOT_IN_A_ROOM = ("That can't be done in a room: a room keeps no memory, and one person's own memories, rules, "
                 "brief, follow-ups and recent work are not read in front of everyone. Nothing ran. Ask in a "
                 "personal chat instead.")
NOT_IN_A_ROOM_REASON = "it is not done in a room, so nothing ran"
NOT_READ_HERE = ("The Knowledge Graph's communities are not read in a room: their summaries describe documents "
                 "the room may not read. Nothing ran. Use the graph's search, neighbours or paths instead.")

Execute = Callable[..., Awaitable[Dict[str, Any]]]


def refused_in_a_room(action_name: str) -> bool:
    """Whether ``action_name`` is refused on the turn running now (a room's)."""
    return in_a_room_turn() and action_name in KEPT_OUT_OF_A_ROOM | NOT_READ_IN_A_ROOM


def kept_to_the_room(execute: Execute) -> Execute:
    """Wrap ``PlatformActionExecutor.execute``: in a room's turn, a call in ``KEPT_OUT_OF_A_ROOM`` is refused
    before anything else runs."""
    @functools.wraps(execute)
    async def wrapped(self: Any, action_name: str, params: Any, caller_context: Any = None) -> Dict[str, Any]:
        if refused_in_a_room(action_name):
            from modules.tools.execution.owner_reasons import refused

            said = NOT_READ_HERE if action_name in NOT_READ_IN_A_ROOM else NOT_IN_A_ROOM
            return refused(said, NOT_IN_A_ROOM_REASON)
        return await execute(self, action_name, params, caller_context)
    return wrapped


def read_as_the_room(action_name: str, params: Any) -> Any:
    """``params`` for the handler: in a room's turn, a call in ``READ_AS_NO_ONE`` carries no person."""
    if not (in_a_room_turn() and action_name in READ_AS_NO_ONE and isinstance(params, dict)):
        return params
    return {key: value for key, value in params.items() if key not in PERSON_PARAMS}


def the_askers_words(chat_id: Any) -> Tuple[Any, ...]:
    """The conditions ``handlers_board_task_review.owner_words`` reads a chat's ``user`` messages under, as the
    words of the person the call is made for. In the room's own turn: the asker's messages alone, never another
    member's. Anywhere else, a room's messages are no one's words (none is read): a personal chat reads as
    before."""
    from sqlalchemy import exists

    from core.models.core import Chat, Message
    from core.models.rooms import CHAT_KIND_ROOM

    turn = current_room_turn()
    if turn is not None and str(turn.room_id) == str(chat_id):
        return (Message.author_user_id == turn.asker_id,)
    return (~exists().where(Chat.id == Message.chat_id, Chat.kind == CHAT_KIND_ROOM),)


def seen_in_a_room(memories: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``memories`` as a room's turn may read them: in a room, no private row (no viewer); else unchanged."""
    kept = list(memories)
    if not in_a_room_turn():
        return kept
    from modules.memory.injection_filter import visible_to_viewer

    return [memory for memory in kept if visible_to_viewer(memory, None)]


__all__ = ["KEPT_OUT_OF_A_ROOM", "NOT_IN_A_ROOM", "NOT_READ_HERE", "NOT_READ_IN_A_ROOM", "READ_AS_NO_ONE",
           "kept_to_the_room", "read_as_the_room", "refused_in_a_room", "seen_in_a_room", "the_askers_words"]
