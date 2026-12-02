"""PRD-289 Wave 1 (§5.6, US-106): a platform call made in a room's turn reads as the room and acts for the asker.

An agent answers a mention in front of everyone in the room. Its turn is marked (``core.security.room_turn``),
and the platform executor reads the mark, never a parameter the model can write:

* **Kept out of a room** (``kept_to_the_room`` on ``PlatformActionExecutor.execute``), refused with a sentence
  before any gate or card: the calls that write memory (what is said in a room stays in the room) and the
  calls that read or act on one person's own things, which the room has no one to read for: their memories
  and standing rules, the resume of their recent work, what Auto did for them, their brief, their follow-ups.
* **Not started from a room** (``STARTS_WORK_ELSEWHERE``): work that would run later, or as another agent's
  run, outside this turn and with no room's mark (a scheduled task, a Watch, a Mission, a Playbook run or
  timer, a ticket filed, handed, moved or re-opened for an agent, a heartbeat, a HARNESS run), refused the same
  way, with ``NOT_STARTED_HERE``: until room-born work runs under the room's rule, it is started in a
  person's own chat.
* **Read as no one** (``read_as_the_room`` in ``_server_params``): a call that reads more for the person
  driving the turn than for anyone else (a card's send-backs, ``platform_get_task``; the chat history,
  ``platform_search_chat_history``, which reads the room itself by the mark) is handed no person.
* **A memory search** sees no private memory (``seen_in_a_room``): a room turn has no viewer, so a private
  row is visible to no one in it (``modules.memory.injection_filter.visible_to_viewer``).
* **Actions follow the asker.** Every other call keeps the person the turn was run for, the asker, as its
  driving user with their super-admin flag: the admin gates judge the asker, never the room's creator or
  another member.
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
# Work that runs later, or as another agent's run, outside this turn and the room's rule.
STARTS_WORK_ELSEWHERE = frozenset({
    "platform_schedule_task", "platform_create_watch", "platform_create_mission", "platform_execute_playbook",
    "platform_schedule_playbook", "platform_create_task",
    # a ticket handed to, moved for or re-opened for an agent starts that agent's run
    "platform_assign_task", "platform_update_task", "platform_update_task_status",
    # a Mission's plan approved, resumed or re-planned runs its agents
    "platform_approve_mission", "platform_resume_mission", "platform_replan_mission", "platform_update_mission_plan",
    # an agent's heartbeat, a HARNESS run, a blog post (which starts a Mission)
    "platform_configure_agent_heartbeat", "platform_harness_trigger", "platform_create_blog_post",
})
# An edit that sets a Playbook's timer starts its runs later, as platform_schedule_playbook does.
SCHEDULED_BY_AN_EDIT = frozenset({"platform_update_playbook"})
SCHEDULE_PARAMS = ("schedule_config", "schedule")
READ_AS_NO_ONE = frozenset({"platform_get_task", "platform_search_chat_history"})
PERSON_PARAMS = ("_driving_user_id", "_driving_super_admin", "_user_id")
NOT_IN_A_ROOM = ("That can't be done in a room: a room keeps no memory, and one person's own memories, rules, "
                 "brief, follow-ups and recent work are not read in front of everyone. Nothing ran. Ask in a "
                 "personal chat instead.")
NOT_IN_A_ROOM_REASON = "it is not done in a room, so nothing ran"
NOT_READ_HERE = ("The Knowledge Graph's communities are not read in a room: their summaries describe documents "
                 "the room may not read. Nothing ran. Use the graph's search, neighbours or paths instead.")
NOT_STARTED_HERE = "That cannot be started from a room yet. Ask me in your own chat."

Execute = Callable[..., Awaitable[Dict[str, Any]]]


def _sets_a_timer(action_name: str, params: Any) -> bool:
    """Whether the call is an edit that sets a Playbook's timer."""
    return action_name in SCHEDULED_BY_AN_EDIT and isinstance(params, dict) and any(
        params.get(name) is not None for name in SCHEDULE_PARAMS)


def refused_in_a_room(action_name: str, params: Any = None) -> bool:
    """Whether ``action_name`` (with ``params``) is refused on the turn running now (a room's)."""
    if not in_a_room_turn():
        return False
    refused = KEPT_OUT_OF_A_ROOM | NOT_READ_IN_A_ROOM | STARTS_WORK_ELSEWHERE
    return action_name in refused or _sets_a_timer(action_name, params)


def _said_for(action_name: str) -> str:
    """The sentence a refused call answers with."""
    if action_name in NOT_READ_IN_A_ROOM:
        return NOT_READ_HERE
    if action_name in STARTS_WORK_ELSEWHERE | SCHEDULED_BY_AN_EDIT:
        return NOT_STARTED_HERE
    return NOT_IN_A_ROOM


def kept_to_the_room(execute: Execute) -> Execute:
    """Wrap ``PlatformActionExecutor.execute``: in a room's turn, a call ``refused_in_a_room`` is refused before
    anything else runs."""
    @functools.wraps(execute)
    async def wrapped(self: Any, action_name: str, params: Any, caller_context: Any = None) -> Dict[str, Any]:
        if refused_in_a_room(action_name, params):
            from modules.tools.execution.owner_reasons import refused

            return refused(_said_for(action_name), NOT_IN_A_ROOM_REASON)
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


__all__ = ["KEPT_OUT_OF_A_ROOM", "NOT_IN_A_ROOM", "NOT_READ_HERE", "NOT_READ_IN_A_ROOM", "NOT_STARTED_HERE",
           "READ_AS_NO_ONE", "SCHEDULED_BY_AN_EDIT", "STARTS_WORK_ELSEWHERE", "kept_to_the_room", "read_as_the_room",
           "refused_in_a_room", "seen_in_a_room", "the_askers_words"]
