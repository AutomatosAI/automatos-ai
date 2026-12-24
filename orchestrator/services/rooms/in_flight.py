"""Which post's turns Stop reaches, and whether a room is answering now (PRD-289 Wave 1, §5.3, US-105).

* **A post's turns** run under their own key in the turn registry (``services.chat_turns``):
  ``post_key(room_id, message_id)``, the room's id and the person's message's. Two posts in one room are two
  keys, so Stop reaches the post it names, and a post still waiting for the room is stopped as one running.
* **The room is answering** while one of its posts holds the room's lock for an agent's turn
  (``services.rooms.turns.holding_the_room``): the room's id is marked here, in this process, and by the
  registry's in-flight marker for every worker, and cleared when the turn lets the lock go.
  ``room_in_flight`` reads the mark of this process; the route reads the registry's as well.

* **A product's agent post** (PRD-303 §5.6) runs its whole turn from the route's worker thread, waiting there for
  the room's lock. So that many posts to one busy room cannot each hold a thread of the pool until their wait runs
  out, a room has at most one agent post waiting or running in this process (``take_agent_post``): another is
  answered "busy" at once, and the product tries again with the same ``Idempotency-Key``.

The room's lock in the session queue stays keyed by the room (``{workspace}:{room}``); the one every worker shares is
``services.rooms.room_lock``.
"""
from __future__ import annotations

import threading
from typing import Any, FrozenSet

POST_KEY = "{room_id}:{message_id}"

_answering: FrozenSet[str] = frozenset()
_agent_posts: FrozenSet[str] = frozenset()
_agent_posts_lock = threading.Lock()  # agent posts are taken from the threadpool's threads: one check-and-take


def post_key(room_id: Any, message_id: Any) -> str:
    """The turn registry's key for one post's turns in a room."""
    return POST_KEY.format(room_id=room_id, message_id=message_id)


def mark_answering(room_id: str) -> None:
    """The room is answering: one of its posts holds the room's lock."""
    global _answering
    _answering = _answering | {str(room_id)}


def clear_answering(room_id: str) -> None:
    """The room's lock is let go."""
    global _answering
    _answering = _answering - {str(room_id)}


def room_in_flight(room_id: Any) -> bool:
    """Whether a post holds the room's lock in this process now."""
    return str(room_id) in _answering


def take_agent_post(room_id: Any) -> bool:
    """The room's one agent-post place in this process, taken: True; False when another agent post for the room is
    waiting for it or running here now. Give it back with ``free_agent_post``."""
    global _agent_posts
    with _agent_posts_lock:
        if str(room_id) in _agent_posts:
            return False
        _agent_posts = _agent_posts | {str(room_id)}
        return True


def free_agent_post(room_id: Any) -> None:
    """The room's agent-post place given back."""
    global _agent_posts
    with _agent_posts_lock:
        _agent_posts = _agent_posts - {str(room_id)}


__all__ = ["POST_KEY", "clear_answering", "free_agent_post", "mark_answering", "post_key", "room_in_flight",
           "take_agent_post"]
