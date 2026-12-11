"""PRD-299 US-301 (socials): what a server key reads of a Socials post.

A server key holding ``socials:read`` reads the workspace's posts through ``platform_get_social_post``
and ``platform_list_social_posts``, as an agent's tools read them, less what says which person did
something and what a person wrote. A post records people: ``created_by`` and ``approved_by`` hold a
member's sign-in id or email (``api/socials.py`` ``_actor``), and each ``review_log`` entry names its
maker in ``by`` and may carry that maker's ``comment`` (a reviewer's request for changes, a reject
reason, an approval note). A key has no person, so on a server key's turn:

- ``created_by`` and ``approved_by`` are left out;
- an entry that says an agent made it (``by`` is ``agent`` or ``agent:<id>``, ``handlers_socials._agent``)
  or a server key (``sdk:<key id>``) is kept whole;
- every other entry gives what was decided and when (``DECISION_KEYS``), never who and never a comment.
  That is a person's entry, and the platform's own as well: a member's id or email cannot be told from
  the name a platform job writes by its shape, so neither gives its maker or its words;
- the post's ``render`` block and what it still needs are read from that history, so a comment an entry
  no longer gives is not given there either.

The status, the times, the approval's time and the receipts are the post's own and stay. Every other
turn reads a post exactly as before (``social_post_results.read_view`` and ``social_post_list.listed``
over ``SocialPost.to_dict``).
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping

from modules.tools.discovery.agent_made_by import KEY_PREFIX
from modules.tools.discovery.handlers_socials import AGENT_ACTOR

PERSON_FIELDS = ("created_by", "approved_by")
REVIEW_LOG = "review_log"
RENDER = "render"
STATUS = "status"
MAKER = "by"
AGENT_PREFIX = f"{AGENT_ACTOR}:"
# What an entry made by anyone but an agent or a key gives: what was decided, and when.
DECISION_KEYS = ("at", "action", "gives_up_at", "scheduled_for", "planned_for", "timezone", "fields", "channels")


def reads_as_a_server_key() -> bool:
    """The turn is a server key's: nobody's, so no person is named to it."""
    from core.security.surface import server_key_turn

    return server_key_turn()


def kept_whole(entry: Mapping[str, Any]) -> bool:
    """The entry says an agent or a server key made it."""
    maker = entry.get(MAKER)
    return isinstance(maker, str) and (maker == AGENT_ACTOR or maker.startswith((AGENT_PREFIX, KEY_PREFIX)))


def entry_as_a_key_reads(entry: Mapping[str, Any]) -> Dict[str, Any]:
    """One history entry as a server key reads it: whole when an agent or a key made it, else what was
    decided and when."""
    if kept_whole(entry):
        return dict(entry)
    return {key: entry[key] for key in DECISION_KEYS if key in entry}


def post_as_a_key_reads(post: Mapping[str, Any]) -> Dict[str, Any]:
    """A post (``SocialPost.to_dict``) as a server key reads it: no person's id or email, its history
    as ``entry_as_a_key_reads`` gives it, and its render's state read from that history."""
    from core.social_render_state import render_block

    log = [entry_as_a_key_reads(entry) for entry in post.get(REVIEW_LOG) or [] if isinstance(entry, Mapping)]
    kept = {key: value for key, value in post.items() if key not in PERSON_FIELDS}
    return {**kept, REVIEW_LOG: log, RENDER: render_block(post.get(STATUS), log)}


def read_for_this_turn(post: Mapping[str, Any]) -> Dict[str, Any]:
    """``platform_get_social_post``'s post: ``read_view`` of it, and on a server key's turn of what a key
    reads of it, with neither person field."""
    from modules.tools.discovery.social_post_results import read_view

    if not reads_as_a_server_key():
        return read_view(post)
    view = read_view(post_as_a_key_reads(post))
    return {key: value for key, value in view.items() if key not in PERSON_FIELDS}


def posts_for_this_turn(posts: Iterable[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """``platform_list_social_posts``' posts before they become rows: as they are, and on a server key's
    turn as a key reads each."""
    found = list(posts)
    if not reads_as_a_server_key():
        return found
    return [post_as_a_key_reads(post) for post in found]


__all__ = ["DECISION_KEYS", "entry_as_a_key_reads", "kept_whole", "post_as_a_key_reads", "posts_for_this_turn",
           "read_for_this_turn", "reads_as_a_server_key"]
