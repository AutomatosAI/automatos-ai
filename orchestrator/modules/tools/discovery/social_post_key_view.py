"""PRD-299 US-301 (socials): what a server key reads of a Socials post.

A server key holding ``socials:read`` reads the workspace's posts through ``platform_get_social_post``
and ``platform_list_social_posts``, as an agent's tools read them, less what says which person did
something, what a person wrote and what a renderer, a channel or an outside service raised. A post records
people: ``created_by`` and ``approved_by`` hold a member's sign-in id or email (``api/socials.py``
``_actor``), and each ``review_log`` entry names its maker in ``by`` and may carry that maker's
``comment`` (a reviewer's request for changes, a reject reason, an approval note). A key has no person,
so on a server key's turn:

- ``created_by`` and ``approved_by`` are left out;
- an entry that ends a render or a publish in failure (``FAILURE_ACTIONS``), whoever made it, gives what
  was decided and when (``DECISION_KEYS``), and ``by`` when an agent or a key made it: never its comment
  (the failure's stored text) and never the renderer's report;
- an entry an agent made (``by`` is ``agent`` or ``agent:<id>``, ``handlers_socials._agent``) gives its
  agent's display name (``agent``) and its ``comment`` ("Drafted by <name>.") only to a key that also
  holds ``agents:read``, as every other read gives an agent's name; everything else of it stays: ``by``
  with the agent's id, and what the agent asks the owner (``questions``, ``warnings``, ``fields``);
- an entry a server key made (``sdk:<key id>``) is kept whole;
- every other entry gives what was decided and when, never who and never a comment. That is a person's
  entry, and the platform's own as well: a member's id or email cannot be told from the name a platform
  job writes by its shape, so neither gives its maker or its words;
- the post's ``render`` block and what it still needs are read from that history, so a comment an entry
  no longer gives is not given there either (a failed render reads ``failed`` with ``why`` None);
- every field that holds a stored failure's text (``STORED_FAILURES``: a channel target's error, the
  composer's preview error, an AI-options slot's error), on the post and on an entry it keeps, gives one
  fixed sentence in its place.

``history_for_this_turn`` hands that history rule to the plan's slot lines
(``social_plan_slots``), so a slot's why is read from the same history a post's own read gives.

The status, the times, the approval's time and the receipts are the post's own and stay. Every other
turn reads a post exactly as before (``social_post_results.read_view`` and ``social_post_list.listed``
over ``SocialPost.to_dict``).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

from core.social_render_state import RENDER_FAILED
from modules.tools.discovery.agent_made_by import KEY_PREFIX
from modules.tools.discovery.handlers_socials import AGENT_ACTOR

PERSON_FIELDS = ("created_by", "approved_by")
REVIEW_LOG = "review_log"
RENDER = "render"
STATUS = "status"
MAKER = "by"
ACTION = "action"
TARGETS, PREVIEW, FOOTAGE = "targets", "preview", "footage"
AGENT_PREFIX = f"{AGENT_ACTOR}:"
PUBLISH_FAILED_ACTION = "publish_failed"  # modules/socials/service.py ACTION_PUBLISH_FAILED
# The entries whose comment is a failure's stored text: a render that failed, a publish that sent nothing.
FAILURE_ACTIONS = (RENDER_FAILED, PUBLISH_FAILED_ACTION)
# What an agent's entry gives only to a key that also holds agents:read: the agent's name and its words.
AGENT_WORDS = ("agent", "comment")
# What an entry made by anyone but an agent or a key gives: what was decided, and when.
DECISION_KEYS = ("at", "action", "gives_up_at", "scheduled_for", "planned_for", "timezone", "fields", "channels")

PUBLISH_FAILED = "Publishing to this channel failed."
PREVIEW_FAILED = "The preview of this post could not be made."
OPTIONS_FAILED = "The AI options for this slot could not be made."
ON_THE_BLOCK, ON_EACH_RECORD = "block", "each"
# Every field of a post (or of an entry it keeps) that holds a stored failure's text: its block, whether the
# field is on the block itself or on each of its records (a list, or a mapping by slot), the field, and the
# sentence a key reads in its place. Field names: SocialPostTarget.to_dict, modules/socials/preview.py,
# modules/socials/ai_options.py ERROR_KEY.
STORED_FAILURES = (
    (TARGETS, ON_EACH_RECORD, "error", PUBLISH_FAILED),
    (PREVIEW, ON_THE_BLOCK, "error", PREVIEW_FAILED),
    (FOOTAGE, ON_EACH_RECORD, "options_error", OPTIONS_FAILED),
)

History = List[Dict[str, Any]]


def reads_as_a_server_key() -> bool:
    """The turn is a server key's: nobody's, so no person is named to it."""
    from core.security.surface import server_key_turn

    return server_key_turn()


def _reads_agents() -> bool:
    """The key also holds ``agents:read``, so it reads an agent's name."""
    from core.auth.scopes import AGENTS_READ
    from core.security.surface import key_reads

    return key_reads(AGENTS_READ)


def _maker(entry: Mapping[str, Any]) -> str:
    maker = entry.get(MAKER)
    return maker if isinstance(maker, str) else ""


def made_by_an_agent(entry: Mapping[str, Any]) -> bool:
    """The entry says an agent made it."""
    maker = _maker(entry)
    return maker == AGENT_ACTOR or maker.startswith(AGENT_PREFIX)


def made_by_a_key(entry: Mapping[str, Any]) -> bool:
    """The entry says a server key made it."""
    return _maker(entry).startswith(KEY_PREFIX)


def _record_as_read(record: Any, field: str, sentence: str) -> Any:
    """``record`` with a stored failure's text in ``field`` as ``sentence``, in a new dict; else as it is."""
    if not isinstance(record, Mapping) or not record.get(field):
        return record
    return {**record, field: sentence}


def _block_as_read(block: Any, where: str, field: str, sentence: str) -> Any:
    """One block of ``STORED_FAILURES`` as a key reads it."""
    if where == ON_THE_BLOCK:
        return _record_as_read(block, field, sentence)
    if isinstance(block, list):
        return [_record_as_read(record, field, sentence) for record in block]
    if isinstance(block, Mapping):
        return {name: _record_as_read(record, field, sentence) for name, record in block.items()}
    return block


def stored_failures_as_read(holder: Mapping[str, Any]) -> Dict[str, Any]:
    """The blocks of ``holder`` (a post, or a history entry) that can hold a stored failure's text, each as a
    key reads it, under its own name; nothing for a block ``holder`` does not carry."""
    return {block: _block_as_read(holder[block], where, field, sentence)
            for block, where, field, sentence in STORED_FAILURES if block in holder}


def _decided(entry: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: entry[key] for key in DECISION_KEYS if key in entry}


def entry_as_a_key_reads(entry: Mapping[str, Any]) -> Dict[str, Any]:
    """One history entry as a server key reads it (the module note), in a new dict."""
    by_an_agent, by_a_key = made_by_an_agent(entry), made_by_a_key(entry)
    if entry.get(ACTION) in FAILURE_ACTIONS:
        return {**_decided(entry), **({MAKER: entry[MAKER]} if by_an_agent or by_a_key else {})}
    if by_a_key or (by_an_agent and _reads_agents()):
        return {**entry, **stored_failures_as_read(entry)}
    if by_an_agent:
        kept = {key: value for key, value in entry.items() if key not in AGENT_WORDS}
        return {**kept, **stored_failures_as_read(kept)}
    return _decided(entry)


def history_as_a_key_reads(review_log: Any) -> History:
    """A post's ``review_log`` as a server key reads it: each entry as ``entry_as_a_key_reads`` gives it."""
    return [entry_as_a_key_reads(entry) for entry in review_log or [] if isinstance(entry, Mapping)]


def history_for_this_turn() -> Optional[Callable[[Any], History]]:
    """How this turn reads a post's history where only a reader is handed on (the plan's slot lines):
    ``history_as_a_key_reads`` on a server key's turn; None on any other turn, which reads it as stored."""
    return history_as_a_key_reads if reads_as_a_server_key() else None


def post_as_a_key_reads(post: Mapping[str, Any]) -> Dict[str, Any]:
    """A post (``SocialPost.to_dict``) as a server key reads it: no person's id or email, its history
    as ``entry_as_a_key_reads`` gives it, its render's state read from that history, and every stored
    failure's text as one fixed sentence (``STORED_FAILURES``)."""
    from core.social_render_state import render_block

    log = history_as_a_key_reads(post.get(REVIEW_LOG))
    kept = {key: value for key, value in post.items() if key not in PERSON_FIELDS}
    return {**kept, **stored_failures_as_read(post), REVIEW_LOG: log, RENDER: render_block(post.get(STATUS), log)}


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


__all__ = ["DECISION_KEYS", "FAILURE_ACTIONS", "OPTIONS_FAILED", "PREVIEW_FAILED", "PUBLISH_FAILED", "STORED_FAILURES",
           "entry_as_a_key_reads", "history_as_a_key_reads", "history_for_this_turn", "made_by_a_key",
           "made_by_an_agent", "post_as_a_key_reads", "posts_for_this_turn", "read_for_this_turn",
           "reads_as_a_server_key", "stored_failures_as_read"]
