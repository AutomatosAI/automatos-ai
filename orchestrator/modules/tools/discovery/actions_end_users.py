"""PRD-299 wave 4 (memory): the end-user actions, for a product's end users and their memories.

An end user is a person a product built on this workspace serves, named by the product's own id for them
(``end_user_id``); their facts live in their own memory, which the workspace's memory actions never reach. These
six actions do what ``/api/memory/end-users`` does (``handlers_end_users``, ``services.end_user_memory``), for a
server key (``memory:read`` to read, ``memory:write`` for the rest) and for a person of the workspace in their
own chat whose role holds the REST route's member permission (``end_user_callers``). A delete and an erase
cannot be undone, so each asks for confirmation.
"""
from __future__ import annotations

from typing import Any, Dict

from core.models.end_users import END_USER_ID_MAX

from .action_registry import ActionDefinition, ActionRegistry
from .end_user_params import (LIST_LIMIT_MAX, MEMORY_ID_MAX, MEMORY_TEXT_MAX, METADATA_JSON_MAX, QUERY_MAX,
                              RETENTION_MAX_DAYS, TAG_MAX, TAGS_MAX)

_END_USER_ID = {"type": "string", "maxLength": END_USER_ID_MAX,
                "description": f"The product's own id for the person: 1 to {END_USER_ID_MAX} letters, digits or "
                               ". _ : @ -."}


def _object(properties: Dict[str, Any], *required: str) -> Dict[str, Any]:
    return {"type": "object", "properties": {"end_user_id": _END_USER_ID, **properties},
            "required": ["end_user_id", *required]}


_BROWSE = _object({
    "query": {"type": "string", "maxLength": QUERY_MAX,
              "description": "Optional. Search their facts and the workspace's for this. Left out: list their own."},
    "limit": {"type": "integer", "minimum": 1, "maximum": LIST_LIMIT_MAX,
              "description": "At most this many. Default 50 without a query (most 200), 20 with one (most 100)."},
})
_STORE = _object({
    "content": {"type": "string", "maxLength": MEMORY_TEXT_MAX, "description": "The fact, in a sentence or two."},
    "tags": {"type": "array", "maxItems": TAGS_MAX, "items": {"type": "string", "maxLength": TAG_MAX},
             "description": "Optional labels."},
    "metadata": {"type": "object", "description": f"Optional, at most {METADATA_JSON_MAX:,} characters as JSON. "
                                                  "owner, stated_by and written_by are set by the platform."},
}, "content")
_CONSENT = _object({
    "consent": {"type": "boolean", "description": "Must be true: the product has the person's consent."},
    "retention_days": {"type": "integer", "minimum": 1, "maximum": RETENTION_MAX_DAYS,
                       "description": "Days their memories are kept. Not with keep_until_erased."},
    "keep_until_erased": {"type": "boolean",
                          "description": "True: kept until they are erased. Not with retention_days."},
}, "consent")
_DELETE = _object({"memory_id": {"type": "string", "maxLength": MEMORY_ID_MAX,
                                 "description": "The fact's id, as platform_browse_end_user_memories shows it."}},
                  "memory_id")


def _register_reads(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_browse_end_user_memories", category="memory", parameters=_BROWSE, permission_level="read",
        description=("Read what is remembered about one end user of a product: a person a product built on this "
                     "workspace serves, named by the product's own id for them (end_user_id). With no query: "
                     "their own facts, newest first. With a query: their facts and the workspace's shared facts "
                     "that match, each with a score, and never another end user's. Not for the workspace's own "
                     "memory: use platform_browse_memories or platform_search_memory for that."),
        tags=["memory", "end users", "read"],
        examples=["what do we remember about customer shopper-7", "search end user player-9's memory for refunds"],
    ))
    registry.register(ActionDefinition(
        name="platform_resume_end_user", category="memory", parameters=_object({}), permission_level="read",
        description=("Where one end user of a product left off: their most recent conversations (title, when, "
                     "and each one's checkpoint summary), plus the decisions, open loops and next steps in their "
                     "facts and the workspace's, never another end user's. Name the person by the product's own "
                     "id for them (end_user_id). For a person of this workspace, use platform_resume_context."),
        tags=["memory", "end users", "resume", "read"],
        examples=["where did customer shopper-7 leave off", "resume end user learner-12"],
    ))


def _register_writes(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_store_end_user_memory", category="memory", parameters=_STORE, permission_level="write",
        description=("Remember one fact about an end user of a product, in that person's own memory, which only "
                     "their conversations and the product read. Their consent must be on record first: record it "
                     "with platform_record_end_user_consent. Store the fact itself in a sentence or two. Never "
                     "store secrets, passwords or card numbers. For the workspace's own memory, use "
                     "platform_store_memory."),
        tags=["memory", "end users", "store", "write"], examples=["remember that shopper-7 prefers evening delivery"],
    ))
    registry.register(ActionDefinition(
        name="platform_record_end_user_consent", category="memory", parameters=_CONSENT, permission_level="write",
        description=("Record that a product has an end user's consent to be remembered, and how long their memories "
                     "are kept. Do this before storing anything about them. retention_days sets the days "
                     "(1-3650); keep_until_erased true keeps them until they are erased: send one or the other, "
                     "never both. Leave both out to keep what is recorded, or, for a new end user, to take the "
                     "product's default. Consent cannot be withdrawn here: to forget a person, use "
                     "platform_erase_end_user."),
        tags=["memory", "end users", "consent", "write"], examples=["record consent for end user shopper-7"],
    ))
    registry.register(ActionDefinition(
        name="platform_delete_end_user_memory", category="memory", parameters=_DELETE,
        permission_level="destructive", requires_confirmation=True,
        description=("Permanently delete one fact from an end user's own memory, by the id "
                     "platform_browse_end_user_memories shows. It never touches another end user's facts or the "
                     "workspace's. This cannot be undone. To forget the person entirely, use "
                     "platform_erase_end_user."),
        tags=["memory", "end users", "delete", "destructive"], examples=["delete that memory of shopper-7"],
    ))
    registry.register(ActionDefinition(
        name="platform_erase_end_user", category="memory", parameters=_object({}), permission_level="destructive",
        requires_confirmation=True,
        description=("Erase an end user of a product completely (a data-protection erasure): every fact in their "
                     "memory, their conversations and their sessions, then their consent record. This cannot be "
                     "undone. If an earlier erase stopped part-way, calling this again finishes it. To remove one "
                     "fact only, use platform_delete_end_user_memory."),
        tags=["memory", "end users", "erase", "destructive"], examples=["erase end user shopper-7 (GDPR request)"],
    ))


def register_end_user_actions(registry: ActionRegistry) -> None:
    """Register the six end-user actions: two reads, two writes, and the delete and erase, which ask first."""
    _register_reads(registry)
    _register_writes(registry)
