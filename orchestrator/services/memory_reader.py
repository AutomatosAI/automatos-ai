"""PRD-206 Q7: which of a workspace's memories a reader may see. One rule for the REST reads
(``GET /api/memory``, ``GET /api/memory/search``, and the Memory page's ``/api/v1/memory/browse``
and ``/stats/recent``) and the platform actions that read memory (``platform_search_memory``,
``platform_browse_memories``, ``platform_get_memory_stats``).

- A memory marked ``scope: private`` is its owner's: it is read only by the person its
  ``metadata.owner`` names (``user:<users.id>``, ``injection_filter.visible_to_viewer``). Every
  other memory is read by every reader. An owner or admin of the workspace reads the same as any
  member: the workspace's memories and their own private ones.
- A reader who is no known person (an agent's background run, a caller whose principal names no
  ``users`` row) reads no private memory.
- A product's server key reads only memories no audience limits and none private to a person
  (PRD-274 W1).

Both sides name the person by the integer ``users.id``: a REST route resolves its principal to it
from what the request itself is bound to (``caller_user_pk``: an integer id, the id a lane carries
in its own claims, the row a Clerk user ID names; never the row an email alone names); the
platform executor injects it as ``_driving_user_id`` from the server-built caller context
(``core.security.driving_user``). ``subject_of`` turns either into the ``user:<id>`` subject a
memory's owner is stored as.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from core.auth.clerk_person import clerk_person_row
from core.auth.dependencies import RequestContext
from core.auth.principal import claimed_user_pk
from core.auth.server_key_gate import is_server_key
from core.security.memory_audience import audience_of
from modules.memory.forget import subject_of
from modules.memory.injection_filter import visible_to_viewer

logger = logging.getLogger(__name__)

Memory = Dict[str, Any]
MayRead = Callable[[Memory], bool]


def readable_by_person(rows: List[Memory], user_pk: Any) -> List[Memory]:
    """The memories the person with ``users.id`` ``user_pk`` may read; with no person (None, or
    anything that is not an id), only those private to no one. A new list."""
    viewer = subject_of(user_pk)
    return [m for m in rows if visible_to_viewer(m, viewer)]


def _a_key_may_read(memory: Memory) -> bool:
    """A server key reads no memory an audience limits and none private to a person."""
    return not audience_of(memory) and visible_to_viewer(memory, None)


def caller_user_pk(db: Session, ctx: RequestContext) -> Optional[int]:
    """The caller's INTEGER ``users.id``, from what the request itself is bound to: an integer id,
    the id the local, device and session lanes carry in their own claims
    (``core.auth.principal.claimed_user_pk``), or the row a Clerk user ID names.

    Narrower than ``core.auth.principal.resolve_user_pk`` on purpose: that one goes on to the row
    an email names, and an email alone never names the reader of a private memory. None when the
    principal names no person, and when the read fails: a caller who cannot be resolved reads no
    private memory.
    """
    user = getattr(ctx, "user", None)
    if user is None:
        return None
    uid = getattr(user, "id", None)
    if isinstance(uid, int) and not isinstance(uid, bool):
        return uid
    claimed = claimed_user_pk(ctx)
    if claimed is not None:
        return claimed
    clerk = getattr(user, "clerk_user_id", None) or (uid if isinstance(uid, str) else None)
    if not clerk:
        return None
    try:
        row = clerk_person_row(db, clerk)
    except Exception:
        logger.warning("[memory_reader] the caller's users.id could not be read", exc_info=True)
        return None
    return int(row[0]) if row else None


async def caller_reads(db: Session, ctx: RequestContext) -> MayRead:
    """The test a REST caller's read puts each memory to: a server key's rule for a key, else the
    person's rule for the ``users.id`` the principal resolves to (no private memory when it
    resolves to none)."""
    if is_server_key(ctx):
        return _a_key_may_read
    viewer = subject_of(await run_in_threadpool(caller_user_pk, db, ctx))
    return lambda memory: visible_to_viewer(memory, viewer)


async def readable_by_caller(db: Session, ctx: RequestContext, rows: List[Memory]) -> List[Memory]:
    """``rows`` narrowed to what a REST caller may read (``caller_reads``). A new list."""
    may_read = await caller_reads(db, ctx)
    return [m for m in rows if may_read(m)]


__all__ = ["caller_reads", "caller_user_pk", "readable_by_caller", "readable_by_person"]
