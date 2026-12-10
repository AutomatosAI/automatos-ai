"""PRD-206 Q7: which of a workspace's memories a reader may see. One rule for the REST reads
(``GET /api/memory``, ``GET /api/memory/search``) and the platform actions that read memory
(``platform_search_memory``, ``platform_browse_memories``, ``platform_get_memory_stats``).

- A memory marked ``scope: private`` is its owner's: it is read only by the person its
  ``metadata.owner`` names (``user:<users.id>``, ``injection_filter.visible_to_viewer``). Every
  other memory is read by every reader. An owner or admin of the workspace reads the same as any
  member: the workspace's memories and their own private ones.
- A reader who is no known person (an agent's background run, a caller whose principal names no
  ``users`` row) reads no private memory.
- A product's server key reads only memories no audience limits and none private to a person
  (PRD-274 W1).

Both sides name the person by the integer ``users.id``: the REST route resolves its principal to
it (``caller_user_pk``: an integer id passes through, a Clerk id names its row); the platform
executor injects it as ``_driving_user_id`` from the server-built caller context
(``core.security.driving_user``). ``subject_of`` turns either into the ``user:<id>`` subject a
memory's owner is stored as.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from core.auth.clerk_person import clerk_person_row
from core.auth.dependencies import RequestContext
from core.auth.server_key_gate import is_server_key
from core.security.memory_audience import audience_of
from modules.memory.forget import subject_of
from modules.memory.injection_filter import visible_to_viewer

logger = logging.getLogger(__name__)

Memory = Dict[str, Any]


def readable_by_person(rows: List[Memory], user_pk: Any) -> List[Memory]:
    """The memories the person with ``users.id`` ``user_pk`` may read; with no person (None, or
    anything that is not an id), only those private to no one. A new list."""
    viewer = subject_of(user_pk)
    return [m for m in rows if visible_to_viewer(m, viewer)]


def readable_by_a_key(rows: List[Memory]) -> List[Memory]:
    """What a server key may read: no memory an audience limits and none private to a person."""
    return [m for m in rows if not audience_of(m) and visible_to_viewer(m, None)]


def caller_user_pk(db: Session, ctx: RequestContext) -> Optional[int]:
    """Resolve the authenticated principal to the INTEGER ``users.id``.

    ``ctx.user.id`` on the Clerk path is the Clerk STRING, never usable as ``users.id`` (the #513
    lesson). An already-integer id (local edition) passes through; otherwise the row its Clerk
    user ID names (``core.auth.clerk_person``). None when unresolvable.
    """
    user = getattr(ctx, "user", None)
    if user is None:
        return None
    uid = getattr(user, "id", None)
    if isinstance(uid, int):
        return uid
    clerk = getattr(user, "clerk_user_id", None) or (uid if isinstance(uid, str) else None)
    if not clerk:
        return None
    try:
        row = clerk_person_row(db, clerk)
    except Exception:
        logger.warning("[memory_reader] internal user resolution failed", exc_info=True)
        return None
    return int(row[0]) if row else None


async def readable_by_caller(db: Session, ctx: RequestContext, rows: List[Memory]) -> List[Memory]:
    """What a REST caller may read: a server key's rule for a key, else the person's rule for the
    ``users.id`` the principal resolves to (no private memory when it resolves to none)."""
    if is_server_key(ctx):
        return readable_by_a_key(rows)
    user_pk = await run_in_threadpool(caller_user_pk, db, ctx)
    return readable_by_person(rows, user_pk)


__all__ = ["caller_user_pk", "readable_by_a_key", "readable_by_caller", "readable_by_person"]
