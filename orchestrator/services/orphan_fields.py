"""Mission field memory that no Mission owns any more: finding it, and removing it.

Every Mission's field lives in one Qdrant collection, its points marked with their ``field_id``. A field is
an orphan only when all of this holds; anything in doubt is kept:

* its id is one a Mission's field is given (a UUID). What a workspace import wrote is kept under
  ``workspace:<id>``, and is never looked at;
* no Mission names it, running, ended or archived (``load_referenced_field_ids``);
* its newest point is over an hour old. A new field's first point is written before the Mission that names
  it is saved.

The collection is read to its end before the database is, so a field made meanwhile is not a candidate, and
nothing is deleted until both reads have succeeded. The coordinator sweeps hourly;
``scripts/nuke_orphan_field_collections.py`` applies the same rule by hand.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import Any, Callable, Dict, List, Mapping, Set
from uuid import UUID

from sqlalchemy.orm import Session

from services.coordinator_db_steps import load_referenced_field_ids

logger = logging.getLogger(__name__)

PAGE = 1000  # points per scroll request
SETTLED_AFTER = timedelta(hours=1)  # how old a field's newest point is before the field can be an orphan
LEGACY_DROPS_PER_SWEEP = 20
LEGACY_PREFIX = "field_"  # one collection per Mission, before the shared one
_JUST_NOW = datetime.max.replace(tzinfo=timezone.utc)  # a point whose age cannot be read counts as new


def _is_a_missions_field(field_id: Any) -> bool:
    """Whether ``field_id`` is an id ``create_context`` gives: a UUID in its usual form."""
    try:
        return isinstance(field_id, str) and str(UUID(field_id)) == field_id
    except ValueError:
        return False


def _written_at(payload: Mapping[str, Any]) -> datetime:
    try:
        at = datetime.fromisoformat(payload.get("created_at"))
    except (TypeError, ValueError):
        return _JUST_NOW
    return at if at.tzinfo else at.replace(tzinfo=timezone.utc)


async def _newest_writes(client: Any, collection: str) -> Dict[str, datetime]:
    """Every Mission field with a point in ``collection``, and when its newest point was written. Raises when
    a page cannot be read."""
    newest: Dict[str, datetime] = {}
    offset: Any = None
    while True:
        points, offset = await client.scroll(
            collection_name=collection, limit=PAGE, offset=offset,
            with_payload=["field_id", "created_at"], with_vectors=False,
        )
        for payload in (point.payload or {} for point in points):
            field_id = payload.get("field_id")
            if _is_a_missions_field(field_id):
                at = _written_at(payload)
                newest[field_id] = max(newest.get(field_id, at), at)
        if not points or offset is None:
            return newest


async def find_orphan_field_ids(client: Any, collection: str, load_owned: Callable[[], Set[str]]) -> List[str]:
    """The fields in ``collection`` that no Mission owns, sorted. ``load_owned`` reads the ids that are owned;
    it runs on a worker thread, after the collection was read. Raises when either read fails."""
    settled_before = datetime.now(timezone.utc) - SETTLED_AFTER
    newest = await _newest_writes(client, collection)
    settled = {field_id for field_id, at in newest.items() if at < settled_before}
    if not settled:
        return []
    return sorted(settled - await asyncio.to_thread(load_owned))


async def _drop_legacy_collections(client: Any, shared: str) -> None:
    """Drop up to ``LEGACY_DROPS_PER_SWEEP`` of the old one-per-Mission collections. One that fails is logged
    and tried again at the next sweep."""
    try:
        found = await client.get_collections()
    except Exception:  # the sweep of the shared collection does not depend on this listing
        logger.exception("[OrphanFields] the Qdrant collections could not be listed")
        return
    legacy = [c.name for c in found.collections if c.name.startswith(LEGACY_PREFIX) and c.name != shared]
    for name in legacy[:LEGACY_DROPS_PER_SWEEP]:
        try:
            await client.delete_collection(name)
            logger.info("[OrphanFields] dropped the legacy collection %s", name)
        except Exception:  # the others still go
            logger.exception("[OrphanFields] the legacy collection %s could not be dropped", name)


async def sweep_orphan_fields(field: Any, db: Session) -> None:
    """Delete the field memory no Mission owns, and the old one-per-Mission collections. ``field`` is the
    shared context; one that is not kept in Qdrant has nothing to sweep. Raises, with no field deleted, when
    the collection or the database cannot be read."""
    from modules.context.adapters.vector_field import SHARED_COLLECTION, VectorFieldSharedContext

    adapter = getattr(field, "_inner", field)  # the instrumentation wraps the adapter
    if not isinstance(adapter, VectorFieldSharedContext):
        return
    client = adapter._client
    await _drop_legacy_collections(client, SHARED_COLLECTION)
    if not await client.collection_exists(SHARED_COLLECTION):
        return
    orphans = await find_orphan_field_ids(client, SHARED_COLLECTION, partial(load_referenced_field_ids, db))
    for field_id in orphans:
        await adapter.destroy_context(field_id)  # logs a delete that fails; the next sweep finds it again
    if orphans:
        logger.info("[OrphanFields] removed the points of %d field(s) no Mission owns", len(orphans))
