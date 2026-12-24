"""The sign-in schemes a toolkit offers, as the synced catalogue holds them."""
from __future__ import annotations

import logging
from typing import List

logger = logging.getLogger(__name__)


def catalogued_auth_schemes(app_slug: str) -> List[str]:
    """The toolkit's schemes from the synced catalogue, on a session of its own.

    ``[]`` when the catalogue does not hold the toolkit, lists no scheme for it or
    cannot be read: the caller then asks Composio.
    """
    # Imported here: the client is also loaded by scripts that open no database.
    from sqlalchemy.exc import SQLAlchemyError

    from core.database.database import SessionLocal
    from core.models.composio_cache import ComposioAppCache

    try:
        with SessionLocal() as db:
            row = db.query(ComposioAppCache.auth_schemes).filter(ComposioAppCache.app_name == app_slug.upper()).first()
    except SQLAlchemyError:
        logger.exception("Could not read %s's sign-in schemes from the catalogue", app_slug)
        return []
    return [str(scheme) for scheme in (row[0] if row else None) or []]
