"""The daily check of every workspace's saved keys (PRD-287 R4, US-103).

The daily model-list job (``services.model_catalog_scheduler``) runs this after the lists. Each active
key not checked for ``MODEL_KEY_RECHECK_AFTER_HOURS`` (so at most once a day, and never again soon
after a person's Test) is checked once, as Test checks it, and its state written by the rules for a
check nobody watches (``key_refusals.check_and_record``): only a provider that refuses the key itself
writes ``refused``, and an unreachable provider writes nothing.

* Where a call would read no workspace's key (an install model lock, or ``WORKSPACE_KEYS_ALLOWED`` off),
  none is read here either: the one rule, ``key_resolver.own_keys_readable``.
* Each key is checked in a session of its own, so a slow provider holds no transaction open over the
  others, and one that fails is logged and the rest are still checked.
* The key is never logged; a log line names the row's id and provider only.
"""
from __future__ import annotations

import logging
from collections import Counter
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import text

logger = logging.getLogger(__name__)

UNCHANGED = "unchanged"
FAILED = "failed"

# The keys due a check: switched on, and not checked since the cut-off. A system job: it reads every
# workspace's rows, and each write names the row and its workspace (``key_refusals._WRITE_STATE``).
_DUE = text(
    "SELECT id, workspace_id FROM user_api_keys WHERE is_active IS TRUE "
    "AND (checked_at IS NULL OR checked_at < :cutoff) ORDER BY id"
)


def check_workspace_keys(now: Optional[datetime] = None) -> Dict[str, int]:
    """Check every key that is due, and answer how many ended in each state (``unchanged`` when the
    check proved nothing, ``failed`` when it could not run). Blocking: run it off the event loop."""
    from config import config
    from core.llm.key_resolver import own_keys_readable

    if not own_keys_readable():
        logger.info("[key-check] no workspace's key is read on this install (a model lock, or keys kept to it)")
        return {}
    cutoff = (now or datetime.utcnow()) - timedelta(hours=int(config.MODEL_KEY_RECHECK_AFTER_HOURS))
    outcomes = Counter(_check_one(key_id, workspace_id) for key_id, workspace_id in _due_keys(cutoff))
    logger.info("[key-check] the daily check of workspaces' keys: %s", dict(outcomes))
    return dict(outcomes)


def _due_keys(cutoff: datetime) -> List[Tuple[int, Any]]:
    from core.database.database import SessionLocal

    db = SessionLocal()
    try:
        return [(row.id, row.workspace_id) for row in db.execute(_DUE, {"cutoff": cutoff})]
    finally:
        db.close()


def _check_one(key_id: int, workspace_id: Any) -> str:
    """Check one key in a session of its own; never raises."""
    from core.database.database import SessionLocal
    from core.llm import key_refusals
    from core.models.core import UserApiKey

    db = SessionLocal()
    try:
        row = (db.query(UserApiKey)
               .filter(UserApiKey.id == key_id, UserApiKey.workspace_id == workspace_id,
                       UserApiKey.is_active.is_(True))
               .first())
        if row is None:  # removed or switched off since the list was read
            return UNCHANGED
        return key_refusals.check_and_record(db, row) or UNCHANGED
    except Exception:  # noqa: BLE001 — logged; the other keys are still checked
        db.rollback()
        logger.exception("[key-check] the daily check of key %s failed", key_id)
        return FAILED
    finally:
        db.close()


__all__ = ["FAILED", "UNCHANGED", "check_workspace_keys"]
