"""The daily check of every workspace's saved keys (PRD-287 R4, US-103).

The daily model-list job (``services.model_catalog_scheduler``) runs this after the lists. Each active
key not checked for ``MODEL_KEY_RECHECK_AFTER_HOURS`` (so at most once a day, and never again soon
after a person's Test) is checked once, as Test checks it, and its state written by the rules for a
check nobody watches (``key_refusals.check_and_record``): only a provider that refuses the key itself
writes ``refused``, and an unreachable provider, or a check past its deadline, writes nothing.

* Where a call would read no workspace's key (an install model lock, or ``WORKSPACE_KEYS_ALLOWED`` off),
  none is read here either: the one rule, ``key_resolver.own_keys_readable``.
* Only a key a call can use is checked: its workspace's "use my key" switch for its provider
  (``byok_overrides``, as ``key_resolver.switched_on_providers`` reads it) is on. A key no call uses is
  never sent anywhere. The switch is read in the same query as the keys, not once per key.
* The run is bounded: the keys tried longest ago first, at most ``MAX_KEYS_PER_RUN`` of them, and none
  started after ``RUN_DEADLINE_SECONDS``; the rest wait for the next run, and the log says how many.
* Every key reached is marked tried (``check_tried_at``, PRD-287 D30, US-410) before it is checked, in a
  write committed on its own, whatever the check then concludes: a key whose check proves nothing (an
  unreachable provider, a check past its deadline) goes behind every key not tried since, so the keys
  after it are reached on the following runs instead of the same keys coming first every day. A key
  never tried comes first; among keys tried equally long ago (never, before the column), the one checked
  longest ago. A key tried since the cut-off is not due. A check that concludes still writes
  ``check_status`` and ``checked_at`` as before (``key_refusals.check_and_record``).
* Each key is checked in a session of its own, so a slow provider holds no transaction open over the
  others, and one that fails is logged and the rest are still checked.
* The key is never logged; a log line names the row's id and provider only.
"""
from __future__ import annotations

import logging
import time
from collections import Counter
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import text

logger = logging.getLogger(__name__)

UNCHANGED = "unchanged"
FAILED = "failed"
# The most keys one daily run checks, and how long it may start checks for; the rest wait for tomorrow.
MAX_KEYS_PER_RUN = 200
RUN_DEADLINE_SECONDS = 20 * 60

# The keys due a check: active, switched on for their provider, and neither checked nor tried since the
# cut-off, the longest untried first (never tried before all others), then the longest unchecked. The switch is a boolean (every writer stores ``bool``), read as JSON text. A
# system job: it reads every workspace's rows, and each write names the row and its workspace
# (``key_refusals._WRITE_STATE``).
_DUE = text(
    "SELECT k.id, k.workspace_id FROM user_api_keys k JOIN workspaces w ON w.id = k.workspace_id "
    "WHERE k.is_active IS TRUE AND (k.checked_at IS NULL OR k.checked_at < :cutoff) "
    "AND (k.check_tried_at IS NULL OR k.check_tried_at < :cutoff) "
    "AND (w.settings -> CAST(:overrides AS text) ->> k.provider) = 'true' "
    "ORDER BY k.check_tried_at ASC NULLS FIRST, k.checked_at ASC NULLS FIRST, k.id LIMIT :limit"
)

# A key reached by the run is marked tried, whatever its check concludes. The update names the row and
# its workspace, as every write of the run does.
_MARK_TRIED = text(
    "UPDATE user_api_keys SET check_tried_at = :tried_at "
    "WHERE id = :id AND workspace_id = CAST(:workspace_id AS uuid)"
)

# The clock the run's deadline reads (a test gives its own).
_clock = time.monotonic


def check_workspace_keys(now: Optional[datetime] = None) -> Dict[str, int]:
    """Check the keys that are due, oldest first and within the run's bounds, and answer how many ended in
    each state (``unchanged`` when the check proved nothing, ``failed`` when it could not run).
    Blocking: run it off the event loop."""
    from config import config
    from core.llm.key_resolver import own_keys_readable

    if not own_keys_readable():
        logger.info("[key-check] no workspace's key is read on this install (a model lock, or keys kept to it)")
        return {}
    deadline = _clock() + RUN_DEADLINE_SECONDS
    cutoff = (now or datetime.utcnow()) - timedelta(hours=int(config.MODEL_KEY_RECHECK_AFTER_HOURS))
    due = _due_keys(cutoff)
    outcomes = _check_in_time(due, deadline)
    logger.info("[key-check] the daily check of workspaces' keys: %s", dict(outcomes))
    if len(due) >= MAX_KEYS_PER_RUN:
        logger.info("[key-check] %d keys were read, the most one run checks: any others due wait for the next run",
                    MAX_KEYS_PER_RUN)
    return dict(outcomes)


def _check_in_time(due: List[Tuple[int, Any]], deadline: float) -> Counter:
    """Check ``due`` in order, starting none once ``deadline`` has passed."""
    outcomes: Counter = Counter()
    for done, (key_id, workspace_id) in enumerate(due):
        if _clock() >= deadline:
            logger.info("[key-check] the run's deadline passed: %d keys left for the next run", len(due) - done)
            break
        outcomes[_check_one(key_id, workspace_id)] += 1
    return outcomes


def _due_keys(cutoff: datetime) -> List[Tuple[int, Any]]:
    from core.database.database import SessionLocal
    from core.llm.key_resolver import BYOK_OVERRIDES_KEY

    db = SessionLocal()
    try:
        rows = db.execute(_DUE, {"cutoff": cutoff, "overrides": BYOK_OVERRIDES_KEY, "limit": MAX_KEYS_PER_RUN})
        return [(row.id, row.workspace_id) for row in rows]
    finally:
        db.close()


def _check_one(key_id: int, workspace_id: Any) -> str:
    """Mark one key tried, then check it, in a session of its own; never raises. The mark is committed
    before the check starts, so a slow provider holds no row lock and a check that fails still counts."""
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
        db.execute(_MARK_TRIED, {"tried_at": datetime.utcnow(), "id": key_id, "workspace_id": str(workspace_id)})
        db.commit()
        return key_refusals.check_and_record(db, row) or UNCHANGED
    except Exception:  # noqa: BLE001 — logged; the other keys are still checked
        db.rollback()
        logger.exception("[key-check] the daily check of key %s failed", key_id)
        return FAILED
    finally:
        db.close()


__all__ = ["FAILED", "MAX_KEYS_PER_RUN", "RUN_DEADLINE_SECONDS", "UNCHANGED", "check_workspace_keys"]
