"""The file path of an agent's newest Deliverable, for its report card (``ActivityService.get_agent_reports``).

The read runs in a savepoint. On Postgres a failed statement leaves the whole transaction refusing every later
statement until a rollback, so when this read failed outside a savepoint, every agent read after it in the same
call answered status "error". Now a failed read costs only this agent's path, and it is logged.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

LATEST_FILE_PATH = text("""
    SELECT file_path FROM deliverables
    WHERE workspace_id = :ws_id
      AND agent_id = :agent_id
      AND deleted_at IS NULL
    ORDER BY created_at DESC
    LIMIT 1
""")


def latest_file_path(db: Session, workspace_id: str, agent_id: Any) -> Optional[str]:
    """The newest live Deliverable's file path of ``agent_id`` in ``workspace_id``; None when it has none or
    the read failed (logged, and the caller's transaction stays usable)."""
    try:
        with db.begin_nested():
            row = db.execute(LATEST_FILE_PATH, {"ws_id": workspace_id, "agent_id": agent_id}).fetchone()
    except SQLAlchemyError:
        logger.exception("Could not read the newest Deliverable of agent %s", agent_id)
        return None
    return row.file_path if row else None
