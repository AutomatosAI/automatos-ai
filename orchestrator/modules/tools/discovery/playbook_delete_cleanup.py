"""What ``platform_delete_playbook`` clears before the Playbook's row goes.

The Playbook's timer job is removed, as the REST delete (``api/workflow_recipes``)
removes it, so a deleted Playbook leaves no job behind in the scheduler. Its trigger
subscriptions are switched off. Each step is non-fatal: the delete goes on, and the
cleanup note says what did not happen in a fixed sentence; the detail is in the log.
"""
from __future__ import annotations

import logging
from typing import Any, List

logger = logging.getLogger(__name__)

TIMER_REMOVED = "Timer removed"
TIMER_NOT_REMOVED = "Timer removal failed"
TRIGGERS_OFF = "Trigger subscriptions deactivated"
TRIGGERS_NOT_OFF = "Trigger cleanup failed"


def _timer_notes(playbook_id: int) -> List[str]:
    """Remove the Playbook's timer job when scheduled runs are on; the note for it."""
    from config import config

    if not config.RECIPE_SCHEDULER_ENABLED:
        return []
    try:
        from services.playbook_scheduler import get_playbook_scheduler

        get_playbook_scheduler().unschedule_playbook(playbook_id)
    except Exception:  # logged; the delete goes on
        logger.exception("[PlatformExecutor] Timer removal failed for playbook %d", playbook_id)
        return [TIMER_NOT_REMOVED]
    return [TIMER_REMOVED]


def _trigger_notes(db: Any, playbook_id: int) -> List[str]:
    """Switch off the Playbook's trigger subscriptions; the note for it."""
    try:
        from api.workflow_recipes import _cleanup_trigger_subscriptions

        _cleanup_trigger_subscriptions(playbook_id, db)
    except Exception:  # logged; the delete goes on
        logger.exception("[PlatformExecutor] Trigger cleanup failed for playbook %d", playbook_id)
        return [TRIGGERS_NOT_OFF]
    return [TRIGGERS_OFF]


def clears_timer_and_triggers(db: Any, playbook_id: int) -> List[str]:
    """Remove the Playbook's timer and switch off its trigger subscriptions, before its
    row is deleted. Returns the cleanup notes, a new list."""
    return [*_timer_notes(playbook_id), *_trigger_notes(db, playbook_id)]
