"""What brings back the work a spending limit parked, whether or not board dispatch runs (PRD-307 §10.3, item 8).

A timer on the shared scheduler, on in every install that runs one (``services.scheduler_boot``), releases the held
tickets (``daily_spend_guard.release_spend_holds``) and the held Playbook runs (``playbook_holds``) whose workspace may
spend again. The board's dispatch loop does the same on its own tick, so a released ticket is claimed at once there:
each release takes a hold once, whichever of them comes first. With ``BOARD_DISPATCH_ENABLED`` off, this timer is what
does it. Missions come back on the coordinator's tick, the only thing that runs them (``limit_pause``).
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, List, Optional

from sqlalchemy.orm import Session

from services.budgets.playbook_holds import release_playbook_holds

logger = logging.getLogger(__name__)

RELEASE_EVERY_SECONDS = 15
JOB_ID = "spending_limit_releases"


def _release_tickets(session_factory: Callable[[], Session]) -> List[int]:
    from services.daily_spend_guard import release_spend_holds

    db = session_factory()
    try:
        return release_spend_holds(db)
    finally:
        db.close()


async def start_released_playbooks(session_factory: Callable[[], Session]) -> None:
    """Run again the held Playbook runs whose workspace may spend again."""
    from services.watch_rerun import launch_execution

    for run in await asyncio.to_thread(release_playbook_holds, session_factory):
        launch_execution(run)


async def release_held_work() -> None:
    """One tick: the tickets go back to Assigned and the Playbook runs start. The database work is off the loop."""
    from core.database.database import SessionLocal

    try:
        await asyncio.to_thread(_release_tickets, SessionLocal)
        await start_released_playbooks(SessionLocal)
    except Exception:  # noqa: BLE001 — logged with its traceback; the holds stay and the next tick tries again
        logger.exception("[budget] the work a spending limit parked could not be released")


class SpendingLimitReleases:
    """Declares the release timer on the shared scheduler."""

    async def start(self, scheduler: Any) -> None:
        scheduler.add_job(release_held_work, "interval", seconds=RELEASE_EVERY_SECONDS, id=JOB_ID,
                          replace_existing=True, max_instances=1, coalesce=True)
        logger.info("[budget] work parked by a spending limit is released every %ds", RELEASE_EVERY_SECONDS)


_releases: Optional[SpendingLimitReleases] = None


def get_spending_limit_releases() -> SpendingLimitReleases:
    """The process's one release timer."""
    global _releases
    if _releases is None:
        _releases = SpendingLimitReleases()
    return _releases


__all__ = ["JOB_ID", "RELEASE_EVERY_SECONDS", "SpendingLimitReleases", "get_spending_limit_releases",
           "release_held_work", "start_released_playbooks"]
