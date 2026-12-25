"""F244 (night 7): the AI credit warns before a night's work would run past it.

Night 7 started with $18.69 on the AI provider's account and spent $18.24. The credit
ran out at 06:53 and stopped the owner's morning at 07:14 with no warning: the
product never showed a balance.

In the local edition the owner pays for every call. There, work that is about to
start (``refuse_new_work``, the board's and the missions' gate) also has the AI
provider's balance looked at, at most every 15 minutes per workspace, off the
caller's path. When what is left is under what the last 24 hours of work cost (or
under LOW_CREDIT_FLOOR_USD), the bell says so, once a day: the workers agree on the day's
one notice through Redis, and without Redis each process remembers its own.
"""
from __future__ import annotations

import asyncio
import functools
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Optional, Set, Tuple

from core.utils.background_tasks import on_the_event_loop

logger = logging.getLogger(__name__)

CHECK_EVERY_SECONDS = 15 * 60
LOW_CREDIT_FLOOR_USD = 2.0
LOW_EVENT = "credit_low"
LOW_TITLE = "AI credit is low"
LOW_NOTICE = ("Your AI credit has ${left:.2f} left on the AI provider account that pays for the agents' model calls. "
              "The last 24 hours of work cost ${day:.2f}, so the next night's work could run out partway. Top it up "
              "before then.")

NOTICED_KEY_PREFIX = "credit-watch:noticed"
NOTICED_MARK = "1"
NOTICED_SECONDS = 24 * 60 * 60

_last_check: Dict[str, float] = {}
_noticed_on: Dict[str, str] = {}
_running: Set["asyncio.Task[Any]"] = set()


def watches_the_credit(guard: Callable[..., Optional[str]]) -> Callable[..., Optional[str]]:
    """Wrap ``refuse_new_work``: its answer is unchanged; the balance is looked at beside it."""
    @functools.wraps(guard)
    def wrapped(db: Any, workspace_id: Any, what: str) -> Optional[str]:
        reason = guard(db, workspace_id, what)
        _schedule_check(workspace_id)
        return reason
    return wrapped


def _schedule_check(workspace_id: Any) -> None:
    """Start a balance check when one is due. The check runs on the event loop, also when
    the work starts from a threadpool route (the suggestion's Start, F105)."""
    from core import editions

    if editions.current().billing or not workspace_id:
        return
    key, now = str(workspace_id), time.monotonic()
    if _due(key, now):
        on_the_event_loop(functools.partial(_start_check, key, now))


def _due(key: str, now: float) -> bool:
    return now - _last_check.get(key, float("-inf")) >= CHECK_EVERY_SECONDS


def _start_check(key: str, now: float) -> None:
    """On the loop's thread, where ``_last_check`` is written: another start may have won."""
    if not _due(key, now):
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return      # no loop here (a script, a sync test): the next start that has one looks
    _last_check[key] = now
    task = loop.create_task(check_credit(key))
    _running.add(task)
    task.add_done_callback(_running.discard)


async def check_credit(workspace_id: str) -> Optional[float]:
    """What is left on the AI provider's account, after the bell has said it is low
    (once a day). None when it can't be read."""
    try:
        api_key, day = await asyncio.to_thread(_key_and_last_day, workspace_id)
        if not api_key:
            return None
        from core.llm.openrouter_analytics import OpenRouterAnalyticsService

        credits = await OpenRouterAnalyticsService().get_credits(api_key)
        if not credits:
            return None
        left = float(credits.get("total_credits") or 0) - float(credits.get("total_usage") or 0)
        if left < max(LOW_CREDIT_FLOOR_USD, day):
            await _ring_once_a_day(workspace_id, left, day)
        return left
    except Exception:
        logger.exception("[credit-watch] could not read the AI credit for workspace %s", workspace_id)
        return None


def _key_and_last_day(workspace_id: str) -> Tuple[Optional[str], float]:
    """The key the calls use, and the last 24 hours' spend, from the database."""
    from sqlalchemy import text

    from core.database.database import get_db_session
    from core.llm.key_resolver import resolve_provider_key

    with get_db_session() as db:
        resolved = resolve_provider_key(db, "openrouter", workspace_id=workspace_id)
        day = db.execute(text("SELECT COALESCE(SUM(total_cost), 0) FROM llm_usage WHERE workspace_id = "
                              "CAST(:ws AS uuid) AND created_at >= :since"),
                         {"ws": workspace_id, "since": datetime.now(timezone.utc) - timedelta(days=1)}).scalar()
    return (resolved.api_key if resolved else None), float(day or 0)


async def _ring_once_a_day(workspace_id: str, left: float, day: float) -> None:
    """Ring unless some worker already did today. A notice that failed is not counted: the next check rings."""
    today = datetime.now(timezone.utc).date().isoformat()
    if not await asyncio.to_thread(_first_notice_on, workspace_id, today):
        return
    try:
        await _ring(workspace_id, left, day)
    except Exception:
        await asyncio.to_thread(_forget_notice_on, workspace_id, today)
        raise


def _redis() -> Optional[Any]:
    """The platform's Redis, or None when there is none (it is optional on a local install)."""
    from core.redis.client import get_redis_client

    client = get_redis_client()
    return None if client is None else client.get_redis()


def _noticed_key(workspace_id: str, today: str) -> str:
    return f"{NOTICED_KEY_PREFIX}:{workspace_id}:{today}"


def _first_notice_on(workspace_id: str, today: str) -> bool:
    """Take the day's one notice: True for the first worker that asks. A worker that was not the first remembers
    nothing, so it can take the notice at a later check if the first one gives it back."""
    if _noticed_on.get(workspace_id) == today or not _claimed(workspace_id, today):
        return False
    _noticed_on[workspace_id] = today
    return True


def _claimed(workspace_id: str, today: str) -> bool:
    """Whether no other worker holds the day's notice. When Redis is missing or fails, only this process's own
    notices count: a second notice is better than none."""
    try:
        redis = _redis()
        if redis is None:
            return True
        return bool(redis.set(_noticed_key(workspace_id, today), NOTICED_MARK, nx=True, ex=NOTICED_SECONDS))
    except Exception:
        logger.exception("[credit-watch] Redis failed; the notice for workspace %s counts for this process only",
                         workspace_id)
        return True


def _forget_notice_on(workspace_id: str, today: str) -> None:
    """Give the day's notice back: it never reached the bell. Never raises."""
    _noticed_on.pop(workspace_id, None)
    try:
        redis = _redis()
        if redis is not None:
            redis.delete(_noticed_key(workspace_id, today))
    except Exception:
        logger.exception("[credit-watch] the notice mark of workspace %s was not dropped", workspace_id)


async def _ring(workspace_id: str, left: float, day: float) -> None:
    from core.database.database import SessionLocal
    from core.services.notification_dispatcher import NotificationDispatcher

    db = SessionLocal()
    try:
        await NotificationDispatcher(db, workspace_id).dispatch(
            event_type=LOW_EVENT, title=LOW_TITLE, message=LOW_NOTICE.format(left=max(left, 0.0), day=day),
            status="warn", severity="urgent")
        db.commit()
    finally:
        db.close()


__all__ = ["LOW_EVENT", "LOW_NOTICE", "check_credit", "watches_the_credit"]
