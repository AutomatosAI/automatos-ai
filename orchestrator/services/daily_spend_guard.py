"""The daily spend limit, and the stop it applies (F034, PRD-293 US-110).

There is no limit unless an operator sets one (PRD-293 D27): people are
responsible for their own spend, and the credits alerts, the AI credit notice
and the Mission budget alert already tell them. The limit is read through the
settings resolver on every check, in PRD-293 D24's order: a value set on the
Limits screen (``llm_cost_audit.spend_ceiling_usd``, seeded empty), then the
``SPEND_CEILING_USD`` environment value, which is 0 (no limit) unless set. A
saved value applies within the resolver's cache time, without a restart.

What a limit may and may not do matters here. It does NOT kill work that is
already running: cancelling a Claude Code session mid-write loses the work and
the money already spent on it. It refuses to START new autonomous work — a
board ticket picked up for execution, a mission dispatched — which is where the
next dollar would go. A human asking Auto a question is never blocked: the
person is present, they can see the number, and it is their call.

Subscription-billed CLI sessions cost no API money and are deliberately still
counted in the read-out but never the reason for a stop.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from sqlalchemy import text as sa_text
from sqlalchemy.orm import Session

from services.credit_watch import watches_the_credit

logger = logging.getLogger(__name__)

SPEND_CATEGORY = "llm_cost_audit"
SPEND_LIMIT_KEY = "spend_ceiling_usd"
# 0 means no limit: the guard is off, which is the default on every install.
NO_CEILING = 0.0
# Where the limit in force comes from (``SpendLimit.source``).
SOURCE_SETTING = "setting"
SOURCE_ENVIRONMENT = "environment"
SPEND_DAY = timedelta(days=1)


@dataclass(frozen=True)
class SpendState:
    """Where the day stands against its ceiling."""

    spent_usd: float
    ceiling_usd: float
    over: bool
    since: datetime

    @property
    def message(self) -> str:
        return (
            f"Spend this window is ${self.spent_usd:.2f}, over the "
            f"${self.ceiling_usd:.2f} ceiling (llm_cost_audit.spend_ceiling_usd), "
            f"counted since {self.since:%Y-%m-%d %H:%M} UTC. No new autonomous work "
            "will start until the ceiling is raised or the window rolls over. Work "
            "already running is not affected, and you can still ask Auto anything — "
            "the ceiling stops the platform spending on its own, not you."
        )


@dataclass(frozen=True)
class SpendLimit:
    """The daily spend limit in force: ``usd`` is ``NO_CEILING`` when there is none, and
    ``source`` is ``SOURCE_SETTING``, ``SOURCE_ENVIRONMENT`` or ``None`` (no limit)."""

    usd: float
    source: Optional[str]


@dataclass(frozen=True)
class SpendToday:
    """The operator's read: the limit in force, this workspace's spend so far in the current
    spend day, and when that day began and ends (UTC)."""

    limit: SpendLimit
    spent_usd: float
    since: datetime
    ends: datetime


def _usd(value: Any) -> Optional[float]:
    """``value`` as a limit in USD (0 or less is no limit), or ``None`` when it is missing, empty,
    not a number or not finite."""
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return max(NO_CEILING, number) if math.isfinite(number) else None


def _warn_not_a_number(raw: Any) -> None:
    """Log a value set here that is not a finite number. An empty one is "none set here": not logged."""
    if raw is None or not str(raw).strip():
        return
    logger.warning("[spend-guard] setting %s.%s holds %r, not a finite number: no limit is read from it",
                   SPEND_CATEGORY, SPEND_LIMIT_KEY, str(raw))


def _environment_limit() -> float:
    """``SPEND_CEILING_USD``: 0, unset or not a number is no limit."""
    from config import config as app_config

    try:
        return max(NO_CEILING, float(getattr(app_config, "SPEND_CEILING_USD", 0) or 0))
    except (TypeError, ValueError):
        return NO_CEILING


def spend_limit() -> SpendLimit:
    """The limit in force and where it comes from (PRD-293 D24).

    * A value set on the screen wins: a number is the limit, and ``0`` is no limit, chosen there,
      so the environment is not consulted. A value on the row that nobody set here is not applied.
    * Else, or when the value set here is empty or not a number, ``SPEND_CEILING_USD`` decides.
    * With nothing set anywhere there is no limit and nothing is stopped.

    The row is asked for as text (the resolver's default here is the empty text), so a value set
    here that is not a finite number reaches this function: it is logged as a warning naming the
    key, and a save refuses such a value (the register's check, ``resolver.write_refusal``). The
    resolver never raises: a failed read falls back to the environment, so it never stops work.
    """
    from core.settings_register import resolver

    from_environment = _environment_limit()
    raw = resolver.setting_value(SPEND_CATEGORY, SPEND_LIMIT_KEY, from_environment, "")
    if resolver.source_of(SPEND_CATEGORY, SPEND_LIMIT_KEY) == resolver.SOURCE_HERE:
        stored = _usd(raw)
        if stored is not None:
            return SpendLimit(usd=stored, source=SOURCE_SETTING if stored > NO_CEILING else None)
        _warn_not_a_number(raw)
    return SpendLimit(
        usd=from_environment,
        source=SOURCE_ENVIRONMENT if from_environment > NO_CEILING else None,
    )


def ceiling_usd(db: Session) -> float:
    """The limit in force in USD, or ``NO_CEILING`` when there is none (``spend_limit``)."""
    return spend_limit().usd


def _spend_day_local_start() -> datetime:
    """When the current spend day began, in ``SPEND_TIMEZONE``.

    The window is a "spend day" beginning at ``SPEND_DAY_START_HOUR`` in
    ``SPEND_TIMEZONE`` — midday by default. An overnight run from the evening
    into the small hours therefore sits wholly inside ONE window, and the
    previous night sits wholly inside the previous one. A UTC calendar day did
    neither: it split every run down the middle at 01:00 local and charged last
    night's spend to tonight.
    """
    from config import config as app_config

    hour = int(getattr(app_config, "SPEND_DAY_START_HOUR", 12) or 0)
    hour = min(max(hour, 0), 23)
    try:
        tz = ZoneInfo(str(getattr(app_config, "SPEND_TIMEZONE", "UTC") or "UTC"))
    except Exception:  # noqa: BLE001 — an unknown zone must not stop the guard
        logger.debug("[spend-guard] unknown SPEND_TIMEZONE — using UTC", exc_info=True)
        tz = timezone.utc

    local_now = datetime.now(tz)
    start = local_now.replace(hour=hour, minute=0, second=0, microsecond=0)
    if local_now < start:
        start -= SPEND_DAY      # before today's boundary → still yesterday's window
    return start


def spend_day() -> Tuple[datetime, datetime]:
    """The current spend day as ``(start, end)`` in UTC. The end is the same hour on the next
    local day, so a change of clock (summer time) moves it with the local day."""
    start = _spend_day_local_start()
    return start.astimezone(timezone.utc), (start + SPEND_DAY).astimezone(timezone.utc)


def window_start() -> datetime:
    """When the current spend window opened (UTC)."""
    return spend_day()[0]


def spent_today_usd(db: Session, workspace_id: Any) -> float:
    """This window's API spend for this workspace, from the ledger."""
    try:
        total = db.execute(
            sa_text(
                "SELECT COALESCE(SUM(total_cost), 0) FROM llm_usage "
                "WHERE workspace_id = CAST(:ws AS uuid) AND created_at >= :since"
            ),
            {"ws": str(workspace_id), "since": window_start()},
        ).scalar()
        return float(total or 0.0)
    except Exception:  # noqa: BLE001 — fail OPEN: a ledger fault must not halt the platform
        logger.warning("[spend-guard] could not read this window's spend — allowing", exc_info=True)
        return 0.0


def spend_state(db: Session, workspace_id: Any) -> SpendState:
    """Today's spend against the ceiling. Fails open in every direction."""
    limit = ceiling_usd(db)
    since = window_start()
    if limit <= NO_CEILING:
        return SpendState(spent_usd=0.0, ceiling_usd=0.0, over=False, since=since)
    spent = spent_today_usd(db, workspace_id)
    return SpendState(spent_usd=spent, ceiling_usd=limit, over=spent >= limit, since=since)


def spend_today(db: Session, workspace_id: Any) -> SpendToday:
    """The operator's read for one workspace: the limit in force, the workspace's spend so far
    in the current spend day (read whether or not a limit is set) and the day's bounds."""
    since, ends = spend_day()
    return SpendToday(limit=spend_limit(), spent_usd=spent_today_usd(db, workspace_id), since=since, ends=ends)


@watches_the_credit  # F244: new work also has the AI credit looked at (local edition)
def refuse_new_work(db: Session, workspace_id: Any, what: str) -> Optional[str]:
    """The reason to refuse starting ``what``, or ``None`` to go ahead.

    Call this at the point new autonomous work would START, never on a path a
    human is waiting on.
    """
    state = spend_state(db, workspace_id)
    if not state.over:
        return None
    logger.warning("[spend-guard] refusing to start %s — %s", what, state.message)
    return state.message


def release_spend_holds(db: Session) -> List[int]:
    """PRD-252 R3: send the tickets a spend hold parked back to Assigned once
    their workspace may start new work again (the ceiling was raised, or the
    window rolled over). The park said they would come back on their own, and
    nothing brought them back. Called on each dispatch tick and by
    ``services.budgets.releases``, which runs without board dispatch; commits only when
    it released something. Returns the released ticket ids."""
    try:
        return _release_spend_holds(db)
    except Exception:  # noqa: BLE001 — a release that fails must not stop the caller's tick
        logger.exception("[spend-guard] could not release held tickets")
        db.rollback()
        return []


def _release_spend_holds(db: Session) -> List[int]:
    from core.services.ticket_reasons import SPEND_HOLD_KEY
    from services.board_dispatcher import notify_task_available
    from services.budgets.holds import stop_reason  # PRD-307: the workspace's own limit parks tickets here too

    held = db.execute(sa_text(
        "SELECT id, workspace_id FROM board_tasks WHERE status = 'blocked' AND runtime_ref ? :key"
    ), {"key": SPEND_HOLD_KEY}).fetchall()
    by_workspace: Dict[str, List[int]] = {}
    for task_id, workspace_id in held:
        by_workspace.setdefault(str(workspace_id), []).append(int(task_id))
    released: List[int] = []
    for workspace_id, ids in by_workspace.items():
        if spend_state(db, workspace_id).over or stop_reason(db, workspace_id) is not None:
            continue
        rows = db.execute(sa_text(
            """
            UPDATE board_tasks
               SET status = 'assigned', blocked_at = NULL, blocked_reason = NULL,
                   runtime_ref = runtime_ref - CAST(:key AS text), updated_at = NOW()
             WHERE id = ANY(:ids) AND status = 'blocked' AND runtime_ref ? :key
         RETURNING id
            """
        ), {"key": SPEND_HOLD_KEY, "ids": ids}).fetchall()
        for (task_id,) in rows:
            notify_task_available(db, workspace_id=workspace_id, task_id=task_id)  # rides the commit below
            released.append(int(task_id))
    if released:
        db.commit()
        logger.info("[spend-guard] released %d held ticket(s): %s", len(released), released)
    return released
