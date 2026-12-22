"""The reservation one model call holds against its workspace's limit (PRD-307 §10.3, item 4).

``CallHold`` is made before the gate runs and closed when the call is over, however it ends. The gate runs on a
thread, so a call can be cancelled while the gate is still writing: whichever of ``hold`` and ``close`` comes second
gives the reservation back. The ledger's write takes it over (``hand_over``) and deletes it in the transaction that
adds the call's cost. One nobody gives back stops counting after ``RESERVATION_TTL_SECONDS``; while its call is
running it is renewed, so a long answer stays held.
"""
from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from decimal import Decimal
from typing import Any, Callable, Iterator, Optional, Sequence
from uuid import UUID

from sqlalchemy.orm import Session

from core.best_effort import off_loop
from services.budgets import store

logger = logging.getLogger(__name__)

RESERVATION_TTL_SECONDS = 300
RENEW_EVERY_SECONDS = RESERVATION_TTL_SECONDS / 3

_current: ContextVar[Optional["CallHold"]] = ContextVar("budget_call_hold", default=None)


class CallHold:
    """What one call sends, or what it may cost when its caller knows (``usd``), and its reservation, if any."""

    def __init__(self, messages: Optional[Sequence[Any]], tools: Optional[Sequence[Any]],
                 usd: Optional[Decimal] = None) -> None:
        self.messages = messages
        self.tools = tools
        self.usd = usd
        self._lock = threading.Lock()
        self._workspace_id: Optional[UUID] = None
        self._reservation_id: Optional[str] = None
        self._closed = False
        self._renewal: Optional[threading.Timer] = None

    def hold(self, workspace_id: UUID, reservation_id: str) -> None:
        """The gate made ``reservation_id`` for this call; given back at once if the call is over already."""
        with self._lock:
            closed = self._closed
            if not closed:
                self._workspace_id, self._reservation_id = workspace_id, reservation_id
                self._renew_later()
        if closed:
            give_back(workspace_id, reservation_id)

    def hand_over(self) -> Optional[str]:
        """The reservation, for the ledger's write to delete. This call no longer gives it back."""
        with self._lock:
            reservation_id, self._reservation_id = self._reservation_id, None
            self._stop_renewing()
        return reservation_id

    def close(self) -> None:
        """The call is over: give back what no write took over."""
        with self._lock:
            self._closed = True
            reservation_id, self._reservation_id = self._reservation_id, None
            self._stop_renewing()
        if reservation_id is not None:
            give_back(self._workspace_id, reservation_id)

    def _renew_later(self) -> None:
        self._renewal = threading.Timer(RENEW_EVERY_SECONDS, self._renew)
        self._renewal.daemon = True
        self._renewal.start()

    def _stop_renewing(self) -> None:
        if self._renewal is not None:
            self._renewal.cancel()
            self._renewal = None

    def _renew(self) -> None:
        with self._lock:
            reservation_id = self._reservation_id
            if reservation_id is None:
                return
            self._renew_later()
        _write("renewed", lambda db: store.renew(db, self._workspace_id, reservation_id, RESERVATION_TTL_SECONDS))


def current_hold() -> Optional[CallHold]:
    """The hold of the model call in progress, in its context (``asyncio.to_thread`` carries it)."""
    return _current.get()


def handed_over() -> Optional[str]:
    """The reservation of the call in progress, now the ledger write's to delete; None when it has none."""
    hold = current_hold()
    return hold.hand_over() if hold is not None else None


@contextmanager
def holding(messages: Optional[Sequence[Any]], tools: Optional[Sequence[Any]],
            usd: Optional[Decimal] = None) -> Iterator[CallHold]:
    """One model call: the gate reserves on the hold, and the end of the block closes it."""
    hold = CallHold(messages, tools, usd)
    token = _current.set(hold)
    try:
        yield hold
    finally:
        _current.reset(token)
        hold.close()


@off_loop
def give_back(workspace_id: Any, reservation_id: str) -> None:
    """Delete a reservation. On an event loop it runs on the best-effort threads; never raises."""
    _write("given back", lambda db: store.release(db, workspace_id, reservation_id))


def _write(what: str, work: Callable[[Session], None]) -> None:
    from core.database.database import SessionLocal

    try:
        db = SessionLocal()
        try:
            work(db)
            db.commit()
        finally:
            db.close()
    except Exception:  # noqa: BLE001 — a reservation left behind stops counting by itself after its time
        logger.warning("[budget] a reservation could not be %s", what, exc_info=True)
