"""A call the limit refuses only because of calls still running waits for them (PRD-307 §10.3, item 4).

What a call reserves is meant to be high, and it is given back in part when the call ends. So a refusal that counts
those reservations is often over in seconds, and ending or holding work for it would be wrong. The gate raises
``CallsUnderWay`` for it. The call then waits, for at most ``WAIT_FOR_CALLS_SECONDS``, asks again every
``ASK_AGAIN_SECONDS``, and is refused only if it still does not fit. The wait is between two gate checks, each on a
session of its own: it holds no connection, no lock and no transaction, and never the event loop.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any, Callable

from services.budgets.errors import BudgetExceededError

WAIT_FOR_CALLS_SECONDS = 60.0
ASK_AGAIN_SECONDS = 0.5


class CallsUnderWay(BudgetExceededError):
    """The spend itself is under the limit; what the calls under way may cost is not. ``ask_again`` runs the gate."""

    def __init__(self, message: str, ask_again: Callable[[], None]) -> None:
        super().__init__(message)
        self.ask_again = ask_again


async def pass_the_gate(gate: Callable[[], None]) -> None:
    """Run ``gate`` on a thread, and wait for the calls under way when only they stand in the way."""
    until = time.monotonic() + WAIT_FOR_CALLS_SECONDS
    while True:
        try:
            return await asyncio.to_thread(gate)
        except CallsUnderWay as held:
            if time.monotonic() >= until:
                raise
            gate = held.ask_again
        await asyncio.sleep(ASK_AGAIN_SECONDS)


def pass_the_gate_sync(gate: Callable[[], None]) -> None:
    """``pass_the_gate`` for a caller on a thread. On an event loop there is no waiting: the refusal stands."""
    until = time.monotonic() + (0 if _on_a_loop() else WAIT_FOR_CALLS_SECONDS)
    while True:
        try:
            return gate()
        except CallsUnderWay as held:
            if time.monotonic() >= until:
                raise
            gate = held.ask_again
        time.sleep(ASK_AGAIN_SECONDS)


def _on_a_loop() -> Any:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None
