"""The board's dispatch loop looks for a ticket on every pass, and sweeps only when the sweeps are due.

The sweeps (lapsed leases, spend holds, late tickets) ran on every pass in every process: about seven reads of
``board_tasks`` a second from four idle workers. They run every ``SWEEP_EVERY_SECONDS`` now; the claim does not wait.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

from config import config
from services import board_dispatcher

SWEEPS = ["requeue_expired_leases", "release_spend_holds", "scan_sla_breaches"]
SETTINGS = NS(BOARD_DISPATCH_MAX_ATTEMPTS=2, BOARD_DISPATCH_CLAIM_BATCH=5, BOARD_DISPATCH_LEASE_SECONDS=600,
              BOARD_DISPATCH_AGENT_SLOTS=3)


@pytest.mark.parametrize("sweep, expected", [(False, ["claim_tasks"]), (True, [*SWEEPS, "claim_tasks"])])
def test_a_pass_always_claims_and_sweeps_only_when_told(monkeypatch, sweep, expected):
    ran = []
    for name in (*SWEEPS, "claim_tasks"):
        monkeypatch.setattr(board_dispatcher, name, lambda _db, *_a, _name=name, **_k: ran.append(_name) or [])
    assert board_dispatcher._claim_and_sweep(MagicMock, SETTINGS, "worker", sweep) == {"claimed": [], "breached": []}
    assert ran == expected


async def _passes(monkeypatch, count, *, every, poll=0.01, notified=False):
    """Whether each of the loop's first ``count`` passes swept; ``notified``: a NOTIFY lands during each pass."""
    swept, stop, wake = [], asyncio.Event(), []

    class _Channel:
        def __init__(self, _channel, on_payload, on_gap):
            wake.append(on_payload)

        def start(self):
            return None

        def stop(self):
            return None

    async def _pass(_worker_id, sweep):
        swept.append(sweep)
        if notified:
            wake[0]("{}")
            await asyncio.sleep(0.01)  # the pass goes on after the notification landed
        if len(swept) == count:
            stop.set()

    monkeypatch.setattr(board_dispatcher, "ChannelListener", _Channel)
    monkeypatch.setattr(board_dispatcher, "_dispatch_once", _pass)
    monkeypatch.setattr(board_dispatcher, "SWEEP_EVERY_SECONDS", every)
    monkeypatch.setattr(config, "BOARD_DISPATCH_ENABLED", True)
    monkeypatch.setattr(config, "BOARD_DISPATCH_POLL_SECONDS", poll)
    await asyncio.wait_for(board_dispatcher.run_dispatch_loop(stop_event=stop), timeout=10.0)
    return swept


@pytest.mark.asyncio
async def test_the_loop_sweeps_at_once_and_then_not_before_the_time_is_up(monkeypatch):
    assert await _passes(monkeypatch, 4, every=600.0) == [True, False, False, False]


@pytest.mark.asyncio
async def test_the_loop_sweeps_again_when_the_time_is_up(monkeypatch):
    assert await _passes(monkeypatch, 3, every=0.0) == [True, True, True]


@pytest.mark.asyncio
async def test_a_ticket_notified_during_a_pass_is_looked_for_at_once(monkeypatch):
    # The poll is far longer than the test may take: only the notification can start the next pass.
    assert len(await _passes(monkeypatch, 3, every=600.0, poll=600.0, notified=True)) == 3
