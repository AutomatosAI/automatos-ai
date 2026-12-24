"""The coordinator's tick does its upkeep as often as it is needed, not every five seconds.

* Parked plans, ended Missions' fields and completed Missions' output are looked at once a minute while no
  Mission runs, and in every tick that advances one, so a Mission that ends is kept in the tick it ends in.
* Field data no Mission refers to is looked for hourly: each look reads the collection, and only a purged
  Mission leaves any.
"""
from __future__ import annotations

import asyncio
from datetime import timedelta
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import pytest

from modules.context.adapters.vector_field import VectorFieldSharedContext
from services import coordinator_service as cs

UPKEEP = ("_sweep_async_planning", "_process_run", "_tidy", "_maybe_compact_fields", "_maybe_archive",
          "_cleanup_orphan_field_data")


@pytest.fixture
def coordinator(monkeypatch):
    """A coordinator whose tick reads ``running`` and whose work is recorded, not done."""
    service, running, session = cs.CoordinatorService(), [], MagicMock()
    session.query.return_value.filter.return_value.all.side_effect = lambda: list(running)
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: session)
    monkeypatch.setattr(cs, "resume_after_limit", AsyncMock())
    monkeypatch.setattr(service, "check_approval_countdowns", lambda _db: 0)
    for name in UPKEEP:
        monkeypatch.setattr(service, name, AsyncMock(return_value=0))
    return NS(service=service, running=running)


async def _ticks(service, count):
    for _ in range(count):
        assert (await service.tick())["status"] == "success"


@pytest.mark.asyncio
async def test_with_no_mission_running_the_tidying_is_done_once_a_minute(coordinator):
    service = coordinator.service
    await _ticks(service, 3)
    assert service._tidy.await_count == 1

    service._last_tidy_at -= timedelta(seconds=cs.TIDY_EVERY_SECONDS)
    await _ticks(service, 2)
    assert service._tidy.await_count == 2


@pytest.mark.asyncio
async def test_every_tick_that_advances_a_mission_tidies(coordinator):
    coordinator.running.append(NS(id="mission-1"))
    await _ticks(coordinator.service, 3)
    assert coordinator.service._process_run.await_count == 3
    assert coordinator.service._tidy.await_count == 3


def test_field_data_without_a_mission_is_looked_for_hourly(monkeypatch):
    field = VectorFieldSharedContext.__new__(VectorFieldSharedContext)
    field._client = NS(scroll=AsyncMock(return_value=([], None)),
                       get_collections=AsyncMock(return_value=NS(collections=[])))
    service = cs.CoordinatorService()
    monkeypatch.setattr(service, "_get_field", lambda: field)
    monkeypatch.setattr(cs, "load_referenced_field_ids", lambda _db: set())

    async def _looks(count):
        for _ in range(count):
            await service._cleanup_orphan_field_data(MagicMock())
        return field._client.scroll.await_count

    assert asyncio.run(_looks(3)) == 1
    service._last_orphan_sweep_at -= timedelta(seconds=cs.HOURLY)
    assert asyncio.run(_looks(3)) == 2
