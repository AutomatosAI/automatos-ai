"""What a mission's shared memory reads often gets stronger, up to a ceiling, and an outage does not empty it.

* The ceiling was a multiple of the strength a pattern had at that moment, so every read raised it: a pattern read a
  few hundred times outranked everything else for good, whatever was asked.
* A memory store that could not be reached was taken for an empty one, and the mission started a new field and lost
  what its steps had shared.
"""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import httpx
import pytest

from core.qdrant import UnexpectedResponse
from modules.context.field_scoring import co_accessed_strength, stability_factor, starting_strength
from tests.test_vector_field import _make_point, adapter, mock_embedder, mock_qdrant  # noqa: F401 — fixtures

CAP = 2.0


def test_reading_together_again_and_again_stops_at_twice_the_start():
    strength = 0.5
    for _ in range(500):
        strength = co_accessed_strength(strength, 5, CAP, 0.5)
    assert strength == pytest.approx(1.0)


def test_a_strength_that_already_ran_away_comes_back_down():
    assert starting_strength(80.0) == 1.0
    assert co_accessed_strength(80.0, 1, CAP) == 2.0
    assert stability_factor(80.0, 0, reinforce_bonus=0.05, reinforce_cap=CAP) == 2.0


def _writes(client):
    return {call.kwargs["points"][0]: call.kwargs["payload"] for call in client.set_payload.call_args_list}


def test_a_read_keeps_the_strength_a_pattern_began_with(adapter, mock_qdrant):  # noqa: F811
    points = [_make_point("a", strength=0.5), _make_point("b", strength=0.9)]
    mock_qdrant.retrieve.return_value = points
    for _ in range(200):
        mock_qdrant.set_payload.reset_mock()
        asyncio.run(adapter._reinforce_batch(["a", "b"]))
        for point in points:
            point.payload.update(_writes(mock_qdrant)[point.id])

    assert [point.payload["base_strength"] for point in points] == [0.5, 0.9]
    assert [point.payload["strength"] for point in points] == pytest.approx([1.0, 1.8])


def test_a_store_that_cannot_be_asked_is_not_an_empty_one(adapter, mock_qdrant):  # noqa: F811
    mock_qdrant.scroll = AsyncMock(return_value=([], None))
    assert asyncio.run(adapter.context_exists("field-1")) is False
    mock_qdrant.scroll = AsyncMock(side_effect=ConnectionError("unreachable"))
    with pytest.raises(ConnectionError):
        asyncio.run(adapter.context_exists("field-1"))


@pytest.mark.parametrize("status, gone", [(404, True), (500, False)])
def test_a_collection_that_is_not_there_holds_no_field(adapter, mock_qdrant, status, gone):  # noqa: F811
    refused = UnexpectedResponse(status, "refused", b"", httpx.Headers())
    mock_qdrant.scroll = AsyncMock(side_effect=refused)
    if gone:
        assert asyncio.run(adapter.context_exists("field-1")) is False
        return
    with pytest.raises(UnexpectedResponse):
        asyncio.run(adapter.context_exists("field-1"))


def test_a_mission_keeps_its_field_through_an_outage(monkeypatch):
    from types import SimpleNamespace as NS

    from services.coordinator_service import CoordinatorService

    service = CoordinatorService()
    monkeypatch.setattr(service, "_get_field", lambda: NS(
        context_exists=AsyncMock(side_effect=ConnectionError("unreachable"))))
    monkeypatch.setattr(service, "_create_mission_field", AsyncMock())
    run = NS(id="run", config={"field_id": "field-1"})

    asyncio.run(service._ensure_mission_field(None, run))

    assert run.config == {"field_id": "field-1"}
    service._create_mission_field.assert_not_awaited()
