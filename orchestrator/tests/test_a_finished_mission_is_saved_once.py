"""A completed Mission's output is looked at once, whatever comes of it.

A Mission with no verified step, or whose document could not be made, was left unmarked: it was tried again at
every look, each try stored another document, and three such Missions kept every older one from being saved.
It is marked now, after its Deliverable was made.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

import pytest

from services import agent_output_scope, knowledge_flywheel
from services.coordinator_service import CoordinatorService

STEP = NS(sequence_number=1, title="Plan", output="Three boxes.")


@pytest.fixture
def save(monkeypatch):
    """Save a completed Mission with ``steps`` whose ingest answers ``document_id``, in a workspace that keeps
    its Missions' output as documents."""
    monkeypatch.setattr(agent_output_scope, "_opted_in", lambda _db, _ws: True)
    monkeypatch.setattr(knowledge_flywheel, "flywheel_enabled", lambda _db, _ws: True)

    def saved(steps, document_id):
        run = NS(id="run-1", workspace_id=UUID(int=9), goal="Christmas boxes", config={"kept": 1})
        ingest, marked_at_delivery = AsyncMock(return_value=document_id), []
        monkeypatch.setattr(knowledge_flywheel, "ingest_agent_output", ingest)
        service = CoordinatorService()
        monkeypatch.setattr(service, "_emit_mission_document", AsyncMock(return_value=None))
        monkeypatch.setattr(service, "_register_final_output_deliverable",
                            AsyncMock(side_effect=lambda *_: marked_at_delivery.append(dict(run.config))))
        db = MagicMock()
        db.query.return_value.filter.return_value.order_by.return_value.all.return_value = steps
        answer = asyncio.run(service._save_mission_output_as_document(db, run))
        return NS(run=run, ingest=ingest, delivered=marked_at_delivery, answer=answer)
    return saved


def test_a_mission_with_nothing_to_save_is_marked(save):
    done = save([], 7)
    assert done.run.config == {"kept": 1, "output_ingest": "skipped_no_output"}
    done.ingest.assert_not_awaited()


def test_a_mission_whose_document_could_not_be_made_is_delivered_then_marked(save):
    done = save([STEP], None)
    assert done.answer is None
    assert done.delivered == [{"kept": 1}]
    assert set(done.run.config) == {"kept", "output_ingest_failed"}


def test_a_saved_mission_names_its_document_and_no_failure(save):
    done = save([STEP], 7)
    assert done.answer == 7 and done.run.config == {"kept": 1, "output_document_id": 7}
    assert "# Mission: Christmas boxes" in done.ingest.await_args.kwargs["content"]
