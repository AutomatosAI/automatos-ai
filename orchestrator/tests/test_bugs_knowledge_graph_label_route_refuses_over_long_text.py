"""``PATCH /api/knowledge/graph/community/{id}/label`` refuses what the label action refuses, never cuts it.

The route cut a title to 80 and a summary to 240 characters without a word (``set_community_label``) and answered
the uncut title, and a summary that was not text answered 500. It now meets ``graph_key_writes.label_text_refusal``,
the rule ``platform_label_graph_community`` meets, and answers 400 with its sentence. Stood in for: the graph
service; no store and no database are read.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS

import pytest
from fastapi import HTTPException

from api import knowledge_graph as api
from modules.knowledge import graph_service
from modules.tools.discovery import graph_key_writes as rules


class _Service:
    def __init__(self):
        self.labelled = []

    async def set_community_label(self, workspace_id, community_id, title, summary=None):
        self.labelled.append((community_id, title, summary))
        return True


@pytest.fixture
def service(monkeypatch):
    stand_in = _Service()
    monkeypatch.setattr(graph_service, "get_graph_service", lambda: stand_in)
    return stand_in


def _label(payload, community_id=3):
    return api.set_community_label(community_id=community_id, payload=payload, ctx=NS(workspace_id=uuid.uuid4()))


def _refusal(payload):
    with pytest.raises(HTTPException) as refused:
        asyncio.run(_label(payload))
    return refused.value.status_code, refused.value.detail


@pytest.mark.parametrize("payload, says", [
    ({"title": "R" * (rules.TITLE_MAX + 1)}, rules.TITLE_TOO_LONG),
    ({"title": "Roasters", "summary": "S" * (rules.SUMMARY_MAX + 1)}, rules.SUMMARY_REFUSED),
    ({"title": "Roasters", "summary": 42}, rules.SUMMARY_REFUSED),
    ({"title": 42}, rules.TITLE_REQUIRED),
    ({"title": "   "}, rules.TITLE_REQUIRED),
])
def test_a_label_the_action_refuses_answers_400_with_its_sentence_and_nothing_is_stored(service, payload, says):
    assert _refusal(payload) == (400, says)
    assert service.labelled == []


def test_a_label_at_the_limits_is_stored_whole_and_answered_as_stored(service):
    title, summary = "R" * rules.TITLE_MAX, "S" * rules.SUMMARY_MAX
    answer = asyncio.run(_label({"title": f"  {title}  ", "summary": summary}))
    assert service.labelled == [(3, title, summary)]
    assert answer == {"success": True, "community_id": 3, "title": title}
