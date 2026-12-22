"""The Knowledge Graph's REST lifecycle routes answer a failure as a failure, in one fixed sentence.

``DELETE /api/knowledge/graph`` answered ``{"success": True}`` even when part of the graph stayed stored
(``graph_lifecycle.delete_workspace_graph`` returns the paths it kept); ``POST /api/knowledge/graph/import`` and
``POST /api/knowledge/graph/build`` put the exception's own text in their 500. Stood in for: the delete's
outcome and the graph service; no store and no database are read.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace as NS

import pytest
from fastapi import HTTPException

from api import knowledge_graph as api
from modules.knowledge import graph_lifecycle
from modules.knowledge import graph_service
from modules.tools.discovery import handlers_graph_writes

DETAIL = "relation workspace_graphs is locked by pid 4411"  # what stays in the log


class _Service:
    async def import_graph(self, workspace_id, graph_data, *, merge=False):
        raise RuntimeError(DETAIL)

    async def build_graph(self, workspace_id):
        raise RuntimeError(DETAIL)


class _Upload:
    filename = "graph.json"

    async def read(self):
        return json.dumps({"nodes": [{"id": "oat-latte"}], "links": []}).encode()


def _ctx():
    return NS(workspace_id=uuid.uuid4())


def _refusal(call):
    with pytest.raises(HTTPException) as refused:
        asyncio.run(call)
    return refused.value.status_code, refused.value.detail


def test_a_delete_that_leaves_part_of_the_graph_stored_is_not_answered_as_success(monkeypatch):
    async def kept_one(workspace_id):
        return ["graph/graph.json"]

    monkeypatch.setattr(graph_lifecycle, "delete_workspace_graph", kept_one)
    assert _refusal(api.delete_graph(ctx=_ctx())) == (500, api.DELETE_INCOMPLETE)


def test_a_delete_that_removes_everything_answers_as_before(monkeypatch):
    async def kept_none(workspace_id):
        return []

    monkeypatch.setattr(graph_lifecycle, "delete_workspace_graph", kept_none)
    assert asyncio.run(api.delete_graph(ctx=_ctx())) == {"success": True, "message": "Graph deleted"}


def test_a_failed_import_answers_one_sentence_without_the_errors_text(monkeypatch):
    monkeypatch.setattr(graph_service, "get_graph_service", lambda: _Service())
    assert _refusal(api.import_graph(ctx=_ctx(), file=_Upload(), merge=False)) == (500, api.IMPORT_FAILED)


def test_a_failed_build_answers_one_sentence_without_the_errors_text(monkeypatch):
    monkeypatch.setattr(graph_service, "get_graph_service", lambda: _Service())
    assert _refusal(api.trigger_graph_build(ctx=_ctx())) == (500, api.BUILD_FAILED)


def test_a_failed_import_or_delete_answers_the_sentence_its_platform_action_answers():
    assert api.IMPORT_FAILED is handlers_graph_writes.IMPORT_FAILED
    assert api.DELETE_INCOMPLETE is handlers_graph_writes.DELETE_INCOMPLETE
