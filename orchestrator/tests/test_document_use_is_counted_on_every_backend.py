"""A document found by a search is counted as used, and a workspace's figures are its own.

S3 Vectors names a passage's document ``external_file_id``, the local backend
``document_id``; both are counted. The usage figures are read for the workspace asked
about, not for the one the service happened to be built with.

Pure tests: the session records its statements. No database.
"""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from modules.rag.access_tracking import retrieved_document_ids
from modules.rag.service import RAGService


@pytest.mark.parametrize("chunk", [
    {"document_id": 7, "metadata": {}},
    {"document_id": "7"},
    {"document_id": None, "metadata": {"external_file_id": "7"}},
    {"metadata": {"document_id": 7}},
    {"metadata": {"doc_id": "7"}},
])
def test_the_document_is_found_wherever_the_backend_named_it(chunk):
    assert retrieved_document_ids([chunk, dict(chunk)]) == {"7"}


def test_an_id_that_names_no_document_is_left_out_and_the_rest_are_counted():
    chunks = [{"document_id": "drive-file-abc"}, {"document_id": 0, "metadata": None}, {"document_id": "12"}]
    assert retrieved_document_ids(chunks) == {"12"}


class _Session:
    """Answers every read with the same figures and keeps what was asked."""

    def __init__(self) -> None:
        self.asked = []

    def execute(self, statement, params=None):
        self.asked.append((str(statement), params))
        row = NS(total_docs=2, total_chunks=5, completed_docs=2, avg_time=12.34, last_query=None)
        return NS(fetchone=lambda: row)


@pytest.mark.parametrize("asked_for", ["ws-asked", None])
def test_the_usage_figures_are_the_workspaces_asked_about(asked_for):
    rag = RAGService.__new__(RAGService)
    rag._workspace_id = "ws-built-with"
    db = _Session()

    stats = rag.get_retrieval_stats(db, workspace_id=asked_for)

    [usage] = [params for sql, params in db.asked if "document_usage" in sql]
    assert usage == {"workspace_id": asked_for}
    assert stats["avg_response_time"] == 12.3
