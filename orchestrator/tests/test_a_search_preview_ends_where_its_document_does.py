"""A document search's preview says which chunks it shows, and whether the document goes on after them.

A document processed again may have its chunks numbered from after the ones they replaced: the
preview is the same as if they were numbered from 0.
"""
from __future__ import annotations

import pytest
from sqlalchemy import text

from api.document_search import aggregated_results

pytestmark = pytest.mark.integration

CHUNKS = 30


@pytest.fixture
def result(db_session, seed_workspace):
    """The search result of a document of ``CHUNKS`` chunks numbered from ``first``, its best match at ``best``."""
    workspace_id = seed_workspace()

    def search(first, best, chunks=CHUNKS):
        document_id = db_session.execute(
            text("INSERT INTO documents (filename, workspace_id, team_access, status, upload_date) "
                 "VALUES ('prices.md', CAST(:ws AS uuid), '{}', 'completed', NOW()) RETURNING id"),
            {"ws": workspace_id}).scalar()
        for place in range(chunks):
            db_session.execute(
                text("INSERT INTO document_chunks (document_id, chunk_index, content) VALUES (:doc, :index, :content)"),
                {"doc": document_id, "index": first + place, "content": f"part {place}"})
        entry = {"document_id": document_id, "best_similarity": 0.9, "best_excerpt": "part", "best_chunk_index": best,
                 "metadata": {}, "source": {}}
        [found] = aggregated_results(db_session, {document_id: entry}, [document_id])
        return found

    return search


def _parts(first, last):
    return "\n\n".join(f"part {place}" for place in range(first, last + 1))


@pytest.mark.parametrize("first", [0, 30])
@pytest.mark.parametrize("match, start, end, goes_on", [
    (0, 0, 5, True),       # the first chunk: nothing before it
    (10, 8, 13, True),
    (26, 24, 29, False),   # up to the last chunk
    (29, 27, 29, False),
])
def test_the_preview_is_the_same_wherever_the_numbers_start(result, first, match, start, end, goes_on):
    found = result(first, first + match)
    assert found["preview"] == _parts(start, end)
    assert (found["preview_chunk_start"], found["preview_chunk_end"]) == (first + start, first + end)
    assert found["preview_truncated"] is goes_on
    assert (found["chunk_count"], found["full_content_available"]) == (CHUNKS, True)


def test_a_document_without_chunks_has_an_empty_preview(result):
    found = result(0, 0, chunks=0)
    assert (found["preview"], found["preview_truncated"], found["full_content_available"]) == ("", False, False)
    assert (found["preview_chunk_start"], found["preview_chunk_end"], found["chunk_count"]) == (0, 0, 0)
