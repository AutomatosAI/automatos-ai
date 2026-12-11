"""platform_grep_documents: a grep's matching is bounded in time and runs off the event loop.

grep_documents reads the chunk rows on the request's session, then hands the matching to
modules/tools/discovery/document_grep.py, which runs it in a worker thread through
``asyncio.to_thread`` with one deadline (GREP_MATCH_SECONDS) shared by every search. A
scan that runs out of time answers PATTERN_TOO_SLOW and no matches; a pattern longer
than GREP_PATTERN_MAX_CHARS is refused before it is compiled or anything is read.

Fixtures and fakes are the ones tests/test_read_document_tool.py uses: ``db=None`` for
the paths that return before any read, and ``db_session`` + ``seed_workspace`` with the
same document and chunk inserts for the rest.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest

from modules.tools.discovery import document_grep

ERR_CHUNK = "the error code is ERR_TIMEOUT here"
# Against "(a|aa)+$" a run of 60 a's then a b takes far longer than any deadline below:
# 30 of them took about 3 seconds, 40 more than 20.
BACKTRACKING_PATTERN = r"(a|aa)+$"
BACKTRACKING_CHUNK = "a" * 60 + "b"
SMALL_DEADLINE_SECONDS = 0.05


def _rows(*contents):
    return [NS(document_id=7, chunk_index=i, content=c) for i, c in enumerate(contents)]


def _seed_chunks(db, workspace_id, contents):
    """One document with a chunk per entry of ``contents``, as test_read_document_tool seeds them."""
    from sqlalchemy import text

    doc_id = db.execute(
        text(
            """
            INSERT INTO documents (filename, workspace_id, team_access, status, upload_date)
            VALUES ('grep.txt', CAST(:ws AS uuid), '{}', 'processed', NOW())
            RETURNING id
            """
        ),
        {"ws": workspace_id},
    ).scalar()
    for i, content in enumerate(contents):
        db.execute(
            text(
                """
                INSERT INTO document_chunks (document_id, chunk_index, content)
                VALUES (:doc, :idx, :content)
                """
            ),
            {"doc": doc_id, "idx": i, "content": content},
        )
    db.flush()
    return doc_id


# --------------------------------------------------------------------------- #
# No database
# --------------------------------------------------------------------------- #

@pytest.mark.asyncio
async def test_an_ordinary_pattern_matches_through_the_bounded_scan():
    rows = _rows(ERR_CHUNK, "nothing to see", "err_disk is lower case")

    found = await document_grep.matching_chunks(
        document_grep.compile_pattern(r"ERR_[A-Z]+"), rows, {7: "grep.txt"}, 20
    )

    assert found == [
        {"document_id": 7, "source_id": 7, "filename": "grep.txt", "chunk_index": 0, "snippet": ERR_CHUNK},
        {"document_id": 7, "source_id": 7, "filename": "grep.txt", "chunk_index": 2,
         "snippet": "err_disk is lower case"},
    ]
    capped = await document_grep.matching_chunks(
        document_grep.compile_pattern(r"ERR_[A-Z]+"), rows, {7: "grep.txt"}, 1
    )
    assert [m["chunk_index"] for m in capped] == [0]


@pytest.mark.asyncio
async def test_a_pattern_over_the_cap_is_refused_before_it_is_compiled_or_anything_is_read():
    from modules.tools.discovery.handlers_documents import grep_documents

    # "(" repeated is not a valid expression: the length sentence proves the cap comes first.
    too_long = "(" * (document_grep.GREP_PATTERN_MAX_CHARS + 1)
    res = await grep_documents(db=None, workspace_id="ws", params={"pattern": too_long})

    assert res == {"success": False, "error": document_grep.PATTERN_TOO_LONG}
    assert document_grep.compile_pattern("a" * document_grep.GREP_PATTERN_MAX_CHARS).pattern


def test_an_invalid_pattern_is_still_a_clear_error():
    with pytest.raises(document_grep.GrepRefused, match=r"^Invalid regular expression: "):
        document_grep.compile_pattern("(")
    with pytest.raises(document_grep.GrepRefused, match=r"^Invalid regular expression: "):
        document_grep.compile_pattern("[a-")


@pytest.mark.asyncio
@pytest.mark.parametrize("not_text", [123, ["ERR"], {"a": 1}, b"ERR"])
async def test_a_pattern_that_is_not_text_is_refused_before_anything_is_read(not_text):
    from modules.tools.discovery.handlers_documents import grep_documents

    res = await grep_documents(db=None, workspace_id="ws", params={"pattern": not_text})

    assert res == {"success": False, "error": document_grep.PATTERN_NOT_TEXT}


@pytest.mark.asyncio
async def test_the_pattern_is_compiled_in_a_worker_thread(monkeypatch):
    calls = []

    async def recording_to_thread(func, /, *args, **kwargs):
        calls.append(func)
        return func(*args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", recording_to_thread)

    assert (await document_grep.compiled(r"ERR_[A-Z]+")).pattern == r"ERR_[A-Z]+"
    assert calls == [document_grep.compile_pattern]


# --------------------------------------------------------------------------- #
# Integration (real Postgres): the handler's answer
# --------------------------------------------------------------------------- #

@pytest.mark.integration
@pytest.mark.asyncio
async def test_an_ordinary_grep_keeps_its_answer(db_session, seed_workspace):
    """The control: a successful call's answer is unchanged, key for key."""
    from modules.tools.discovery.handlers_documents import grep_documents

    ws = seed_workspace()
    doc_id = _seed_chunks(db_session, ws, [ERR_CHUNK, "nothing to see"])

    res = await grep_documents(db_session, ws, {"pattern": r"ERR_[A-Z]+"})

    assert res == {
        "success": True,
        "pattern": r"ERR_[A-Z]+",
        "matches": [{"document_id": doc_id, "source_id": doc_id, "filename": "grep.txt",
                     "chunk_index": 0, "snippet": ERR_CHUNK}],
        "count": 1,
        "scanned_chunks": 2,
        "truncated": False,
    }


@pytest.mark.integration
@pytest.mark.asyncio
async def test_a_search_that_runs_out_of_time_answers_the_sentence_and_no_matches(
    db_session, seed_workspace, monkeypatch
):
    from modules.tools.discovery.handlers_documents import grep_documents

    ws = seed_workspace()
    _seed_chunks(db_session, ws, [ERR_CHUNK, "ERR_DISK"])

    def out_of_time(rx, rows, doc_names, limit, seconds):
        raise TimeoutError("regex timed out")

    monkeypatch.setattr(document_grep, "grep_rows", out_of_time)

    res = await grep_documents(db_session, ws, {"pattern": r"ERR_[A-Z]+"})

    assert res == {"success": False, "error": document_grep.PATTERN_TOO_SLOW}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_a_pattern_that_backtracks_badly_answers_the_sentence(db_session, seed_workspace, monkeypatch):
    """A real search, not a fake: chunk 0 matches at once, chunk 1 never finishes in time,
    and the answer is the sentence, not chunk 0's match."""
    from modules.tools.discovery.handlers_documents import grep_documents

    monkeypatch.setattr(document_grep, "GREP_MATCH_SECONDS", SMALL_DEADLINE_SECONDS)
    ws = seed_workspace()
    _seed_chunks(db_session, ws, ["aa", BACKTRACKING_CHUNK])

    res = await grep_documents(db_session, ws, {"pattern": BACKTRACKING_PATTERN})

    assert res == {"success": False, "error": document_grep.PATTERN_TOO_SLOW}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_the_matching_runs_through_asyncio_to_thread_without_the_session(
    db_session, seed_workspace, monkeypatch
):
    from modules.tools.discovery.handlers_documents import grep_documents

    calls = []

    async def recording_to_thread(func, /, *args, **kwargs):
        calls.append((func, args, kwargs))
        return func(*args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", recording_to_thread)
    ws = seed_workspace()
    _seed_chunks(db_session, ws, [ERR_CHUNK])

    res = await grep_documents(db_session, ws, {"pattern": r"ERR_[A-Z]+"})

    matching = [call for call in calls if call[0] is document_grep.grep_rows]
    assert len(matching) == 1
    _, args, kwargs = matching[0]
    assert all(arg is not db_session for arg in (*args, *kwargs.values()))
    assert res["success"] is True and res["count"] == 1
