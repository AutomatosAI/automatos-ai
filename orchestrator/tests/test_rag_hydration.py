"""PRD-154 S1 — RAG full-chunk hydration is batched (one SQL round-trip) and
consumed by the retrieval/format primitives.

Root cause (reports/PLATFORM_DEEP_REVIEW_2026-06.md §2.1): candidates carry only
the 500-char S3 metadata preview; the full chunk text lives in
``document_chunks.content``. ``_expand_to_parent_context`` hydrated it — but via
one query PER candidate (N+1) into ``expanded_content`` that NOTHING read,
because the selection (``_optimize_with_context_optimizer``) kept reading the
500-char ``content`` preview. So the formatter's 4000-char/doc budget never filled.

Most tests pin the fix with NO DB and NO network: the app's session is faked so
we can both (a) count the hydration round-trips — exactly one, regardless of
candidate count — and (b) prove the read-sites consume the hydrated full text,
not the preview. The query itself runs once on real Postgres.
"""
from __future__ import annotations

import os

# --- collection-order guard (Ralph mandate for module-level modules.* import) -
os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

import tests.conftest as _conftest  # noqa: E402
_conftest._restore_real_app_modules()

import asyncio  # noqa: E402
import threading  # noqa: E402

import pytest  # noqa: E402
from sqlalchemy import text  # noqa: E402

from modules.rag.chunk_hydration import fetch_chunk_texts  # noqa: E402
from modules.rag.service import RAGConfig, RAGService  # noqa: E402

PREVIEW_LEN = 500
PREVIEW = "p" * PREVIEW_LEN
WS = "00000000-0000-0000-0000-0000000000c1"


def _expander() -> RAGService:
    """Bare service with parent-child expansion ON and a window of 1 — bypasses
    the DB-reading ``__init__``/``RAGConfig.__post_init__``."""
    svc = RAGService.__new__(RAGService)
    cfg = RAGConfig.__new__(RAGConfig)
    cfg.parent_child_expansion = True
    cfg.expansion_window = 1
    svc.config = cfg
    return svc


class _Sessions:
    """Stands in for ``SessionLocal``: every session answers ``rows``, and says what it was asked,
    on which thread, and whether it was closed."""

    def __init__(self, rows, fails=False):
        self.rows, self.fails, self.asked, self.closed = rows, fails, [], 0

    def __call__(self):
        return self

    def execute(self, _statement, params):
        self.asked.append((params, threading.get_ident()))
        if self.fails:
            raise RuntimeError("the database is away")
        return self

    def mappings(self):
        return self

    def all(self):
        return self.rows

    def close(self):
        self.closed += 1


@pytest.fixture
def sessions(monkeypatch):
    def answer(rows, **kwargs):
        made = _Sessions(rows, **kwargs)
        monkeypatch.setattr("core.database.database.SessionLocal", made)
        return made
    return answer


# ====================================================== batched single query ===


def test_hydration_is_a_single_batched_query(sessions):
    """Three candidates across two documents → exactly one SQL round-trip, and
    every candidate is hydrated with full chunk text well beyond the preview."""
    svc = _expander()
    candidates = [
        {"document_id": "10", "content": PREVIEW, "metadata": {"chunk_index": 5}},
        {"document_id": "10", "content": PREVIEW, "metadata": {"chunk_index": 6}},
        {"document_id": "20", "content": PREVIEW, "metadata": {"chunk_index": 0}},
    ]
    # Full chunk text in PG — each well past the 500-char preview.
    full = {
        (10, 4): "A" * 800, (10, 5): "B" * 800, (10, 6): "C" * 800, (10, 7): "D" * 800,
        (20, 0): "E" * 800, (20, 1): "F" * 800,
    }
    rows = [{"document_id": d, "chunk_index": c, "content": t} for (d, c), t in full.items()]
    made = sessions(rows)

    out = asyncio.run(svc._expand_to_parent_context(candidates, expand_window=1))

    # The whole point: ONE hydration round-trip, not one-per-candidate.
    assert len(made.asked) == 1

    for cand in out:
        body = cand["expanded_content"]
        assert len(body) > PREVIEW_LEN          # hydrated, not the 500-char cap
        assert PREVIEW not in body              # not the preview text


def test_hydration_falls_back_to_preview_when_parent_absent(sessions):
    """A candidate whose parent chunk is not in PG keeps its preview (and the
    single round-trip still holds)."""
    svc = _expander()
    candidates = [{"document_id": "99", "content": PREVIEW, "metadata": {"chunk_index": 3}}]
    made = sessions([])  # nothing comes back from PG

    out = asyncio.run(svc._expand_to_parent_context(candidates, expand_window=1))

    assert len(made.asked) == 1
    assert out[0]["expanded_content"] == PREVIEW


# ============================================ the app's own connections ===


def test_the_chunks_are_read_on_the_apps_connections_off_the_loop(sessions):
    made = sessions([])
    asyncio.run(fetch_chunk_texts([(10, 1), (20, 3)], WS))

    [(params, thread)] = made.asked
    assert params == {"doc_ids": [10, 20], "indexes": [1, 3], "workspace_id": WS}
    assert thread != threading.get_ident()
    assert made.closed == 1


def test_a_failed_read_still_gives_the_connection_back(sessions):
    made = sessions([], fails=True)
    with pytest.raises(RuntimeError):
        asyncio.run(fetch_chunk_texts([(10, 1)], WS))
    assert made.closed == 1


@pytest.mark.integration
def test_only_the_chunks_asked_for_come_back_and_only_the_workspaces(db_session, seed_workspace, monkeypatch):
    from tests.helpers_prd289_turns import Kept

    home, other = seed_workspace(), seed_workspace()
    ids = {}
    for workspace in (home, other):
        ids[workspace] = db_session.execute(
            text("INSERT INTO documents (filename, status, workspace_id) "
                 "VALUES ('notes.md', 'completed', CAST(:ws AS uuid)) RETURNING id"), {"ws": workspace}).scalar()
        for index in range(3):
            db_session.execute(
                text("INSERT INTO document_chunks (document_id, chunk_index, content) VALUES (:doc, :index, :content)"),
                {"doc": ids[workspace], "index": index, "content": f"part {index}"})
    db_session.flush()
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: Kept(db_session))
    asked = [(ids[home], 0), (ids[home], 2), (ids[home], 9), (ids[other], 1)]

    def found(workspace_id):
        rows = asyncio.run(fetch_chunk_texts(asked, workspace_id))
        return sorted((row["document_id"], row["chunk_index"], row["content"]) for row in rows)

    in_home = [(ids[home], 0, "part 0"), (ids[home], 2, "part 2")]
    assert found(home) == in_home
    assert found(None) == sorted([*in_home, (ids[other], 1, "part 1")])


# ===================================================== read-sites consume it ===


def test_optimizer_consumes_hydrated_text():
    """``_optimize_with_context_optimizer`` must surface
    ``expanded_content`` into the selected chunk."""
    svc = RAGService.__new__(RAGService)
    candidates = [{
        "document_id": "10",
        "content": PREVIEW,
        "expanded_content": "G" * 3000,
        "similarity": 0.9,
        "source_file": "doc.md",
        "metadata": {"chunk_index": 5},
    }]
    result = asyncio.run(
        svc._optimize_with_context_optimizer(
            "q", candidates, max_chunks=5, max_tokens=100_000, diversity=0.3
        )
    )
    assert result.chunks
    assert result.chunks[0]["content"] == "G" * 3000
