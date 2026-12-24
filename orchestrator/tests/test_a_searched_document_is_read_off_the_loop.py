"""A document search's view for the screen: built on a worker thread, reading only the documents
the agent may see, in two queries at most, and with no connection held during a download."""
from __future__ import annotations

import asyncio
import io
import threading
import uuid
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

import core.database.database as database
import core.storage as storage
from modules.tools.formatting import document_text
from modules.tools.formatting.result_formatter import ToolResultFormatter
from modules.tools.tool_router import ToolRouter

FILES = {
    1: ("s3://bucket/a/notes.md", "notes.md"),
    2: ("s3://bucket/a/plan.txt", "plan.txt"),
    3: ("s3://bucket/a/report.pdf", "report.pdf"),
}
CHUNKS = {1: ["one a", "one b"], 2: ["two a"], 3: ["three a", "", "three b"]}


class _Engine:
    """Answers the two reads of the module, and counts the connections that are out."""

    def __init__(self):
        self.out = 0
        self.reads = []

    @contextmanager
    def connect(self):
        self.out += 1
        try:
            yield self
        finally:
            self.out -= 1

    def execute(self, statement, params):
        ids = params["ids"]
        table = "documents" if "FROM documents" in str(statement) else "document_chunks"
        self.reads.append((table, ids))
        if table == "documents":
            rows = [(n, *FILES[n]) for n in ids if n in FILES]
        else:
            rows = [(n, text) for n in ids for text in CHUNKS.get(n, [])]
        return SimpleNamespace(fetchall=lambda: rows)


@pytest.fixture()
def engine(monkeypatch):
    fake = _Engine()
    monkeypatch.setattr(database, "engine", fake)
    return fake


@pytest.fixture()
def bucket(monkeypatch, engine):
    """Object storage: the keys asked for, how many connections were out, and which keys fail."""
    state = SimpleNamespace(asked=[], held=[], failing=set())

    def get_object(Bucket, Key):
        state.asked.append(Key)
        state.held.append(engine.out)
        if Key in state.failing:
            raise RuntimeError("the object cannot be read")
        return {"Body": io.BytesIO(f"whole {Key}".encode())}

    monkeypatch.setattr(storage, "get_s3_client", lambda: SimpleNamespace(get_object=get_object))
    return state


def test_a_text_file_comes_whole_and_any_other_type_as_its_passages(engine, bucket):
    texts = document_text.whole_texts(["3", 1, 2, 1, None, "no number"])

    assert texts == {1: "whole a/notes.md", 2: "whole a/plan.txt", 3: "three a\n\nthree b"}
    assert engine.reads == [("documents", [1, 2, 3]), ("document_chunks", [3])]


def test_no_connection_is_held_while_the_originals_are_downloaded(engine, bucket):
    document_text.whole_texts([1, 2])

    assert sorted(bucket.asked) == ["a/notes.md", "a/plan.txt"]
    assert bucket.held == [0, 0]


def test_an_original_that_cannot_be_downloaded_gives_its_stored_passages(engine, bucket):
    bucket.failing.add("a/notes.md")

    assert document_text.whole_texts([1, 2]) == {1: "one a\n\none b", 2: "whole a/plan.txt"}


def test_a_failed_read_keeps_the_matched_passages(monkeypatch):
    def refuse():
        raise RuntimeError("no database")

    monkeypatch.setattr(database, "engine", SimpleNamespace(connect=refuse))
    view = {"documents": [{"document_id": 1, "content": "matched", "full_content": "matched"}]}

    assert document_text.with_whole_text(view) == view


# ── the router ────────────────────────────────────────────────────────────────

RESULT = {
    "success": True,
    "results": [
        {"document_id": 1, "filename": "notes.md", "content": "matched one", "similarity": 0.9},
        {"document_id": 2, "filename": "plan.txt", "content": "matched two", "similarity": 0.8},
    ],
}


@pytest.fixture()
def router(monkeypatch):
    """A router whose agent may see document 1 only."""
    import modules.rag.retrieval_filters as filters
    import modules.tools.discovery.handlers_documents as handlers

    monkeypatch.setattr(database, "SessionLocal", lambda: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(handlers, "_resolve_agent_team", lambda _db, _agent_id: None)
    monkeypatch.setattr(filters, "allowed_document_ids", lambda _db, _ids, _filters: {"1"})
    built = ToolRouter.__new__(ToolRouter)
    built.formatter = ToolResultFormatter()
    return built


def test_a_document_out_of_scope_is_never_read(router, engine, bucket):
    view = asyncio.run(router._frontend_data(RESULT, "search_knowledge", 5, uuid.uuid4()))

    assert [d["document_id"] for d in view["documents"]] == [1]
    assert view["documents"][0]["full_content"] == "whole a/notes.md"
    assert view["documents"][0]["content"] == "whole a/notes.md"
    assert engine.reads == [("documents", [1])]
    assert bucket.asked == ["a/notes.md"]


def test_the_loop_runs_while_a_documents_view_is_built(router, monkeypatch):
    built_on = []

    def view(*_args):
        built_on.append(threading.get_ident())
        return {"documents": []}

    monkeypatch.setattr(router, "_documents_view", view)

    async def turn():
        await router._frontend_data(RESULT, "search_documents", 5, uuid.uuid4())
        return threading.get_ident()

    loop_thread = asyncio.run(turn())

    assert len(built_on) == 1
    assert built_on[0] != loop_thread
