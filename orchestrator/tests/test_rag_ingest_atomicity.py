"""PRD-142 Wave 3 · WS-J · W3-S8 — RAG atomicity + tenant + heartbeat.

The RAG primitive's BRAIN §3.x contract says: *ingest→chunk→embed→index is
atomic per document, and delete removes the vector*. The §H DoD adds:
*failure path tested, tenant-isolated, observable via heartbeat finding*.

Today the dual-write to Postgres ``document_chunks`` + the S3 Vectors backend
isn't fully atomic — if the S3 batch insert raises, the in-flight Postgres
chunk inserts rely on garbage-collection rollback rather than an explicit
``conn.rollback()``, and if the chunks commit but a *later* step (status
update, graph hook) fails we'd leak S3 vectors for a doc Postgres
will mark FAILED. The delete path likewise tears down Postgres rows but
never asked the S3 backend to drop the vectors — the §H "delete removes the
vector" line goes one way only.

These tests pin the W3-S8 hardening contract:

* **Atomicity (failure path):** when ``S3Vectors.add_documents`` raises,
  ``chunk_store.replace_chunks`` rolls the chunk INSERTs back and re-raises —
  no half-indexed doc, and the document's earlier chunks stay searchable.
* **Workspace isolation (A4):** every chunk INSERT carries the document's
  ``workspace_id``; the helper never lets a None / cross-workspace value
  through, so the search-side workspace filter has a real boundary to
  enforce.
* **Delete removes the vector (§H):** the manager's ``delete_document``
  asks the S3 backend to drop the chunk-vectors for the doc when S3
  Vectors mode is on, never just-postgres.
* **Heartbeat (W3-S1 wiring):** the manager emits a ``rag`` /
  ``green`` finding on ingest success and a ``rag`` / ``down`` finding
  on failure via the W3-S1 helper — un-instrumented before this story.

Pure unit shape — heavy infra (boto3, ``docx``) is stubbed in
``sys.modules`` before importing ``modules.rag.ingestion.manager`` so the
test runs without AWS / DOCX deps, mirroring the
``test_memory_single_write_path`` pattern.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest


# ---------------------------------------------------------------------------
# Path / env / heavy-module stubs — must run BEFORE importing the manager.
# ---------------------------------------------------------------------------

ORCH_ROOT = Path(__file__).resolve().parent.parent
if str(ORCH_ROOT) not in sys.path:
    sys.path.insert(0, str(ORCH_ROOT))

for _k, _v in {
    "POSTGRES_USER": "test",
    "POSTGRES_PASSWORD": "test",
    "POSTGRES_HOST": "localhost",
    "POSTGRES_PORT": "5432",
    "POSTGRES_DB": "test",
}.items():
    os.environ.setdefault(_k, _v)


def _stub_module(name, **attrs):
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules.setdefault(name, mod)
    return sys.modules[name]


# boto3 — used at module level in manager.py. Only ``boto3.client`` is
# referenced from the test surface; everything else can be a MagicMock.
if "boto3" not in sys.modules:
    _boto = types.ModuleType("boto3")
    _boto.client = MagicMock(return_value=MagicMock())
    sys.modules["boto3"] = _boto

# botocore.exceptions.ClientError — manager.py imports it at top-level.
if "botocore" not in sys.modules:
    _botocore = types.ModuleType("botocore")
    _botocore_exc = types.ModuleType("botocore.exceptions")

    class _ClientError(Exception):
        pass

    _botocore_exc.ClientError = _ClientError
    sys.modules["botocore"] = _botocore
    sys.modules["botocore.exceptions"] = _botocore_exc

# magic stubs are typically present, but a couple of CI envs lack it.
if "magic" not in sys.modules:
    _magic = types.ModuleType("magic")
    _magic.from_file = lambda *a, **k: "text/plain"
    sys.modules["magic"] = _magic

import importlib.util  # noqa: E402

# pytesseract / PIL are pulled by the multimodal processors which
# manager.py reaches only at *call* time — but ``modules.rag.__init__`` does
# top-level eager imports, so stubbing here is the simplest unblock when
# Pillow is not installed. Never shadow a real Pillow installation in
# sys.modules, or later tests in the same shard fail on PIL.Image / PIL.ImageCms.
sys.modules.setdefault("pytesseract", types.ModuleType("pytesseract"))

_LEAKED_PARENT_STUBS: dict[str, types.ModuleType] = {}

if "PIL" not in sys.modules and importlib.util.find_spec("PIL") is None:
    _pil = types.ModuleType("PIL")
    _pil_img = types.ModuleType("PIL.Image")
    _pil_img.Image = type("Image", (), {})  # type-annotation marker
    _pil.Image = _pil_img
    sys.modules["PIL"] = _pil
    sys.modules["PIL.Image"] = _pil_img
    _LEAKED_PARENT_STUBS["PIL"] = _pil
    _LEAKED_PARENT_STUBS["PIL.Image"] = _pil_img


# ---------------------------------------------------------------------------
# Parent-package isolation. ``modules.rag.__init__`` eagerly loads the full
# service + chunking + ingestion + multimodal chain (network-touching
# embedding manager construction + heavy tokenizers); the manager module
# itself is testable in isolation, so stub the parent packages BEFORE
# importing it. Mirrors the consumers.chatbot stub pattern in
# ``test_memory_single_write_path``.
# ---------------------------------------------------------------------------

# Record the path-only parent stubs we create so ``teardown_module`` can drop
# them again — a leaked bare ``modules`` stub has no ``tools`` attribute and
# breaks later siblings' ``monkeypatch.setattr("modules.tools.…")`` walks.
for _pkg in ("modules", "modules.rag", "modules.rag.ingestion"):
    if _pkg not in sys.modules:
        _stub = types.ModuleType(_pkg)
        _stub.__path__ = [str(ORCH_ROOT / _pkg.replace(".", "/"))]
        sys.modules[_pkg] = _stub
        _LEAKED_PARENT_STUBS[_pkg] = _stub

# semantic_chunker / multimodal are referenced from manager.py inside ``try``
# blocks — they fail to import gracefully. Pre-stub so the try block fails
# fast without dragging in PIL/Image internals. The ``modules.rag.chunking``
# stub carries a path like its parents: manager.py imports the vendored
# splitters from ``modules.rag.chunking.text_splitters`` at module top
# (PRD-262 US-026), so a bare stub would fail the import whenever this module
# is collected before anything loads the real ``modules.rag``.
_chunking_stub = types.ModuleType("modules.rag.chunking")
_chunking_stub.__path__ = [str(ORCH_ROOT / "modules" / "rag" / "chunking")]
if sys.modules.setdefault("modules.rag.chunking", _chunking_stub) is _chunking_stub:
    _LEAKED_PARENT_STUBS["modules.rag.chunking"] = _chunking_stub
_sc_stub = types.ModuleType("modules.rag.chunking.semantic_chunker")
_sc_stub.SemanticChunker = MagicMock()
_sc_stub.ChunkingStrategy = MagicMock()
sys.modules.setdefault("modules.rag.chunking.semantic_chunker", _sc_stub)

# Pre-stub multimodal so import-time references resolve without pytesseract /
# PIL internals being walked.
_mm_stub = types.ModuleType("modules.rag.ingestion.multimodal")
_mm_stub.TableProcessor = MagicMock
_mm_stub.FormulaProcessor = MagicMock
_mm_stub.ImageProcessor = MagicMock
_mm_stub.MultimodalDocumentProcessor = MagicMock
sys.modules.setdefault("modules.rag.ingestion.multimodal", _mm_stub)
_LEAKED_PARENT_STUBS["modules.rag.chunking.semantic_chunker"] = _sc_stub
_LEAKED_PARENT_STUBS["modules.rag.ingestion.multimodal"] = _mm_stub

_manager_path = ORCH_ROOT / "modules" / "rag" / "ingestion" / "manager.py"
_spec = importlib.util.spec_from_file_location(
    "modules.rag.ingestion.manager", str(_manager_path)
)
_manager_mod = importlib.util.module_from_spec(_spec)
sys.modules["modules.rag.ingestion.manager"] = _manager_mod
_LEAKED_PARENT_STUBS["modules.rag.ingestion.manager"] = _manager_mod
_spec.loader.exec_module(_manager_mod)


def teardown_module(module):
    """Drop the path-only ``modules.*`` stubs this module installed so they
    don't poison sibling tests' attribute walks (e.g. a bare ``modules`` stub
    with no ``tools`` attr breaking ``monkeypatch.setattr("modules.tools.…")``).
    Identity-checked so we never evict a real import or another test's stub."""
    for _name, _stub in _LEAKED_PARENT_STUBS.items():
        if sys.modules.get(_name) is _stub:
            del sys.modules[_name]


DocumentChunk = _manager_mod.DocumentChunk
DocumentManager = _manager_mod.DocumentManager
DocumentStatus = _manager_mod.DocumentStatus
DocumentType = _manager_mod.DocumentType


def _bare_manager(*, workspace_id="ws-rag-1", use_s3=True, s3_backend=None):
    """Build a DocumentManager via ``__new__`` so we never run ``__init__``
    (which hits S3, embeddings, and the embedding manager). Attributes
    needed by the methods under test are set explicitly; everything else
    is left undefined so an accidental side-effect blows up loudly.
    """
    mgr = DocumentManager.__new__(DocumentManager)
    mgr.workspace_id = workspace_id
    mgr.use_s3_vectors = use_s3
    mgr._s3_backend = s3_backend if s3_backend is not None else MagicMock()
    mgr.db_config = {"host": "x"}
    mgr.s3_bucket = "test-bucket"
    return mgr


def _chunk(idx=0, *, document_id=42, content="hello world chunk content", embedding=None):
    c = DocumentChunk(
        document_id=document_id,
        chunk_index=idx,
        content=content,
        embedding=embedding or [0.1] * 8,
        metadata={"chunk_index": idx},
        parent_content=None,
    )
    if not hasattr(c, "headers"):
        c.headers = None
    return c


class _RecordingCursor:
    """Records its connection's statements so we can assert against the dual-write."""

    def __init__(self, conn):
        self.conn = conn
        self.rowcount = 0
        self._row = None

    def execute(self, stmt, params=None):
        self.conn.executes.append((str(stmt), tuple(params) if params else ()))
        if self.conn.fail_on and self.conn.fail_on in str(stmt):
            raise RuntimeError(self.conn.fail_on)
        if "FOR UPDATE" in str(stmt):
            self._row = (42,) if self.conn.document_there else None
        else:
            self._row = None
        # Simulate "1 row deleted/inserted" for DELETE assertions.
        if "DELETE" in str(stmt).upper():
            self.rowcount = 1
        return None

    def fetchone(self):
        return self._row

    def fetchall(self):
        return [(index,) for index in self.conn.old]

    def close(self):
        pass


class _RecordingConn:
    """Records commit/rollback so atomicity can be asserted. ``old``: the numbers of the
    chunks its document holds."""

    def __init__(self, old=()):
        self.old = old
        self.executes: list[tuple[str, tuple]] = []
        self.fail_on = None
        self.document_there = True
        self.commits = 0
        self.rollbacks = 0
        self.closed = False

    def cursor(self, *_a, **_k):
        return _RecordingCursor(self)

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def close(self):
        self.closed = True


# ===========================================================================
# 1. ATOMICITY — failure path: S3 raises => conn.rollback() + re-raise.
# ===========================================================================


def _store(monkeypatch, vectors, chunks, *, old=(), document_id=42, workspace_id="ws-rag-1",
           filename="report.pdf", file_type=DocumentType.PDF):
    """Run ``replace_chunks`` over a recording connection whose document holds the chunks ``old``."""
    conn = _RecordingConn(old)
    monkeypatch.setattr(_manager_mod.psycopg2, "connect", MagicMock(return_value=conn))
    source = _manager_mod.IngestSource(document_id=document_id, workspace_id=workspace_id, filename=filename,
                                       file_path="/tmp/3f9c.tmp", file_type=file_type)
    return conn, lambda: _manager_mod.replace_chunks({"host": "x"}, vectors, source, chunks, 100)


def _vectors(**kw):
    return MagicMock(add_documents=MagicMock(return_value=[], **kw), delete_keys=MagicMock(return_value=(0, 0)))


def _inserts(conn):
    return [(s, p) for s, p in conn.executes if "INSERT INTO document_chunks" in s]


def test_persist_rolls_back_chunks_when_s3_raises(monkeypatch):
    """If the S3 batch insert raises, the chunk INSERTs MUST be rolled back before
    the failure is re-raised, so they don't survive without their vector
    counterparts ("atomic per document"), and the document's earlier vectors
    MUST be left alone: only the keys this run was writing are taken back."""
    backend = _vectors(side_effect=RuntimeError("S3 vector outage"))
    conn, store = _store(monkeypatch, backend, [_chunk(0), _chunk(1)], old=(0, 1, 2))

    with pytest.raises(RuntimeError, match="S3 vector outage"):
        store()

    assert len(_inserts(conn)) == 2, "expected 2 chunk INSERTs before the S3 call"
    assert conn.rollbacks == 1, "expected exactly 1 explicit rollback on S3 failure"
    assert conn.commits == 0, "no commit may run on the failure path"
    backend.delete_keys.assert_called_once_with(["doc_42_chunk_3", "doc_42_chunk_4"])


def test_persist_replaces_exactly_the_old_vectors_on_the_happy_path(monkeypatch):
    """The new vectors have keys of their own, and once the transaction is
    committed exactly the old chunks' vectors are deleted."""
    backend = _vectors()
    conn, store = _store(monkeypatch, backend, [_chunk(0), _chunk(1)], old=(0, 1, 2))
    backend.delete_keys.side_effect = lambda _keys: (conn.commits, 0) if conn.commits else pytest.fail(
        "an old vector was deleted before the new chunks were committed")

    store()

    (documents,) = [call.kwargs["documents"] for call in backend.add_documents.call_args_list]
    assert [d["chunk_index"] for d in documents] == [3, 4]
    assert [p[1] for _s, p in _inserts(conn)] == [3, 4]
    backend.delete_keys.assert_called_once_with(["doc_42_chunk_0", "doc_42_chunk_1", "doc_42_chunk_2"])
    assert conn.rollbacks == 0 and conn.commits == 1 and conn.closed


def test_a_first_ingest_is_numbered_from_zero_and_deletes_no_vector(monkeypatch):
    backend = _vectors()
    conn, store = _store(monkeypatch, backend, [_chunk(0), _chunk(1)])
    store()
    assert [p[1] for _s, p in _inserts(conn)] == [0, 1]
    backend.delete_keys.assert_not_called()


def test_a_later_failure_takes_the_new_vectors_back(monkeypatch):
    """The status update fails once the vectors are in: they go again, and the old ones stay."""
    backend = _vectors()
    conn, store = _store(monkeypatch, backend, [_chunk(0)], old=(0,))
    conn.fail_on = "UPDATE documents"
    with pytest.raises(RuntimeError, match="UPDATE documents"):
        store()
    assert conn.commits == 0 and conn.rollbacks == 1
    backend.delete_keys.assert_called_once_with(["doc_42_chunk_1"])


def test_an_old_vector_that_cannot_be_deleted_does_not_fail_the_document(monkeypatch):
    backend = _vectors()
    backend.delete_keys.side_effect = RuntimeError("S3 vector outage")
    conn, store = _store(monkeypatch, backend, [_chunk(0)], old=(0,))
    store()
    assert conn.commits == 1 and conn.rollbacks == 0


def test_a_document_deleted_meanwhile_is_not_stored(monkeypatch):
    backend = _vectors()
    conn, store = _store(monkeypatch, backend, [_chunk(0)])
    conn.document_there = False
    with pytest.raises(LookupError):
        store()
    assert conn.commits == 0 and _inserts(conn) == []
    backend.add_documents.assert_not_called()


def test_persist_without_a_vector_store_keeps_the_embedding_in_postgres(monkeypatch):
    """Local mode: the chunk INSERT carries the embedding column itself, so
    there's no separate vector step, and the numbers start at 0 again."""
    conn, store = _store(monkeypatch, None, [_chunk(0)], old=(0, 1), document_id=99, filename="note.txt",
                         file_type=DocumentType.TEXT)
    store()
    ((statement, params),) = _inserts(conn)
    assert "embedding" in statement and [0.1] * 8 in params and params[1] == 0
    assert conn.rollbacks == 0 and conn.commits == 1


# ===========================================================================
# 2. WORKSPACE ISOLATION (A4) — chunk INSERTs carry workspace_id; the S3
#    side stores under a workspace-scoped backend.
# ===========================================================================


def test_persist_includes_workspace_id_in_chunk_insert(monkeypatch):
    """Every chunk INSERT MUST include the document's workspace_id as a
    bound parameter — the read-side filter at ``service.py::_get_candidates``
    relies on it. A None / fabricated workspace_id is the cross-tenant
    leak primitive (A4)."""
    conn, store = _store(monkeypatch, _vectors(), [_chunk(0)], document_id=7, workspace_id="ws-A")
    store()
    assert _inserts(conn), "expected at least one chunk INSERT"
    for stmt, params in _inserts(conn):
        assert "workspace_id" in stmt, "INSERT INTO document_chunks must name the workspace_id column"
        assert "ws-A" in params, f"workspace_id 'ws-A' must be bound in the chunk INSERT params; got {params!r}"


def test_s3_vector_metadata_names_the_workspace_and_the_documents_own_name(monkeypatch):
    """Ingest passes ``workspace_id`` through to the document records given to
    add_documents, so the metadata stays workspace-tagged downstream, and the
    document's name, which search results cite, not the local file's."""
    backend = _vectors()
    _conn, store = _store(monkeypatch, backend, [_chunk(0)], document_id=11, workspace_id="ws-A",
                          filename="ws-a-doc.txt", file_type=DocumentType.TEXT)
    store()
    documents = backend.add_documents.call_args.kwargs["documents"]
    assert documents, "expected the chunks to be fed to the vector store"
    for doc in documents:
        assert doc.get("workspace_id") == "ws-A", f"the payload must carry workspace_id='ws-A'; got {doc!r}"
        assert doc["file_name"] == doc["source_file"] == "ws-a-doc.txt"


# ===========================================================================
# 3. DELETE REMOVES THE VECTOR — §H "delete removes the vector".
# ===========================================================================


def test_delete_document_removes_s3_vectors_when_s3_mode(monkeypatch):
    """``delete_document`` must drop the chunk-vectors from the S3 backend
    when ``use_s3_vectors=True`` — today the manager tears down Postgres
    rows only, leaving orphan vectors per workspace per deleted doc.
    """
    backend = MagicMock()
    backend.delete_documents = MagicMock(return_value=3)

    mgr = _bare_manager(s3_backend=backend)

    # Replace psycopg2.connect with a recording conn so the postgres delete
    # path runs without a real DB. Use monkeypatch (not a raw module assign):
    # ``_manager_mod.psycopg2`` is the one shared psycopg2 module, so a raw
    # ``psycopg2.connect = ...`` leaks the mock process-wide and the next test
    # to open a REAL connection on the shared engine (test_w2s5) gets a fake
    # conn fed to SQLAlchemy's on_connect ``register_uuid`` → TypeError.
    # monkeypatch restores the real connect at teardown.
    fake_conn = _RecordingConn()
    monkeypatch.setattr(_manager_mod.psycopg2, "connect", MagicMock(return_value=fake_conn))

    ok = mgr.delete_document(42)
    assert ok is True

    backend.delete_documents.assert_called_once_with("42"), (
        "S3 backend must be asked to drop the chunk-vectors for the doc"
    )


def test_delete_document_skips_s3_when_legacy_pgvector_mode(monkeypatch):
    """In legacy pgvector mode there are no S3 vectors to drop — the
    delete path must NOT call delete_documents on a backend that does not
    own those vectors."""
    backend = MagicMock()
    mgr = _bare_manager(use_s3=False, s3_backend=backend)

    # monkeypatch so the global psycopg2.connect is restored at teardown.
    monkeypatch.setattr(_manager_mod.psycopg2, "connect", MagicMock(return_value=_RecordingConn()))

    mgr.delete_document(7)

    backend.delete_documents.assert_not_called()


def test_delete_document_does_not_raise_when_s3_cleanup_fails(monkeypatch):
    """Postgres commit has already happened by the time we ask S3 to drop
    its vectors — an S3 outage at that point is a logged warning, not a
    user-visible 500. Otherwise a flaky S3 would block deletes the
    foreground row was already gone for."""
    backend = MagicMock()
    backend.delete_documents = MagicMock(side_effect=RuntimeError("S3 outage"))
    mgr = _bare_manager(s3_backend=backend)

    # monkeypatch so the global psycopg2.connect is restored at teardown.
    monkeypatch.setattr(_manager_mod.psycopg2, "connect", MagicMock(return_value=_RecordingConn()))

    # Must NOT raise — S3 failure is best-effort after the postgres commit.
    ok = mgr.delete_document(42)
    assert ok is True


# ===========================================================================
# 4. HEARTBEAT (W3-S1 wiring) — rag/green on success, rag/down on failure.
# ===========================================================================


def test_emit_ingest_heartbeat_green_on_success(monkeypatch):
    """The manager exposes a small wrapper that calls
    ``services.heartbeat_service.emit_primitive_finding`` with primitive='rag'
    and the appropriate status. This is the W3-S1 pathfinder wiring for
    the RAG tile."""
    calls: list[tuple] = []

    def _fake_emit(workspace_id, primitive, status, detail=""):
        calls.append((workspace_id, primitive, status, detail))
        return True

    fake_module = types.ModuleType("services.heartbeat_service")
    fake_module.emit_primitive_finding = _fake_emit
    monkeypatch.setitem(sys.modules, "services.heartbeat_service", fake_module)

    mgr = _bare_manager(workspace_id="ws-rag-2")
    mgr._emit_ingest_heartbeat(document_id=42, status="green", detail="2 chunks")

    assert calls == [("ws-rag-2", "rag", "green", "2 chunks")]


def test_emit_ingest_heartbeat_down_on_failure(monkeypatch):
    """A failure surfaces as 'down' so the per-primitive tile reflects the
    real outage state instead of staying stale on the last 'green'."""
    calls: list[tuple] = []

    def _fake_emit(workspace_id, primitive, status, detail=""):
        calls.append((workspace_id, primitive, status, detail))
        return True

    fake_module = types.ModuleType("services.heartbeat_service")
    fake_module.emit_primitive_finding = _fake_emit
    monkeypatch.setitem(sys.modules, "services.heartbeat_service", fake_module)

    mgr = _bare_manager(workspace_id="ws-rag-2")
    mgr._emit_ingest_heartbeat(
        document_id=99, status="down", detail="S3 vector outage"
    )

    assert calls == [("ws-rag-2", "rag", "down", "S3 vector outage")]


def test_emit_ingest_heartbeat_swallows_emit_failure(monkeypatch):
    """A failed heartbeat write NEVER breaks the ingest path — the §H
    'observable' line is best-effort. (Mirrors the
    ``emit_primitive_finding`` swallow guarantee already in W3-S1.)"""

    def _raising_emit(*_a, **_k):
        raise RuntimeError("heartbeat DB unreachable")

    fake_module = types.ModuleType("services.heartbeat_service")
    fake_module.emit_primitive_finding = _raising_emit
    monkeypatch.setitem(sys.modules, "services.heartbeat_service", fake_module)

    mgr = _bare_manager(workspace_id="ws-rag-2")
    # MUST NOT raise.
    mgr._emit_ingest_heartbeat(
        document_id=42, status="green", detail="ok"
    )


def test_emit_ingest_heartbeat_skips_when_no_workspace(monkeypatch):
    """No workspace_id => no per-workspace tile to update — silent skip,
    not a defaulted ws ID (A4: workspace_id is carried, never guessed)."""
    calls: list[tuple] = []

    def _fake_emit(*a, **k):
        calls.append((a, k))
        return True

    fake_module = types.ModuleType("services.heartbeat_service")
    fake_module.emit_primitive_finding = _fake_emit
    monkeypatch.setitem(sys.modules, "services.heartbeat_service", fake_module)

    mgr = _bare_manager(workspace_id=None)
    mgr._emit_ingest_heartbeat(document_id=42, status="green")

    assert calls == [], (
        "no workspace_id must mean no emit; never fabricate a default"
    )
