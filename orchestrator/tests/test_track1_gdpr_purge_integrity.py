"""Track 1 GDPR purge integrity & erasure completeness regression tests.

Covers:
1. Honest failure reporting when any SQL table returns the ``-1`` error sentinel
   (both in ``workspace_purge.purge_workspace_sync`` rollback/hold and in
   ``gdpr_service._failed_steps``).
2. Post-erasure ``gdpr:erasure`` audit receipt persistence with nullable
   ``audit_logs.workspace_id`` (``ON DELETE SET NULL``) after the workspace row
   is hard-deleted.
3. Multi-bucket / multi-prefix S3 erasure (``workspaces/{id}/``,
   ``generated-images/{id}/``, distinct ``RECIPE_LOG_S3_BUCKET``, and
   ``SOCIALS_PUBLIC_MEDIA_BUCKET/brand-references/{id}/``).
4. Paginated S3 Vectors erasure for workspace documents and cloud documents.
5. Local ``DOCUMENT_STORAGE_DIR/<workspace_id>`` cleanup without touching
   sibling workspaces.
6. Redis ``CacheService.clear_workspace`` and ``GraphifyService.invalidate_cache``
   eviction during workspace purge.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List
from uuid import uuid4

from botocore.exceptions import ClientError
from sqlalchemy import text

from config import config
from core.cache.service import CacheService
from core.workspaces.audit import AuditLog
from services import gdpr_service, workspace_purge


class _FakePaginator:
    def __init__(self, store: Dict[tuple[str, str], List[str]], missing_buckets: set[str] | None = None):
        self._store = store
        self._missing = missing_buckets or set()

    def paginate(self, Bucket: str, Prefix: str):
        if Bucket in self._missing:
            raise ClientError({"Error": {"Code": "NoSuchBucket", "Message": "missing"}}, "ListObjectsV2")
        keys = [k for (b, p), ks in self._store.items() if b == Bucket and p == Prefix for k in ks]
        yield {"Contents": [{"Key": k} for k in keys]}


class _FakeS3:
    def __init__(self, store: Dict[tuple[str, str], List[str]], missing_buckets: set[str] | None = None):
        self.store = store
        self.missing_buckets = missing_buckets or set()
        self.deleted_calls: List[tuple[str, List[str]]] = []

    def get_paginator(self, name: str):
        assert name == "list_objects_v2"
        return _FakePaginator(self.store, self.missing_buckets)

    def delete_objects(self, Bucket: str, Delete: dict):
        keys = [obj["Key"] for obj in Delete["Objects"]]
        self.deleted_calls.append((Bucket, keys))
        return {"Deleted": [{"Key": k} for k in keys], "Errors": []}


class _FakeRedis:
    def __init__(self, keys: List[str]):
        self.keys_set = set(keys)

    def scan_iter(self, match: str = "*", count: int = 500):
        import fnmatch

        return iter([k for k in sorted(self.keys_set) if fnmatch.fnmatch(k, match)])

    def delete(self, *keys: str):
        for k in keys:
            self.keys_set.discard(k)
        return len(keys)


def test_gdpr_failed_steps_flags_sql_minus_one_sentinel_and_store_errors():
    """A ``-1`` SQL sentinel or store error must never produce ``complete: True``."""
    failed = gdpr_service._failed_steps(
        {"close": True, "field_memory": 0, "durable_memory": 0},
        {"workspace_row_deleted": True, "rows_deleted": {"agents": 2, "orphan_tbl": -1}},
    )
    assert "sql" in failed

    failed_extra = gdpr_service._failed_steps(
        {"close": True, "field_memory": 0, "durable_memory": 0},
        {
            "workspace_row_deleted": True,
            "rows_deleted": {},
            "s3_vectors_errors": 1,
            "local_file_errors": 1,
            "cache_errors": 1,
        },
    )
    assert set(failed_extra) == {"s3_vectors", "local_files", "cache"}


def test_purge_holds_and_rolls_back_when_any_sql_table_fails(monkeypatch):
    """If ``_delete_rows`` records ``-1`` for any table, the workspace row stays soft-deleted."""
    from core.database.database import SessionLocal

    ws_id = uuid4()
    s = SessionLocal()
    try:
        s.execute(
            text("INSERT INTO workspaces (id, name, deleted_at) VALUES (CAST(:id AS uuid), 't1-gdpr-hold', NOW())"),
            {"id": str(ws_id)},
        )
        s.commit()
    finally:
        s.close()

    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "QDRANT_URL", "")
    monkeypatch.setattr(config, "S3_VECTORS_ENABLED", False)
    monkeypatch.setattr(workspace_purge, "_build_s3_client", lambda: None)
    monkeypatch.setattr(workspace_purge, "_delete_rows", lambda db, wid: {"agents": 1, "stuck_table": -1})

    try:
        res = workspace_purge.purge_workspace_sync(ws_id)
        assert res.skipped_reason == workspace_purge.SQL_DELETE_FAILED
        assert res.workspace_row_deleted is False
        assert res.failed_tables == ["stuck_table"]

        check = SessionLocal()
        try:
            still_present = check.execute(
                text("SELECT 1 FROM workspaces WHERE id = CAST(:id AS uuid)"), {"id": str(ws_id)}
            ).first()
            assert still_present is not None
        finally:
            check.close()
    finally:
        cleanup = SessionLocal()
        try:
            cleanup.execute(text("DELETE FROM workspaces WHERE id = CAST(:id AS uuid)"), {"id": str(ws_id)})
            cleanup.commit()
        finally:
            cleanup.close()


def test_audit_log_model_allows_null_workspace_id_and_gdpr_uses_it(monkeypatch):
    """Post-erasure ``gdpr:erasure`` writes ``workspace_id=None`` with ``resource_id`` preserved."""
    col = AuditLog.__table__.c.workspace_id
    assert col.nullable is True
    fk = next(iter(col.foreign_keys))
    assert fk.ondelete == "SET NULL"

    captured: List[Dict[str, Any]] = []

    class _RecordingAuditService:
        def __init__(self, db):
            self.db = db

        def log(self, **kwargs):
            captured.append(kwargs)
            return object()

    import core.workspaces.audit as audit_mod

    monkeypatch.setattr(audit_mod, "AuditService", _RecordingAuditService)
    monkeypatch.setattr(gdpr_service, "_close_workspace", lambda ws: True)
    monkeypatch.setattr(gdpr_service, "_erase_field_memory", lambda ws, subject_id=None: 0)
    monkeypatch.setattr(gdpr_service, "_erase_durable_memory", lambda ws, subject_id=None: 0)
    monkeypatch.setattr(
        gdpr_service,
        "_purge_sql",
        lambda ws: {"workspace_row_deleted": True, "rows_deleted": {"agents": 1}},
    )

    ws = uuid4()
    res = gdpr_service.erase_workspace(object(), ws, requested_by="user:42")
    assert res["complete"] is True
    assert len(captured) == 1
    row = captured[0]
    assert row["action"] == "gdpr:erasure"
    assert row["workspace_id"] is None
    assert row["resource_id"] == str(ws)
    assert row["details"]["erased_workspace_id"] == str(ws)


def test_multi_bucket_s3_purge_covers_images_logs_and_public_media(monkeypatch):
    """S3 purge wipes documents, generated images, distinct recipe logs, and public brand media."""
    ws = uuid4()
    store = {
        ("docs-bkt", f"workspaces/{ws}/"): [f"workspaces/{ws}/doc1.pdf"],
        ("docs-bkt", f"generated-images/{ws}/"): [f"generated-images/{ws}/img1.png"],
        ("logs-bkt", f"workspaces/{ws}/"): [f"workspaces/{ws}/logs/step_1.json"],
        ("pub-bkt", f"brand-references/{ws}/"): [f"brand-references/{ws}/ref.png"],
    }
    fake_s3 = _FakeS3(store)
    monkeypatch.setattr(config, "S3_DOCUMENTS_BUCKET", "docs-bkt")
    monkeypatch.setattr(config, "RECIPE_LOG_S3_BUCKET", "logs-bkt")
    monkeypatch.setattr(config, "SOCIALS_PUBLIC_MEDIA_BUCKET", "pub-bkt")
    monkeypatch.setattr(workspace_purge, "_build_s3_client", lambda: fake_s3)

    result = workspace_purge.PurgeResult(workspace_id=str(ws))
    workspace_purge._purge_workspace_s3(ws, result)

    assert result.s3_objects_deleted == 4
    assert result.s3_errors == 0
    deleted_keys = {k for _, keys in fake_s3.deleted_calls for k in keys}
    assert deleted_keys == {
        f"workspaces/{ws}/doc1.pdf",
        f"generated-images/{ws}/img1.png",
        f"workspaces/{ws}/logs/step_1.json",
        f"brand-references/{ws}/ref.png",
    }


def test_optional_missing_public_media_bucket_does_not_fail_purge(monkeypatch):
    """A missing optional ``SOCIALS_PUBLIC_MEDIA_BUCKET`` must not block workspace purge."""
    ws = uuid4()
    fake_s3 = _FakeS3(
        {("docs-bkt", f"workspaces/{ws}/"): [f"workspaces/{ws}/a.txt"]},
        missing_buckets={"pub-missing"},
    )
    monkeypatch.setattr(config, "S3_DOCUMENTS_BUCKET", "docs-bkt")
    monkeypatch.setattr(config, "RECIPE_LOG_S3_BUCKET", "docs-bkt")
    monkeypatch.setattr(config, "SOCIALS_PUBLIC_MEDIA_BUCKET", "pub-missing")
    monkeypatch.setattr(workspace_purge, "_build_s3_client", lambda: fake_s3)

    result = workspace_purge.PurgeResult(workspace_id=str(ws))
    workspace_purge._purge_workspace_s3(ws, result)

    assert result.s3_objects_deleted == 1
    assert result.s3_errors == 0


def test_local_workspace_directory_purged_without_affecting_siblings(monkeypatch, tmp_path: Path):
    """Local files under ``DOCUMENT_STORAGE_DIR/<ws>`` are erased while sibling workspaces stay."""
    ws_a = uuid4()
    ws_b = uuid4()
    dir_a = tmp_path / str(ws_a) / "generated"
    dir_b = tmp_path / str(ws_b) / "generated"
    dir_a.mkdir(parents=True)
    dir_b.mkdir(parents=True)
    (dir_a / "a1.pdf").write_bytes(b"pdf")
    (dir_a / "a2.png").write_bytes(b"png")
    (dir_b / "b1.pdf").write_bytes(b"keep")

    monkeypatch.setattr(config, "DOCUMENT_STORAGE_DIR", str(tmp_path))
    result = workspace_purge.PurgeResult(workspace_id=str(ws_a))
    ok = workspace_purge._purge_workspace_local_files(ws_a, result)

    assert ok is True
    assert result.local_files_deleted == 2
    assert result.local_file_errors == 0
    assert not (tmp_path / str(ws_a)).exists()
    assert (dir_b / "b1.pdf").exists()


def test_cache_service_clear_workspace_and_graph_invalidation(monkeypatch):
    """Workspace purge clears only target workspace Redis cache keys and graph cache."""
    ws_a = str(uuid4())
    ws_b = str(uuid4())
    fake_redis = _FakeRedis([
        f"cache:search:{ws_a}:k1",
        f"cache:search:{ws_a}:k2",
        f"cache:search:{ws_b}:k1",
        "cache:embedding:default:abc",
    ])
    cache_svc = CacheService(fake_redis)  # type: ignore[arg-type]
    invalidated_graphs: List[str] = []

    class _FakeGraphSvc:
        def invalidate_cache(self, workspace_id: str) -> None:
            invalidated_graphs.append(workspace_id)

    import core.cache.service as cache_mod
    import modules.knowledge.graph_service as graph_mod

    monkeypatch.setattr(cache_mod, "get_cache_service", lambda: cache_svc)
    monkeypatch.setattr(graph_mod, "get_graph_service", lambda: _FakeGraphSvc())

    result = workspace_purge.PurgeResult(workspace_id=ws_a)
    workspace_purge._invalidate_workspace_caches(uuid4() if False else ws_a, result)  # type: ignore[arg-type]

    assert result.cache_keys_deleted == 2
    assert result.cache_errors == 0
    assert fake_redis.keys_set == {f"cache:search:{ws_b}:k1", "cache:embedding:default:abc"}
    assert invalidated_graphs == [ws_a]


def test_s3_vectors_paginated_workspace_purge(monkeypatch):
    """S3 Vectors deletion paginates ``nextToken`` and reports errors without swallowing."""
    from modules.search.vector_store.backends.s3_vectors_backend import S3VectorsBackend

    deleted_batches: List[List[str]] = []

    class _FakeS3VectorsClient:
        def list_vectors(self, **kwargs):
            prefix = kwargs["keyPrefix"]
            token = kwargs.get("nextToken")
            if prefix == "doc_101_chunk_" and token is None:
                return {"vectors": [{"key": "doc_101_chunk_0"}], "nextToken": "page2"}
            if prefix == "doc_101_chunk_" and token == "page2":
                return {"vectors": [{"key": "doc_101_chunk_1"}]}
            return {"vectors": []}

        def delete_vectors(self, **kwargs):
            deleted_batches.append(list(kwargs["keys"]))
            return {}

    backend = object.__new__(S3VectorsBackend)
    backend.workspace_id = str(uuid4())
    backend.bucket_name = "vec-bkt"
    backend.index_name = "idx"
    backend.client = _FakeS3VectorsClient()
    backend._ensure_setup = lambda: None  # type: ignore[method-assign]

    deleted, errors = backend.delete_workspace_files(["101", "202"])
    assert deleted == 2
    assert errors == 0
    assert deleted_batches == [["doc_101_chunk_0"], ["doc_101_chunk_1"]]


def test_public_erasure_exposes_new_hold_reasons():
    """``api.gdpr.public_erasure`` preserves explicit hold reason codes."""
    from api.gdpr import public_erasure

    for reason in (
        workspace_purge.SQL_DELETE_FAILED,
        workspace_purge.S3_VECTORS_DELETE_FAILED,
        workspace_purge.LOCAL_DELETE_FAILED,
    ):
        out = public_erasure(
            {
                "workspace_id": str(uuid4()),
                "sql": {"workspace_row_deleted": False, "skipped_reason": reason},
                "failed": ["sql"],
                "complete": False,
            }
        )
        assert out["sql"]["skipped_reason"] == reason
        assert out["complete"] is False
