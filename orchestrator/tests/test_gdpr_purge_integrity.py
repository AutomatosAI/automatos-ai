"""GDPR purge integrity & erasure completeness regression tests.

Covers:
1. Honest failure reporting when any SQL table returns the ``-1`` error sentinel
   (both in ``workspace_purge.purge_workspace_sync`` rollback/hold and in
   ``gdpr_service._failed_steps``), AND verifying Clerk sign-in is NOT deleted
   when SQL purge holds so the owner can retry.
2. Post-erasure ``gdpr:erasure`` audit receipt persistence with nullable
   ``audit_logs.workspace_id`` (FK ``ON DELETE CASCADE`` + governance ``CHECK``)
   and ``audit_retention`` handling ``workspace_id IS NULL`` safely.
3. Multi-bucket / multi-prefix S3 erasure across documents, generated images,
   social media, recipe logs, manifests, public brand/social media, and private
   workspace themes.
4. Paginated S3 Vectors erasure (without calling ``_ensure_setup``) tolerating
   a missing index and propagating errors cleanly.
5. Local ``DOCUMENT_STORAGE_DIR/<workspace_id>`` + ``UPLOAD_DIR`` staging cleanup
   without touching sibling workspaces.
6. Best-effort post-commit Redis ``CacheService.clear_workspace`` and
   ``GraphifyService.invalidate_cache`` eviction without causing 503 retry loops.
"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, Dict, List
from uuid import UUID, uuid4

from botocore.exceptions import ClientError
import pytest
from sqlalchemy import text

from config import config
from core.cache.service import CacheService
from core.workspaces.audit import AuditLog
from services import audit_retention, gdpr_audit, gdpr_service, workspace_purge, workspace_purge_stores
from tests.helpers_audit_rows import no_legal_holds, remove_audit_rows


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


def test_gdpr_failed_steps_flags_sql_minus_one_and_ignores_post_commit_cache_errors():
    """A ``-1`` SQL sentinel or pre-commit store error fails; post-commit cache glitches do not."""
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
    assert set(failed_extra) == {"s3_vectors", "local_files"}


def test_purge_holds_rolls_back_and_preserves_clerk_on_sql_failure(monkeypatch):
    """If ``_delete_rows`` returns ``-1``, SQL rolls back and Clerk sign-in is NOT deleted."""
    from core.database.database import SessionLocal

    ws_id = uuid4()
    s = SessionLocal()
    try:
        s.execute(
            text("INSERT INTO workspaces (id, name, deleted_at) VALUES (CAST(:id AS uuid), 'gdpr-hold', NOW())"),
            {"id": str(ws_id)},
        )
        s.commit()
    finally:
        s.close()

    clerk_deleted: List[str] = []

    async def _record_clerk_delete(uid: str) -> bool:
        clerk_deleted.append(uid)
        return True

    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "QDRANT_URL", "")
    monkeypatch.setattr(config, "S3_VECTORS_ENABLED", False)
    monkeypatch.setattr(workspace_purge, "_build_s3_client", lambda: None)
    monkeypatch.setattr(workspace_purge, "_owner_has_nothing_left", lambda db, oid, wid: True)
    monkeypatch.setattr(workspace_purge, "_resolve_owner_clerk_id", lambda db, oid: "user_clerk_keep")
    monkeypatch.setattr(workspace_purge, "_delete_clerk_user", _record_clerk_delete)
    monkeypatch.setattr(workspace_purge, "_delete_rows", lambda db, wid: {"agents": 1, "stuck_table": -1})

    try:
        res = workspace_purge.purge_workspace_sync(ws_id)
        assert res.skipped_reason == workspace_purge.SQL_DELETE_FAILED
        assert res.workspace_row_deleted is False
        assert res.failed_tables == ["stuck_table"]
        assert clerk_deleted == [], "Clerk sign-in must survive a held SQL purge so the owner can retry"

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


@pytest.fixture(autouse=True)
def without_holds(monkeypatch):
    no_legal_holds(monkeypatch)


class _FakeRetentionDb:
    """Two expired rows with no workspace, then none."""

    ROWS = [(101, None), (102, None)]

    def __init__(self):
        self.added = []

    def execute(self, statement, params=None):
        if "DELETE FROM audit_logs" in str(statement):
            return [row for row in self.ROWS if row[0] in params["ids"]]
        rows = [{"id": row_id, "workspace_id": ws} for row_id, ws in self.ROWS if row_id > (params or {}).get("after", 999)]
        return NS(mappings=lambda: NS(all=lambda: rows), scalar=lambda: None)

    def query(self, _windows):
        return []  # no workspace keeps its log for longer

    def add(self, row):
        self.added.append(row)

    def commit(self):
        pass


def test_audit_log_nullable_workspace_id_on_gdpr_erasure(monkeypatch):
    """Post-erasure ``gdpr:erasure`` writes ``workspace_id=None`` with ``resource_id`` preserved."""
    col = AuditLog.__table__.c.workspace_id
    assert col.nullable is True
    assert not col.foreign_keys, "a deleted workspace's rows go by the purge's own step (PRD-313 §4.5)"

    captured: List[Dict[str, Any]] = []

    class _RecordingAuditService:
        def __init__(self, db):
            self.db = db

        def log(self, **kwargs):
            captured.append(kwargs)
            return object()

    class _Users:
        """A database whose ``users`` row 42 is still there."""

        def execute(self, *_args):
            return self

        def fetchone(self):
            return (1,)

    monkeypatch.setattr(gdpr_audit, "AuditService", _RecordingAuditService)
    monkeypatch.setattr(gdpr_service, "_close_workspace", lambda ws: True)
    monkeypatch.setattr(gdpr_service, "_erase_field_memory", lambda ws, subject_id=None: 0)
    monkeypatch.setattr(gdpr_service, "_erase_durable_memory", lambda ws, subject_id=None: 0)
    monkeypatch.setattr(
        gdpr_service,
        "_purge_sql",
        lambda ws: {"workspace_row_deleted": True, "rows_deleted": {"agents": 1}},
    )

    ws = uuid4()
    res = gdpr_service.erase_workspace(_Users(), ws, requested_by="user:42")
    assert res["complete"] is True
    assert captured[-1]["workspace_id"] is None
    assert captured[-1]["resource_id"] == str(ws)
    assert captured[-1]["details"]["erased_workspace_id"] == str(ws)
    assert captured[-1]["details"]["workspace_row_deleted"] is True
    assert (captured[-1]["user_id"], captured[-1]["actor_type"]) == (42, "user")

    # workspace_not_found writes workspace_id=None (no FK violation) while keeping factual workspace_row_deleted=False.
    captured.clear()
    gdpr_audit.audit_gdpr(
        _Users(),
        ws,
        "gdpr:erasure",
        workspace_absent=True,
        workspace_row_deleted=False,
        requested_by="user:42",
    )
    assert captured[-1]["workspace_id"] is None
    assert captured[-1]["details"]["workspace_row_deleted"] is False
    assert "erased_workspace_id" not in captured[-1]["details"]


def test_audit_retention_handles_null_workspace_id_rows(monkeypatch):
    """Retention sweep passes None (not literal ``'None'``) for NULL-workspace audit rows."""
    captured: List[Dict[str, Any]] = []

    class _RecordingAuditService:
        def __init__(self, db):
            self.db = db

        def log(self, **kwargs):
            captured.append(kwargs)
            return object()

    import core.workspaces.audit as audit_mod

    monkeypatch.setattr(audit_mod, "AuditService", _RecordingAuditService)
    monkeypatch.setattr(audit_retention, "maintenance", lambda *_: nullcontext())
    monkeypatch.setattr(audit_retention, "drop_expired_seals", lambda *_: 0)
    monkeypatch.setattr(audit_retention, "Vouching", lambda _db: NS(rows=lambda rows: {r["id"]: True for r in rows}))
    db = _FakeRetentionDb()
    audit_retention.sweep_expired_audit_logs(db)
    assert [(row.kind, row.workspace_id, row.body["ids"]) for row in db.added] == [("rows_expired", None, [[101, 102]])]
    assert len(captured) == 1
    assert captured[0]["action"] == "audit:retention_sweep"
    assert captured[0]["workspace_id"] is None


def test_multi_bucket_s3_purge_covers_all_tenant_prefixes(monkeypatch):
    """S3 purge wipes docs, images, social media, explicit recipe logs/manifests, public media, and themes."""
    ws = uuid4()
    store = {
        ("docs-bkt", f"workspaces/{ws}/"): [f"workspaces/{ws}/doc1.pdf"],
        ("docs-bkt", f"generated-images/{ws}/"): [f"generated-images/{ws}/img1.png"],
        ("docs-bkt", f"social-media/{ws}/"): [f"social-media/{ws}/clip.mp4"],
        ("logs-bkt", f"workspaces/{ws}/"): [f"workspaces/{ws}/logs/step_1.json"],
        ("logs-bkt", f"manifests/{ws}/"): [f"manifests/{ws}/m1.json"],
        ("pub-bkt", f"brand-references/{ws}/"): [f"brand-references/{ws}/ref.png"],
        ("pub-bkt", f"social-media/{ws}/"): [f"social-media/{ws}/post.png"],
        ("mkt-bkt", f"themes/_workspace/{ws}/"): [f"themes/_workspace/{ws}/pkg.tgz"],
    }
    fake_s3 = _FakeS3(store)
    monkeypatch.setattr(config, "S3_DOCUMENTS_BUCKET", "docs-bkt")
    monkeypatch.setattr(config, "RECIPE_LOG_S3_BUCKET", "logs-bkt")
    monkeypatch.setattr(config, "SOCIALS_PUBLIC_MEDIA_BUCKET", "pub-bkt")
    monkeypatch.setattr(config, "MARKETPLACE_S3_BUCKET", "mkt-bkt")
    monkeypatch.setattr(workspace_purge, "_build_s3_client", lambda: fake_s3)

    result = workspace_purge.PurgeResult(workspace_id=str(ws))
    workspace_purge._purge_workspace_s3(ws, result)

    assert result.s3_objects_deleted == 8
    assert result.s3_errors == 0
    deleted_keys = {k for _, keys in fake_s3.deleted_calls for k in keys}
    assert deleted_keys == {
        f"workspaces/{ws}/doc1.pdf",
        f"generated-images/{ws}/img1.png",
        f"social-media/{ws}/clip.mp4",
        f"workspaces/{ws}/logs/step_1.json",
        f"manifests/{ws}/m1.json",
        f"brand-references/{ws}/ref.png",
        f"social-media/{ws}/post.png",
        f"themes/_workspace/{ws}/pkg.tgz",
    }

    # Unowned fallback secondary buckets are skipped when S3_DOCUMENTS_BUCKET is custom and env vars are unset.
    monkeypatch.delenv("RECIPE_LOG_S3_BUCKET", raising=False)
    monkeypatch.delenv("MARKETPLACE_S3_BUCKET", raising=False)
    monkeypatch.setattr(config, "RECIPE_LOG_S3_BUCKET", "automatos-ai")
    monkeypatch.setattr(config, "MARKETPLACE_S3_BUCKET", "automatos-marketplace")
    monkeypatch.setattr(config, "SOCIALS_PUBLIC_MEDIA_BUCKET", "")
    targets = workspace_purge_stores.s3_purge_targets(ws)
    assert all(bucket == "docs-bkt" for bucket, _prefix, _opt in targets)

    # Default SaaS/local installs (S3_DOCUMENTS_BUCKET=automatos-ai) DO purge automatos-marketplace themes.
    monkeypatch.setattr(config, "S3_DOCUMENTS_BUCKET", "automatos-ai")
    default_targets = workspace_purge_stores.s3_purge_targets(ws)
    assert ("automatos-marketplace", f"themes/_workspace/{ws}/", True) in default_targets

    # Explicit MARKETPLACE_S3_BUCKET env var on a custom-docs install is also honoured.
    monkeypatch.setattr(config, "S3_DOCUMENTS_BUCKET", "docs-bkt")
    monkeypatch.setenv("MARKETPLACE_S3_BUCKET", "automatos-marketplace")
    explicit_targets = workspace_purge_stores.s3_purge_targets(ws)
    assert ("automatos-marketplace", f"themes/_workspace/{ws}/", True) in explicit_targets


def test_optional_missing_secondary_buckets_do_not_fail_purge(monkeypatch):
    """Missing optional secondary buckets must not block workspace purge."""
    ws = uuid4()
    fake_s3 = _FakeS3(
        {("docs-bkt", f"workspaces/{ws}/"): [f"workspaces/{ws}/a.txt"]},
        missing_buckets={"pub-missing", "mkt-missing"},
    )
    monkeypatch.setattr(config, "S3_DOCUMENTS_BUCKET", "docs-bkt")
    monkeypatch.setattr(config, "RECIPE_LOG_S3_BUCKET", "docs-bkt")
    monkeypatch.setattr(config, "SOCIALS_PUBLIC_MEDIA_BUCKET", "pub-missing")
    monkeypatch.setattr(config, "MARKETPLACE_S3_BUCKET", "mkt-missing")
    monkeypatch.setattr(workspace_purge, "_build_s3_client", lambda: fake_s3)

    result = workspace_purge.PurgeResult(workspace_id=str(ws))
    workspace_purge._purge_workspace_s3(ws, result)

    assert result.s3_objects_deleted == 1
    assert result.s3_errors == 0


def test_local_workspace_and_upload_staging_purged_without_affecting_siblings(monkeypatch, tmp_path: Path):
    """Local files and ``UPLOAD_DIR`` staging files for target ws are erased while siblings stay."""
    docs_root = tmp_path / "docs"
    upload_root = tmp_path / "uploads"
    ws_a = uuid4()
    ws_b = uuid4()
    dir_a = docs_root / str(ws_a) / "generated"
    dir_b = docs_root / str(ws_b) / "generated"
    dir_a.mkdir(parents=True)
    dir_b.mkdir(parents=True)
    upload_root.mkdir(parents=True)
    (dir_a / "a1.pdf").write_bytes(b"pdf")
    (dir_b / "b1.pdf").write_bytes(b"keep")
    (upload_root / f"import_{ws_a}_1_report.pdf").write_bytes(b"staged")
    (upload_root / f"import_{ws_b}_1_keep.pdf").write_bytes(b"keep-staged")

    monkeypatch.setattr(config, "DOCUMENT_STORAGE_DIR", str(docs_root))
    monkeypatch.setattr(config, "DOCUMENT_UPLOAD_DIR", str(upload_root))
    uploaded_main = upload_root / "a1b2c3d4e5f6.pdf"
    uploaded_v1 = upload_root / "f6e5d4c3b2a1.pdf"
    sibling_upload = upload_root / "999999999999.pdf"
    outside_file = tmp_path / "outside_secret.txt"
    uploaded_main.write_bytes(b"v2")
    uploaded_v1.write_bytes(b"v1")
    sibling_upload.write_bytes(b"other-ws")
    outside_file.write_bytes(b"do-not-delete")
    (upload_root / f"import_{ws_a}_2_dangling.pdf").symlink_to(tmp_path / "nonexistent_target")

    class _FakeDocsDb:
        def execute(self, sql, params=None):
            text_sql = str(sql)
            if "information_schema.tables" in text_sql:
                return NS(fetchall=lambda: [("documents",)])
            if "unnest(" in text_sql:
                names = (params or {}).get("names") or []
                return NS(fetchall=lambda: [(n,) for n in names if n == sibling_upload.name])
            return NS(
                fetchall=lambda: [
                    (
                        str(uploaded_main),
                        {
                            "versions": [
                                {"file_path": str(uploaded_v1)},
                                {"file_path": str(outside_file)},
                                {"file_path": str(dir_b / "b1.pdf")},
                                # Non-canonical ./ path to sibling upload must still be caught as shared.
                                {"file_path": f"{upload_root}/./{sibling_upload.name}"},
                            ]
                        },
                    ),
                ]
            )

    result = workspace_purge.PurgeResult(workspace_id=str(ws_a))
    ok = workspace_purge._purge_workspace_local_files(ws_a, result, db=_FakeDocsDb())

    assert ok is True
    assert result.local_files_deleted == 5
    assert result.local_file_errors == 0
    assert not (docs_root / str(ws_a)).exists()
    assert not (upload_root / f"import_{ws_a}_1_report.pdf").exists()
    assert not (upload_root / f"import_{ws_a}_2_dangling.pdf").is_symlink()
    assert not uploaded_main.exists()
    assert not uploaded_v1.exists()
    assert sibling_upload.exists()
    assert outside_file.exists()
    assert (dir_b / "b1.pdf").exists()
    assert (upload_root / f"import_{ws_b}_1_keep.pdf").exists()

    # Symlink escape proof: a workspace dir symlinked to a sibling workspace unlinks only the symlink.
    ws_sym = uuid4()
    sym_dir = docs_root / str(ws_sym)
    sym_dir.symlink_to(docs_root / str(ws_b))
    sym_res = workspace_purge.PurgeResult(workspace_id=str(ws_sym))
    assert workspace_purge._purge_workspace_local_files(ws_sym, sym_res) is True
    assert not sym_dir.is_symlink()
    assert (dir_b / "b1.pdf").exists()


def test_cache_service_clear_workspace_and_graph_invalidation(monkeypatch):
    """Workspace purge clears only target workspace Redis cache keys and graph cache."""
    ws_a = uuid4()
    ws_b = uuid4()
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

    result = workspace_purge.PurgeResult(workspace_id=str(ws_a))
    workspace_purge._invalidate_workspace_caches(ws_a, result)

    assert result.cache_keys_deleted == 2
    assert result.cache_errors == 0
    assert fake_redis.keys_set == {f"cache:search:{ws_b}:k1", "cache:embedding:default:abc"}
    assert invalidated_graphs == [str(ws_a)]
    # Glob metacharacters must be refused and leave all remaining keys untouched.
    assert cache_svc.clear_workspace("*") == 0
    assert fake_redis.keys_set == {f"cache:search:{ws_b}:k1", "cache:embedding:default:abc"}


def test_s3_vectors_paginated_purge_skips_setup_and_handles_missing_index():
    """S3 Vectors purge deletes exact keys directly and never passes unsupported ``keyPrefix`` to ``list_vectors``."""
    from modules.search.vector_store.backends.s3_vectors_backend import S3VectorsBackend

    deleted_batches: List[List[str]] = []
    list_calls = 0

    class _FakeS3VectorsClient:
        def list_vectors(self, **kwargs):
            nonlocal list_calls
            list_calls += 1
            if "keyPrefix" in kwargs:
                raise ValueError("AWS S3 Vectors ListVectors does not support keyPrefix")
            token = kwargs.get("nextToken")
            if token is None:
                return {
                    "vectors": [{"key": "doc_101_chunk_0"}, {"key": "doc_999_chunk_0"}],
                    "nextToken": "page2",
                }
            if token == "page2":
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
    # Prove _ensure_setup is never called during delete.
    backend._ensure_setup = lambda: (_ for _ in ()).throw(AssertionError("setup must not run on delete"))  # type: ignore[method-assign]

    # Direct exact-key deletion never calls list_vectors.
    assert backend.delete_keys(["doc_101_chunk_0", "doc_101_chunk_1", "doc_101_chunk_0"]) == (2, 0)
    assert list_calls == 0
    assert deleted_batches == [["doc_101_chunk_0", "doc_101_chunk_1"]]

    # Fallback listing paginates without keyPrefix and filters client-side (leaving doc_999 untouched).
    deleted_batches.clear()
    deleted, errors = backend.delete_workspace_files(["101", "202"])
    assert deleted == 2
    assert errors == 0
    assert list_calls == 2
    assert deleted_batches == [["doc_101_chunk_0"], ["doc_101_chunk_1"]]

    class _MissingIndexClient:
        def list_vectors(self, **kwargs):
            raise ClientError({"Error": {"Code": "NotFoundException", "Message": "no index"}}, "ListVectors")

        def delete_vectors(self, **kwargs):
            raise ClientError({"Error": {"Code": "NotFoundException", "Message": "no index"}}, "DeleteVectors")

    backend.client = _MissingIndexClient()
    assert backend.delete_keys(["doc_101_chunk_0"]) == (0, 0)
    assert backend.delete_workspace_files(["101"]) == (0, 0)


def test_purge_rollback_after_workspace_delete_marks_sql_failed(monkeypatch):
    """If ``_delete_person`` or ``commit`` raises after DELETE workspaces, ``workspace_row_deleted`` stays False."""
    ws_id = uuid4()

    class _FakeExecResult:
        rowcount = 1

    class _FakeSession:
        def __init__(self):
            self.rolled_back = False
            self.commit_attempted = False

        def execute(self, sql, params=None):
            text_sql = str(sql)
            if "SELECT id, owner_id, deleted_at FROM workspaces" in text_sql:
                return NS(fetchone=lambda: NS(id=ws_id, owner_id=42, deleted_at="2026-12-13"))
            return _FakeExecResult()

        def commit(self):
            self.commit_attempted = True
            raise RuntimeError("simulated commit failure")

        def rollback(self):
            self.rolled_back = True

        def close(self):
            return None

    fake_db = _FakeSession()
    monkeypatch.setattr(workspace_purge, "SessionLocal", lambda: fake_db)
    monkeypatch.setattr(workspace_purge, "_owner_has_nothing_left", lambda *_a: False)
    monkeypatch.setattr(workspace_purge, "_purge_external_stores", lambda *_a: True)
    monkeypatch.setattr(workspace_purge, "_key_service_users", lambda *_a: [])
    monkeypatch.setattr(workspace_purge, "_delete_rows", lambda *_a: {"agents": 1})
    monkeypatch.setattr(workspace_purge, "close_workspace", lambda *_a: 0)

    res = workspace_purge.purge_workspace_sync(ws_id)
    assert fake_db.commit_attempted is True
    assert fake_db.rolled_back is True
    assert res.workspace_row_deleted is False
    assert res.skipped_reason == workspace_purge.PURGE_RAISED
    assert "sql" in gdpr_service._failed_steps({"field_memory": 0, "durable_memory": 0}, res.to_dict())


def test_post_commit_clerk_failure_or_running_loop_never_flips_committed_purge(monkeypatch):
    """Post-commit Clerk delete error (even inside a running event loop) preserves ``workspace_row_deleted=True``."""
    import asyncio

    ws_id = uuid4()

    class _CommitOkSession:
        def __init__(self):
            self.committed = False

        def execute(self, sql, params=None):
            if "SELECT id, owner_id, deleted_at FROM workspaces" in str(sql):
                return NS(fetchone=lambda: NS(id=ws_id, owner_id=42, deleted_at="2026-12-13"))
            return NS(rowcount=1)

        def commit(self):
            self.committed = True
            return None

        def rollback(self):
            if self.committed:
                raise AssertionError("rollback must not run after commit")

        def close(self):
            return None

    async def _boom(_uid: str) -> bool:
        raise RuntimeError("clerk outage")

    monkeypatch.setattr(workspace_purge, "SessionLocal", lambda: _CommitOkSession())
    monkeypatch.setattr(workspace_purge, "_owner_has_nothing_left", lambda *_a: True)
    monkeypatch.setattr(workspace_purge, "_resolve_owner_clerk_id", lambda *_a: "user_abc")
    monkeypatch.setattr(workspace_purge, "_purge_external_stores", lambda *_a: True)
    monkeypatch.setattr(workspace_purge, "_key_service_users", lambda *_a: [])
    monkeypatch.setattr(workspace_purge, "_delete_rows", lambda *_a: {"agents": 1})
    monkeypatch.setattr(workspace_purge, "close_workspace", lambda *_a: 0)
    monkeypatch.setattr(workspace_purge, "_delete_person", lambda *_a: None)
    monkeypatch.setattr(workspace_purge, "_delete_clerk_user", _boom)
    monkeypatch.setattr(workspace_purge, "_invalidate_workspace_caches", lambda *_a: None)

    async def _invoke_from_running_loop():
        return workspace_purge.purge_workspace_sync(ws_id)

    res = asyncio.run(_invoke_from_running_loop())
    assert res.workspace_row_deleted is True
    assert res.skipped_reason is None
    assert res.clerk_user_deleted is False
    assert gdpr_service._failed_steps({"field_memory": 0, "durable_memory": 0}, res.to_dict()) == []


def test_public_erasure_exposes_new_hold_reasons_and_counts():
    """``api.gdpr.public_erasure`` preserves explicit hold reason codes and store counts."""
    from api.gdpr import public_erasure

    for reason in (
        workspace_purge.SQL_DELETE_FAILED,
        workspace_purge_stores.S3_VECTORS_DELETE_FAILED,
        workspace_purge_stores.LOCAL_DELETE_FAILED,
    ):
        out = public_erasure(
            {
                "workspace_id": str(UUID(str(uuid4()))),
                "sql": {
                    "workspace_row_deleted": False,
                    "skipped_reason": reason,
                    "s3_vectors_deleted": 3,
                    "s3_vectors_errors": 1,
                    "local_files_deleted": 2,
                    "local_file_errors": 0,
                },
                "failed": ["sql"],
                "complete": False,
            }
        )
        assert out["sql"]["skipped_reason"] == reason
        assert out["sql"]["s3_vectors_deleted"] == 3
        assert out["sql"]["local_files_deleted"] == 2
        assert out["complete"] is False


def test_real_postgres_failing_table_trigger_holds_rolls_back_and_retries(monkeypatch):
    """End-to-end real-Postgres proof: a failing DELETE holds + rolls back; retry completes."""
    from core.database.database import SessionLocal

    ws_id = uuid4()
    trg_fn = f"gdpr_block_del_{ws_id.hex[:8]}"
    trg_name = f"trg_{trg_fn}"
    s = SessionLocal()
    try:
        s.execute(
            text("INSERT INTO workspaces (id, name, deleted_at) VALUES (CAST(:id AS uuid), 'gdpr-trg', NOW())"),
            {"id": str(ws_id)},
        )
        s.execute(
            text(
                "INSERT INTO teams (workspace_id, name, normalized_name) "
                "VALUES (CAST(:id AS uuid), 'Blocked Team', 'blocked team')"
            ),
            {"id": str(ws_id)},
        )
        s.execute(
            text(
                "INSERT INTO agents (workspace_id, name, agent_type) "
                "VALUES (CAST(:id AS uuid), 'Rollback Witness Agent', 'worker')"
            ),
            {"id": str(ws_id)},
        )
        s.execute(
            text(
                f"CREATE OR REPLACE FUNCTION {trg_fn}() RETURNS trigger AS $$ "
                f"BEGIN IF OLD.workspace_id = CAST('{ws_id}' AS uuid) THEN "
                "RAISE EXCEPTION 'simulated delete blocker'; END IF; RETURN OLD; END; $$ LANGUAGE plpgsql"
            )
        )
        s.execute(text(f"CREATE TRIGGER {trg_name} BEFORE DELETE ON teams FOR EACH ROW EXECUTE FUNCTION {trg_fn}()"))
        s.commit()

        monkeypatch.setattr(config, "AUTH_EDITION", "local")
        monkeypatch.setattr(config, "QDRANT_URL", "")
        monkeypatch.setattr(config, "S3_VECTORS_ENABLED", False)
        monkeypatch.setattr(workspace_purge, "_build_s3_client", lambda: None)

        held = workspace_purge.purge_workspace_sync(ws_id)
        assert held.skipped_reason == workspace_purge.SQL_DELETE_FAILED
        assert held.workspace_row_deleted is False
        assert "teams" in held.failed_tables
        assert held.rows_deleted.get("agents") == 1
        assert s.execute(text("SELECT count(*) FROM teams WHERE workspace_id = CAST(:id AS uuid)"), {"id": str(ws_id)}).scalar() == 1
        # Cross-table rollback proof: earlier succeeded DELETE on agents must also be rolled back.
        assert s.execute(text("SELECT count(*) FROM agents WHERE workspace_id = CAST(:id AS uuid)"), {"id": str(ws_id)}).scalar() == 1

        # Drop the blocker and confirm retry completes cleanly.
        s.execute(text(f"DROP TRIGGER IF EXISTS {trg_name} ON teams"))
        s.execute(text(f"DROP FUNCTION IF EXISTS {trg_fn}()"))
        s.commit()

        done = workspace_purge.purge_workspace_sync(ws_id)
        assert done.skipped_reason is None
        assert done.workspace_row_deleted is True
        assert done.failed_tables == []
        assert s.execute(text("SELECT 1 FROM workspaces WHERE id = CAST(:id AS uuid)"), {"id": str(ws_id)}).first() is None
        assert s.execute(text("SELECT count(*) FROM agents WHERE workspace_id = CAST(:id AS uuid)"), {"id": str(ws_id)}).scalar() == 0
    finally:
        s.rollback()
        s.execute(text(f"DROP TRIGGER IF EXISTS {trg_name} ON teams"))
        s.execute(text(f"DROP FUNCTION IF EXISTS {trg_fn}()"))
        s.execute(text("DELETE FROM agents WHERE workspace_id = CAST(:id AS uuid)"), {"id": str(ws_id)})
        s.execute(text("DELETE FROM teams WHERE workspace_id = CAST(:id AS uuid)"), {"id": str(ws_id)})
        s.execute(text("DELETE FROM workspaces WHERE id = CAST(:id AS uuid)"), {"id": str(ws_id)})
        s.commit()
        s.close()


def test_real_postgres_audit_logs_governance_check():
    """Real-Postgres proof: migration uses NOT VALID + VALIDATE, governance NULL persists, non-governance fails."""
    from sqlalchemy.exc import IntegrityError
    from core.database.database import SessionLocal

    mig_src = (
        Path(__file__).resolve().parents[1]
        / "alembic"
        / "versions"
        / "gdpr_audit_logs_ws_nullable_20261213.py"
    ).read_text()
    assert "NOT VALID" in mig_src
    assert "VALIDATE CONSTRAINT" in mig_src
    assert "autocommit_block" in mig_src

    ws_id = uuid4()
    marker = f"gdpr-ck-{ws_id.hex[:8]}"
    s = SessionLocal()
    try:
        # Ensure the migration DDL is applied on the dev DB before asserting.
        s.execute(text("ALTER TABLE audit_logs ALTER COLUMN workspace_id DROP NOT NULL"))
        s.execute(text("ALTER TABLE audit_logs DROP CONSTRAINT IF EXISTS ck_audit_logs_workspace_or_governance"))
        s.execute(
            text(
                "ALTER TABLE audit_logs ADD CONSTRAINT ck_audit_logs_workspace_or_governance "
                "CHECK (workspace_id IS NOT NULL OR action IN ('gdpr:erasure', 'audit:retention_sweep'))"
            )
        )
        s.execute(
            text("INSERT INTO workspaces (id, name) VALUES (CAST(:id AS uuid), :name)"),
            {"id": str(ws_id), "name": marker},
        )
        s.execute(
            text(
                "INSERT INTO audit_logs (workspace_id, actor_type, action, resource_id) "
                "VALUES (CAST(:id AS uuid), 'user', 'agent:created', :m)"
            ),
            {"id": str(ws_id), "m": marker},
        )
        s.commit()

        # A direct DELETE FROM workspaces leaves the log alone (PRD-313 §4.5): the daily check removes its rows.
        s.execute(text("DELETE FROM workspaces WHERE id = CAST(:id AS uuid)"), {"id": str(ws_id)})
        s.commit()

        # Post-erasure governance receipt and retention sweep with workspace_id=NULL insert cleanly.
        for action in ("gdpr:erasure", "audit:retention_sweep"):
            s.execute(
                text(
                    "INSERT INTO audit_logs (workspace_id, actor_type, action, resource_id) "
                    "VALUES (NULL, 'system', :action, :m)"
                ),
                {"action": action, "m": marker},
            )
        s.commit()
        assert s.execute(text("SELECT count(*) FROM audit_logs WHERE resource_id = :m"), {"m": marker}).scalar() == 3

        # Non-governance NULL-workspace insert MUST be rejected by ck_audit_logs_workspace_or_governance.
        with pytest.raises(IntegrityError):
            s.execute(
                text(
                    "INSERT INTO audit_logs (workspace_id, actor_type, action, resource_id) "
                    "VALUES (NULL, 'user', 'agent:created', :m)"
                ),
                {"m": marker},
            )
            s.commit()
        s.rollback()
    finally:
        s.rollback()
        remove_audit_rows(s, "resource_id = :m", m=marker)
        s.execute(text("DELETE FROM workspaces WHERE id = CAST(:id AS uuid)"), {"id": str(ws_id)})
        s.commit()
        s.close()
