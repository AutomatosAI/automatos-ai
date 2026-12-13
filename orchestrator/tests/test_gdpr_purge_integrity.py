"""GDPR purge integrity & erasure completeness regression tests.

Covers:
1. Honest failure reporting when any SQL table returns the ``-1`` error sentinel
   (both in ``workspace_purge.purge_workspace_sync`` rollback/hold and in
   ``gdpr_service._failed_steps``), AND verifying Clerk sign-in is NOT deleted
   when SQL purge holds so the owner can retry.
2. Post-erasure ``gdpr:erasure`` audit receipt persistence with nullable
   ``audit_logs.workspace_id`` (``ON DELETE SET NULL``) and ``audit_retention``
   handling ``workspace_id IS NULL`` safely.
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

from pathlib import Path
from typing import Any, Dict, List
from uuid import UUID, uuid4

from botocore.exceptions import ClientError
from sqlalchemy import text

from config import config
from core.cache.service import CacheService
from core.workspaces.audit import AuditLog
from services import audit_retention, gdpr_service, workspace_purge, workspace_purge_stores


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


class _FakeRetentionQuery:
    def __init__(self, result):
        self._result = result

    def filter(self, *a, **kw):
        return self

    def group_by(self, *a, **kw):
        return self

    def limit(self, *a, **kw):
        return self

    def all(self):
        return self._result

    def delete(self, **kw):
        return 1


class _FakeRetentionDb:
    def __init__(self):
        self._calls = 0

    def query(self, *args):
        self._calls += 1
        if self._calls == 1:
            return _FakeRetentionQuery([(None, 2)])
        if self._calls == 2:
            return _FakeRetentionQuery([(101,)])
        return _FakeRetentionQuery([])

    def commit(self):
        pass


def test_audit_log_nullable_workspace_id_on_gdpr_erasure(monkeypatch):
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
    assert captured[-1]["workspace_id"] is None
    assert captured[-1]["resource_id"] == str(ws)
    assert captured[-1]["details"]["erased_workspace_id"] == str(ws)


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
    audit_retention.sweep_expired_audit_logs(_FakeRetentionDb())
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
    monkeypatch.setenv("RECIPE_LOG_S3_BUCKET", "logs-bkt")
    monkeypatch.setenv("MARKETPLACE_S3_BUCKET", "mkt-bkt")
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

    # Unowned fallback secondary buckets are skipped when S3_DOCUMENTS_BUCKET is custom.
    monkeypatch.setattr(config, "RECIPE_LOG_S3_BUCKET", "automatos-ai")
    monkeypatch.setattr(config, "MARKETPLACE_S3_BUCKET", "automatos-marketplace")
    monkeypatch.setattr(config, "SOCIALS_PUBLIC_MEDIA_BUCKET", "")
    targets = workspace_purge_stores.s3_purge_targets(ws)
    assert all(bucket == "docs-bkt" for bucket, _prefix, _opt in targets)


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
    monkeypatch.setattr(config, "UPLOAD_DIR", str(upload_root), raising=False)
    result = workspace_purge.PurgeResult(workspace_id=str(ws_a))
    ok = workspace_purge._purge_workspace_local_files(ws_a, result)

    assert ok is True
    assert result.local_files_deleted == 2
    assert result.local_file_errors == 0
    assert not (docs_root / str(ws_a)).exists()
    assert not (upload_root / f"import_{ws_a}_1_report.pdf").exists()
    assert (dir_b / "b1.pdf").exists()
    assert (upload_root / f"import_{ws_b}_1_keep.pdf").exists()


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


def test_s3_vectors_paginated_purge_skips_setup_and_handles_missing_index():
    """S3 Vectors purge paginates ``nextToken``, never runs setup, and treats missing index as 0."""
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
    # Prove _ensure_setup is never called during delete.
    backend._ensure_setup = lambda: (_ for _ in ()).throw(AssertionError("setup must not run on delete"))  # type: ignore[method-assign]

    deleted, errors = backend.delete_workspace_files(["101", "202"])
    assert deleted == 2
    assert errors == 0
    assert deleted_batches == [["doc_101_chunk_0"], ["doc_101_chunk_1"]]

    class _MissingIndexClient:
        def list_vectors(self, **kwargs):
            raise ClientError({"Error": {"Code": "NotFoundException", "Message": "no index"}}, "ListVectors")

    backend.client = _MissingIndexClient()
    assert backend.delete_workspace_files(["101"]) == (0, 0)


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
        assert s.execute(text("SELECT count(*) FROM teams WHERE workspace_id = CAST(:id AS uuid)"), {"id": str(ws_id)}).scalar() == 1

        # Drop the blocker and confirm retry completes cleanly.
        s.execute(text(f"DROP TRIGGER IF EXISTS {trg_name} ON teams"))
        s.execute(text(f"DROP FUNCTION IF EXISTS {trg_fn}()"))
        s.commit()

        done = workspace_purge.purge_workspace_sync(ws_id)
        assert done.skipped_reason is None
        assert done.workspace_row_deleted is True
        assert done.failed_tables == []
        assert s.execute(text("SELECT 1 FROM workspaces WHERE id = CAST(:id AS uuid)"), {"id": str(ws_id)}).first() is None
    finally:
        s.rollback()
        s.execute(text(f"DROP TRIGGER IF EXISTS {trg_name} ON teams"))
        s.execute(text(f"DROP FUNCTION IF EXISTS {trg_fn}()"))
        s.execute(text("DELETE FROM teams WHERE workspace_id = CAST(:id AS uuid)"), {"id": str(ws_id)})
        s.execute(text("DELETE FROM workspaces WHERE id = CAST(:id AS uuid)"), {"id": str(ws_id)})
        s.commit()
        s.close()
