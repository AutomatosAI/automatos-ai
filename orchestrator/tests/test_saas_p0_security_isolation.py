"""Regression tests for SaaS P0 security & multi-tenant isolation fixes:

1. Clerk ``org_role="admin"`` / ``"org:admin"`` MUST NOT escalate a tenant admin
   to platform-wide ``system_role="admin"``, and non-staff ``super_admin`` metadata
   is demoted to ``"user"`` (``core/auth/clerk.py``).
2. ``VectorFieldSharedContext.query()``, ``InstrumentedSharedContext.query()``,
   and ``handlers_field.field_query``/``field_inject`` enforce Qdrant
   ``workspace_id`` tenant filtering and provenance stamping.
3. ``workspace-worker`` ``InternalAuthMiddleware`` fails CLOSED (401) by default
   when ``WORKER_INTERNAL_TOKEN`` is unset (including Enterprise Helm charts with
   neither ``AUTH_EDITION`` nor ``ENVIRONMENT`` set), while preserving explicit
   local dev posture.
4. ``automatos_logs_api`` escapes LogQL convenience parameters, blocks Loki label
   path traversal (``../``), and validates ``direction`` and relative durations.
"""
from __future__ import annotations

import asyncio
import importlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

from fastapi import FastAPI
from fastapi.testclient import TestClient

from config import config
from core.auth.clerk import ClerkAuth
from core.monitoring import automatos_logs_api
from modules.context.adapters import redis_context
from modules.context.adapters.vector_field import VectorFieldSharedContext
from modules.context.instrumentation import InstrumentedSharedContext


def test_clerk_org_role_admin_and_non_staff_super_admin_cannot_escalate(monkeypatch):
    monkeypatch.setattr(config, "PLATFORM_STAFF_EMAIL_DOMAIN", "automatos.app")
    auth = ClerkAuth.__new__(ClerkAuth)
    for org_role in ("admin", "org:admin", "super_admin"):
        info = auth.extract_user_info({
            "sub": "user_tenant_1",
            "email": "tenant-admin@customer.example",
            "org_role": org_role,
            "org_id": "org_customer_1",
        })
        assert info["system_role"] == "user"
        assert info["role"] == "user"
        assert info["org_role"] == org_role

    # Non-staff user with super_admin / mixed-case Admin metadata must also be demoted to "user".
    for bad_role in ("super_admin", "Admin", "SUPER_ADMIN"):
        demoted_super = auth.extract_user_info({
            "sub": "user_fake_super",
            "email": "attacker@customer.example",
            "metadata": {"role": bad_role},
        })
        assert demoted_super["system_role"] == "user"

    # Explicit platform metadata.role still works for genuine platform staff.
    platform_admin = auth.extract_user_info({
        "sub": "user_platform_1",
        "email": "ops@automatos.app",
        "metadata": {"role": "admin"},
        "org_role": "member",
    })
    assert platform_admin["system_role"] == "admin"

    # Non-dict public_metadata / non-string role safely default to "user".
    for bad_claims in (
        {"sub": "u1", "email": "u@example.com", "public_metadata": "not-a-dict", "org_role": "admin"},
        {"sub": "u2", "email": "ops@automatos.app", "metadata": {"role": ["admin"]}},
    ):
        assert auth.extract_user_info(bad_claims)["system_role"] == "user"


def test_vector_field_query_applies_workspace_id_filter_and_telemetry():
    captured_filters = []

    class _StubField(VectorFieldSharedContext):
        def __init__(self):
            pass

        async def _scored_search(
            self, qfilter, query, top_k, *, label, query_vector=None, record_access=True, workspace_id=None,
        ):
            captured_filters.append((qfilter, label, record_access, workspace_id))
            return []

    field = _StubField()
    instrumented = InstrumentedSharedContext(field, "vector_field")

    asyncio.run(instrumented.query("field-123", "find secrets", agent_id=7, top_k=5, workspace_id="ws-tenant-a"))
    assert len(captured_filters) == 1
    qfilter, _label, _rec, ws_telemetry = captured_filters[0]
    conditions = {cond.key: cond.match.value for cond in qfilter.must}
    assert conditions == {"field_id": "field-123", "workspace_id": "ws-tenant-a"}
    assert ws_telemetry == "ws-tenant-a"

    # Backward-compatible omit still filters on field_id.
    asyncio.run(field.query("field-123", "legacy call", agent_id=7, top_k=5))
    qfilter_legacy = captured_filters[1][0]
    assert {cond.key: cond.match.value for cond in qfilter_legacy.must} == {"field_id": "field-123"}

    # get_patterns, measure_stability, and archive_into_workspace respect workspace_id isolation.
    scroll_filters = []
    stamped_calls = []

    class _StubQdrantClient:
        async def scroll(self, collection_name, scroll_filter, limit):
            scroll_filters.append(scroll_filter)
            return (
                [
                    NS(id="p-own", payload={"workspace_id": "ws-tenant-a", "key": "k1", "value": "v1", "agent_id": 1, "strength": 1.0, "access_count": 0, "created_at": "2026-12-13T00:00:00+00:00", "last_accessed": "2026-12-13T00:00:00+00:00"}),
                    NS(id="p-null", payload={"workspace_id": None, "key": "k2", "value": "v2", "agent_id": 1, "strength": 1.0, "access_count": 0, "created_at": "2026-12-13T00:00:00+00:00", "last_accessed": "2026-12-13T00:00:00+00:00"}),
                    NS(id="p-other", payload={"workspace_id": "ws-tenant-b", "key": "k3", "value": "v3", "agent_id": 1, "strength": 1.0, "access_count": 0, "created_at": "2026-12-13T00:00:00+00:00", "last_accessed": "2026-12-13T00:00:00+00:00"}),
                ],
                None,
            )

        async def set_payload(self, collection_name, payload, points):
            stamped_calls.append((payload, list(points)))

    vf_iso = VectorFieldSharedContext.__new__(VectorFieldSharedContext)
    vf_iso._client = _StubQdrantClient()
    vf_iso._archival_threshold = 0.2
    vf_iso._scoring_params = lambda: NS(half_life_hours=24.0, access_boost=0.1, floor=0.05)  # type: ignore[assignment]
    vf_iso._compute_decayed_strength = lambda s, *_a: s  # type: ignore[assignment]

    asyncio.run(vf_iso.get_patterns("field-123", workspace_id="ws-tenant-a"))
    asyncio.run(vf_iso.measure_stability("field-123", workspace_id="ws-tenant-a"))
    assert {c.key: c.match.value for c in scroll_filters[0].must} == {"field_id": "field-123", "workspace_id": "ws-tenant-a"}
    assert {c.key: c.match.value for c in scroll_filters[1].must} == {"field_id": "field-123", "workspace_id": "ws-tenant-a"}

    asyncio.run(vf_iso.archive_into_workspace("field-123", "ws-tenant-a"))
    assert len(stamped_calls) == 1
    assert stamped_calls[0][1] == ["p-own", "p-null"]  # never overwrites ws-tenant-b!


def test_redis_shared_context_query_filters_by_workspace_id(monkeypatch):
    payloads = [
        json.dumps({"id": "p1", "key": "k1", "value": "workspace-a secret", "agent_id": 1, "strength": 1.0, "provenance": {"workspace_id": "ws-a"}}),
        json.dumps({"id": "p2", "key": "k2", "value": "workspace-b secret", "agent_id": 1, "strength": 1.0, "provenance": {"workspace_id": "ws-b"}}),
        json.dumps({"id": "p3", "key": "k3", "value": "untagged secret", "agent_id": 1, "strength": 1.0, "provenance": {}}),
    ]

    class _FakeAsyncRedis:
        async def lrange(self, _key, _start, _end):
            return payloads

        async def aclose(self):
            return None

    async def _fake_get_redis():
        return _FakeAsyncRedis()

    monkeypatch.setattr(redis_context, "_get_async_redis", _fake_get_redis)
    ctx = redis_context.RedisSharedContext()

    scoped = asyncio.run(ctx.query("field-1", "secret", agent_id=1, top_k=10, workspace_id="ws-a"))
    assert [p["key"] for p in scoped] == ["k1"]

    unscoped = asyncio.run(ctx.query("field-1", "secret", agent_id=1, top_k=10))
    assert sorted(p["key"] for p in unscoped) == ["k1", "k2", "k3"]


def test_worker_http_fails_closed_by_default_and_on_hosted_editions(monkeypatch, tmp_path):
    worker_dir = str(Path(__file__).resolve().parents[2] / "services" / "workspace-worker")
    monkeypatch.syspath_prepend(worker_dir)
    monkeypatch.delenv("WORKER_INTERNAL_TOKEN", raising=False)
    monkeypatch.setenv("WORKSPACE_VOLUME_PATH", str(tmp_path))

    # Avoid colliding with the global Prometheus REGISTRY across worker tests.
    stub_metrics = NS(
        add_starlette_metrics=lambda app, **kw: None,
        record_http_request=lambda *a, **kw: None,
        record_http_error=lambda *a, **kw: None,
        metrics_response=lambda: (b"", "text/plain"),
    )
    monkeypatch.setitem(__import__("sys").modules, "automatos_metrics", stub_metrics)

    worker_config = importlib.import_module("worker_config")
    worker_http = importlib.import_module("worker_http")
    importlib.reload(worker_config)
    importlib.reload(worker_http)

    dummy_worker = NS(_worker_id="w-1", _active_tasks={}, concurrency=1)
    app = worker_http.build_app(dummy_worker)
    ws = "11111111-1111-4111-8111-111111111111"

    with TestClient(app) as client:
        # Unset AUTH_EDITION + unset ENVIRONMENT (Helm chart default) MUST fail closed.
        monkeypatch.delenv("AUTH_EDITION", raising=False)
        monkeypatch.delenv("ENVIRONMENT", raising=False)
        assert client.get("/health").status_code == 200
        assert client.get(f"/workspaces/{ws}/files").status_code == 401

        for env_key, env_val in (
            ("AUTH_EDITION", "saas"),
            ("AUTH_EDITION", "enterprise"),
            ("ENVIRONMENT", "production"),
            ("ENVIRONMENT", "staging"),
        ):
            monkeypatch.delenv("AUTH_EDITION", raising=False)
            monkeypatch.delenv("ENVIRONMENT", raising=False)
            monkeypatch.setenv(env_key, env_val)
            assert client.get("/health").status_code == 200
            refused = client.get(f"/workspaces/{ws}/files")
            assert refused.status_code == 401
            assert refused.json() == {"error": "Unauthorized"}

        # Precedence & boundary checks: production or hosted edition always fails closed,
        # while unset AUTH_EDITION + ENVIRONMENT=development (docker-compose posture) stays open.
        for auth_ed, env_name, expected_status in (
            ("local", "production", 401),
            ("local", "preprod", 401),
            ("saas", "development", 401),
            (None, "development", 200),
            ("local", "development", 200),
        ):
            monkeypatch.delenv("AUTH_EDITION", raising=False)
            monkeypatch.delenv("ENVIRONMENT", raising=False)
            monkeypatch.delenv("RAILWAY_ENVIRONMENT", raising=False)
            if auth_ed is not None:
                monkeypatch.setenv("AUTH_EDITION", auth_ed)
            if env_name is not None:
                monkeypatch.setenv("ENVIRONMENT", env_name)
            assert client.get(f"/workspaces/{ws}/files").status_code == expected_status

        # RAILWAY_ENVIRONMENT always forces fail-closed even with local/development.
        monkeypatch.setenv("AUTH_EDITION", "local")
        monkeypatch.setenv("ENVIRONMENT", "development")
        monkeypatch.setenv("RAILWAY_ENVIRONMENT", "production")
        assert client.get(f"/workspaces/{ws}/files").status_code == 401
        monkeypatch.delenv("RAILWAY_ENVIRONMENT", raising=False)

    # Rebuild app with whitespace-only token to prove worker_internal_token() strips it and fails closed.
    monkeypatch.setenv("AUTH_EDITION", "saas")
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("WORKER_INTERNAL_TOKEN", "   ")
    ws_app = worker_http.build_app(dummy_worker)
    with TestClient(ws_app) as ws_client:
        assert ws_client.get(f"/workspaces/{ws}/files", headers={"X-Internal-Token": "   "}).status_code == 401


def test_logs_api_escapes_logql_and_blocks_label_path_traversal():
    logql = automatos_logs_api._build_logql(
        query=None,
        service='api"} |= "secret\ninjected',
        level='error\\',
        workspace_id='ws-1" | json | ctx_ws="ws-2',
        error_fingerprint=None,
        request_id=None,
        module=None,
    )
    assert "\n" not in logql
    assert 'service="api\\"} |= \\"secretinjected"' in logql
    assert 'level="error\\\\"' in logql
    assert 'ctx_ws="ws-1\\" | json | ctx_ws=\\"ws-2"' in logql

    app = FastAPI()
    app.dependency_overrides[automatos_logs_api.require_super_admin] = lambda: NS(user=NS(system_role="super_admin"))
    app.include_router(automatos_logs_api.create_logs_router(), prefix="/api")

    with TestClient(app) as client:
        for bad_label in ("%2e%2e", "bad-label!", "1starts_with_digit"):
            assert client.get(f"/api/logs/label/{bad_label}/values").status_code == 422

        for path_traversal in ("../rules", "service/../../etc"):
            assert client.get(f"/api/logs/label/{path_traversal}/values").status_code in (404, 422)

        assert client.get("/api/logs/query", params={"direction": "sideways"}).status_code == 422
        assert client.get("/api/logs/query", params={"start": "1h&query={foo=~'.*'}"}).status_code == 422

    # Non-stream matrix responses return [] cleanly and non-HTTP schemes are rejected.
    assert automatos_logs_api._parse_loki_streams({"data": {"resultType": "matrix", "result": [{"values": [[1.5, "2"]]}]}}) == []
    from urllib.request import Request as _Req
    import pytest as _pytest

    with _pytest.raises(ValueError, match="Unsupported Loki URL scheme"):
        automatos_logs_api._read_loki_url(_Req("file:///etc/passwd"), timeout=1)
