"""Regression tests for Track 1 SaaS P0 security & multi-tenant isolation fixes:

1. Clerk ``org_role="admin"`` / ``"org:admin"`` MUST NOT escalate a tenant admin
   to platform-wide ``system_role="admin"`` (``core/auth/clerk.py``).
2. ``VectorFieldSharedContext.query()`` and ``InstrumentedSharedContext.query()``
   enforce Qdrant ``workspace_id`` tenant filtering whenever ``workspace_id`` is supplied.
3. ``workspace-worker`` ``InternalAuthMiddleware`` fails CLOSED (401) when
   ``WORKER_INTERNAL_TOKEN`` is empty under hosted/multi-tenant editions
   (``saas``, ``enterprise``) or ``production``/``staging`` environments, while
   preserving local dev behavior.
4. ``automatos_logs_api`` escapes LogQL convenience parameters, blocks Loki label
   path traversal (``../``), and validates ``direction`` and relative durations.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from core.auth.clerk import ClerkAuth
from core.monitoring import automatos_logs_api
from modules.context.adapters.vector_field import VectorFieldSharedContext
from modules.context.instrumentation import InstrumentedSharedContext


def test_clerk_org_role_admin_does_not_escalate_to_platform_system_admin():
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

    # Explicit platform metadata.role still works for genuine platform admins.
    platform_admin = auth.extract_user_info({
        "sub": "user_platform_1",
        "email": "ops@automatos.app",
        "metadata": {"role": "admin"},
        "org_role": "member",
    })
    assert platform_admin["system_role"] == "admin"

    # Non-dict public_metadata safely defaults to "user".
    malformed = auth.extract_user_info({
        "sub": "user_bad_meta",
        "email": "u@example.com",
        "public_metadata": "not-a-dict",
        "org_role": "admin",
    })
    assert malformed["system_role"] == "user"


def test_vector_field_query_applies_workspace_id_filter_when_provided():
    captured_filters = []

    class _StubField(VectorFieldSharedContext):
        def __init__(self):
            pass

        async def _scored_search(self, qfilter, query, top_k, *, label, query_vector=None, record_access=True):
            captured_filters.append((qfilter, label, record_access))
            return []

    field = _StubField()
    instrumented = InstrumentedSharedContext(field, "vector_field")

    asyncio.run(instrumented.query("field-123", "find secrets", agent_id=7, top_k=5, workspace_id="ws-tenant-a"))
    assert len(captured_filters) == 1
    qfilter, _label, _rec = captured_filters[0]
    conditions = {cond.key: cond.match.value for cond in qfilter.must}
    assert conditions == {"field_id": "field-123", "workspace_id": "ws-tenant-a"}

    # Backward-compatible omit still filters on field_id.
    asyncio.run(field.query("field-123", "legacy call", agent_id=7, top_k=5))
    qfilter_legacy = captured_filters[1][0]
    assert {cond.key: cond.match.value for cond in qfilter_legacy.must} == {"field_id": "field-123"}


def test_worker_http_fails_closed_without_token_on_saas_enterprise_and_production(monkeypatch, tmp_path):
    import importlib
    import sys
    from pathlib import Path

    worker_dir = str(Path(__file__).resolve().parents[2] / "services" / "workspace-worker")
    if worker_dir not in sys.path:
        sys.path.insert(0, worker_dir)
    monkeypatch.delenv("WORKER_INTERNAL_TOKEN", raising=False)
    monkeypatch.setenv("WORKSPACE_BASE_PATH", str(tmp_path))

    worker_config = importlib.import_module("worker_config")
    worker_http = importlib.import_module("worker_http")
    importlib.reload(worker_config)
    importlib.reload(worker_http)

    dummy_worker = NS(_worker_id="w-1", _active_tasks={}, concurrency=1)
    app = worker_http.build_app(dummy_worker)
    ws = "11111111-1111-4111-8111-111111111111"

    with TestClient(app) as client:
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

        # Local dev with no token still works as before.
        monkeypatch.setenv("AUTH_EDITION", "local")
        monkeypatch.setenv("ENVIRONMENT", "development")
        assert client.get(f"/workspaces/{ws}/files").status_code == 200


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
    app.dependency_overrides[automatos_logs_api.require_super_admin] = lambda: NS(user=NS(system_role="admin"))
    app.include_router(automatos_logs_api.create_logs_router(), prefix="/api")

    with TestClient(app) as client:
        for bad_label in ("../rules", "service/../../etc", "bad-label!", "1starts_with_digit"):
            resp = client.get(f"/api/logs/label/{bad_label}/values")
            assert resp.status_code in (404, 422)

        assert automatos_logs_api._validate_label_name("service_name_1") == "service_name_1"
        with pytest.raises(HTTPException) as exc_info:
            automatos_logs_api._validate_label_name("../series")
        assert exc_info.value.status_code == 422

        bad_dir = client.get("/api/logs/query", params={"direction": "sideways"})
        assert bad_dir.status_code == 422

        bad_start = client.get("/api/logs/query", params={"start": "1h&extra=1"})
        assert bad_start.status_code == 422
