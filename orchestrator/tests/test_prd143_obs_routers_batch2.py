"""PRD-143 S7 — obs routers batch 2 locked to the super admin.

Router-wide ``require_super_admin`` (core/auth/super_admin.py, S5) on:
api/llm_analytics.py (``admin_router``; workspace ``router`` rides ``require_workspace_admin``),
api/statistics.py, api/composio_analytics.py, api/database_analytics.py,
api/execution_history.py, api/reports.py.
api/kpi_api.py rides ``require_workspace_admin`` (all 5 workspace-scoped GETs; pinned below).

api/memory_stats.py is NO LONGER router-wide locked: PRD-77's Memory Explorer is
a per-workspace USER feature, so its reads (/browse, /health, /stats/*, /layers)
ride hybrid auth and are workspace-scoped. Only its mutating verbs
(DELETE /{id}, POST /consolidate) keep the super-admin lock on ``admin_router`` —
covered by ``test_p2w2_authz_boundary_sweep::test_obs_tier_mutating_routes_stay_super_admin_locked``.

Every endpoint on these routers must 403 for any principal that is not
literally ``system_role == 'super_admin'`` — member, workspace admin/owner,
API-key admin (hybrid.py:783) — and must NOT 401/403 the super admin.

Same parametrized shape as batch 1 (test_prd143_obs_routers_batch1.py):
one representative GET per router; the dependency is router-wide, so one
representative proves the whole router.
"""
from __future__ import annotations

import os
import uuid
from unittest.mock import MagicMock

import pytest

# Dummy POSTGRES_* satisfies the config chain at import (blessed pattern,
# see test_prd143_su_executor_gate.py) — the port points at nothing so any
# fail-soft connect refuses instantly. CI exports real vars (setdefault no-ops).
os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db

_WS = uuid.uuid4()

MEMBER = UserContext(id="u-member", role="member", system_role="user")
WS_ADMIN = UserContext(id="u-ws-admin", role="admin", system_role="user")
WS_OWNER = UserContext(id="u-ws-owner", role="owner", system_role="user")
# hybrid.py:783 — API-key principals carry system_role='admin'.
API_KEY_ADMIN = UserContext(id="api_key", email=None, role="admin", system_role="admin")
SUPER_ADMIN = UserContext(id="u-gerard", role="admin", system_role="super_admin")

# (router module, router attribute, representative GET path) — one per locked
# router. llm_analytics carries TWO routers; both are part of the obs surface.
ROUTERS = [
    # api.llm_analytics "router" moved OFF the su-locked list 2026-07-30:
    # workspace owners/admins may read their own workspace's LLM analytics
    # (every endpoint filters by ctx.workspace_id). New contract lives in the
    # TestLlmAnalyticsWorkspaceAccess block below. Its mutating POST
    # (/openrouter/sync) keeps a route-level su lock, asserted there and by
    # the authz boundary sweep.
    pytest.param("api.llm_analytics", "admin_router", "/api/admin/analytics/costs", id="llm_admin_analytics"),
    pytest.param("api.statistics", "router", "/api/system/agents/statistics", id="statistics"),
    pytest.param("api.composio_analytics", "router", "/api/analytics/composio/apps", id="composio_analytics"),
    pytest.param("api.database_analytics", "router", "/api/database/analytics/stats", id="database_analytics"),
    pytest.param("api.execution_history", "router", "/api/execution-history/workflow/1/latest", id="execution_history"),
    # api.kpi_api moved OFF the su-locked list: all 5 GET endpoints are strictly
    # ctx.workspace_id-scoped Command Centre KPIs (incl. default-visible Cost Tracker)
    # and now ride require_workspace_admin (same contract as llm_analytics router).
    pytest.param("api.reports", "router", "/api/reports/stats", id="reports"),
]


def _fake_db() -> MagicMock:
    """Query-chain stub: every chained call returns the query, terminals
    return empty/zero so su-path handlers compute real (empty) payloads."""
    db = MagicMock()
    q = MagicMock()
    for chain in ("filter", "filter_by", "group_by", "order_by", "limit", "offset", "join", "outerjoin", "distinct"):
        getattr(q, chain).return_value = q
    q.scalar.return_value = 0
    q.all.return_value = []
    q.first.return_value = None
    q.count.return_value = 0
    db.query.return_value = q
    result = MagicMock()
    result.fetchall.return_value = []
    result.fetchone.return_value = None
    result.scalar.return_value = 0
    db.execute.return_value = result
    return db


def _client(module_name: str, router_attr: str, user: UserContext) -> TestClient:
    import importlib

    module = importlib.import_module(module_name)

    app = FastAPI()
    app.include_router(getattr(module, router_attr))

    auth_type = "api_key" if user is API_KEY_ADMIN else "clerk"

    def _override_ctx():
        return RequestContext(workspace_id=_WS, user=user, auth_type=auth_type)

    def _override_db():
        yield _fake_db()

    app.dependency_overrides[get_request_context_hybrid] = _override_ctx
    app.dependency_overrides[get_db] = _override_db
    return TestClient(app, raise_server_exceptions=False)


def _assert_su_403(resp) -> None:
    assert resp.status_code == 403, f"expected 403, got {resp.status_code}: {resp.text}"
    assert resp.json()["detail"] == "Super admin only"


@pytest.mark.parametrize("module_name, router_attr, path", ROUTERS)
def test_403_for_member(module_name, router_attr, path):
    resp = _client(module_name, router_attr, MEMBER).get(path)
    _assert_su_403(resp)


@pytest.mark.parametrize("module_name, router_attr, path", ROUTERS)
def test_403_for_workspace_admin(module_name, router_attr, path):
    # Workspace-level admin AND owner without the system role: both refused.
    _assert_su_403(_client(module_name, router_attr, WS_ADMIN).get(path))
    _assert_su_403(_client(module_name, router_attr, WS_OWNER).get(path))


@pytest.mark.parametrize("module_name, router_attr, path", ROUTERS)
def test_403_for_api_key_admin(module_name, router_attr, path):
    resp = _client(module_name, router_attr, API_KEY_ADMIN).get(path)
    _assert_su_403(resp)


@pytest.mark.parametrize("module_name, router_attr, path", ROUTERS)
def test_not_403_for_super_admin(module_name, router_attr, path):
    resp = _client(module_name, router_attr, SUPER_ADMIN).get(path)
    assert resp.status_code not in (401, 403), (
        f"super admin must pass the gate; got {resp.status_code}: {resp.text}"
    )


# ── 2026-07-30: llm_analytics workspace-scoped router — new contract ────────
#
# Workspace owners/admins read their OWN workspace's LLM analytics
# (require_workspace_admin). Members and API-key principals still 403.
# The mutating POST /openrouter/sync keeps a route-level super-admin lock.

_USAGE = "/api/analytics/llm/usage"
_SYNC = "/api/analytics/llm/openrouter/sync"

# require_workspace_admin resolves membership by ctx.user.clerk_user_id —
# principals without one refuse before the DB probe (workspace_admin.py).
CK_MEMBER = UserContext(id="u-member", role="member", system_role="user", clerk_user_id="ck_member")
CK_WS_ADMIN = UserContext(id="u-ws-admin", role="admin", system_role="user", clerk_user_id="ck_admin")
CK_WS_OWNER = UserContext(id="u-ws-owner", role="owner", system_role="user", clerk_user_id="ck_owner")


def _member_db(is_admin_member: bool) -> MagicMock:
    """Fake db whose raw-SQL membership probe answers the workspace-admin
    check; query-chain terminals stay empty like _fake_db."""
    db = _fake_db()
    result = MagicMock()
    result.fetchone.return_value = (1,) if is_admin_member else None
    result.fetchall.return_value = []
    result.scalar.return_value = 0
    db.execute.return_value = result
    return db


def _ws_client(user: UserContext, is_admin_member: bool) -> TestClient:
    import importlib

    module = importlib.import_module("api.llm_analytics")
    app = FastAPI()
    app.include_router(module.router)
    app.include_router(module.sync_router)

    def _override_ctx():
        return RequestContext(workspace_id=_WS, user=user, auth_type="clerk")

    def _override_db():
        yield _member_db(is_admin_member)

    app.dependency_overrides[get_request_context_hybrid] = _override_ctx
    app.dependency_overrides[get_db] = _override_db
    return TestClient(app, raise_server_exceptions=False)


def test_llm_analytics_member_still_403():
    # Clerk id present, but the membership probe finds no owner/admin row.
    resp = _ws_client(CK_MEMBER, is_admin_member=False).get(_USAGE)
    assert resp.status_code == 403, f"expected 403, got {resp.status_code}: {resp.text}"
    assert resp.json()["detail"] == "Workspace admin only"


def test_llm_analytics_api_key_admin_still_403():
    # API-key principals (system_role='admin') carry no clerk_user_id —
    # refused by require_workspace_admin before the DB probe.
    resp = _ws_client(API_KEY_ADMIN, is_admin_member=True).get(_USAGE)
    assert resp.status_code == 403, f"expected 403, got {resp.status_code}: {resp.text}"


def test_llm_analytics_workspace_admin_and_owner_pass():
    for user in (CK_WS_ADMIN, CK_WS_OWNER):
        resp = _ws_client(user, is_admin_member=True).get(_USAGE)
        assert resp.status_code not in (401, 403), (
            f"workspace admin/owner must read own analytics; got {resp.status_code}: {resp.text}"
        )


def test_llm_analytics_super_admin_passes_without_membership():
    resp = _ws_client(SUPER_ADMIN, is_admin_member=False).get(_USAGE)
    assert resp.status_code not in (401, 403), (
        f"super admin must pass; got {resp.status_code}: {resp.text}"
    )


def test_llm_analytics_openrouter_sync_stays_super_admin_locked():
    # Even a legitimate workspace admin must not trigger the mutating sync —
    # it lives on sync_router, super-admin-only.
    resp = _ws_client(CK_WS_ADMIN, is_admin_member=True).post(_SYNC)
    assert resp.status_code == 403, f"expected 403, got {resp.status_code}: {resp.text}"
    assert resp.json()["detail"] == "Super admin only"
    ok = _ws_client(SUPER_ADMIN, is_admin_member=False).post(_SYNC)
    assert ok.status_code not in (401, 403), (
        f"super admin must reach the sync handler; got {ok.status_code}: {ok.text}"
    )


# ── kpi_api workspace-scoped router & Enterprise OIDC session contract ───────
#
# All 5 KPI GET routes (incl. default-visible Cost Tracker) filter strictly by
# ctx.workspace_id and ride require_workspace_admin: workspace owners/admins on
# Clerk and Enterprise OIDC session lanes pass, while plain members, non-member
# Enterprise install admins, non-admin paired devices, anonymous callers, and
# API-key principals still 403. Cross-workspace /api/admin/analytics/dashboard
# stays strictly super_admin-only even for Enterprise install admins.

_KPI_PATHS = [
    "/api/kpi/cost-tracker",
    "/api/kpi/agent-performance",
    "/api/kpi/playbook-metrics",
    "/api/kpi/approval-gates",
    "/api/kpi/decisions-needed",
    "/api/kpi/roi-summary",
]
# PRD-293 US-110: the daily spend read rides the same router-wide gate and adds a system-admin
# gate of its own, so it is not in the workspace-admin lists above (test_prd293_us110_daily_spend_limit).
_KPI_DAILY_SPEND = "/api/kpi/daily-spend"
_ADMIN_DASHBOARD = "/api/admin/analytics/dashboard?period=30d"


def _session_user(user_pk: int, system_role: str = "admin") -> UserContext:
    from core.auth.principal import AUTH_SESSION_CLAIM_SOURCE

    return UserContext(
        id=f"user-{user_pk}@example.test",
        email=f"user-{user_pk}@example.test",
        system_role=system_role,
        raw_claims={"source": AUTH_SESSION_CLAIM_SOURCE, "user_id": user_pk},
    )


def _device_user(user_pk: int, system_role: str = "user") -> UserContext:
    from core.auth.principal import MOBILE_DEVICE_CLAIM_SOURCE

    return UserContext(
        id=f"device-{user_pk}@example.test",
        email=f"device-{user_pk}@example.test",
        system_role=system_role,
        raw_claims={"source": MOBILE_DEVICE_CLAIM_SOURCE, "user_id": user_pk},
    )


def _dependant_calls(dependant) -> list:
    found = [dependant.call]
    for sub in dependant.dependencies:
        found.extend(_dependant_calls(sub))
    return found


def _kpi_client(
    user: UserContext | None,
    *,
    auth_type: str = "clerk",
    is_admin_member: bool = False,
) -> TestClient:
    import importlib

    module = importlib.import_module("api.kpi_api")
    app = FastAPI()
    app.include_router(module.router)

    def _override_ctx():
        return RequestContext(workspace_id=_WS, user=user, auth_type=auth_type)

    def _override_db():
        yield _member_db(is_admin_member)

    app.dependency_overrides[get_request_context_hybrid] = _override_ctx
    app.dependency_overrides[get_db] = _override_db
    return TestClient(app, raise_server_exceptions=False)


def test_kpi_router_structurally_carries_require_workspace_admin_on_every_route():
    """Structural guard: kpi_api.router carries require_workspace_admin router-wide,
    enumerates exactly the 6 expected KPI routes and the daily spend read, and no route
    overrides/bypasses it."""
    import importlib

    from fastapi.routing import APIRoute

    from core.auth.workspace_admin import require_workspace_admin

    module = importlib.import_module("api.kpi_api")
    router_dep_fns = [getattr(d, "dependency", None) for d in (module.router.dependencies or [])]
    assert require_workspace_admin in router_dep_fns, (
        "api.kpi_api.router lost its router-wide require_workspace_admin dependency"
    )

    api_routes = [r for r in module.router.routes if isinstance(r, APIRoute)]
    assert sorted(r.path for r in api_routes) == sorted(_KPI_PATHS + [_KPI_DAILY_SPEND])
    for route in api_routes:
        assert require_workspace_admin in _dependant_calls(route.dependant), (
            f"{route.path} bypassed router-wide require_workspace_admin"
        )


@pytest.mark.parametrize("path", _KPI_PATHS)
def test_kpi_enterprise_session_workspace_admin_passes(path):
    from core.auth.session_lane import SESSION_AUTH_TYPE

    install_admin = _session_user(42, system_role="admin")
    resp = _kpi_client(install_admin, auth_type=SESSION_AUTH_TYPE, is_admin_member=True).get(path)
    assert resp.status_code == 200, f"{path}: expected 200, got {resp.status_code}: {resp.text}"


@pytest.mark.parametrize("path", _KPI_PATHS)
def test_kpi_enterprise_install_admin_without_workspace_membership_403(path):
    """Enterprise install admin (system_role='admin') who is NOT an owner/admin member of
    the target workspace must still receive 403 from require_workspace_admin."""
    from core.auth.session_lane import SESSION_AUTH_TYPE

    install_admin = _session_user(42, system_role="admin")
    resp = _kpi_client(install_admin, auth_type=SESSION_AUTH_TYPE, is_admin_member=False).get(path)
    assert resp.status_code == 403, f"{path}: expected 403, got {resp.status_code}: {resp.text}"
    assert resp.json()["detail"] == "Workspace admin only"


@pytest.mark.parametrize("path", _KPI_PATHS)
def test_kpi_enterprise_session_non_admin_member_403(path):
    from core.auth.session_lane import SESSION_AUTH_TYPE

    member = _session_user(99, system_role="user")
    resp = _kpi_client(member, auth_type=SESSION_AUTH_TYPE, is_admin_member=False).get(path)
    assert resp.status_code == 403, f"{path}: expected 403, got {resp.status_code}: {resp.text}"
    assert resp.json()["detail"] == "Workspace admin only"


@pytest.mark.parametrize("path", _KPI_PATHS)
def test_kpi_paired_device_non_admin_403(path):
    from core.auth.device import DEVICE_AUTH_TYPE

    device_member = _device_user(77, system_role="user")
    resp = _kpi_client(device_member, auth_type=DEVICE_AUTH_TYPE, is_admin_member=False).get(path)
    assert resp.status_code == 403, f"{path}: expected 403, got {resp.status_code}: {resp.text}"
    assert resp.json()["detail"] == "Workspace admin only"


@pytest.mark.parametrize("path", _KPI_PATHS)
def test_kpi_anonymous_caller_403(path):
    resp = _kpi_client(None, auth_type="anonymous", is_admin_member=False).get(path)
    assert resp.status_code == 403, f"{path}: expected 403, got {resp.status_code}: {resp.text}"
    assert resp.json()["detail"] == "Workspace admin only"


@pytest.mark.parametrize("path", _KPI_PATHS)
def test_kpi_clerk_workspace_admin_and_owner_pass(path):
    for user in (CK_WS_ADMIN, CK_WS_OWNER):
        resp = _kpi_client(user, auth_type="clerk", is_admin_member=True).get(path)
        assert resp.status_code == 200, f"{path}: expected 200, got {resp.status_code}: {resp.text}"


@pytest.mark.parametrize("path", _KPI_PATHS)
def test_kpi_member_and_api_key_still_403(path):
    resp = _kpi_client(CK_MEMBER, auth_type="clerk", is_admin_member=False).get(path)
    assert resp.status_code == 403, f"{path}: expected 403, got {resp.status_code}: {resp.text}"
    assert resp.json()["detail"] == "Workspace admin only"

    api_resp = _kpi_client(API_KEY_ADMIN, auth_type="api_key", is_admin_member=True).get(path)
    assert api_resp.status_code == 403, f"{path}: expected 403, got {api_resp.status_code}: {api_resp.text}"
    assert api_resp.json()["detail"] == "Workspace admin only"


@pytest.mark.parametrize("path", _KPI_PATHS)
def test_kpi_super_admin_passes_without_membership(path):
    resp = _kpi_client(SUPER_ADMIN, auth_type="clerk", is_admin_member=False).get(path)
    assert resp.status_code == 200, f"{path}: expected 200, got {resp.status_code}: {resp.text}"


def test_admin_analytics_dashboard_stays_super_admin_only_in_enterprise_session():
    """Enterprise install admins (system_role='admin') must still receive 403 on the
    cross-workspace SaaS platform dashboard; only literal super_admin passes."""
    import importlib
    from core.auth.session_lane import SESSION_AUTH_TYPE

    module = importlib.import_module("api.llm_analytics")
    app = FastAPI()
    app.include_router(module.admin_router)
    app.dependency_overrides[get_db] = lambda: (yield _fake_db())

    install_admin = _session_user(42, system_role="admin")
    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        workspace_id=_WS, user=install_admin, auth_type=SESSION_AUTH_TYPE,
    )
    resp = TestClient(app, raise_server_exceptions=False).get(_ADMIN_DASHBOARD)
    _assert_su_403(resp)

    su_session = _session_user(7, system_role="super_admin")
    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        workspace_id=_WS, user=su_session, auth_type=SESSION_AUTH_TYPE,
    )
    ok = TestClient(app, raise_server_exceptions=False).get(_ADMIN_DASHBOARD)
    assert ok.status_code not in (401, 403), f"expected super_admin pass, got {ok.status_code}: {ok.text}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
