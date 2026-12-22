"""PRD-307 Wave 1 (§4.1, §10.3 item 9): who may read a workspace's spending limit and change it, and the answers.

* Any member reads it. Owners and admins change it; an editor, a viewer, someone who is no member, a server key and
  the install's API key are refused and nothing is saved. A server key is told so in a sentence of its own.
* On the hosted edition a change needs a fresh sign-in; the read does not.
* A body that forgets a limit, or names one that is no amount, is refused: a mistake never lifts a limit.
* A stop that reaches a route answers 402 or 503 with its code and its sentence.

No database: the role comes from the context and ``services.budgets.settings`` is stood in for. Its real half is
``test_prd307_w1_limits_saved_realdb.py``.
"""
from __future__ import annotations

import time
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

import api.budgets as routes
from config import config
from core.auth import workspace_permission
from core.auth.step_up import STEP_UP_MARKER_ATTR, install_step_up_handler
from router_manifest import MANIFEST_ROUTERS, RouterSpec
from services.budgets.errors import BudgetCheckUnavailableError, BudgetExceededError, install_spending_stop_handler
from services.credits.routing import is_credit_stop

WS = uuid4()
USER_PK = 41
PATH = "/api/workspaces/current/budget"
SPENDING_LIMIT_STEP_UP_ROUTES = {("PUT", PATH)}  # its share of the app-wide pin in test_prd261_c1_wire.py
VIEW = {"daily_limit_usd": 25.0}
CHANGE = {"daily_limit_usd": 25, "monthly_limit_usd": None, "hard_stop": True}


def _person(role, **extra):
    return SimpleNamespace(auth_type="clerk", workspace_id=WS, user=SimpleNamespace(
        clerk_user_id="clerk_person", system_role="user", role=role, **extra))


SERVER_KEY = SimpleNamespace(auth_type="sdk_key", workspace_id=WS,
                             user=SimpleNamespace(system_role="service", role=None))
INSTALL_KEY = SimpleNamespace(auth_type="api_key", workspace_id=WS,
                              user=SimpleNamespace(id="api_key", system_role="admin", role=None))


@pytest.fixture
def service(monkeypatch):
    """Roles from the context, and the two service calls recorded. The local edition, where a sign-in is fresh."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(workspace_permission, "resolve_workspace_role", lambda db, ctx: ctx.user.role)
    monkeypatch.setattr(routes, "resolve_user_pk", lambda db, ctx: USER_PK)
    calls = SimpleNamespace(views=[], saves=[])

    def view(_db, workspace_id):
        calls.views.append(workspace_id)
        return VIEW

    def save(_db, workspace_id, change, user_id):
        calls.saves.append((workspace_id, change, user_id))
        return VIEW

    monkeypatch.setattr(routes, "view", view)
    monkeypatch.setattr(routes, "save", save)
    return calls


def _client(ctx) -> TestClient:
    from core.auth.hybrid import get_request_context_hybrid
    from core.database.database import get_db

    app = FastAPI()
    install_step_up_handler(app)
    app.include_router(routes.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[get_db] = lambda: SimpleNamespace()
    return TestClient(app)


def test_the_router_is_mounted_and_only_the_change_asks_for_a_fresh_sign_in():
    assert RouterSpec("api.budgets") in MANIFEST_ROUTERS
    ages = {}
    for route in routes.router.routes:
        if isinstance(route, APIRoute):
            ages[(next(iter(route.methods)), route.path)] = [
                getattr(dep.call, STEP_UP_MARKER_ATTR) for dep in route.dependant.dependencies
                if hasattr(dep.call, STEP_UP_MARKER_ATTR)]
    assert ages == {("GET", PATH): [], ("PUT", PATH): [config.STEP_UP_MAX_AGE_MINUTES]}


@pytest.mark.parametrize("role", ["owner", "admin", "editor", "viewer"])
def test_any_member_reads_the_workspaces_own_limit(service, role):
    answer = _client(_person(role)).get(PATH)
    assert (answer.status_code, answer.json()) == (200, VIEW)
    assert service.views == [WS]


def test_someone_who_is_no_member_reads_nothing(service):
    assert _client(_person(None)).get(PATH).status_code == 403
    assert service.views == []


@pytest.mark.parametrize("role", ["owner", "admin"])
def test_an_owner_or_admin_changes_it(service, role):
    body = {**CHANGE, "daily_limit_usd": "25.50", "alert_thresholds": [90, 50, 90]}
    answer = _client(_person(role)).put(PATH, json=body)
    assert answer.status_code == 200, answer.text
    ((workspace, change, user),) = service.saves
    assert (workspace, user) == (WS, USER_PK)
    assert (change.daily_limit_usd, change.monthly_limit_usd, change.hard_stop) == (Decimal("25.50"), None, True)
    assert (change.fail_closed_on_error, change.alert_thresholds) == (None, (50, 90))


@pytest.mark.parametrize("ctx", [_person("editor"), _person("viewer"), _person(None), SERVER_KEY, INSTALL_KEY],
                         ids=["editor", "viewer", "no-member", "server-key", "install-api-key"])
def test_nobody_else_changes_it(service, ctx):
    assert _client(ctx).put(PATH, json=CHANGE).status_code == 403
    assert service.saves == []


def test_a_server_key_is_told_who_can(service):
    assert _client(SERVER_KEY).put(PATH, json=CHANGE).json()["detail"] == routes.SERVER_KEY_REFUSED


@pytest.mark.parametrize("fva, status", [([-1, -1], 403), ([0, -1], 200)])
def test_on_the_hosted_edition_a_change_needs_a_fresh_sign_in(service, monkeypatch, fva, status):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    owner = _person("owner", raw_claims={"sub": "clerk_person", "iat": int(time.time()), "fva": fva})
    answer = _client(owner).put(PATH, json=CHANGE)
    assert answer.status_code == status, answer.text
    if status == 403:
        assert answer.json()["code"] == "step_up_required"
    assert len(service.saves) == (1 if status == 200 else 0)
    assert _client(owner).get(PATH).status_code == 200


@pytest.mark.parametrize("body", [
    {"daily_limit_usd": 25, "hard_stop": True},
    {"daily_limit_usd": 25, "monthly_limit_usd": None},
    {**CHANGE, "daily_limit_usd": 0},
    {**CHANGE, "daily_limit_usd": -5},
    {**CHANGE, "daily_limit_usd": 1.234},
    {**CHANGE, "daily_limit_usd": 1_000_001},
    {**CHANGE, "daily_limit_usd": "NaN"},
    {**CHANGE, "daily_limit_usd": "Infinity"},
    {**CHANGE, "hard_stop": "false"},
    {**CHANGE, "alert_thresholds": [0]},
    {**CHANGE, "alert_thresholds": [100]},
    {**CHANGE, "daily_limit": 25},
], ids=["no-monthly", "no-hard-stop", "zero", "negative", "three-decimals", "too-much", "nan", "infinity",
        "a-word-for-true", "share-0", "share-100", "an-unknown-name"])
def test_a_body_that_is_not_a_whole_limit_is_refused(service, body):
    assert _client(_person("owner")).put(PATH, json=body).status_code == 422
    assert service.saves == []


@pytest.mark.parametrize("stop, status, code", [
    (BudgetExceededError("The daily limit is reached."), 402, "budget_exceeded"),
    (BudgetCheckUnavailableError(), 503, "budget_check_unavailable"),
])
def test_a_stop_that_reaches_a_route_answers_its_code_and_sentence(stop, status, code):
    app = FastAPI()
    install_spending_stop_handler(app)

    @app.get("/work")
    def work():
        raise stop

    answer = TestClient(app).get("/work")
    assert answer.status_code == status
    assert answer.json() == {"detail": {"code": code, "message": str(stop)}}
    assert is_credit_stop(stop), "every lane that ends on a money stop ends on this one"
