"""The health routes, the three webhooks' secrets, the hosted edition's start-up and a widget key's
document read.

* ``GET /api/agents/health`` answers for the caller's workspace: its agents active in this process,
  none of another workspace's and none with no workspace. ``GET /api/agents/active`` lists the same
  set, and ``POST /api/agents/{id}/test-capabilities`` and ``/add-skills`` answer an agent of another
  workspace exactly as they answer one that is not active.
* ``GET /metrics`` is served to a request that reached the service directly; one that carries
  ``X-Forwarded-For``, ``Forwarded`` or ``X-Real-IP`` is 404.
* ``GET /health/bootstrap``: a failed stage answers its error's type name; the text goes to the log.
* ``GET /api/health/endpoints`` is behind ``require_super_admin``.
* ``POST /api/composio/webhook``, ``POST /api/code-graph/webhook/github`` and ``POST /api/alerts/ingest``
  refuse every delivery while their secret is not configured (500, as ``POST /api/github/webhook``);
  with it configured, a correct signature or token is accepted and a missing or wrong one is 401.
* ``GET /api/github/health`` answers liveness only.
* ``AUTH_EDITION=saas`` with ``REQUIRE_AUTH`` false refuses to start; local and enterprise start.
* ``GET /api/widget/documents/{id}`` with a team-locked key reads its team's and shared documents;
  another team's is 404 "Document not found".

Pure where it can be (hand-built requests, doubles for the factory and the database); the widget
read runs on the test Postgres, as ``test_widget_docs_schema.py`` does.
"""
from __future__ import annotations

import os

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

import asyncio  # noqa: E402
import base64  # noqa: E402
import hashlib  # noqa: E402
import hmac  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import time  # noqa: E402
import uuid  # noqa: E402
from datetime import datetime  # noqa: E402
from types import SimpleNamespace as NS  # noqa: E402

import pytest  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from starlette.requests import Request  # noqa: E402

import tests.conftest as _conftest  # noqa: E402

_conftest._restore_real_app_modules()

from api import agent_endpoints  # noqa: E402
from api import codegraph as codegraph_api  # noqa: E402
from api import composio as composio_api  # noqa: E402
from api import github_webhooks  # noqa: E402
from api import composio_webhook_signature  # noqa: E402
from core.auth.hybrid import get_request_context_hybrid  # noqa: E402
from core.auth.super_admin import require_super_admin  # noqa: E402
from core.models.bootstrap import BootstrapReport, BootstrapStage, run_stage  # noqa: E402
from core.monitoring import automatos_alerts  # noqa: E402
from core.security.client_ip import PROXY_HEADERS, came_through_a_proxy  # noqa: E402
from tests.test_prd277_enterprise_start_up import (  # noqa: E402,F401  (the fixture restores config after a reload)
    STAND_IN_CLERK_SECRET,
    _enterprise,
    _fresh_config,
    _restore_config_module,  # noqa: F401  (autouse: puts config back after each reload)
)

WS_MINE = uuid.UUID("00000000-0000-0000-0000-00000000a001")
WS_OTHER = uuid.UUID("00000000-0000-0000-0000-00000000a002")
LOCAL_WS = "00000000-0000-0000-0000-00000000a003"
CLERK_JWKS = "https://clerk.example.test/.well-known/jwks.json"
PROXY_REQUEST_HEADERS = [{"X-Forwarded-For": "198.51.100.7"}, {"Forwarded": "for=198.51.100.7"},
                         {"X-Real-IP": "198.51.100.7"}]
NOT_CONFIGURED = "Webhook secret not configured"
# A test secret built from parts, so no literal looks like a credential.
TEST_SECRET = "health" + "-" + "routes" + "-" + "test"


def _dependant_calls(dependant) -> set:
    calls = {getattr(dependant, "call", None)}
    for sub in getattr(dependant, "dependencies", []) or []:
        calls |= _dependant_calls(sub)
    return calls


def _make_request(headers: dict, body: bytes = b"{}", path: str = "/api/webhooks/test") -> Request:
    scope = {
        "type": "http",
        "method": "POST",
        "path": path,
        "headers": [(k.lower().encode(), str(v).encode()) for k, v in headers.items()],
        "query_string": b"",
    }

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(scope, receive)


def _refusal(call) -> tuple:
    with pytest.raises(HTTPException) as refused:
        call()
    return refused.value.status_code, refused.value.detail


class _PoisonedDb:
    """A database the handler must never reach: the refusal comes first."""

    def query(self, *args, **kwargs):
        raise AssertionError("db must not be touched")

    def execute(self, *args, **kwargs):
        raise AssertionError("db must not be touched")


# --------------------------------------------------------------------------- GET /api/agents/health


def _runtime(agent_id: int, workspace_id, name: str):
    from modules.agents import AgentLifecycle, AgentRuntime

    return AgentRuntime(
        agent_id=agent_id, metadata=NS(name=name), llm_manager=NS(config=NS(provider=NS(value="anthropic"))),
        lifecycle_state=AgentLifecycle.ACTIVE, created_at=datetime.now(), execution_count=3,
        workspace_id=workspace_id,
    )


def test_agents_health_lists_the_callers_workspaces_active_agents_and_none_of_another(monkeypatch):
    active = {
        1: _runtime(1, WS_MINE, "Mine"),
        2: _runtime(2, WS_OTHER, "Theirs"),
        3: _runtime(3, None, "No workspace"),
        4: _runtime(4, str(WS_MINE), "Mine too"),  # a workspace held as text is the same workspace
    }
    monkeypatch.setattr(agent_endpoints, "_factory", NS(active_agents=active))

    answer = asyncio.run(agent_endpoints.agent_system_health(ctx=NS(workspace_id=WS_MINE)))

    assert answer["status"] == "healthy" and answer["active_agents"] == 2
    assert answer["agents"] == [
        {"id": 1, "name": "Mine", "lifecycle": "active", "executions": 3, "llm_provider": "anthropic"},
        {"id": 4, "name": "Mine too", "lifecycle": "active", "executions": 3, "llm_provider": "anthropic"},
    ]
    assert "Theirs" not in json.dumps(answer) and "No workspace" not in json.dumps(answer)


def test_agents_health_declares_the_callers_context():
    (route,) = [r for r in agent_endpoints.router.routes if r.path == "/api/agents/health"]
    assert get_request_context_hybrid in _dependant_calls(route.dependant)


# --------------------------------------------------------------------------- GET /api/agents/active


def test_active_agents_lists_the_callers_workspaces_agents_and_none_of_another(monkeypatch):
    active = {
        1: _runtime(1, WS_MINE, "Mine"),
        2: _runtime(2, WS_OTHER, "Theirs"),
        3: _runtime(3, None, "No workspace"),
        4: _runtime(4, str(WS_MINE), "Mine too"),
    }

    async def status_of(agent_id):
        return {"status": "active", "agent": {"id": agent_id, "name": active[agent_id].metadata.name}}

    monkeypatch.setattr(agent_endpoints, "_factory", NS(active_agents=active, get_agent_status=status_of))

    answer = asyncio.run(agent_endpoints.list_active_agents(ctx=NS(workspace_id=WS_MINE)))

    assert [entry["agent"]["id"] for entry in answer["agents"]] == [1, 4]
    assert answer["total"] == 2
    assert "Theirs" not in json.dumps(answer) and "No workspace" not in json.dumps(answer)


# ------------------------------------------- POST /api/agents/{id}/test-capabilities and /add-skills

_ID_ROUTES = {
    "test-capabilities": lambda agent_id, ctx: agent_endpoints.test_agent_capabilities_endpoint(
        agent_id, ctx=ctx),
    "add-skills": lambda agent_id, ctx: agent_endpoints.add_agent_skills(
        agent_id, {"skills": ["writing"]}, ctx=ctx),
}


def _id_route_answer(monkeypatch, route: str, active: dict, agent_id: int) -> tuple:
    monkeypatch.setattr(agent_endpoints, "_factory", NS(active_agents=active))
    ctx = NS(workspace_id=WS_MINE)
    return _refusal(lambda: asyncio.run(_ID_ROUTES[route](agent_id, ctx)))


@pytest.mark.parametrize("route", sorted(_ID_ROUTES))
def test_an_id_route_answers_another_workspaces_agent_as_one_that_is_not_active(monkeypatch, route):
    theirs = _id_route_answer(monkeypatch, route, {2: _runtime(2, WS_OTHER, "Theirs")}, 2)
    not_active = _id_route_answer(monkeypatch, route, {}, 2)
    no_workspace = _id_route_answer(monkeypatch, route, {2: _runtime(2, None, "No workspace")}, 2)

    assert theirs == not_active == no_workspace == (404, "Agent 2 not found in runtime")
    # The caller's own active agent gets past the lookup to the route's own answer.
    mine = _id_route_answer(monkeypatch, route, {2: _runtime(2, WS_MINE, "Mine")}, 2)
    assert mine[0] == 501


# --------------------------------------------------------------------------- GET /metrics


def _metrics_client():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from core.monitoring.automatos_metrics import setup_metrics

    app = FastAPI()
    setup_metrics(app, service_name="health-routes-test")
    return TestClient(app)


def test_metrics_are_served_to_a_direct_request_and_404_through_a_proxy():
    client = _metrics_client()

    direct = client.get("/metrics")
    assert direct.status_code == 200 and "automatos_http_requests" in direct.text
    for headers in PROXY_REQUEST_HEADERS:
        proxied = client.get("/metrics", headers=headers)
        assert proxied.status_code == 404, headers
        assert "automatos_" not in proxied.text, headers


def test_a_proxy_header_in_any_case_marks_the_request_as_proxied():
    assert set(PROXY_HEADERS) == {
        "x-forwarded-for", "x-original-forwarded-for", "forwarded", "x-real-ip", "x-forwarded-host",
        "x-forwarded-proto", "x-forwarded-server", "via", "cf-connecting-ip", "true-client-ip", "fly-client-ip",
    }
    assert len(PROXY_HEADERS) == len(set(PROXY_HEADERS))
    for name in ("X-Forwarded-For", "FORWARDED", "x-real-ip"):
        assert came_through_a_proxy([("accept", "*/*"), (name, "198.51.100.7")]), name
    assert not came_through_a_proxy([("accept", "*/*"), ("x-request-id", "r-1")])


# --------------------------------------------------------------------------- GET /health/bootstrap


class OperationalError(Exception):
    """Stands in for a driver's connection error, whose text names the server."""


def test_a_failed_stage_answers_its_error_type_and_none_of_its_text(caplog):
    text = "could not connect to server db.internal.example:5432 as user automatos"

    def fail():
        raise OperationalError(text)

    report = BootstrapReport()
    with caplog.at_level(logging.ERROR, logger="core.models.bootstrap"):
        asyncio.run(run_stage(report, BootstrapStage.DATABASE_INIT, fail))

    (stage,) = report.as_dict()["stages"]
    assert (stage["stage"], stage["status"], stage["error"]) == ("database_init", "failed", "OperationalError")
    assert isinstance(stage["duration_ms"], int)
    assert report.as_dict()["failed_stages"] == ["database_init"]
    assert "db.internal" not in json.dumps(report.as_dict())
    assert any(text in record.getMessage() for record in caplog.records), "the log holds the error's text"


# --------------------------------------------------------------------------- GET /api/health/endpoints


def test_endpoint_health_is_for_a_super_admin():
    from fastapi.routing import APIRoute, iter_route_contexts

    import main

    routes = [r for r in iter_route_contexts(main.app.routes)
              if isinstance(r.original_route, APIRoute) and r.path == "/api/health/endpoints" and "GET" in r.methods]
    assert len(routes) == 1
    assert require_super_admin in _dependant_calls(routes[0].dependant)


# --------------------------------------------------------------------------- POST /api/composio/webhook


def _composio(request: Request):
    return lambda: asyncio.run(composio_api.handle_webhook(request=request, x_composio_signature=None, db=_PoisonedDb()))


def _composio_plain(body: bytes, signature):
    request = _make_request({}, body)
    return lambda: asyncio.run(composio_api.handle_webhook(request=request, x_composio_signature=signature,
                                                           db=_PoisonedDb()))


def _v3_headers(body: bytes, secret_b64: str) -> dict:
    webhook_id, timestamp = "wh_health_routes", str(int(time.time()))
    signed = f"{webhook_id}.{timestamp}.".encode() + body
    digest = hmac.new(base64.b64decode(secret_b64), signed, hashlib.sha256).digest()
    return {"webhook-id": webhook_id, "webhook-timestamp": timestamp,
            "webhook-signature": "v1," + base64.b64encode(digest).decode()}


@pytest.mark.parametrize("unset", [None, ""])
def test_composio_webhook_is_refused_with_no_secret_and_checks_signatures_with_one(monkeypatch, unset):
    from services import webhook_dedup

    monkeypatch.setattr(webhook_dedup, "_get_redis", lambda: None)  # the replay store plays no part here
    body = b"{}"
    secret_b64 = base64.b64encode(TEST_SECRET.encode()).decode()

    # Patched on the config object the check reads, as test_p2w2_webhook_signature_reject.py does.
    monkeypatch.setattr(composio_webhook_signature.config, "COMPOSIO_WEBHOOK_SECRET", unset)
    assert _refusal(_composio(_make_request(_v3_headers(body, secret_b64), body))) == (500, NOT_CONFIGURED)
    assert _refusal(_composio(_make_request({}, body))) == (500, NOT_CONFIGURED)

    monkeypatch.setattr(composio_webhook_signature.config, "COMPOSIO_WEBHOOK_SECRET", secret_b64)
    # Signed: past the signature, the empty body is a 400 further on (no trigger name).
    assert _refusal(_composio(_make_request(_v3_headers(body, secret_b64), body)))[0] == 400
    plain = hmac.new(secret_b64.encode(), body, hashlib.sha256).hexdigest()
    assert _refusal(_composio_plain(body, plain))[0] == 400
    assert _refusal(_composio_plain(body, "0" * 64)) == (401, "Invalid webhook signature")
    wrong_v3 = {**_v3_headers(body, secret_b64), "webhook-signature": "v1,bm90LXRoZS1zaWduYXR1cmU="}
    assert _refusal(_composio(_make_request(wrong_v3, body))) == (401, "Invalid webhook signature")
    assert _refusal(_composio(_make_request({}, body))) == (401, "Missing webhook signature")


# --------------------------------------------------------------------------- POST /api/code-graph/webhook/github


def _push(body: bytes, signature: str, event: str = "ping"):
    request = _make_request({}, body, path="/api/code-graph/webhook/github")
    return lambda: asyncio.run(codegraph_api.github_push_webhook(
        request=request, x_hub_signature_256=signature, x_github_event=event))


@pytest.mark.parametrize("unset", [None, ""])
def test_code_graph_webhook_is_refused_with_no_secret_and_checks_signatures_with_one(monkeypatch, unset):
    body = b'{"repository": {}}'
    signed = "sha256=" + hmac.new(TEST_SECRET.encode(), body, hashlib.sha256).hexdigest()

    # The code-graph push webhook checks with api.github_webhooks.require_github_signature.
    monkeypatch.setattr(github_webhooks.config, "GITHUB_WEBHOOK_SECRET", unset)
    assert _refusal(_push(body, signed, event="push")) == (500, NOT_CONFIGURED)
    assert _refusal(_push(body, "", event="push")) == (500, NOT_CONFIGURED)

    monkeypatch.setattr(github_webhooks.config, "GITHUB_WEBHOOK_SECRET", TEST_SECRET)
    assert _push(body, signed)() == {"success": True, "ignored_event": "ping"}
    assert _refusal(_push(body, "sha256=" + "0" * 64)) == (401, "Invalid signature")
    assert _refusal(_push(body, "")) == (401, "Missing signature")


def test_github_health_answers_liveness_and_nothing_about_the_secret(monkeypatch):
    for value in ("", TEST_SECRET):
        monkeypatch.setattr(github_webhooks.config, "GITHUB_WEBHOOK_SECRET", value)
        answer = asyncio.run(github_webhooks.github_integration_health())
        assert answer == {"status": "healthy"}
        assert "secret" not in json.dumps(answer).lower()


# --------------------------------------------------------------------------- POST /api/alerts/ingest


class _AlertDb:
    def __init__(self):
        self.commits = 0

    def execute(self, *args, **kwargs):
        raise AssertionError("an empty batch writes nothing")

    def commit(self):
        self.commits += 1


def _ingest(authorization, db=None):
    payload = automatos_alerts.AlertManagerPayload(status="firing", alerts=[])
    return lambda: automatos_alerts._ingest_alerts(payload, db or _PoisonedDb(), authorization, None, None)


@pytest.mark.parametrize("unset", [None, ""])
def test_alert_ingest_is_refused_with_no_token_and_compares_the_token_in_constant_time(monkeypatch, unset):
    token = TEST_SECRET
    monkeypatch.setattr(automatos_alerts.config, "ALERT_INGEST_TOKEN", unset)
    assert _refusal(_ingest(f"Bearer {token}")) == (500, automatos_alerts.TOKEN_NOT_CONFIGURED)
    assert _refusal(_ingest(None)) == (500, automatos_alerts.TOKEN_NOT_CONFIGURED)

    compared = []

    def spy(a, b):
        compared.append((a, b))
        return a == b

    monkeypatch.setattr(automatos_alerts.config, "ALERT_INGEST_TOKEN", token)
    monkeypatch.setattr(automatos_alerts.hmac, "compare_digest", spy)
    db = _AlertDb()
    assert _ingest(f"Bearer {token}", db)() == {"status": "ok", "processed": 0, "errors": 0}
    assert db.commits == 1 and compared, "the token is compared with hmac.compare_digest"
    assert _refusal(_ingest("Bearer not-the-token")) == (401, "Invalid token")
    assert _refusal(_ingest(token)) == (401, "Invalid token")  # the token without "Bearer "
    assert _refusal(_ingest(None)) == (401, "Missing token")


# --------------------------------------------------------------------------- the hosted edition's start-up


def test_the_hosted_edition_with_sign_in_off_refuses_to_start_and_the_others_start():
    hosted = {"AUTH_EDITION": "saas", "CLERK_JWKS_URL": CLERK_JWKS, "CLERK_SECRET_KEY": STAND_IN_CLERK_SECRET}

    with pytest.raises(RuntimeError) as refused:
        _fresh_config(**hosted, REQUIRE_AUTH="false").validate_auth_edition()
    assert "AUTH_EDITION=saas" in str(refused.value) and "REQUIRE_AUTH" in str(refused.value)

    _fresh_config(**hosted, REQUIRE_AUTH="true").validate_auth_edition()  # must not raise
    _fresh_config(**hosted).validate_auth_edition()  # unset is true: must not raise
    for value in ("false", "true"):
        _fresh_config(AUTH_EDITION="local", DEFAULT_WORKSPACE_ID=LOCAL_WS,
                      REQUIRE_AUTH=value).validate_auth_edition()  # local forces it false: starts
        _enterprise(REQUIRE_AUTH=value).validate_auth_edition()  # enterprise forces it true: starts


# --------------------------------------------------------------------------- GET /api/widget/documents/{id}


def _seed_doc(db, ws: str, filename: str, teams: list) -> int:
    from sqlalchemy import text

    doc_id = db.execute(
        text(
            "INSERT INTO documents (filename, original_filename, workspace_id, team_access, status, upload_date) "
            "VALUES (:fn, :fn, CAST(:ws AS uuid), CAST(:teams AS varchar[]), 'processed', NOW()) RETURNING id"
        ),
        {"fn": filename, "ws": ws, "teams": teams},
    ).scalar()
    db.execute(
        text("INSERT INTO document_chunks (document_id, chunk_index, content) VALUES (:doc, 0, :content)"),
        {"doc": doc_id, "content": f"{filename} content"},
    )
    db.flush()
    return doc_id


@pytest.mark.integration
def test_a_team_locked_widget_key_reads_its_team_and_shared_documents_and_404s_another_teams(
        db_session, seed_workspace):
    from api.widgets.documents import get_document

    ws = seed_workspace()
    sales = _seed_doc(db_session, ws, "sales.pdf", ["sales"])
    shared = _seed_doc(db_session, ws, "shared.pdf", [])
    support = _seed_doc(db_session, ws, "support.pdf", ["support"])
    locked = NS(workspace_id=uuid.UUID(ws), team=" Sales ")  # normalised as the search normalises it

    assert get_document(sales, auth=locked, _perm=locked, db=db_session).title == "sales.pdf"
    assert get_document(shared, auth=locked, _perm=locked, db=db_session).title == "shared.pdf"
    assert _refusal(lambda: get_document(support, auth=locked, _perm=locked, db=db_session)) == (
        404, "Document not found")
    # The same answer as a document that does not exist.
    assert _refusal(lambda: get_document(support + 100000, auth=locked, _perm=locked, db=db_session)) == (
        404, "Document not found")

    unlocked = NS(workspace_id=uuid.UUID(ws), team=None)
    assert get_document(support, auth=unlocked, _perm=unlocked, db=db_session).title == "support.pdf"
