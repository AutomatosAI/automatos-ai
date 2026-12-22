"""PRD-293 US-409 (D22): who may ask what Replace address will do and replace it, the limit, the answer.

* Both routes are for owners and admins (``workspace:manage``, the people shown the address); an editor, a
  viewer, a server key and the install's API key are refused, and nothing runs for them.
* Replace is limited per workspace; past the limit it is 429 with ``Retry-After`` and nothing is replaced.
* The answer carries each channel's outcome and the new address, as the workspace read gives it.
* A save that fails answers 500 with no key in it, and the session is rolled back.
* Who is acting is resolved before anything is saved; once the new key is saved, a failed audit write or a
  channel step that cannot run is logged without a key and the answer still goes out.
* Replace needs a fresh sign-in (the preview does not): a hosted owner without one is asked to confirm and
  nothing is replaced; on the local edition it passes.
* The drivers: only Telegram registers the address again, through the ``setWebhook`` its connect makes.

No database and no network: the role lookup answers from the context, and the service is replaced where a
route would reach the database. The real-database half is ``test_prd293_us409_webhook_address_realdb.py``.
"""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

import api.workspace_webhook_address as routes
from api.widgets.rate_limit import RateLimitStore
from channels.drivers import get_driver
from config import config
from core.auth import workspace_permission
from core.auth.step_up import STEP_UP_MARKER_ATTR, install_step_up_handler
from core.auth.workspace_permission import PERMISSION_MARKER_ATTR
from router_manifest import MANIFEST_ROUTERS, RouterSpec
from services import workspace_webhook_address as webhook_address

WS = uuid4()
BACKEND = "https://api.example.test"
PREVIEW = "/api/workspaces/current/webhook-address/replace-preview"
REPLACE = "/api/workspaces/current/webhook-address/replace"
# The one route here that needs a fresh sign-in on the hosted edition (test_prd261_c1_wire.py holds the
# whole app to the routes that carry step-up).
WEBHOOK_ADDRESS_STEP_UP_ROUTES = {("POST", REPLACE)}
MANAGE = "workspace:manage"
OUTCOME = {"id": "c1", "platform": "slack", "name": "Slack", "outcome": "must_reconnect", "note": "Copy it."}


def _person(role):
    return SimpleNamespace(auth_type="clerk", workspace_id=WS,
                           user=SimpleNamespace(clerk_user_id="clerk_person", system_role="user", role=role))


SERVER_KEY = SimpleNamespace(auth_type="sdk_key", workspace_id=WS,
                             user=SimpleNamespace(system_role="service", role=None))
INSTALL_KEY = SimpleNamespace(auth_type="api_key", workspace_id=WS,
                              user=SimpleNamespace(id="api_key", system_role="admin", role=None))


class _FakePipeline:
    def __init__(self, redis):
        self._redis, self._ops = redis, []

    def __getattr__(self, name):
        def queue(*args, **kwargs):
            self._ops.append((name, args, kwargs))
            return self
        return queue

    def execute(self):
        return [getattr(self._redis, name)(*args, **kwargs) for name, args, kwargs in self._ops]


class _FakeRedis:
    """The sorted-set commands ``RateLimitStore`` uses, on a dict."""

    def __init__(self):
        self.z = {}

    def zremrangebyscore(self, key, low, high):
        marks = self.z.get(key, {})
        for member in [m for m, score in marks.items() if float(low) <= score <= float(high)]:
            marks.pop(member)

    def zcard(self, key):
        return len(self.z.get(key, {}))

    def zrange(self, key, start, end, withscores=False):
        marks = sorted(self.z.get(key, {}).items(), key=lambda kv: kv[1])[start:end + 1]
        return marks if withscores else [m for m, _ in marks]

    def zadd(self, key, mapping):
        self.z.setdefault(key, {}).update(mapping)

    def expire(self, key, ttl):
        return True

    def pipeline(self):
        return _FakePipeline(self)


@pytest.fixture
def service(monkeypatch):
    """Roles from the context, a fake Redis window, and the service's two calls recorded. The local edition,
    where a fresh sign-in passes; the hosted tests below set their own."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(workspace_permission, "resolve_workspace_role", lambda db, ctx: ctx.user.role)
    redis = _FakeRedis()
    monkeypatch.setattr(routes, "_rate_store", RateLimitStore(redis_factory=lambda: redis))
    monkeypatch.setattr(config, "BACKEND_URL", BACKEND)
    calls = SimpleNamespace(previews=[], replaces=[], key=uuid4().hex)

    def preview(db, workspace_id):
        calls.previews.append(workspace_id)
        return {"channels": [], "elsewhere": [], "outside": webhook_address.OUTSIDE_NOTE}

    def replace(db, ctx, run):
        calls.replaces.append(ctx.workspace_id)
        return calls.key, [OUTCOME]

    monkeypatch.setattr(webhook_address, "preview", preview)
    monkeypatch.setattr(webhook_address, "replace", replace)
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


# ---------------------------------------------------------------------------
# Who may ask
# ---------------------------------------------------------------------------


def test_the_router_is_mounted_and_both_routes_carry_the_manage_gate():
    assert RouterSpec("api.workspace_webhook_address") in MANIFEST_ROUTERS
    paths = {}
    for route in routes.router.routes:
        if isinstance(route, APIRoute):
            markers = [getattr(dep.call, PERMISSION_MARKER_ATTR, None) for dep in route.dependant.dependencies]
            paths[(next(iter(route.methods)), route.path)] = MANAGE in markers
    assert paths == {("GET", PREVIEW): True, ("POST", REPLACE): True}


@pytest.mark.parametrize("role", ["owner", "admin"])
def test_an_owner_or_admin_previews_and_replaces(service, role):
    client = _client(_person(role))

    preview = client.get(PREVIEW)
    replaced = client.post(REPLACE)

    assert preview.status_code == 200 and preview.json()["outside"] == webhook_address.OUTSIDE_NOTE
    assert replaced.status_code == 200, replaced.text
    assert replaced.json() == {
        "channels": [OUTCOME],
        "webhook_url": f"{BACKEND}/api/webhooks/ws/{service.key}", "webhook_key": service.key,
    }
    assert service.previews == [WS] and service.replaces == [WS]


@pytest.mark.parametrize("ctx", [_person("editor"), _person("viewer"), _person(None), SERVER_KEY, INSTALL_KEY],
                         ids=["editor", "viewer", "no-member", "server-key", "install-api-key"])
def test_anyone_else_is_refused_and_nothing_runs(service, ctx):
    client = _client(ctx)

    assert client.get(PREVIEW).status_code == 403
    refused = client.post(REPLACE)

    assert refused.status_code == 403
    assert service.key not in refused.text
    assert service.previews == [] and service.replaces == []


# ---------------------------------------------------------------------------
# A fresh sign-in
# ---------------------------------------------------------------------------


def _hosted_owner(fva):
    claims = {"sub": "clerk_person", "iat": int(time.time()), "fva": fva}
    return SimpleNamespace(auth_type="clerk", workspace_id=WS, user=SimpleNamespace(
        clerk_user_id="clerk_person", system_role="user", role="owner", raw_claims=claims))


def test_replace_needs_a_fresh_sign_in_and_the_preview_does_not():
    ages = {}
    for route in routes.router.routes:
        if isinstance(route, APIRoute):
            ages[(next(iter(route.methods)), route.path)] = [
                getattr(dep.call, STEP_UP_MARKER_ATTR) for dep in route.dependant.dependencies
                if hasattr(dep.call, STEP_UP_MARKER_ATTR)]
    assert ages == {("GET", PREVIEW): [], ("POST", REPLACE): [config.STEP_UP_MAX_AGE_MINUTES]}


def test_a_hosted_owner_without_a_fresh_sign_in_is_asked_to_confirm_and_nothing_is_replaced(service, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")

    answer = _client(_hosted_owner([-1, -1])).post(REPLACE)

    assert answer.status_code == 403 and answer.json()["code"] == "step_up_required"
    assert service.key not in answer.text and service.replaces == []


def test_a_hosted_owner_who_just_signed_in_replaces(service, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")

    answer = _client(_hosted_owner([0, -1])).post(REPLACE)

    assert answer.status_code == 200, answer.text
    assert service.replaces == [WS]


def test_on_the_local_edition_replace_asks_for_no_sign_in(service):
    assert _client(_person("owner")).post(REPLACE).status_code == 200


# ---------------------------------------------------------------------------
# The limit
# ---------------------------------------------------------------------------


def test_replace_is_limited_per_workspace(service):
    client = _client(_person("owner"))

    answers = [client.post(REPLACE) for _ in range(routes.REPLACE_LIMIT + 1)]

    assert [a.status_code for a in answers] == [200] * routes.REPLACE_LIMIT + [429]
    assert int(answers[-1].headers["Retry-After"]) > 0
    assert answers[-1].json()["detail"] == routes.LIMITED_MESSAGE
    assert len(service.replaces) == routes.REPLACE_LIMIT, "the refused call replaced nothing"


def test_the_preview_is_not_limited(service):
    client = _client(_person("owner"))

    assert all(client.get(PREVIEW).status_code == 200 for _ in range(routes.REPLACE_LIMIT + 1))


# ---------------------------------------------------------------------------
# A save that fails
# ---------------------------------------------------------------------------


class _FailingSession:
    def __init__(self, key):
        self.workspace = SimpleNamespace(webhook_key=key, settings={})
        self.rolled_back = False

    def get(self, _model, _id):
        return self.workspace

    def execute(self, *_args, **_kwargs):
        return None

    def commit(self):
        raise OperationalError("UPDATE workspaces", {"webhook_key": self.workspace.webhook_key}, Exception("down"))

    def rollback(self):
        self.rolled_back = True


def test_a_failed_save_raises_with_no_key_and_rolls_back(monkeypatch):
    lines = []
    monkeypatch.setattr(webhook_address, "logger", SimpleNamespace(
        error=lambda msg, *args: lines.append(msg % args)))
    old_key = uuid4().hex
    db = _FailingSession(old_key)

    with pytest.raises(webhook_address.AddressNotSaved) as raised:
        webhook_address.save_new_key(db, WS)

    new_key = db.workspace.webhook_key
    assert db.rolled_back and lines
    for text_ in [str(raised.value), *lines]:
        assert old_key not in text_ and new_key not in text_


def test_the_route_answers_500_when_the_save_fails(service, monkeypatch):
    def fails(db, ctx, run):
        raise webhook_address.AddressNotSaved("the new webhook address could not be saved")

    monkeypatch.setattr(webhook_address, "replace", fails)

    answer = _client(_person("owner")).post(REPLACE)

    assert answer.status_code == 500 and answer.json()["detail"] == routes.NOT_SAVED_MESSAGE


# ---------------------------------------------------------------------------
# Once the new key is saved, the answer goes out
# ---------------------------------------------------------------------------


class _Session:
    """A session that saves: the workspace by ``get``, every statement accepted, commits and rollbacks counted."""

    def __init__(self):
        self.workspace = SimpleNamespace(webhook_key=uuid4().hex, settings={})
        self.commits = self.rollbacks = 0

    def get(self, _model, _id):
        return self.workspace

    def execute(self, *_args, **_kwargs):
        return None

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


SLACK_CHANNEL = webhook_address.ReceivingChannel("c1", "slack", "Slack", {}, get_driver("slack")())
OWNER_CTX = SimpleNamespace(workspace_id=WS, user=SimpleNamespace(id=7))


def _lines(monkeypatch):
    lines = []
    monkeypatch.setattr(webhook_address, "logger", SimpleNamespace(
        error=lambda msg, *args: lines.append(msg % args), info=lambda msg, *args: lines.append(msg % args),
        warning=lambda msg, *args: lines.append(msg % args)))
    return lines


def test_who_is_acting_is_resolved_before_anything_is_saved(monkeypatch):
    order = []
    db = _Session()
    monkeypatch.setattr(webhook_address, "receiving_channels", lambda db, workspace_id: ())
    monkeypatch.setattr(webhook_address, "resolve_user_pk", lambda db, ctx: order.append("who") or 7)
    real_save = webhook_address.save_new_key
    monkeypatch.setattr(webhook_address, "save_new_key", lambda db, ws: order.append("save") or real_save(db, ws))
    monkeypatch.setattr(webhook_address, "record", lambda db, ws, user_pk, outcomes: order.append(("record", user_pk)))

    webhook_address.replace(db, OWNER_CTX, lambda fn, *args: asyncio.run(fn(*args)))

    assert order == ["who", "save", ("record", 7)]


def test_a_failed_audit_write_is_logged_without_a_key_and_the_answer_still_goes_out(monkeypatch):
    lines = _lines(monkeypatch)
    db = _Session()
    old_key = db.workspace.webhook_key
    monkeypatch.setattr(webhook_address, "receiving_channels", lambda db, workspace_id: (SLACK_CHANNEL,))

    class _FailingAudit:
        def __init__(self, _db):
            pass

        def log(self, **kwargs):
            raise OperationalError("INSERT INTO audit_logs", {"key": db.workspace.webhook_key}, Exception("down"))

    monkeypatch.setattr(webhook_address, "AuditService", _FailingAudit)

    new_key, outcomes = webhook_address.replace(db, OWNER_CTX, lambda fn, *args: asyncio.run(fn(*args)))

    assert new_key == db.workspace.webhook_key and [item["outcome"] for item in outcomes] == ["must_reconnect"]
    assert db.rollbacks == 1 and lines
    for line in lines:
        assert old_key not in line and new_key not in line and "/api/webhooks/ws/" not in line


def test_a_channel_step_that_cannot_run_reports_each_channel_failed_and_the_answer_still_goes_out(monkeypatch):
    lines = _lines(monkeypatch)
    db = _Session()
    monkeypatch.setattr(webhook_address, "receiving_channels", lambda db, workspace_id: (SLACK_CHANNEL,))
    monkeypatch.setattr(webhook_address, "AuditService", lambda _db: SimpleNamespace(log=lambda **kwargs: None))

    def run(_fn, _channels, readdress):
        raise RuntimeError(f"no event loop for {readdress.address}")

    new_key, outcomes = webhook_address.replace(db, OWNER_CTX, run)

    assert new_key == db.workspace.webhook_key
    assert [(item["id"], item["outcome"]) for item in outcomes] == [("c1", "failed")]
    assert all(new_key not in line for line in lines)


# ---------------------------------------------------------------------------
# The drivers
# ---------------------------------------------------------------------------


def test_only_telegram_registers_the_address_again():
    from channels.drivers import get_driver, list_platforms

    again = {platform: get_driver(platform).can_reregister_webhook() for platform in list_platforms()}
    receives = {platform: get_driver(platform).receives_at_workspace_address for platform in list_platforms()}

    assert again == {"discord": False, "slack": False, "telegram": True, "webhook": False, "whatsapp": False}
    assert receives == {"discord": False, "slack": True, "telegram": True, "webhook": False, "whatsapp": True}


def test_a_driver_that_cannot_says_so_and_names_a_step():
    from channels.drivers.slack import SlackDriver

    with pytest.raises(NotImplementedError):
        asyncio.run(SlackDriver().reregister_webhook(workspace_id="ws", config={}, webhook_url=BACKEND))
    assert SlackDriver.address_change_step.endswith(".")


def test_telegram_registers_again_through_set_webhook(monkeypatch):
    import httpx
    from channels.drivers.telegram import TelegramDriver

    posted = []

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return False

        async def post(self, url, **kwargs):
            posted.append((url, kwargs))
            return SimpleNamespace(status_code=200, headers={"content-type": "application/json"},
                                   json=lambda: {"ok": True})

    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **kw: _Client())
    address = f"{BACKEND}/api/webhooks/ws/new"

    result = asyncio.run(TelegramDriver().reregister_webhook(
        workspace_id="ws", config={"bot_token": "1:placeholder"}, webhook_url=address))

    assert result.ok is True
    ((url, kwargs),) = posted
    assert url.endswith("/setWebhook") and kwargs["json"]["url"] == address
