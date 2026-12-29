"""PRD-324 Wave 2 (US-201, US-202, US-203): managed SaaS webhooks, secret rotation, delivery receipts & replay.

Tests real PostgreSQL 16 across all 5 signature profiles (positive, tampered body, wrong secret, non-ASCII header,
expired timestamp, duplicate Stripe ``t=``, concurrent burst dedup, 550 KB Shopify payload, >1 MB 413, uniform 401,
Enterprise 403, post-auth workspace 429, grace-window secret rotation + expiry, TOCTOU digest recheck,
zero-body 401 receipt hygiene, redacted preview vs replay blob, override_fields replay, dry-run test ping,
cross-workspace isolation, sibling drift fixes, and read-only Auto delivery diagnostics).
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Dict

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

from api import composio_webhook_signature, webhook_signatures, workflow_calls, workflow_definitions
from config import config
from core import editions
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.workflow_definitions import WorkflowRun, WorkflowWebhookDelivery
from modules.tools.discovery.handlers_workflows import WORKFLOW_HANDLERS
from services.workflow_engine import by_itself, calls_in, store, webhook_deliveries

pytest_plugins = ("tests.helpers_prd320",)

SHOPIFY_SECRET = "shpss_test_secret_value_12345"
GITHUB_SECRET = "gh_webhook_secret_value_12345"
STRIPE_SECRET = "whsec_stripe_secret_value_12345"
BEARER_SECRET = "bearer_token_secret_value_1234567890"


def _webhook_yaml(profile: str = "standard_webhooks", *, with_json: bool = False, redact: str = "") -> str:
    redact_line = f", redact_fields: [{redact}]" if redact else ""
    if with_json:
        return (
            "name: order-hook\n"
            "title: Order Hook\n"
            "about: Order ${order_id}\n"
            f"starts: {{by: webhook, profile: {profile}{redact_line}, with: {{order_id: \"${{body.id}}\", order: \"${{body}}\"}}}}\n"
            "facts: {order_id: text, order: json}\n"
            "steps:\n"
            "  - {id: shape, title: Shape, transform: {sets: {tag: \"upper(order.currency)\"}}, gives: {tag: text}}\n"
            "  - {id: rest, title: Rest, after: [shape], wait: {for: 1h}}\n"
        )
    return (
        "name: order-hook\n"
        "title: Order Hook\n"
        "about: Order ${repo} #${pull}\n"
        f"starts: {{by: webhook, profile: {profile}{redact_line}, with: {{repo: \"${{body.repository.name}}\", pull: \"${{body.number}}\"}}}}\n"
        "facts: {repo: text, pull: number}\n"
        "steps:\n"
        "  - {id: rest, title: Rest, wait: {for: 1h}}\n"
    )


def _shopify_headers(secret: str, raw: bytes, delivery_id: str = "shp_1") -> Dict[str, str]:
    sig = base64.b64encode(hmac.new(secret.encode("utf-8"), raw, hashlib.sha256).digest()).decode("ascii")
    return {"X-Shopify-Hmac-Sha256": sig, "X-Shopify-Webhook-Id": delivery_id, "Content-Type": "application/json"}


def _github_headers(secret: str, raw: bytes, delivery_id: str = "gh_1") -> Dict[str, str]:
    sig = "sha256=" + hmac.new(secret.encode("utf-8"), raw, hashlib.sha256).hexdigest()
    return {"X-Hub-Signature-256": sig, "X-GitHub-Delivery": delivery_id, "Content-Type": "application/json"}


def _stripe_headers(secret: str, raw: bytes, *, ts: int | None = None, duplicate_t: bool = False) -> Dict[str, str]:
    stamp = str(int(time.time()) if ts is None else ts)
    sig = hmac.new(secret.encode("utf-8"), f"{stamp}.".encode("utf-8") + raw, hashlib.sha256).hexdigest()
    header = f"t={stamp},t={stamp},v1={sig}" if duplicate_t else f"t={stamp},v1={sig}"
    return {"Stripe-Signature": header, "Content-Type": "application/json"}


def _bearer_headers(secret: str, delivery_id: str = "am_1") -> Dict[str, str]:
    return {"Authorization": f"Bearer {secret}", "Idempotency-Key": delivery_id, "Content-Type": "application/json"}


def _turn_on(world, profile: str, secret: str | None, *, with_json: bool = False, redact: str = ""):
    def_id = world.save(_webhook_yaml(profile, with_json=with_json, redact=redact))
    with world.sessions() as db:
        row, shown = by_itself.turn_on(
            db, world.id, def_id, by=world.people["admin"], secret=secret, signature_profile=profile,
        )
        db.commit()
        return def_id, row.id, shown


def _make_client(world, role: str = "admin"):
    app = FastAPI()
    app.include_router(workflow_calls.router)
    app.include_router(workflow_definitions.router)

    def _db():
        with world.sessions() as db:
            yield db

    def _ctx():
        return RequestContext(
            workspace_id=world.id,
            auth_type="session",
            user=UserContext(
                id=world.email(role),
                email=world.email(role),
                system_role="user",
                raw_claims={"source": "auth_session", "user_id": world.people[role]},
            ),
        )

    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_request_context_hybrid] = _ctx
    app.dependency_overrides[workflow_definitions.STEP_UP] = lambda: None
    return TestClient(app)


# --- 5 signature profiles & security invariants -------------------------------------------------------------------------

@pytest.mark.parametrize("profile, secret, header_fn", [
    ("shopify_hmac", SHOPIFY_SECRET, _shopify_headers),
    ("github_hmac", GITHUB_SECRET, _github_headers),
    ("stripe_v1", STRIPE_SECRET, _stripe_headers),
    ("bearer_secret", BEARER_SECRET, lambda s, _r: _bearer_headers(s)),
])
def test_vendor_profiles_accept_valid_and_reject_bad_signatures(world, profile, secret, header_fn):
    _def_id, start_id, shown = _turn_on(world, profile, secret)
    assert shown is None  # user-supplied secret is NEVER echoed back
    body_obj = {"id": "evt_123", "repository": {"name": "acme/shop"}, "number": 42}
    raw = json.dumps(body_obj).encode("utf-8")
    good_headers = header_fn(secret, raw)
    with world.sessions() as db:
        run, is_new = calls_in.receive(db, start_id, calls_in.Call("", "", "", raw, headers=good_headers))
        db.commit()
        assert is_new and run.facts == {"repo": "acme/shop", "pull": 42}
        # Replaying same authenticated delivery returns existing run (200)
        run2, is_new2 = calls_in.receive(db, start_id, calls_in.Call("", "", "", raw, headers=good_headers))
        db.commit()
        assert not is_new2 and run2.id == run.id
        # Tampered body -> uniform 401 for HMAC profiles (bearer_secret authenticates via header token)
        if profile != "bearer_secret":
            with pytest.raises(calls_in.NotSigned):
                calls_in.receive(db, start_id, calls_in.Call("", "", "", b'{"number": 99}', headers=good_headers))
        # Wrong secret -> uniform 401
        with pytest.raises(calls_in.NotSigned):
            calls_in.receive(db, start_id, calls_in.Call("", "", "", raw, headers=header_fn("wrong_secret_value_1234567890", raw)))
        # Non-ASCII header -> uniform 401 (never crashes hmac.compare_digest)
        bad_headers = {k: "héllo" for k in good_headers}
        with pytest.raises(calls_in.NotSigned):
            calls_in.receive(db, start_id, calls_in.Call("", "", "", raw, headers=bad_headers))


def test_stripe_rejects_duplicate_t_and_expired_timestamp(world):
    _def_id, start_id, _ = _turn_on(world, "stripe_v1", STRIPE_SECRET)
    raw = json.dumps({"id": "evt_dup_t", "repository": {"name": "acme/shop"}, "number": 1}).encode("utf-8")
    with world.sessions() as db:
        with pytest.raises(calls_in.NotSigned):
            calls_in.receive(db, start_id, calls_in.Call("", "", "", raw, headers=_stripe_headers(STRIPE_SECRET, raw, duplicate_t=True)))
        with pytest.raises(calls_in.NotSigned):
            calls_in.receive(db, start_id, calls_in.Call("", "", "", raw, headers=_stripe_headers(STRIPE_SECRET, raw, ts=int(time.time()) - 301)))


def test_shopify_dedup_binds_to_body_digest_not_unsigned_header(world):
    def_id, start_id, _ = _turn_on(world, "shopify_hmac", SHOPIFY_SECRET)
    raw = json.dumps({"repository": {"name": "acme/shop"}, "number": 7}).encode("utf-8")
    with world.sessions() as db:
        run1, is_new1 = calls_in.receive(db, start_id, calls_in.Call("", "", "", raw, headers=_shopify_headers(SHOPIFY_SECRET, raw, "hdr_A")))
        db.commit()
        # Attacker replays exact body with spoofed delivery header -> deduplicated to run1!
        run2, is_new2 = calls_in.receive(db, start_id, calls_in.Call("", "", "", raw, headers=_shopify_headers(SHOPIFY_SECRET, raw, "hdr_SPOOF")))
        db.commit()
        assert is_new1 and not is_new2 and run1.id == run2.id
        assert db.query(WorkflowRun).filter_by(definition_id=def_id).count() == 1


def test_shopify_concurrent_burst_starts_single_run(world):
    def_id, start_id, _ = _turn_on(world, "shopify_hmac", SHOPIFY_SECRET)
    raw = json.dumps({"repository": {"name": "acme/shop"}, "number": 55}).encode("utf-8")
    barrier = threading.Barrier(10)

    def send(idx: int):
        headers = _shopify_headers(SHOPIFY_SECRET, raw, f"burst_{idx}")
        with world.sessions() as db:
            barrier.wait(timeout=10)
            run, is_new = calls_in.receive(db, start_id, calls_in.Call("", "", "", raw, headers=headers))
            db.commit()
            return run.id, is_new

    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(send, range(10)))
    assert len({r[0] for r in results}) == 1
    assert sum(1 for _, is_new in results if is_new) == 1
    with world.sessions() as db:
        assert db.query(WorkflowRun).filter_by(definition_id=def_id).count() == 1


def test_payload_cap_550kb_accepted_and_over_1mb_rejected(world):
    _def_id, start_id, _ = _turn_on(world, "shopify_hmac", SHOPIFY_SECRET)
    client = _make_client(world)
    big_pad = "x" * 550_000
    raw_550 = json.dumps({"repository": {"name": "acme/shop"}, "number": 10, "pad": big_pad}).encode("utf-8")
    resp = client.post(f"/api/workflow-calls/{start_id}", content=raw_550, headers=_shopify_headers(SHOPIFY_SECRET, raw_550, "big_1"))
    assert resp.status_code == 202
    assert workflow_calls.MAX_BYTES == 1_000_000
    raw_over = b"{" + b" " * workflow_calls.MAX_BYTES + b"}"
    resp_over = client.post(f"/api/workflow-calls/{start_id}", content=raw_over, headers=_shopify_headers(SHOPIFY_SECRET, raw_over, "too_big"))
    assert resp_over.status_code == 413


def test_enterprise_returns_403_and_post_auth_rate_limit_returns_429(world, monkeypatch):
    _def_id, start_id, _ = _turn_on(world, "shopify_hmac", SHOPIFY_SECRET)
    raw = json.dumps({"repository": {"name": "acme/shop"}, "number": 1}).encode("utf-8")
    headers = _shopify_headers(SHOPIFY_SECRET, raw, "ent_1")
    with world.sessions() as db:
        with pytest.raises(calls_in.TooManyCalls) as exc:
            calls_in.receive(db, start_id, calls_in.Call("", "", "", raw, headers=headers), rate_checker=lambda _ws: (False, 42))
        assert exc.value.retry_after == 42
    monkeypatch.setattr(editions, "current", lambda: editions.CAPABILITIES["enterprise"])
    client = _make_client(world)
    resp = client.post(f"/api/workflow-calls/{start_id}", content=raw, headers=headers)
    assert resp.status_code == 403


def test_rejected_auth_stores_zero_body_and_redacts_json_facts(world):
    def_id, start_id, _ = _turn_on(world, "shopify_hmac", SHOPIFY_SECRET, with_json=True, redact="customer.email")
    secret_payload = json.dumps({
        "id": "ord_1", "currency": "usd",
        "customer": {"email": "alice@example.com", "name": "Alice"},
        "api_token": "sk-" + "proj-" + "1234567890" + "abcdefghijklmnop",
    }).encode("utf-8")
    with world.sessions() as db:
        with pytest.raises(calls_in.NotSigned):
            calls_in.receive(db, start_id, calls_in.Call("", "", "", secret_payload, headers=_shopify_headers("wrong_secret_value_1234", secret_payload, "bad_1")))
        bad_row = db.query(WorkflowWebhookDelivery).filter_by(definition_id=def_id, outcome="rejected_auth").one()
        assert bad_row.payload_preview is None and bad_row.replay_payload_encrypted is None
        assert bad_row.payload_sha256 is None and bad_row.delivery_key is None
        run, _ = calls_in.receive(db, start_id, calls_in.Call("", "", "", secret_payload, headers=_shopify_headers(SHOPIFY_SECRET, secret_payload, "ok_1")))
        db.commit()
        assert run.facts["order"]["customer"]["email"] == "[REDACTED]"
        assert run.facts["order"]["api_token"] == "[REDACTED]"
        assert run.facts["order"]["customer"]["name"] == "Alice"


def test_grace_window_rotation_expiry_and_immediate_revocation(world):
    def_id, start_id, _ = _turn_on(world, "shopify_hmac", SHOPIFY_SECRET)
    new_secret = "shpss_rotated_secret_value_99999"
    raw1 = json.dumps({"repository": {"name": "acme/shop"}, "number": 1}).encode("utf-8")
    raw2 = json.dumps({"repository": {"name": "acme/shop"}, "number": 2}).encode("utf-8")
    with world.sessions() as db:
        row, shown = by_itself.rotate_webhook_secret(db, world.id, def_id, by=world.people["admin"], secret=new_secret, grace_minutes=30)
        db.commit()
        assert shown is None and row.previous_secret_encrypted is not None and row.previous_secret_expires_at is not None
        # Old secret still works inside grace window
        _, is_new = calls_in.receive(db, start_id, calls_in.Call("", "", "", raw1, headers=_shopify_headers(SHOPIFY_SECRET, raw1, "g_1")))
        db.commit()
        assert is_new
        # Expired grace window rejects old secret
        row.previous_secret_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        db.commit()
        with pytest.raises(calls_in.NotSigned):
            calls_in.receive(db, start_id, calls_in.Call("", "", "", raw2, headers=_shopify_headers(SHOPIFY_SECRET, raw2, "g_2")))
        # Rotate with grace_minutes=0 immediately clears previous secret
        row2, _ = by_itself.rotate_webhook_secret(db, world.id, def_id, by=world.people["admin"], secret="shpss_third_secret_value_88888", grace_minutes=0)
        db.commit()
        assert row2.previous_secret_encrypted is None and row2.previous_secret_expires_at is None


def test_delivery_replay_override_and_cross_workspace_denial(world):
    def_id, start_id, _ = _turn_on(world, "shopify_hmac", SHOPIFY_SECRET)
    # Missing required "repo" field -> 422 rejected_payload with encrypted replay blob
    bad_raw = json.dumps({"number": 77}).encode("utf-8")
    with world.sessions() as db:
        with pytest.raises(calls_in.NotAccepted):
            calls_in.receive(db, start_id, calls_in.Call("", "", "", bad_raw, headers=_shopify_headers(SHOPIFY_SECRET, bad_raw, "rep_1")))
        delivery = db.query(WorkflowWebhookDelivery).filter_by(definition_id=def_id, outcome="rejected_payload").one()
        assert delivery.replay_payload_encrypted is not None
        # Cross-workspace replay denied
        with pytest.raises(webhook_deliveries.NoDelivery):
            webhook_deliveries.replay_delivery(db, uuid.uuid4(), def_id, delivery.id, actor_id=world.people["admin"])
        # Replay with override_fields succeeds under turned_on_by
        run, replayed = webhook_deliveries.replay_delivery(
            db, world.id, def_id, delivery.id, actor_id=world.people["admin2"],
            override_fields={"repository": {"name": "acme/replayed"}},
        )
        db.commit()
        assert run.facts == {"repo": "acme/replayed", "pull": 77}
        assert run.started_by == world.people["admin"]
        assert replayed.replayed_at is not None and replayed.run_id == run.id


def test_webhook_test_dry_run_and_auto_list_deliveries(world):
    def_id, start_id, _ = _turn_on(world, "shopify_hmac", SHOPIFY_SECRET, with_json=True, redact="customer.email")
    payload = {"id": "ord_dry", "currency": "eur", "customer": {"email": "bob@example.com"}}
    with world.sessions() as db:
        sim = webhook_deliveries.test_webhook(db, world.id, def_id, payload=payload)
        assert sim["ok"] is True
        assert sim["transformed"]["shape"]["tag"] == "EUR"
        assert sim["mapped_facts"]["order"]["customer"]["email"] == "[REDACTED]"
        assert db.query(WorkflowRun).filter_by(definition_id=def_id).count() == 0
        # Auto read-only tool requires workspace:manage driving admin
        out_admin = asyncio.run(WORKFLOW_HANDLERS["platform_list_workflow_deliveries"](
            db, world.id, {"workflow_id": str(def_id), "_driving_user_id": world.people["admin"]},
        ))
        assert out_admin["success"] is True and out_admin["deliveries"] == []
        assert "secret" not in json.dumps(out_admin)
        for bad_params in (
            {"workflow_id": str(def_id), "_driving_user_id": world.people["editor"]},
            {"workflow_id": str(def_id)},
        ):
            refused = asyncio.run(WORKFLOW_HANDLERS["platform_list_workflow_deliveries"](db, world.id, bad_params))
            assert refused["success"] is False and "admin" in refused["error"].lower()


def test_turn_on_secret_validation_and_by_itself_view(world):
    def_id = world.save(_webhook_yaml("shopify_hmac"))
    with world.sessions() as db:
        with pytest.raises(by_itself.CannotTurnItOn, match="at least 16"):
            by_itself.turn_on(db, world.id, def_id, by=world.people["admin"], secret="short")
        with pytest.raises(by_itself.CannotTurnItOn, match="Supply a signing secret"):
            by_itself.turn_on(db, world.id, def_id, by=world.people["admin"])
        by_itself.turn_on(db, world.id, def_id, by=world.people["admin"], secret=SHOPIFY_SECRET)
        db.commit()
        view = by_itself.view(db, store.definition(db, world.id, def_id), world.people["admin"])
        assert view["signature_profile"] == "shopify_hmac"
        assert view["secret_configured"] is True
        assert view["grace_expires_at"] is None
        assert view["replay_retention_days"] == config.WORKFLOW_WEBHOOK_REPLAY_DAYS


def test_sibling_drift_fixes_composio_v3_and_webhook_signatures(monkeypatch):
    # Composio V3 timestamp drift check
    secret_raw = base64.b64encode(b"0123456789abcdef0123456789abcdef").decode("ascii")
    monkeypatch.setattr(config, "COMPOSIO_WEBHOOK_SECRET", secret_raw)
    body = b'{"event":"test"}'
    old_ts = str(int(time.time()) - 301)
    key = base64.b64decode(secret_raw)
    sig = base64.b64encode(hmac.new(key, f"id1.{old_ts}.".encode() + body, hashlib.sha256).digest()).decode()
    req = Request({"type": "http", "headers": [
        (b"webhook-id", b"id1"), (b"webhook-timestamp", old_ts.encode()), (b"webhook-signature", f"v1,{sig}".encode()),
    ]})
    with pytest.raises(HTTPException) as exc:
        composio_webhook_signature.require_composio_signature(req, body, None)
    assert exc.value.status_code == 401

    # webhook_signatures UTF-8 bytes compare_digest with non-ASCII header
    async def _run():
        bad_req = Request({"type": "http", "headers": [(b"x-hub-signature-256", "sha256=ééé".encode("latin-1"))]})
        bad_req._body = b"{}"
        with pytest.raises(HTTPException) as exc2:
            await webhook_signatures._verify_webhook_signature(bad_req, "my_secret")
        assert exc2.value.status_code == 401

    asyncio.run(_run())


def test_bearer_secret_min_length_and_auto_generation(world):
    def_id = world.save(_webhook_yaml("bearer_secret"))
    with world.sessions() as db:
        with pytest.raises(by_itself.CannotTurnItOn, match="at least 24"):
            by_itself.turn_on(db, world.id, def_id, by=world.people["admin"], secret="too_short_bearer")
        row, shown = by_itself.turn_on(db, world.id, def_id, by=world.people["admin"])
        db.commit()
        assert shown is not None and len(shown) >= 32
        assert row.signature_profile == "bearer_secret"


def test_webhook_admin_routes_contracts_and_rbac(world, monkeypatch):
    def_id = world.save(_webhook_yaml("shopify_hmac", with_json=True, redact="customer.email"))
    admin = _make_client(world, role="admin")
    editor = _make_client(world, role="editor")
    monkeypatch.setattr(workflow_definitions, "check_step_up", lambda *a, **k: None)

    # turn-on with supplied secret returns secret: null, secret_configured: true
    r_on = admin.post(f"/api/workflow-definitions/{def_id}/turn-on", json={"secret": SHOPIFY_SECRET, "signature_profile": "shopify_hmac"})
    assert r_on.status_code == 201, r_on.text
    assert r_on.json()["secret"] is None and r_on.json()["secret_configured"] is True
    assert r_on.json()["signature_profile"] == "shopify_hmac"

    # Non-admin denied on all webhook management routes
    assert editor.post(f"/api/workflow-definitions/{def_id}/webhook/set-secret", json={"secret": SHOPIFY_SECRET}).status_code == 403
    assert editor.post(f"/api/workflow-definitions/{def_id}/webhook/rotate-secret", json={"grace_minutes": 10}).status_code == 403
    assert editor.get(f"/api/workflow-definitions/{def_id}/webhook/deliveries").status_code == 403
    assert editor.post(f"/api/workflow-definitions/{def_id}/webhook/test", json={"payload": {}}).status_code == 403

    # set-secret & rotate-secret exact response shapes
    r_set = admin.post(f"/api/workflow-definitions/{def_id}/webhook/set-secret", json={"secret": "shpss_" + "new_supplied_" + "secret_12345"})
    assert r_set.status_code == 200
    assert r_set.json() == {"ok": True, "signature_profile": "shopify_hmac", "secret_configured": True, "secret": None, "grace_expires_at": None}

    r_rot = admin.post(f"/api/workflow-definitions/{def_id}/webhook/rotate-secret", json={"secret": "shpss_" + "rot_supplied_" + "secret_67890", "grace_minutes": 15})
    assert r_rot.status_code == 200
    rot_data = r_rot.json()
    assert rot_data["ok"] is True and rot_data["secret"] is None and rot_data["secret_configured"] is True
    assert rot_data["grace_expires_at"] is not None

    # webhook/test dry-run exact shape
    r_test = admin.post(f"/api/workflow-definitions/{def_id}/webhook/test", json={"payload": {"id": "o1", "currency": "gbp"}})
    assert r_test.status_code == 200
    test_data = r_test.json()
    assert test_data["ok"] is True and test_data["transformed"]["shape"]["tag"] == "GBP"
    assert set(test_data) == {"ok", "mapped_facts", "ran", "skipped", "transformed", "error"}

    # deliveries list shape
    r_del = admin.get(f"/api/workflow-definitions/{def_id}/webhook/deliveries")
    assert r_del.status_code == 200 and r_del.json() == {"deliveries": []}


def test_double_replay_same_timestamp_and_toctou_profile_recheck(world):
    def_id, start_id, _ = _turn_on(world, "shopify_hmac", SHOPIFY_SECRET)
    bad_raw = json.dumps({"number": 88}).encode("utf-8")
    fixed_now = datetime.now(timezone.utc)
    with world.sessions() as db:
        with pytest.raises(calls_in.NotAccepted):
            calls_in.receive(db, start_id, calls_in.Call("", "", "", bad_raw, headers=_shopify_headers(SHOPIFY_SECRET, bad_raw, "dbl_1")), now=fixed_now)
        delivery = db.query(WorkflowWebhookDelivery).filter_by(definition_id=def_id, outcome="rejected_payload").one()
        run1, _ = webhook_deliveries.replay_delivery(
            db, world.id, def_id, delivery.id, actor_id=world.people["admin"],
            override_fields={"repository": {"name": "acme/one"}}, now=fixed_now,
        )
        run2, _ = webhook_deliveries.replay_delivery(
            db, world.id, def_id, delivery.id, actor_id=world.people["admin"],
            override_fields={"repository": {"name": "acme/two"}}, now=fixed_now,
        )
        db.commit()
        assert run1.id != run2.id and run1.start_key != run2.start_key
        row = by_itself.on(db, def_id)
        digest = webhook_profiles_digest(SHOPIFY_SECRET)
        assert calls_in._digest_still_valid(row, "shopify_hmac", digest, fixed_now) is True
        assert calls_in._digest_still_valid(row, "github_hmac", digest, fixed_now) is False


def webhook_profiles_digest(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def test_subtree_redaction_nul_sanitization_and_purge(world):
    from services.workflow_engine.clock import WorkflowClock

    subtree_yaml = (
        "name: customer-hook\n"
        "title: Customer Hook\n"
        "about: Customer ${cid}\n"
        "starts: {by: webhook, profile: shopify_hmac, redact_fields: [customer.email], "
        "with: {cid: \"${body.id}\", customer: \"${body.customer}\"}}\n"
        "facts: {cid: text, customer: json}\n"
        "steps:\n"
        "  - {id: rest, title: Rest, wait: {for: 1h}}\n"
    )
    def_id = world.save(subtree_yaml)
    with world.sessions() as db:
        row, _ = by_itself.turn_on(db, world.id, def_id, by=world.people["admin"], secret=SHOPIFY_SECRET, signature_profile="shopify_hmac")
        db.commit()
        raw = json.dumps({"id": "c_1", "customer": {"email": "nul@example.com", "note": "hi\x00there"}}).encode("utf-8")
        run, _ = calls_in.receive(db, row.id, calls_in.Call("", "", "", raw, headers=_shopify_headers(SHOPIFY_SECRET, raw, "sub_1")))
        db.commit()
        assert run.facts["customer"]["email"] == "[REDACTED]" and "\x00" not in run.facts["customer"]["note"]
        receipt = db.query(WorkflowWebhookDelivery).filter_by(definition_id=def_id, delivery_key="sub_1").one()
        assert receipt.payload_preview["customer"]["email"] == "[REDACTED]"
        assert "\x00" not in receipt.payload_preview["customer"]["note"]
        sim = webhook_deliveries.test_webhook(db, world.id, def_id, payload={"id": "c_2", "customer": {"email": "dry@example.com", "name": "Dry"}})
        assert sim["ok"] is True and sim["mapped_facts"]["customer"]["email"] == "[REDACTED]"
        receipt_id = receipt.id
        receipt.expires_at = datetime.now(timezone.utc) - timedelta(seconds=10)
        db.commit()
        assert WorkflowClock._purge_deliveries(db) >= 1
        assert db.query(WorkflowWebhookDelivery).filter_by(id=receipt_id).first() is None


def test_webhook_test_missing_required_fact_and_turn_on_step_up(world, monkeypatch):
    missing_fact_yaml = (
        "name: missing-hook\n"
        "title: Missing Hook\n"
        "about: Test\n"
        "starts: {by: hand}\n"
        "facts: {required_id: text}\n"
        "steps:\n"
        "  - {id: rest, title: Rest, wait: {for: 1h}}\n"
    )
    missing_def = world.save(missing_fact_yaml)
    with world.sessions() as db:
        sim_missing = webhook_deliveries.test_webhook(db, world.id, missing_def, payload={})
        assert sim_missing["ok"] is False and "missing" in (sim_missing["error"] or "").lower()
    monkeypatch.setattr(editions, "current", lambda: editions.CAPABILITIES["saas"])
    admin = _make_client(world, role="admin")
    assert admin.post(f"/api/workflow-definitions/{missing_def}/turn-on", json={"secret": SHOPIFY_SECRET}).status_code == 403
