"""PRD-326 Wave 2A (US-201): ``ddef_hmac`` webhook profile, body-hash 409 guard & migration tests.

Tests real PostgreSQL 16 across:
- ``ddef_hmac`` secret generation (32-byte CSPRNG), ``sha256=<hex>`` & base64 signatures,
  mandatory ``X-Ddef-Timestamp`` (±300s skew), mandatory ``X-Ddef-Delivery-Id`` (1..200 chars),
  zero-body 401 receipts, PII ``redact_fields`` scrubbing, and per-env secret isolation.
- Body-hash mismatch ``409 Conflict`` guard when ``(workspace_id, start_id, delivery_key)`` is
  reused with a different ``payload_sha256``, while matching ``payload_sha256`` returns ``200`` dedup.
- Wave 2A Alembic migration revision chain and ``table_map.py`` classification.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import importlib.util
import json
import time
from pathlib import Path
from typing import Dict

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import workflow_calls
from core.database.database import get_db
from core.models.workflow_definitions import WorkflowRun, WorkflowWebhookDelivery
from services.workflow_engine import by_itself, calls_in, webhook_deliveries, webhook_profiles
from services.workspace_move import table_map

pytest_plugins = ("tests.helpers_prd320",)


def _ddef_yaml(name: str = "factory-hook", profile: str = "ddef_hmac") -> str:
    return (
        f"name: {name}\n"
        "title: Factory Shipment Hook\n"
        "about: Event ${event_id}\n"
        f"starts: {{by: webhook, profile: {profile}, "
        "redact_fields: [recipient_email, customer_email, shipping_address], "
        "with: {event_id: \"${body.event_id}\", payload: \"${body}\"}}\n"
        "facts: {event_id: text, payload: json}\n"
        "steps:\n"
        "  - {id: shape, title: Shape, transform: {sets: {tag: \"upper(event_id)\"}}, gives: {tag: text}}\n"
        "  - {id: rest, title: Rest, after: [shape], wait: {for: 1h}}\n"
    )


def _ddef_headers(
    secret: str,
    raw: bytes,
    *,
    delivery_id: str = "deliv_001",
    ts: int | None = None,
    use_base64: bool = False,
) -> Dict[str, str]:
    stamp = str(int(time.time()) if ts is None else ts)
    mac = hmac.new(secret.encode("utf-8"), f"{stamp}.".encode("utf-8") + raw, hashlib.sha256).digest()
    sig = base64.b64encode(mac).decode("ascii") if use_base64 else f"sha256={mac.hex()}"
    return {
        "X-Ddef-Timestamp": stamp,
        "X-Ddef-Delivery-Id": delivery_id,
        "X-Ddef-Signature-256": sig,
        "Content-Type": "application/json",
    }


def _shopify_headers(secret: str, raw: bytes, delivery_id: str = "shp_001") -> Dict[str, str]:
    sig = base64.b64encode(hmac.new(secret.encode("utf-8"), raw, hashlib.sha256).digest()).decode("ascii")
    return {
        "X-Shopify-Hmac-Sha256": sig,
        "X-Shopify-Webhook-Id": delivery_id,
        "Content-Type": "application/json",
    }


def _make_client(world) -> TestClient:
    app = FastAPI()
    app.include_router(workflow_calls.router)

    def _db():
        with world.sessions() as db:
            yield db

    app.dependency_overrides[get_db] = _db
    return TestClient(app)


def _turn_on_workflow(world, name: str, profile: str = "ddef_hmac", secret: str | None = None):
    def_id = world.save(_ddef_yaml(name=name, profile=profile))
    with world.sessions() as db:
        row, shown = by_itself.turn_on(
            db, world.id, def_id, by=world.people["admin"], secret=secret, signature_profile=profile,
        )
        db.commit()
        return def_id, row.id, shown


def test_ddef_generate_secret_and_hex_or_base64_signatures(world):
    secret = webhook_profiles.generate_secret("ddef_hmac")
    assert secret is not None
    assert secret.startswith("ddef_whsec_")
    assert len(secret) >= 40

    def_id, start_id, shown = _turn_on_workflow(world, "ddef-auto", "ddef_hmac", secret=None)
    assert shown is not None and shown.startswith("ddef_whsec_")

    client = _make_client(world)
    raw_hex = json.dumps({
        "event_id": "ship-101",
        "recipient_email": "ops@acme.test",
        "shipping_address": "123 Factory Ln",
    }).encode("utf-8")
    resp_hex = client.post(f"/api/workflow-calls/{start_id}", content=raw_hex, headers=_ddef_headers(shown, raw_hex, delivery_id="d-hex-1"))
    assert resp_hex.status_code == 202
    assert resp_hex.json()["started"] is True

    raw_b64 = json.dumps({"event_id": "ship-102", "customer_email": "vip@acme.test"}).encode("utf-8")
    resp_b64 = client.post(
        f"/api/workflow-calls/{start_id}", content=raw_b64,
        headers=_ddef_headers(shown, raw_b64, delivery_id="d-b64-1", use_base64=True),
    )
    assert resp_b64.status_code == 202
    assert resp_b64.json()["started"] is True

    with world.sessions() as db:
        run = db.query(WorkflowRun).filter(WorkflowRun.definition_id == def_id).first()
        assert run is not None
        assert "ops@acme.test" not in json.dumps(run.facts)
        assert "123 Factory Ln" not in json.dumps(run.facts)
        receipt = db.query(WorkflowWebhookDelivery).filter(
            WorkflowWebhookDelivery.start_id == start_id,
            WorkflowWebhookDelivery.delivery_key == "d-hex-1",
        ).first()
        assert receipt is not None
        assert "ops@acme.test" not in json.dumps(receipt.payload_preview)


def test_ddef_hmac_rejects_missing_stale_timestamp_missing_id_and_bad_sig(world):
    _def_id, start_id, secret = _turn_on_workflow(world, "ddef-strict", "ddef_hmac")
    assert secret is not None
    client = _make_client(world)
    raw = json.dumps({"event_id": "ship-200"}).encode("utf-8")

    # Missing timestamp -> 401
    h_no_ts = _ddef_headers(secret, raw, delivery_id="no-ts")
    h_no_ts.pop("X-Ddef-Timestamp")
    assert client.post(f"/api/workflow-calls/{start_id}", content=raw, headers=h_no_ts).status_code == 401

    # Malformed timestamp -> 401
    h_bad_ts = _ddef_headers(secret, raw, delivery_id="bad-ts")
    h_bad_ts["X-Ddef-Timestamp"] = "not-a-timestamp"
    assert client.post(f"/api/workflow-calls/{start_id}", content=raw, headers=h_bad_ts).status_code == 401

    # Stale timestamp (>300s old) -> 401
    h_stale = _ddef_headers(secret, raw, delivery_id="stale", ts=int(time.time()) - 305)
    assert client.post(f"/api/workflow-calls/{start_id}", content=raw, headers=h_stale).status_code == 401

    # Future timestamp (>300s ahead) -> 401
    h_future = _ddef_headers(secret, raw, delivery_id="future", ts=int(time.time()) + 305)
    assert client.post(f"/api/workflow-calls/{start_id}", content=raw, headers=h_future).status_code == 401

    # Missing delivery id -> 401
    h_no_id = _ddef_headers(secret, raw, delivery_id="")
    assert client.post(f"/api/workflow-calls/{start_id}", content=raw, headers=h_no_id).status_code == 401

    # Over-length delivery id (>200 chars) -> 401
    h_long_id = _ddef_headers(secret, raw, delivery_id="x" * 201)
    assert client.post(f"/api/workflow-calls/{start_id}", content=raw, headers=h_long_id).status_code == 401

    # Wrong secret -> 401
    h_wrong = _ddef_headers("ddef_whsec_wrong_secret_value_1234567890", raw, delivery_id="wrong-sec")
    assert client.post(f"/api/workflow-calls/{start_id}", content=raw, headers=h_wrong).status_code == 401

    # Tampered body -> 401
    h_good = _ddef_headers(secret, raw, delivery_id="tamper")
    assert client.post(f"/api/workflow-calls/{start_id}", content=b'{"event_id":"tampered"}', headers=h_good).status_code == 401

    # 401 receipts persist zero body/delivery_key/payload_sha256
    with world.sessions() as db:
        rejects = db.query(WorkflowWebhookDelivery).filter(
            WorkflowWebhookDelivery.start_id == start_id,
            WorkflowWebhookDelivery.outcome == webhook_deliveries.OUTCOME_REJECTED_AUTH,
        ).all()
        assert len(rejects) == 8
        assert all(r.delivery_key is None and r.payload_sha256 is None and r.payload_preview is None for r in rejects)


def test_delivery_key_matching_body_dedups_200_and_mismatched_body_returns_409(world):
    def_id, start_id, secret = _turn_on_workflow(world, "ddef-conflict", "ddef_hmac")
    assert secret is not None
    client = _make_client(world)

    raw_a = json.dumps({"event_id": "ship-301", "qty": 10}).encode("utf-8")
    raw_b = json.dumps({"event_id": "ship-301", "qty": 999}).encode("utf-8")

    r1 = client.post(f"/api/workflow-calls/{start_id}", content=raw_a, headers=_ddef_headers(secret, raw_a, delivery_id="deliv-same"))
    assert r1.status_code == 202
    assert r1.json()["started"] is True

    # Same delivery_key + same body -> idempotent 200 deduplicated
    r2 = client.post(f"/api/workflow-calls/{start_id}", content=raw_a, headers=_ddef_headers(secret, raw_a, delivery_id="deliv-same"))
    assert r2.status_code == 200
    assert r2.json()["started"] is False
    assert r2.json()["run"] == r1.json()["run"]

    # Same delivery_key + DIFFERENT body -> fail closed with 409 Conflict!
    r3 = client.post(f"/api/workflow-calls/{start_id}", content=raw_b, headers=_ddef_headers(secret, raw_b, delivery_id="deliv-same"))
    assert r3.status_code == 409

    with world.sessions() as db:
        assert db.query(WorkflowRun).filter(WorkflowRun.definition_id == def_id).count() == 1
        conflict_row = db.query(WorkflowWebhookDelivery).filter(
            WorkflowWebhookDelivery.start_id == start_id,
            WorkflowWebhookDelivery.outcome == webhook_deliveries.OUTCOME_CONFLICT,
        ).first()
        assert conflict_row is not None
        assert conflict_row.http_status == 409


def test_shopify_reused_delivery_key_with_different_body_also_returns_409(world):
    secret = "shpss_test_conflict_secret_123456"
    _def_id, start_id, _ = _turn_on_workflow(world, "shopify-conflict", "shopify_hmac", secret=secret)
    client = _make_client(world)
    raw_1 = json.dumps({"event_id": "ord-1", "amount": 100}).encode("utf-8")
    raw_2 = json.dumps({"event_id": "ord-1", "amount": 9999}).encode("utf-8")

    assert client.post(f"/api/workflow-calls/{start_id}", content=raw_1, headers=_shopify_headers(secret, raw_1, "shp-reuse")).status_code == 202
    assert client.post(f"/api/workflow-calls/{start_id}", content=raw_1, headers=_shopify_headers(secret, raw_1, "shp-reuse")).status_code == 200
    assert client.post(f"/api/workflow-calls/{start_id}", content=raw_2, headers=_shopify_headers(secret, raw_2, "shp-reuse")).status_code == 409


def test_per_env_ddef_secrets_are_isolated(world):
    _stg_def, stg_start, stg_secret = _turn_on_workflow(world, "env-stg-hook", "ddef_hmac")
    _prod_def, prod_start, prod_secret = _turn_on_workflow(world, "env-prod-hook", "ddef_hmac")
    assert stg_secret and prod_secret and stg_secret != prod_secret

    raw = json.dumps({"event_id": "ship-iso"}).encode("utf-8")
    with world.sessions() as db:
        with pytest.raises(calls_in.NotSigned):
            calls_in.receive(db, prod_start, calls_in.Call("", "", "", raw, headers=_ddef_headers(stg_secret, raw, delivery_id="iso-1")))
        run, is_new = calls_in.receive(db, prod_start, calls_in.Call("", "", "", raw, headers=_ddef_headers(prod_secret, raw, delivery_id="iso-2")))
        db.commit()
        assert is_new and run is not None


def test_delivery_key_mismatch_after_7_days_still_returns_409(world):
    from datetime import datetime, timedelta, timezone

    _def_id, start_id, secret = _turn_on_workflow(world, "ddef-old-conflict", "ddef_hmac")
    assert secret is not None
    client = _make_client(world)
    raw_1 = json.dumps({"event_id": "ship-old-1", "qty": 1}).encode("utf-8")
    raw_2 = json.dumps({"event_id": "ship-old-1", "qty": 2}).encode("utf-8")
    assert client.post(f"/api/workflow-calls/{start_id}", content=raw_1, headers=_ddef_headers(secret, raw_1, delivery_id="deliv-aged")).status_code == 202
    with world.sessions() as db:
        row = db.query(WorkflowWebhookDelivery).filter(
            WorkflowWebhookDelivery.start_id == start_id,
            WorkflowWebhookDelivery.delivery_key == "deliv-aged",
        ).first()
        assert row is not None
        row.received_at = datetime.now(timezone.utc) - timedelta(days=10)
        db.commit()
    resp = client.post(f"/api/workflow-calls/{start_id}", content=raw_2, headers=_ddef_headers(secret, raw_2, delivery_id="deliv-aged"))
    assert resp.status_code == 409


def test_wave2a_migration_and_table_map_classification():
    mig_path = (
        Path(__file__).resolve().parents[1]
        / "alembic" / "versions" / "prd326_w2a_automation_blueprints_20261230.py"
    )
    assert mig_path.exists()
    spec = importlib.util.spec_from_file_location("prd326_w2a_mig", mig_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.revision == "prd326_w2a_automation_blueprints_20261230"
    assert mod.down_revision == "prd326_w1_pdlc_envs_and_gitops_20261230"

    entry = table_map.rule_for("pdlc_automation_blueprints")
    assert entry is not None
    assert entry.moved is False
    assert entry.secret_columns == ("secret_metadata",)
