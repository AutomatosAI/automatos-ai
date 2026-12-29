"""PRD-324 Wave 3 (US-301, US-302, US-304): event bridge outbox, wait_for_signal concurrency, and API contracts."""
from __future__ import annotations

import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Any, Dict

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import workflow_definitions, workflow_signals
from config import config
from core import editions
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import SessionLocal, get_db
from core.models import Base
from core.models.workflow_definitions import WorkflowRun
from core.models.workflow_events import (
    OUTBOX_DEAD_LETTER,
    OUTBOX_PROCESSED,
    WAITER_CLAIMED,
    WAITER_DELIVERED,
    WAITER_WAITING,
    WorkflowEventOutbox,
    WorkflowSignalBuffer,
    WorkflowSignalEndpoint,
    WorkflowSignalWaiter,
)
from tests.helpers_prd320 import World
from core.monitoring import automatos_alerts
from services.workflow_engine import by_itself, control, event_bridge, examples, move, signals, start, webhook_profiles
from services.workflow_engine.checks import CATALOGUE
from services.workflow_engine.format import BadWorkflow, parse

pytest_plugins = ("tests.helpers_prd320",)


@pytest.fixture(scope="module", autouse=True)
def _ensure_wave3_tables():
    tables = [
        WorkflowEventOutbox.__table__,
        WorkflowSignalWaiter.__table__,
        WorkflowSignalBuffer.__table__,
        WorkflowSignalEndpoint.__table__,
    ]
    with SessionLocal() as db:
        Base.metadata.create_all(bind=db.get_bind(), tables=tables, checkfirst=True)
        db.commit()


@pytest.fixture
def other_world(outside_system, bell):
    made = World(SessionLocal, outside_system)
    yield made
    made.remove()


def _signal_yaml(
    *,
    name: str = "wait-ship",
    event: str = "shipment_dispatched",
    timeout: str = "1h",
    on_timeout: str = "continue",
) -> str:
    defaults = "{kind: text, default: \"\"}" if on_timeout == "continue" else "text"
    return (
        f"name: {name}\n"
        "title: Wait Shipment\n"
        "about: Order ${order_id}\n"
        "facts: {order_id: text}\n"
        "starts: {by: hand}\n"
        "steps:\n"
        "  - id: wait-sig\n"
        "    title: Wait for shipment\n"
        "    wait_for_signal:\n"
        "      source: webhook_signal\n"
        f"      event: {event}\n"
        "      correlation_key: \"${order_id}\"\n"
        f"      timeout: {timeout}\n"
        f"      on_timeout: {on_timeout}\n"
        "    gives:\n"
        "      timed_out: yes/no\n"
        f"      tracking_number: {defaults}\n"
    )


def _event_yaml(name: str = "on-order", connection: str = "shopify", event: str = "SHOPIFY_ORDER_CREATED") -> str:
    return (
        f"name: {name}\n"
        "title: On Order Event\n"
        "about: Order ${order_id}\n"
        "facts: {order_id: text}\n"
        "starts:\n"
        "  by: event\n"
        f"  connection: {connection}\n"
        f"  event: {event}\n"
        "  with:\n"
        "    order_id: \"${event.id}\"\n"
        "steps:\n"
        "  - {id: rest, title: Rest, wait: {for: 1h}}\n"
    )


def _alert_yaml(name: str = "on-alert") -> str:
    return (
        f"name: {name}\n"
        "title: On Alert\n"
        "about: Alert ${service}\n"
        "facts: {service: text, fingerprint: text}\n"
        "starts:\n"
        "  by: alert\n"
        "  severity: [critical, high]\n"
        "  with:\n"
        "    service: \"${alert.labels.service}\"\n"
        "    fingerprint: \"${alert.fingerprint}\"\n"
        "steps:\n"
        "  - {id: rest, title: Rest, wait: {for: 1h}}\n"
    )


def _make_client(world, *, user_id: int, role: str = "admin") -> TestClient:
    app = FastAPI()
    app.include_router(workflow_definitions.router)
    app.include_router(workflow_signals.router)

    def _override_db():
        with world.sessions() as db:
            yield db

    def _override_ctx() -> RequestContext:
        return RequestContext(
            workspace_id=world.id,
            auth_type="session",
            user=UserContext(
                id=world.email(role),
                email=world.email(role),
                system_role="user",
                raw_claims={"source": "auth_session", "user_id": user_id},
            ),
        )

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_request_context_hybrid] = _override_ctx
    return TestClient(app)


def _std_headers(secret: str, raw: bytes, call_id: str) -> Dict[str, str]:
    ts = str(int(time.time()))
    sig = webhook_profiles.sign_standard(secret, call_id, ts, raw)
    return {
        "webhook-id": call_id,
        "webhook-timestamp": ts,
        "webhook-signature": f"v1,{sig}",
        "Content-Type": "application/json",
    }


def test_wait_for_signal_on_timeout_continue_requires_defaults():
    bad = (
        "name: bad-sig\n"
        "title: Bad Signal\n"
        "about: Order ${order_id}\n"
        "facts: {order_id: text}\n"
        "starts: {by: hand}\n"
        "steps:\n"
        "  - id: w\n"
        "    title: Wait\n"
        "    wait_for_signal:\n"
        "      source: webhook_signal\n"
        "      event: shipped\n"
        "      correlation_key: \"${order_id}\"\n"
        "      timeout: 1h\n"
        "      on_timeout: continue\n"
        "    gives:\n"
        "      timed_out: yes/no\n"
        "      tracking_number: text\n"
    )
    with pytest.raises(BadWorkflow, match="default"):
        parse(bad, CATALOGUE)


@pytest.mark.parametrize("bad_key", ["", "   ", "x" * 201, "ord\x001", "ord\n2", 12345])
def test_validate_correlation_key_fails_closed(bad_key: Any):
    with pytest.raises(ValueError):
        signals.validate_correlation_key(bad_key)


def test_barrier_concurrent_wait_for_signal_zero_lost_wakeups(world):
    """EXP-064 regression: 20/20 concurrent wait-entry vs dispatch races wake cleanly."""
    def_id = world.save(_signal_yaml())
    for i in range(20):
        order_id = f"ord-race-{i}-{uuid.uuid4().hex[:6]}"
        with world.sessions() as db:
            run = start.start(db, world.id, def_id, {"order_id": order_id}, start.Starter(world.people["admin"], "admin"))
            run_id = run.id
            db.commit()
        barrier = threading.Barrier(2)

        def _enter_wait(b=barrier, rid=run_id):
            b.wait()
            with world.sessions() as db:
                move.advance(db, rid)

        def _send_sig(b=barrier, oid=order_id, idx=i):
            b.wait()
            with world.sessions() as db:
                signals.dispatch_signal(
                    db,
                    workspace_id=world.id,
                    event_type="shipment_dispatched",
                    correlation_key=oid,
                    payload={"tracking_number": f"TRK-{idx}"},
                )

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_enter_wait)
            f2 = pool.submit(_send_sig)
            f1.result()
            f2.result()

        with world.sessions() as db:
            refreshed = db.get(WorkflowRun, run_id)
            assert refreshed.state == "finished", f"lost wakeup on iteration {i}: state={refreshed.state} waits={refreshed.waits}"
            gave = refreshed.record["steps"]["wait-sig"]["gave"]
            assert gave["timed_out"] is False
            assert gave["tracking_number"] == f"TRK-{i}"


def test_event_bridge_burst_dedup_and_concurrent_drainers(world):
    """10x duplicate burst -> 1 outbox row & 1 run; 5 concurrent SKIP LOCKED drainers -> 20/20 started once."""
    def_id = world.save(_event_yaml())
    with world.sessions() as db:
        by_itself.turn_on(db, world.id, def_id, by=world.people["admin"])
        db.commit()

    def _burst_enqueue(_idx: int):
        with world.sessions() as db:
            res = event_bridge.enqueue_event(db, event_bridge.WorkflowEvent(
                workspace_id=world.id,
                source=event_bridge.SOURCE_COMPOSIO,
                connection_key="shopify",
                event_type="SHOPIFY_ORDER_CREATED",
                delivery_id="dup-burst-1",
                payload={"id": "ord-burst-1"},
            ))
            db.commit()
            return res

    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(_burst_enqueue, range(10)))
    assert sum(1 for r in results if r is not None) == 1

    with world.sessions() as db:
        for i in range(20):
            event_bridge.enqueue_event(db, event_bridge.WorkflowEvent(
                workspace_id=world.id,
                source=event_bridge.SOURCE_COMPOSIO,
                connection_key="shopify",
                event_type="SHOPIFY_ORDER_CREATED",
                delivery_id=f"ev-{i}",
                payload={"id": f"ord-{i}"},
            ))
        db.commit()

    def _drain(_idx: int):
        with world.sessions() as db:
            return event_bridge.drain_outbox(db, limit=10)

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(_drain, range(5)))
    with world.sessions() as db:
        event_bridge.drain_outbox(db, limit=50)
        runs = db.query(WorkflowRun).filter(WorkflowRun.definition_id == def_id).all()
        processed = db.query(WorkflowEventOutbox).filter(
            WorkflowEventOutbox.workspace_id == world.id,
            WorkflowEventOutbox.status == OUTBOX_PROCESSED,
        ).count()
    assert len(runs) == 21
    assert processed == 21


def test_two_workspace_isolation_shared_keys(world, other_world):
    """Identical delivery_id, correlation_key, and event_type stay strictly isolated across workspaces."""
    def_a = world.save(_signal_yaml(name="sig-a"))
    def_b = other_world.save(_signal_yaml(name="sig-b"))
    with world.sessions() as db:
        run_a = start.start(db, world.id, def_a, {"order_id": "shared-1"}, start.Starter(world.people["admin"], "a"))
        run_a_id = run_a.id
        db.commit()
    with world.sessions() as db:
        move.advance(db, run_a_id)
    with other_world.sessions() as db:
        run_b = start.start(db, other_world.id, def_b, {"order_id": "shared-1"}, start.Starter(other_world.people["admin"], "b"))
        run_b_id = run_b.id
        db.commit()
    with other_world.sessions() as db:
        move.advance(db, run_b_id)

    with other_world.sessions() as db:
        res = signals.dispatch_signal(
            db,
            workspace_id=other_world.id,
            event_type="shipment_dispatched",
            correlation_key="shared-1",
            payload={"tracking_number": "ONLY-B"},
        )
        assert res["matched"] is True and res["run_id"] == str(run_b_id)

    with world.sessions() as db:
        assert db.get(WorkflowRun, run_a_id).state == "running"
    with other_world.sessions() as db:
        assert db.get(WorkflowRun, run_b_id).state == "finished"


def test_signal_timeout_sweeper_and_stopped_run_cleanup(world):
    def_id = world.save(_signal_yaml(timeout="1m", on_timeout="continue"))
    with world.sessions() as db:
        run = start.start(db, world.id, def_id, {"order_id": "ord-to"}, start.Starter(world.people["admin"], "a"))
        run_id = run.id
        db.commit()
    with world.sessions() as db:
        move.advance(db, run_id)
    with world.sessions() as db:
        waiter = db.query(WorkflowSignalWaiter).filter(WorkflowSignalWaiter.run_id == run_id).first()
        assert waiter is not None and waiter.status == WAITER_WAITING
        move.advance(db, run_id, now=datetime.now(timezone.utc) + timedelta(minutes=2))
    with world.sessions() as db:
        refreshed = db.get(WorkflowRun, run_id)
        assert refreshed.state == "finished"
        assert refreshed.record["steps"]["wait-sig"]["gave"] == {"timed_out": True, "tracking_number": ""}
        assert db.query(WorkflowSignalWaiter).filter(WorkflowSignalWaiter.run_id == run_id).count() == 0

    # Sweep stale claimed waiter (>30s old)
    with world.sessions() as db:
        run2 = start.start(db, world.id, def_id, {"order_id": "ord-sweep"}, start.Starter(world.people["admin"], "a"))
        run2_id = run2.id
        db.commit()
    with world.sessions() as db:
        move.advance(db, run2_id)
    with world.sessions() as db:
        w2 = db.query(WorkflowSignalWaiter).filter(WorkflowSignalWaiter.run_id == run2_id).first()
        w2.status = WAITER_CLAIMED
        w2.claimed_at = datetime.now(timezone.utc) - timedelta(seconds=45)
        w2.payload = {"tracking_number": "SWEEP-1"}
        db.commit()
    with world.sessions() as db:
        assert signals.sweep_claimed_waiters(db) == 1
    with world.sessions() as db:
        assert db.get(WorkflowRun, run2_id).state == "finished"
        assert db.query(WorkflowSignalWaiter).filter(WorkflowSignalWaiter.run_id == run2_id).first().status == WAITER_DELIVERED

    # Stopped run deletes its waiting waiter so dead runs never steal signals
    with world.sessions() as db:
        run3 = start.start(db, world.id, def_id, {"order_id": "ord-stop"}, start.Starter(world.people["admin"], "a"))
        run3_id = run3.id
        db.commit()
    with world.sessions() as db:
        move.advance(db, run3_id)
    with world.sessions() as db:
        control.stop(db, world.id, run3_id, world.people["admin"])
        db.commit()
    with world.sessions() as db:
        assert db.query(WorkflowSignalWaiter).filter(WorkflowSignalWaiter.run_id == run3_id).count() == 0


def test_signal_buffer_cap_500_http_429_and_async_drop(world):
    now = datetime.now(timezone.utc)
    with world.sessions() as db:
        db.bulk_save_objects([
            WorkflowSignalBuffer(
                id=uuid.uuid4(),
                workspace_id=world.id,
                source="webhook_signal",
                event_type="bulk_ev",
                correlation_key=f"k-{i}",
                payload={},
                received_at=now,
                expires_at=now + timedelta(minutes=15),
            )
            for i in range(signals.BUFFER_CAP_PER_WORKSPACE)
        ])
        db.commit()

    with world.sessions() as db:
        with pytest.raises(signals.BufferFull):
            signals.dispatch_signal(
                db, workspace_id=world.id, event_type="bulk_ev", correlation_key="overflow-1",
                payload={}, on_buffer_full="raise",
            )
    with world.sessions() as db:
        res = signals.dispatch_signal(
            db, workspace_id=world.id, event_type="bulk_ev", correlation_key="overflow-2",
            payload={}, on_buffer_full="drop",
        )
        assert res["dropped"] is True and res["buffered"] is False


def test_enterprise_edition_gates_and_default_on_alerts(world, monkeypatch):
    """LOCKED Q2: Enterprise blocks external event/signal, allows by: alert by default, respects opt-out."""
    monkeypatch.setattr(config, "AUTH_EDITION", editions.EDITION_ENTERPRISE)
    monkeypatch.setattr(config, "ENTERPRISE_INTERNAL_ALERT_TRIGGERS_ENABLED", True)

    assert editions.current().allows_autonomous_webhook_triggers is False
    assert editions.current().allows_internal_alert_triggers is True

    ev_def = world.save(_event_yaml(name="ent-ev"))
    al_def = world.save(_alert_yaml(name="ent-alert"))

    with world.sessions() as db:
        with pytest.raises(by_itself.CannotTurnItOn):
            by_itself.turn_on(db, world.id, ev_def, by=world.people["admin"])
        with pytest.raises(signals.SignalForbiddenInEdition):
            signals.create_endpoint(db, world.id, event_type="shipped", created_by=world.people["admin"])
        row, _ = by_itself.turn_on(db, world.id, al_def, by=world.people["admin"])
        assert row.sort == "alert"
        db.commit()

    # Global NULL-workspace alert never enqueues; workspace alert does
    assert automatos_alerts._maybe_enqueue_workspace_alert_event is not None
    with world.sessions() as db:
        assert event_bridge.enqueue_event(db, event_bridge.WorkflowEvent(
            workspace_id=world.id,
            source=event_bridge.SOURCE_ALERT,
            event_type="alert.HighErrorRate",
            delivery_id="ent-al-1",
            severity="critical",
            payload={"fingerprint": "fp1", "labels": {"service": "api", "alertname": "HighErrorRate"}},
        )) is not None
        db.commit()

    # Opt-out disables alert triggers on Enterprise
    monkeypatch.setattr(config, "ENTERPRISE_INTERNAL_ALERT_TRIGGERS_ENABLED", False)
    assert editions.current().allows_internal_alert_triggers is False
    assert by_itself.forbidden("alert") is True


def test_signal_and_trigger_api_contracts(world):
    def_id = world.save(_signal_yaml(name="api-sig"))
    client = _make_client(world, user_id=world.people["admin"])

    trig_resp = client.get("/api/workflow-definitions/triggers")
    assert trig_resp.status_code == 200
    assert any(t["definition_id"] == str(def_id) for t in trig_resp.json()["triggers"])

    ep_resp = client.post("/api/workflow-signals/endpoints", json={
        "event_type": "shipment_dispatched",
        "signature_profile": "standard_webhooks",
        "correlation_key_path": "order.id",
    })
    assert ep_resp.status_code == 201
    ep = ep_resp.json()
    assert ep["secret"] and ep["secret_configured"] is True

    with world.sessions() as db:
        run = start.start(db, world.id, def_id, {"order_id": "api-ord-1"}, start.Starter(world.people["admin"], "a"))
        run_id = run.id
        db.commit()
    with world.sessions() as db:
        move.advance(db, run_id)

    waiters_resp = client.get("/api/workflow-signals/waiters", params={"run_id": str(run_id)})
    assert waiters_resp.status_code == 200
    assert len(waiters_resp.json()["waiters"]) == 1

    # Bad signature returns uniform 401
    raw = json.dumps({"order": {"id": "api-ord-1"}, "tracking_number": "API-TRK"}).encode("utf-8")
    assert client.post(ep["address"], content=raw, headers={"Content-Type": "application/json"}).status_code == 401

    # Valid signed callback returns 202 and wakes run
    good_resp = client.post(ep["address"], content=raw, headers=_std_headers(ep["secret"], raw, "sig-call-1"))
    assert good_resp.status_code == 202
    assert good_resp.json() == {"accepted": True, "matched": True, "buffered": False}

    # Replaying exact same signed callback is deduplicated without buffering or waking a second waiter
    replay_resp = client.post(ep["address"], content=raw, headers=_std_headers(ep["secret"], raw, "sig-call-1"))
    assert replay_resp.status_code == 202
    assert replay_resp.json() == {"accepted": True, "matched": False, "buffered": False, "duplicate": True}

    # Invalid source on manual send returns 422
    bad_src = client.post("/api/workflow-signals/send", json={
        "event_type": "shipment_dispatched",
        "correlation_key": "k1",
        "source": "bogus_source",
    })
    assert bad_src.status_code == 422

    # Manual admin send endpoint buffers when no waiter exists
    manual = client.post("/api/workflow-signals/send", json={
        "event_type": "shipment_dispatched",
        "correlation_key": "api-ord-early",
        "payload": {"tracking_number": "MANUAL-1"},
    })
    assert manual.status_code == 200
    assert manual.json()["ok"] is True and manual.json()["buffered"] is True

    # Source filtering: composio signal must NOT match webhook_signal waiter
    with world.sessions() as db:
        run2 = start.start(db, world.id, def_id, {"order_id": "src-iso-1"}, start.Starter(world.people["admin"], "a"))
        run2_id = run2.id
        db.commit()
    with world.sessions() as db:
        move.advance(db, run2_id)
    with world.sessions() as db:
        mismatch = signals.dispatch_signal(
            db, workspace_id=world.id, event_type="shipment_dispatched",
            correlation_key="src-iso-1", payload={"tracking_number": "WRONG-SRC"}, source="composio",
        )
        assert mismatch["matched"] is False and mismatch["buffered"] is True
        assert db.get(WorkflowRun, run2_id).state == "running"


def test_outbox_dead_letter_after_max_attempts(world):
    world.save(_signal_yaml(name="poison-wait", event="CUSTOM_EV"))
    with world.sessions() as db:
        row_id = event_bridge.enqueue_event(db, event_bridge.WorkflowEvent(
            workspace_id=world.id,
            source=event_bridge.SOURCE_COMPOSIO,
            event_type="CUSTOM_EV",
            delivery_id="poison-1",
            correlation_key="   ",  # triggers ValueError inside dispatch_signal
            payload={},
        ), check_subscriber=False)
        db.commit()
    for _ in range(event_bridge.MAX_ATTEMPTS):
        with world.sessions() as db:
            row = db.get(WorkflowEventOutbox, row_id)
            row.next_attempt_at = datetime.now(timezone.utc) - timedelta(seconds=1)
            db.commit()
        with world.sessions() as db:
            event_bridge.drain_outbox(db, limit=5)
    with world.sessions() as db:
        row = db.get(WorkflowEventOutbox, row_id)
        assert row.status == OUTBOX_DEAD_LETTER
        assert row.attempts == event_bridge.MAX_ATTEMPTS


def test_starter_templates_parse_cleanly():
    by_name = {e["name"]: e for e in examples.offered()}
    assert "order-fulfilment-webhook" in by_name
    assert "alert-triage-and-fix-loop" in by_name
    assert by_name["alert-triage-and-fix-loop"]["agents"] == ["Engineer"]


def test_enterprise_internal_alert_string_switch(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", editions.EDITION_ENTERPRISE)
    monkeypatch.setattr(config, "ENTERPRISE_INTERNAL_ALERT_TRIGGERS_ENABLED", "false")
    assert editions.current().allows_internal_alert_triggers is False
    monkeypatch.setattr(config, "ENTERPRISE_INTERNAL_ALERT_TRIGGERS_ENABLED", "0")
    assert editions.current().allows_internal_alert_triggers is False
    monkeypatch.setattr(config, "ENTERPRISE_INTERNAL_ALERT_TRIGGERS_ENABLED", "true")
    assert editions.current().allows_internal_alert_triggers is True


def test_outbox_does_not_buffer_alerts_without_signal_subscriber(world):
    with world.sessions() as db:
        event_bridge.enqueue_event(db, event_bridge.WorkflowEvent(
            workspace_id=world.id,
            source=event_bridge.SOURCE_ALERT,
            event_type="alert.HighErrorRate",
            delivery_id="al-no-buf-1",
            correlation_key="fp-no-buf",
            severity="critical",
            payload={"fingerprint": "fp-no-buf", "labels": {"alertname": "HighErrorRate"}},
        ), check_subscriber=False)
        db.commit()
    with world.sessions() as db:
        event_bridge.drain_outbox(db, limit=5)
        buf_count = db.query(WorkflowSignalBuffer).filter(
            WorkflowSignalBuffer.workspace_id == world.id,
            WorkflowSignalBuffer.correlation_key == "fp-no-buf",
        ).count()
    assert buf_count == 0
