"""Live local spike tests for PRD-300 feed thresholds -> /api/alerts/ingest -> investigation handoff."""
from __future__ import annotations

import os
import time
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import httpx
import pytest
from sqlalchemy import text

from core.models.core import BoardTask
from services.dashboards.telemetry.threshold_alerts import (
    AlertState,
    ThresholdRule,
    dispatch_threshold_transition,
    evaluate_threshold,
    open_or_reuse_tile_investigation,
)

PROM_URL = os.environ.get("SPIKE_PROM_URL", "")
EMITTER_URL = os.environ.get("SPIKE_EMITTER_URL", "")


def _read_prom_error_ratio(prom_url: str) -> float:
    with httpx.Client(timeout=5.0) as client:
        resp = client.get(
            f"{prom_url.rstrip('/')}/api/v1/query",
            params={"query": 'http_error_ratio{workspace="ws-alpha",service="api"}'},
        )
        resp.raise_for_status()
        res = resp.json().get("data", {}).get("result", [])
        assert res, "Expected http_error_ratio series for ws-alpha"
        return float(res[0]["value"][1])


def _wait_prom_value(prom_url: str, predicate, timeout_s: float = 12.0) -> float:
    deadline = time.monotonic() + timeout_s
    last = -1.0
    while time.monotonic() < deadline:
        last = _read_prom_error_ratio(prom_url)
        if predicate(last):
            return last
        time.sleep(0.5)
    raise AssertionError(f"Prometheus did not reach expected value within {timeout_s}s; last={last}")


def test_threshold_scenarios_flap_sustained_cooldown_resolve_and_tile_dedupe(db_session, seed_workspace) -> None:
    """Verify all 4 fault scenarios (flap, sustained+cooldown, recovery, investigate_tile dedupe) against Postgres."""
    ws = UUID(str(seed_workspace()))
    dash_id = uuid4()
    rule = ThresholdRule(
        workspace_id=ws,
        dashboard_id=dash_id,
        feed_key="error_rate",
        query='http_error_ratio{workspace="ws-alpha",service="api"}',
        op="gt",
        value=0.05,
        for_seconds=30,
        cooldown_seconds=300,
        severity="critical",
        on_fire="open_war_room",
        token_budget_cap=25000,
        resolve_ticks=2,
    )
    t0 = datetime(2026, 12, 14, 23, 0, 0, tzinfo=timezone.utc)
    state = AlertState()

    # Scenario A: Transient flap (8% for 15s < 30s, then back to 0.5%) -> 0 alerts fired.
    state, tr1 = evaluate_threshold(rule, state, 0.08, t0)
    assert state.status == "pending" and tr1 is None
    state, tr2 = evaluate_threshold(rule, state, 0.08, t0 + timedelta(seconds=15))
    assert state.status == "pending" and tr2 is None
    state, tr3 = evaluate_threshold(rule, state, 0.005, t0 + timedelta(seconds=20))
    assert state.status == "ok" and tr3 is None

    # Scenario B: Sustained breach (12% for 120s across 12 ticks at 10s) -> exactly 1 alert + 1 task.
    fired_events = []
    for tick in range(12):
        now = t0 + timedelta(seconds=30 + tick * 10)
        state, tr = evaluate_threshold(rule, state, 0.12, now)
        state, info = dispatch_threshold_transition(db_session, rule, state, tr, 0.12, now)
        if info["transition"] == "fire":
            fired_events.append(info)
    assert len(fired_events) == 1
    assert state.status == "firing" and state.active_task_id is not None

    # Verify infrastructure_alerts row + BoardTask carry 100% of required handoff context + budget cap.
    fp = rule.fingerprint()
    alert_row = db_session.execute(
        text("SELECT status, severity, alertname FROM infrastructure_alerts WHERE fingerprint = :fp"),
        {"fp": fp},
    ).mappings().first()
    assert alert_row is not None and alert_row["status"] == "firing" and alert_row["severity"] == "critical"

    tasks = db_session.query(BoardTask).filter(BoardTask.workspace_id == ws, BoardTask.source_id == fp).all()
    assert len(tasks) == 1
    handoff = tasks[0].planning_data["alert_handoff"]
    for key in ("fingerprint", "dashboard_id", "dashboard_url", "feed_key", "query", "threshold", "observed_value", "window_start", "window_end", "token_budget_cap"):
        assert key in handoff and handoff[key] is not None
    assert handoff["token_budget_cap"] == 25000

    # Scenario D: One-click `investigate_tile` while incident is open reuses existing task (0 duplicates).
    reused_task, created = open_or_reuse_tile_investigation(db_session, rule, 0.12, t0 + timedelta(seconds=150))
    assert created is False and reused_task.id == tasks[0].id

    # Scenario C: Recovery (2 consecutive clean ticks) -> transitions to resolved in Postgres.
    state, tr_rec1 = evaluate_threshold(rule, state, 0.005, t0 + timedelta(seconds=160))
    assert state.status == "firing" and tr_rec1 is None
    state, tr_rec2 = evaluate_threshold(rule, state, 0.005, t0 + timedelta(seconds=170))
    assert state.status == "resolved" and tr_rec2 == "resolve"
    state, res_info = dispatch_threshold_transition(db_session, rule, state, tr_rec2, 0.005, t0 + timedelta(seconds=170))
    assert res_info["transition"] == "resolve"
    resolved_rows = db_session.execute(
        text("SELECT status, resolved_at FROM infrastructure_alerts WHERE fingerprint = :fp"),
        {"fp": fp},
    ).mappings().all()
    assert len(resolved_rows) == 1
    assert resolved_rows[0]["status"] == "resolved" and resolved_rows[0]["resolved_at"] is not None


@pytest.mark.skipif(not (PROM_URL and EMITTER_URL), reason="Requires live local Prometheus + emitter spike stack")
def test_live_prometheus_fault_injection_to_alert_and_resolve(db_session, seed_workspace) -> None:
    """Inject real error-rate spike into live emitter -> Prometheus scrape -> alert fire -> recovery resolve."""
    ws = UUID(str(seed_workspace()))
    rule = ThresholdRule(
        workspace_id=ws,
        dashboard_id=uuid4(),
        feed_key="live_api_error_rate",
        query='http_error_ratio{workspace="ws-alpha",service="api"}',
        op="gt",
        value=0.05,
        for_seconds=2,
        cooldown_seconds=60,
        resolve_ticks=1,
    )
    state = AlertState()
    t_start = time.monotonic()
    try:
        # 1. Inject sustained breach (12%) into live emitter and wait for Prometheus scrape.
        httpx.post(f"{EMITTER_URL.rstrip('/')}/control", json={"alpha_err_rate": 0.12}, timeout=5.0).raise_for_status()
        obs1 = _wait_prom_value(PROM_URL, lambda v: v > 0.05)
        now1 = datetime.now(timezone.utc)
        state, tr1 = evaluate_threshold(rule, state, obs1, now1)
        assert state.status == "pending" and tr1 is None

        time.sleep(2.1)
        obs2 = _read_prom_error_ratio(PROM_URL)
        now2 = datetime.now(timezone.utc)
        state, tr2 = evaluate_threshold(rule, state, obs2, now2)
        state, fire_info = dispatch_threshold_transition(db_session, rule, state, tr2, obs2, now2)
        fire_elapsed = round(time.monotonic() - t_start, 2)
        assert fire_info["transition"] == "fire" and fire_info["task_created"] is True

        # 2. Recover emitter to 0.5%, wait for Prometheus scrape, and verify auto-resolve.
        httpx.post(f"{EMITTER_URL.rstrip('/')}/control", json={"alpha_err_rate": 0.005}, timeout=5.0).raise_for_status()
        obs3 = _wait_prom_value(PROM_URL, lambda v: v <= 0.05)
        now3 = datetime.now(timezone.utc)
        state, tr3 = evaluate_threshold(rule, state, obs3, now3)
        state, res_info = dispatch_threshold_transition(db_session, rule, state, tr3, obs3, now3)
        total_elapsed = round(time.monotonic() - t_start, 2)
        assert res_info["transition"] == "resolve"
        print(
            f"THRESHOLD LIVE LOOP: observed_breach={obs2} fire_elapsed={fire_elapsed}s "
            f"observed_recovery={obs3} total_cycle={total_elapsed}s task_id={fire_info['task_id']}"
        )
    finally:
        httpx.post(f"{EMITTER_URL.rstrip('/')}/control", json={"alpha_err_rate": 0.005}, timeout=5.0)
