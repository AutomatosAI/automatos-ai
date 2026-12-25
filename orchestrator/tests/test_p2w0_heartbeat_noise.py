"""PRD-185 S11: heartbeat write-side noise removal.

Two write-side fixes:
  1. The 30s durable-store health probe used to write one ``heartbeat_results`` row per
     workspace EVERY tick (~2880/ws/day). It must now emit only on a health
     STATE CHANGE (baseline + transitions), killing the steady-state spam while
     keeping the memory-primitive tile fed.
  2. The daily summary used to double-write its digest into memory — once as a
     fabricated user/assistant L3 conversation that got injected into real
     prompts, once as an L2 heartbeat_log row. Both are gone.

Pure — the probe is driven with a mocked durable store + a fake scheduler; the daily-summary
removal is asserted against the source. No DB / network.
"""
import sys
import types
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

_orchestrator_root = str(Path(__file__).resolve().parent.parent)
if _orchestrator_root not in sys.path:
    sys.path.insert(0, _orchestrator_root)

from services.heartbeat_service import HeartbeatService


def _fake_scheduler_with_ws(ws_id: str):
    job = MagicMock()
    job.id = f"orch_hb_{ws_id}"
    sched = MagicMock()
    sched.get_jobs.return_value = [job]
    return sched


def _install_durable(monkeypatch, healthy: bool):
    """Point the probe at a fake durable store with the given health.

    Stubs ``modules.memory.unified_memory_service`` in ``sys.modules`` BEFORE the
    tick's local ``from ... import get_unified_memory_service`` runs, so the real
    (pgvector/asyncpg-heavy) memory chain never loads — the project's standard
    pattern (see test_heartbeat_primitive_findings.py)."""
    fake_client = MagicMock()
    fake_client.health = AsyncMock(return_value={"healthy": healthy})
    fake_unified = MagicMock()
    fake_unified._durable = fake_client
    fake_module = types.ModuleType("modules.memory.unified_memory_service")
    fake_module.get_unified_memory_service = lambda: fake_unified
    monkeypatch.setitem(
        sys.modules, "modules.memory.unified_memory_service", fake_module
    )
    return fake_client


@pytest.mark.asyncio
async def test_probe_emits_only_on_state_change(monkeypatch):
    svc = HeartbeatService()
    svc._scheduler = _fake_scheduler_with_ws("ws-1")
    fake_client = _install_durable(monkeypatch, healthy=True)

    emits = []
    monkeypatch.setattr(
        "services.heartbeat_service.emit_primitive_finding",
        lambda ws, prim, status, detail="": emits.append((ws, prim, status)),
    )

    # Tick 1 — baseline green → one emit.
    await svc._durable_memory_probe_tick()
    assert emits == [("ws-1", "memory", "green")]

    # Tick 2 — still green → NO new row (the anti-spam guarantee).
    await svc._durable_memory_probe_tick()
    assert len(emits) == 1

    # Tick 3 — durable store goes down → transition → one more emit.
    fake_client.health = AsyncMock(return_value={"healthy": False})
    await svc._durable_memory_probe_tick()
    assert emits[-1] == ("ws-1", "memory", "down")
    assert len(emits) == 2

    # Tick 4 — still down → no new row.
    await svc._durable_memory_probe_tick()
    assert len(emits) == 2


@pytest.mark.asyncio
async def test_probe_pings_store_every_tick(monkeypatch):
    # The health round-trip is the loud failure surface and must run on EVERY
    # tick, independent of the (transition-gated) primitive emit.
    svc = HeartbeatService()
    svc._scheduler = _fake_scheduler_with_ws("ws-1")
    fake_client = _install_durable(monkeypatch, healthy=True)
    monkeypatch.setattr(
        "services.heartbeat_service.emit_primitive_finding",
        lambda *a, **k: True,
    )

    await svc._durable_memory_probe_tick()
    await svc._durable_memory_probe_tick()
    assert fake_client.health.await_count == 2


@pytest.mark.asyncio
async def test_an_outage_is_one_error_in_the_log_and_the_recovery_one_line(monkeypatch, caplog):
    svc = HeartbeatService()  # no scheduler: what the log says never waits for a tile to update
    fake_client = _install_durable(monkeypatch, healthy=False)

    with caplog.at_level("INFO", logger="services.heartbeat_service"):
        for _ in range(3):
            await svc._durable_memory_probe_tick()
        assert [r.levelname for r in caplog.records] == ["ERROR"]

        fake_client.health = AsyncMock(return_value={"healthy": True})
        for _ in range(3):
            await svc._durable_memory_probe_tick()
        assert [r.levelname for r in caplog.records] == ["ERROR", "INFO"]

        fake_client.health = AsyncMock(return_value={"healthy": False})
        await svc._durable_memory_probe_tick()
        assert [r.levelname for r in caplog.records] == ["ERROR", "INFO", "ERROR"]


def test_daily_summary_no_fabricated_conversation_or_double_write():
    src = (
        Path(_orchestrator_root) / "services" / "heartbeat_service.py"
    ).read_text()
    # The fabricated "User: … / Assistant: …" heartbeat turn is gone.
    assert "Daily heartbeat summary request" not in src, (
        "the fabricated heartbeat conversation must be removed"
    )
    # The daily summary must not write the digest into the memory plane at all.
    assert "store_conversation(" not in src, (
        "heartbeat must not write the daily digest to L3 memory"
    )
    assert "store_short_term(" not in src, (
        "heartbeat must not write the daily digest to L2 memory"
    )
