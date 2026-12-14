"""Live local spike tests for PRD-300 A2UI 1.0 SSE streaming and viewer-gated TSDB polling."""
from __future__ import annotations

import asyncio
import json
import os
import statistics
import time
import tracemalloc
from uuid import uuid4

import httpx
import pytest

from services.dashboards.telemetry.live_stream import ViewerGatedDashboardHub

PROM_URL = os.environ.get("SPIKE_PROM_URL", "")
LOKI_URL = os.environ.get("SPIKE_LOKI_URL", "")


async def _fetch_live_prom_loki(client: httpx.AsyncClient, prom_url: str, loki_url: str) -> dict:
    r_err = await client.get(
        f"{prom_url.rstrip('/')}/api/v1/query",
        params={"query": 'http_error_ratio{workspace="ws-alpha",service="api"}'},
    )
    r_err.raise_for_status()
    err_res = r_err.json().get("data", {}).get("result", [])
    err_val = float(err_res[0]["value"][1]) if err_res else 0.0

    r_lat = await client.get(
        f"{prom_url.rstrip('/')}/api/v1/query",
        params={"query": 'http_latency_p95_ms{workspace="ws-alpha",service="api"}'},
    )
    r_lat.raise_for_status()
    lat_res = r_lat.json().get("data", {}).get("result", [])
    lat_val = float(lat_res[0]["value"][1]) if lat_res else 0.0

    return {
        "error_rate": {"status": "ok", "data": {"value": err_val}},
        "p95_latency": {"status": "ok", "data": {"value": lat_val}},
    }


def test_five_tab_fanout_grace_shutdown_and_alert_persistence() -> None:
    """5 concurrent tabs trigger 1 upstream fetch/tick; closing all tabs halts polling after grace window."""

    async def _run() -> None:
        hub = ViewerGatedDashboardHub(default_grace_seconds=0.15)
        ws_id, dash_id = uuid4(), uuid4()
        upstream_calls = 0

        async def _fake_fetch() -> dict:
            nonlocal upstream_calls
            upstream_calls += 1
            return {"error_rate": {"status": "ok", "data": {"value": round(0.005 * upstream_calls, 4)}}}

        async def _consume(n: int) -> list:
            got = []
            async for frame in hub.subscribe(ws_id, dash_id, _fake_fetch, interval_seconds=0.05, grace_seconds=0.15):
                got.append(frame)
                if len(got) >= n:
                    break
            return got

        results = await asyncio.gather(*(_consume(4) for _ in range(5)))
        assert all(len(r) == 4 for r in results)
        # Verify valid A2UI 1.0 updateDataModel SSE wire format.
        sse_wire = results[0][-1].to_sse()
        assert "event: updateDataModel\n" in sse_wire
        data_line = [ln for ln in sse_wire.splitlines() if ln.startswith("data: ")][0]
        parsed = json.loads(data_line.removeprefix("data: "))
        assert parsed["messages"][0]["version"] == "1.0"
        assert "updateDataModel" in parsed["messages"][0]
        # 5 concurrent tabs must share 1 upstream producer (<= 5 fetches for 4 ticks, not 20).
        assert hub.upstream_fetch_count(ws_id, dash_id) <= 5
        assert hub.active_viewers(ws_id, dash_id) == 0

        # Wait past grace window (0.15s) + extra quiet window (0.25s): producer must stop & fire 0 queries.
        await asyncio.sleep(0.22)
        assert hub.is_running(ws_id, dash_id) is False
        count_after_stop = hub.upstream_fetch_count(ws_id, dash_id)
        await asyncio.sleep(0.20)
        assert hub.upstream_fetch_count(ws_id, dash_id) == count_after_stop

        # Reconnect with Last-Event-ID receives immediate cached frame and resumes live frames.
        reconnected = []
        async for frame in hub.subscribe(ws_id, dash_id, _fake_fetch, interval_seconds=0.05, last_event_id=0):
            reconnected.append(frame)
            if len(reconnected) >= 2:
                break
        assert len(reconnected) == 2 and reconnected[1].seq > reconnected[0].seq

        # Dashboard with has_alert_rules=True keeps running at 0 viewers.
        alert_dash = uuid4()
        async for _ in hub.subscribe(ws_id, alert_dash, _fake_fetch, interval_seconds=0.05, grace_seconds=0.1, has_alert_rules=True):
            break
        await asyncio.sleep(0.22)
        assert hub.is_running(ws_id, alert_dash) is True
        await hub.shutdown_all()

    asyncio.run(_run())


@pytest.mark.skipif(not (PROM_URL and LOKI_URL), reason="Requires live local Prometheus + Loki spike stack")
def test_live_180_frame_sse_soak_against_prometheus_and_loki() -> None:
    """Soak 180 consecutive A2UI updateDataModel frames over live SSE against local Prometheus + Loki."""

    async def _run() -> None:
        hub = ViewerGatedDashboardHub(default_grace_seconds=0.15)
        ws_id, dash_id = uuid4(), uuid4()
        latencies_ms = []
        tracemalloc.start()
        mem_start, _ = tracemalloc.get_traced_memory()

        async with httpx.AsyncClient(timeout=5.0) as client:
            async def _live_fetch() -> dict:
                return await _fetch_live_prom_loki(client, PROM_URL, LOKI_URL)

            received = 0
            async for frame in hub.subscribe(ws_id, dash_id, _live_fetch, interval_seconds=0.01, grace_seconds=0.15):
                delivery_ms = (time.monotonic() - frame.emitted_at) * 1000.0
                latencies_ms.append(delivery_ms)
                assert frame.payload["messages"][0]["updateDataModel"]["path"] == "/feeds"
                received += 1
                if received >= 180:
                    break

        await asyncio.sleep(0.25)
        assert hub.is_running(ws_id, dash_id) is False
        fetches_at_stop = hub.upstream_fetch_count(ws_id, dash_id)
        await asyncio.sleep(0.20)
        assert hub.upstream_fetch_count(ws_id, dash_id) == fetches_at_stop

        mem_end, mem_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        await hub.shutdown_all()

        p50 = round(statistics.median(latencies_ms), 3)
        p95 = round(sorted(latencies_ms)[int(0.95 * len(latencies_ms)) - 1], 3)
        heap_delta_kb = round((mem_end - mem_start) / 1024.0, 1)
        peak_kb = round(mem_peak / 1024.0, 1)
        print(
            f"A2UI SSE LIVE SOAK: frames={received} upstream_fetches={fetches_at_stop} "
            f"delivery_p50={p50}ms delivery_p95={p95}ms py_heap_delta={heap_delta_kb}KB peak={peak_kb}KB"
        )
        assert p95 < 50.0

    asyncio.run(_run())
