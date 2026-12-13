"""Regression tests for ops and KPI reliability fixes:

1. ``GET /api/kpi/agent-performance`` reports ``tasks_completed`` from ``done`` (not ``total``)
   and exposes ``tasks_total`` alongside it.
2. ``alembic/env.py`` enables ``transaction_per_migration=True`` and sets a bounded PostgreSQL
   ``lock_timeout`` from ``ALEMBIC_LOCK_TIMEOUT_MS``.
3. ``SandboxReaperScheduler`` registers ``sandbox.reap_expired`` on the shared scheduler boot list.
4. Partner HTTP client safely decodes streaming ``gzip`` and ``deflate`` answers while blocking
   decompression bombs and unsupported encodings.
"""
from __future__ import annotations

import asyncio
import gzip
import importlib.util
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock
from uuid import uuid4

import httpx
import pytest

from config import config
import core.security.web_access as wa
from modules.tools.partner import client as partner_client
from modules.tools.partner.request import PartnerRefusal
from services import scheduler_boot
from services.sandbox import reaper as sandbox_reaper


class _ChunkStream(httpx.AsyncByteStream):
    """Yields raw bytes in small chunks to exercise live streaming decompression."""

    def __init__(self, payload: bytes, step: int = 32) -> None:
        self._payload = payload
        self._step = step

    async def __aiter__(self):
        for idx in range(0, len(self._payload), self._step):
            yield self._payload[idx:idx + self._step]


def _load_alembic_env(monkeypatch, *, run_online: bool = False):
    """Load ``orchestrator/alembic/env.py`` with a stubbed Alembic ``context``."""
    env_path = Path(__file__).resolve().parents[1] / "alembic" / "env.py"
    calls = {"configure": [], "begin_tx": 0, "run_migrations": 0}

    class _Tx:
        def __enter__(self):
            calls["begin_tx"] += 1
            return self

        def __exit__(self, *_exc):
            return False

    fake_ctx = NS(
        config=NS(config_file_name=None, config_ini_section="alembic", get_main_option=lambda _k: "",
                  get_section=lambda *_a: {}),
        is_offline_mode=lambda: not run_online,
        configure=lambda **kw: calls["configure"].append(kw),
        begin_transaction=lambda: _Tx(),
        run_migrations=lambda: calls.__setitem__("run_migrations", calls["run_migrations"] + 1),
    )
    import alembic
    monkeypatch.setattr(alembic, "context", fake_ctx)
    spec = importlib.util.spec_from_file_location("_test_alembic_env", env_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["_test_alembic_env"] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop("_test_alembic_env", None)
    return module, calls


# --- 1. KPI agent-performance ---------------------------------------------------------------

def test_agent_performance_reports_done_as_tasks_completed_and_exposes_total(monkeypatch):
    from api import kpi_api

    rows = [
        NS(assigned_agent_id=1, name="Ada", total=10, done=7, avg_sec=12.34),
        NS(assigned_agent_id=2, name="Bo", total=4, done=0, avg_sec=None),
        NS(assigned_agent_id=3, name="Skip", total=0, done=0, avg_sec=0),
    ]
    monkeypatch.setattr(kpi_api, "_get_agent_performance_rows", lambda db, ctx, since: rows)

    result = kpi_api.get_agent_performance(period="30d", ctx=NS(workspace_id=uuid4()), db=MagicMock())

    assert result["total_agents"] == 2
    by_name = {row["name"]: row for row in result["agents"]}
    assert by_name["Ada"]["tasks_completed"] == 7
    assert by_name["Ada"]["tasks_total"] == 10
    assert by_name["Ada"]["success_rate"] == 70.0
    assert by_name["Bo"]["tasks_completed"] == 0
    assert by_name["Bo"]["tasks_total"] == 4
    assert by_name["Bo"]["success_rate"] == 0.0


# --- 2. Alembic transaction_per_migration & lock_timeout ------------------------------------

def test_alembic_online_enables_transaction_per_migration_and_sets_pg_lock_timeout(monkeypatch):
    monkeypatch.setattr(config, "DATABASE_URL", "postgresql://user:pass@localhost/db")
    monkeypatch.setattr(config, "ALEMBIC_LOCK_TIMEOUT_MS", "7500")
    executed = []
    committed = []

    class _FakeConn:
        dialect = NS(name="postgresql")

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def execute(self, stmt):
            executed.append(str(stmt))

        def commit(self):
            committed.append(True)

    fake_engine = NS(connect=lambda: _FakeConn())
    import core.database.tls as db_tls
    monkeypatch.setattr(db_tls, "create_app_engine", lambda url, **kw: fake_engine)

    _mod, calls = _load_alembic_env(monkeypatch, run_online=True)

    assert executed == ["SET lock_timeout = '7500ms'"]
    assert committed == [True]
    assert calls["configure"][0]["transaction_per_migration"] is True
    assert calls["run_migrations"] == 1


def test_alembic_lock_timeout_skips_non_postgres_and_validates_env(monkeypatch):
    mod, _ = _load_alembic_env(monkeypatch, run_online=False)

    sqlite_conn = NS(dialect=NS(name="sqlite"), execute=MagicMock(), commit=MagicMock())
    mod._apply_postgres_lock_timeout(sqlite_conn)
    sqlite_conn.execute.assert_not_called()

    monkeypatch.setattr(config, "ALEMBIC_LOCK_TIMEOUT_MS", "0")
    pg_conn = NS(dialect=NS(name="postgresql"), execute=MagicMock(), commit=MagicMock())
    mod._apply_postgres_lock_timeout(pg_conn)
    pg_conn.execute.assert_not_called()

    monkeypatch.setattr(config, "ALEMBIC_LOCK_TIMEOUT_MS", "-5")
    with pytest.raises(ValueError, match="non-negative"):
        mod._lock_timeout_ms()

    monkeypatch.setattr(config, "ALEMBIC_LOCK_TIMEOUT_MS", "not-a-number")
    with pytest.raises(ValueError, match="non-negative integer"):
        mod._lock_timeout_ms()


# --- 3. Sandbox reaper scheduling -----------------------------------------------------------

def test_sandbox_reaper_is_registered_on_scheduler_boot_and_schedules_interval(monkeypatch):
    registered = [entry[1] for entry in scheduler_boot._BEFORE_SCHEDULED_TASKS]
    assert "SandboxReaperScheduler" in registered

    scheduled = []
    monkeypatch.setattr("core.jobs.schedules.schedule", lambda *a, **k: scheduled.append((a, k)))
    sched = sandbox_reaper.get_sandbox_reaper_scheduler()
    asyncio.run(sched.start(scheduler=NS()))

    assert len(scheduled) == 1
    args, _kwargs = scheduled[0]
    assert args[1] == sandbox_reaper.REAP_JOB_KIND
    assert args[2] == "platform"


# --- 4. Partner HTTP client streaming gzip/deflate + zip-bomb cap ---------------------------

def _patch_partner_transport(monkeypatch, handler):
    monkeypatch.setattr(config, "WEB_ACCESS_DENY", ())
    monkeypatch.setattr(wa, "_getaddrinfo", lambda host, port, proto=None: [(2, 1, 6, "", ("93.184.216.34", port))])
    sent = []

    def recording(req: httpx.Request) -> httpx.Response:
        sent.append(req)
        return handler(req)

    def factory(**kwargs):
        kwargs.pop("verify", None)
        return httpx.AsyncClient(transport=httpx.MockTransport(recording), **kwargs)

    monkeypatch.setattr(partner_client, "_async_client", factory)
    return sent


def _raw_deflate(data: bytes) -> bytes:
    comp = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    return comp.compress(data) + comp.flush()


@pytest.mark.parametrize("encoding, compress_fn", [
    ("gzip", gzip.compress),
    ("deflate", zlib.compress),
    ("deflate", _raw_deflate),
])
def test_partner_client_decodes_streaming_gzip_and_deflate(monkeypatch, encoding, compress_fn):
    expected = b'{"data": [{"id": "SO-1"}]}'
    compressed = compress_fn(expected)
    sent = _patch_partner_transport(
        monkeypatch,
        lambda _req: httpx.Response(200, headers={"content-encoding": encoding}, stream=_ChunkStream(compressed)),
    )

    answer = asyncio.run(partner_client.get("https://hub.partner.example/api/v1/orders", {}))

    assert answer.status_code == 200
    assert answer.body == expected
    assert "gzip" in sent[0].headers["accept-encoding"]


def test_partner_client_blocks_streaming_gzip_bomb_at_max_response_bytes(monkeypatch):
    monkeypatch.setattr(partner_client, "MAX_RESPONSE_BYTES", 2_000)
    # 200 KB of zeroes compresses down to < 400 bytes on the wire — a classic decompression bomb.
    bomb = gzip.compress(b"0" * 200_000)
    assert len(bomb) < 1_000
    _patch_partner_transport(
        monkeypatch,
        lambda _req: httpx.Response(200, headers={"content-encoding": "gzip"}, stream=_ChunkStream(bomb)),
    )

    with pytest.raises(PartnerRefusal) as refused:
        asyncio.run(partner_client.get("https://hub.partner.example/api/v1/orders", {}))

    assert refused.value.code == partner_client.RESPONSE_TOO_LARGE


def test_partner_client_rejects_corrupt_gzip_and_unsupported_encoding(monkeypatch):
    _patch_partner_transport(
        monkeypatch,
        lambda _req: httpx.Response(200, headers={"content-encoding": "gzip"}, stream=_ChunkStream(b"not-valid-gzip")),
    )
    with pytest.raises(PartnerRefusal) as corrupt:
        asyncio.run(partner_client.get("https://hub.partner.example/api/v1/orders", {}))
    assert corrupt.value.code == partner_client.UNREADABLE

    _patch_partner_transport(
        monkeypatch,
        lambda _req: httpx.Response(200, headers={"content-encoding": "zstd"}, stream=_ChunkStream(b"abc")),
    )
    with pytest.raises(PartnerRefusal) as unsupported:
        asyncio.run(partner_client.get("https://hub.partner.example/api/v1/orders", {}))
    assert unsupported.value.code == partner_client.UNREADABLE
