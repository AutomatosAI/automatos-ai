"""Readiness security, data-governance, and reliability hardening regression suite.

Covers:
- GDPR Art. 5(1)(e) / Art. 17 memory archival retention: workspace-wide durable scroll,
  namespace-grouped deletion, purge-only default, and subject-tag / exchange exclusion.
- Agent http_request loopback and scheme refusal (including legacy IPv4, 0.0.0.0/8,
  embedded-IPv4 IPv6, and empty-scheme redirect hooks).
- SSH execution hardening: outbound policy enforcement, pinned-host / port / username
  binding on stored credentials, SSH credential type enforcement, dual-auth refusal,
  and workspace_id forwarding through UnifiedToolExecutor.
- Structured & console (text + JSON) log secret scrubbing without corrupting token counts.
- Workspace-scoped Redis embedding cache across DocumentManager and ActionSemanticIndex.
- Fail-closed defaults for EU AI Act Art. 5 generation guard, enterprise policy plane,
  and enterprise device pairing.
- Step-up authentication wiring on destructive/credential/admin routes.
- Deferred trial credit grant retry on interactive asks (concurrency-safe, error-isolated).
- Workspace-worker command substitution / background-& blocking, persistent SSH TOFU
  known_hosts, and K8s sandbox runner 404/terminated-pod handling + optional CA ConfigMap.
"""
from __future__ import annotations

import asyncio
import importlib
import importlib.util
import json
import logging
import os
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]

# Exported for the app-wide step-up wire pin in tests/test_prd261_c1_wire.py.
HARDENING_STEP_UP_ROUTES = {
    ("POST", "/api/v1/gdpr/erase"),
    ("POST", "/api/v1/gdpr/erase-subject"),
    ("POST", "/api/system-settings/bulk-update"),
    ("POST", "/api/system-settings/reset-to-defaults"),
    ("POST", "/api/admin/workspaces/{workspace_id}/pause"),
    ("POST", "/api/admin/workspaces/{workspace_id}/resume"),
    ("DELETE", "/api/admin/workspaces/{workspace_id}"),
    ("POST", "/api/admin/workspaces/{workspace_id}/purge"),
    ("POST", "/api/admin/workspaces/{workspace_id}/restore"),
    ("PUT", "/api/mcp-connectors/{name}"),
    ("DELETE", "/api/mcp-connectors/{name}"),
    ("POST", "/api/keys"),
    ("DELETE", "/api/keys/{key_id}"),
    ("PUT", "/api/keys/platform"),
    ("DELETE", "/api/keys/platform/{provider}"),
}


def _load_file_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Memory archival retention, namespace-scoped deletion, and subject exclusion
# ---------------------------------------------------------------------------


def test_memory_archival_scrolls_all_namespaces_and_deletes_by_owning_namespace(monkeypatch):
    from config import config
    import services.memory_archival_job as archival

    ws_id = str(uuid4())
    old_ts = (datetime.now(tz=timezone.utc) - timedelta(days=365)).isoformat()
    scoped_deletes = []
    l2_deleted_batches = []
    graph_imports = []

    class _FakeDurable:
        async def scroll_workspace(self, workspace_id: str):
            yield [
                ("mem-ws", {
                    "content": "aged workspace fact with author agent_id",
                    "created_at": old_ts,
                    "namespace": f"mem:{workspace_id}",
                    "subject_id": "user:12",
                    "metadata": {"agent_id": 7},
                }),
                ("mem-agent", {
                    "content": "aged agent fact",
                    "created_at": old_ts,
                    "namespace": f"mem:{workspace_id}:agent:7",
                    "metadata": {},
                }),
                ("mem-enduser", {
                    "content": "aged end user memory",
                    "created_at": old_ts,
                    "namespace": f"mem:{workspace_id}:end_user:eu-1",
                    "metadata": {},
                }),
            ]

    class _FakeMemoryService:
        _durable = _FakeDurable()

        async def delete_memories_scoped(self, memory_ids, user_id: str, workspace_id: str) -> bool:
            scoped_deletes.append((list(memory_ids), user_id, workspace_id))
            return True

    class _FakeGraphService:
        async def import_graph(self, **kwargs):
            graph_imports.append(kwargs)

    monkeypatch.setattr(config, "MEMORY_ARCHIVAL_PROMOTE_TO_GRAPH", False, raising=False)
    monkeypatch.setattr(archival, "_active_workspace_ids_sync", lambda: [ws_id])
    monkeypatch.setattr(
        archival,
        "_fetch_l2_archival_candidates_sync",
        lambda ws, thr, bs: [{"id": "l2-1", "content": "old exchange", "content_type": "exchange", "metadata": {}}],
    )
    monkeypatch.setattr(
        archival,
        "_delete_l2_rows_sync",
        lambda ws, ids: l2_deleted_batches.append((ws, list(ids))) or len(ids),
    )
    monkeypatch.setattr("modules.memory.unified_memory_service.get_unified_memory_service", lambda: _FakeMemoryService())
    monkeypatch.setattr("modules.knowledge.graph_service.get_graph_service", lambda: _FakeGraphService())

    summary = asyncio.run(archival.MemoryArchivalJob().run_once())
    assert summary["l2_archived"] == 1
    assert summary["l3_archived"] == 3
    assert summary["nodes_imported"] == 0
    assert summary["errors"] == 0
    assert graph_imports == []
    assert l2_deleted_batches == [(ws_id, ["l2-1"])]
    assert scoped_deletes == [
        (["mem-ws"], f"mem:{ws_id}", ws_id),
        (["mem-agent"], f"mem:{ws_id}:agent:7", ws_id),
        (["mem-enduser"], f"mem:{ws_id}:end_user:eu-1", ws_id),
    ]


def test_memory_archival_opt_in_graph_excludes_top_level_subject_end_user_and_exchanges(monkeypatch):
    from config import config
    import services.memory_archival_job as archival

    ws_id = str(uuid4())
    old_ts = (datetime.now(tz=timezone.utc) - timedelta(days=365)).isoformat()
    graph_imports = []

    class _FakeDurable:
        async def scroll_workspace(self, workspace_id: str):
            yield [
                ("mem-top-subject", {
                    "content": "Alice phone 555",
                    "created_at": old_ts,
                    "namespace": f"mem:{workspace_id}",
                    "subject_id": "user:99",
                    "metadata": {},  # subject_id is top-level ONLY (matches DurableMemoryStore.add)
                }),
                ("mem-owner", {
                    "content": "Private preference",
                    "created_at": old_ts,
                    "namespace": f"mem:{workspace_id}",
                    "metadata": {"owner": "user:42"},
                }),
                ("mem-enduser", {
                    "content": "Customer chat",
                    "created_at": old_ts,
                    "namespace": f"mem:{workspace_id}:end_user:cust-5",
                    "metadata": {},
                }),
                ("mem-org", {
                    "content": "Deploy window Tuesday",
                    "created_at": old_ts,
                    "namespace": f"mem:{workspace_id}",
                    "metadata": {},
                }),
            ]

    class _FakeMemoryService:
        _durable = _FakeDurable()

        async def delete_memories_scoped(self, memory_ids, user_id: str, workspace_id: str) -> bool:
            return user_id != f"mem:{workspace_id}:end_user:cust-5"  # simulate one namespace failure

    class _FakeGraphService:
        async def import_graph(self, **kwargs):
            graph_imports.append(kwargs)

    monkeypatch.setattr(config, "MEMORY_ARCHIVAL_PROMOTE_TO_GRAPH", True, raising=False)
    monkeypatch.setattr(archival, "_active_workspace_ids_sync", lambda: [ws_id])
    monkeypatch.setattr(
        archival,
        "_fetch_l2_archival_candidates_sync",
        lambda ws, thr, bs: [
            {"id": "l2-exch", "content": "Raw user exchange", "content_type": "exchange", "metadata": {}},
            {"id": "l2-summary", "content": "Recipe summary", "content_type": "recipe_summary", "metadata": {}},
        ],
    )
    monkeypatch.setattr(archival, "_delete_l2_rows_sync", lambda ws, ids: len(ids))
    monkeypatch.setattr("modules.memory.unified_memory_service.get_unified_memory_service", lambda: _FakeMemoryService())
    monkeypatch.setattr("modules.knowledge.graph_service.get_graph_service", lambda: _FakeGraphService())

    summary = asyncio.run(archival.MemoryArchivalJob().run_once())
    assert len(graph_imports) == 1
    node_ids = {n["id"] for n in graph_imports[0]["graph_data"]["nodes"]}
    assert node_ids == {"l2:l2-summary", "l3:mem-org"}
    assert summary["nodes_imported"] == 2
    assert summary["l3_archived"] == 3
    assert summary["errors"] == 1


# ---------------------------------------------------------------------------
# Agent http_request loopback and scheme refusal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "host",
    [
        "localhost",
        "localhost.localdomain",
        "sub.localhost",
        "127.0.0.1",
        "127.1",
        "2130706433",
        "0x7f000001",
        "0177.0.0.1",
        "0.0.0.0",
        "0.0.0.1",
        "::1",
        "::ffff:127.0.0.1",
        "::127.0.0.1",
        "64:ff9b::127.0.0.1",
        "2002:7f00:0001::",
    ],
)
def test_is_loopback_host_blocks_legacy_ipv4_zero_net_and_embedded_ipv6(host):
    from modules.tools.execution.http_hosts import is_loopback_host

    assert is_loopback_host(host) is True


@pytest.mark.parametrize("edition", ["local", "saas", "enterprise"])
@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:8000/api/admin/workspaces",
        "http://127.0.0.1:6379/",
        "http://127.0.0.2:8000/health",
        "http://[::1]:8000/health",
        "http://0.0.0.0:8000/health",
        "http://sub.localhost:8000/health",
        "file:///etc/passwd",
    ],
)
def test_http_request_refuses_loopback_and_non_http_schemes_by_default(monkeypatch, edition, url):
    from config import config
    from modules.tools.execution import exec_shell

    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    monkeypatch.setattr(config, "INTERNAL_API_HOSTNAME", "localhost")
    monkeypatch.setattr(config, "INTERNAL_FRONTEND_HOSTNAME", "localhost")
    monkeypatch.setattr(config, "AGENT_HTTP_ALLOW_LOOPBACK", False)

    res = asyncio.run(exec_shell.execute_http_request(None, "http_request", {"url": url}, agent_id=1))
    assert res["success"] is False


def test_refuse_hosts_off_the_list_rejects_empty_scheme():
    from modules.tools.execution.http_hosts import HostNotAllowed, refuse_hosts_off_the_list

    fake_req = SimpleNamespace(url=SimpleNamespace(scheme="", host="api.automatos.app"))
    with pytest.raises(HostNotAllowed):
        asyncio.run(refuse_hosts_off_the_list(fake_req))


# ---------------------------------------------------------------------------
# SSH outbound policy, stored credential binding, and workspace_id forwarding
# ---------------------------------------------------------------------------


def test_ssh_execute_blocks_private_loopback_imds_via_operator_host(monkeypatch):
    from config import config
    from modules.tools.execution import exec_shell

    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "OUTBOUND_PRIVATE_ALLOW", "")

    for host in ("127.0.0.1", "169.254.169.254", "10.0.0.5"):
        res = asyncio.run(
            exec_shell.execute_ssh(
                None,
                "ssh_execute",
                {"host": host, "command": "id", "password": "pw"},
                agent_id=1,
            )
        )
        assert res["success"] is False
        assert "outbound policy" in res["error"].lower()


def test_ssh_execute_enforces_stored_host_port_username_and_refuses_dual_auth(monkeypatch):
    from modules.tools.execution import exec_shell

    ws_id = uuid4()

    # Dual auth (both credential_id and inline password) refused
    res_dual = asyncio.run(
        exec_shell.execute_ssh(
            None,
            "ssh_execute",
            {"host": "bastion.example", "command": "id", "credential_id": 7, "password": "inline"},
            agent_id=1,
            workspace_id=ws_id,
        )
    )
    assert res_dual["success"] is False and "not both" in res_dual["error"].lower()

    # Stored credential without host refused
    monkeypatch.setattr(
        exec_shell,
        "_resolve_stored_ssh_credential",
        lambda ex, ws, cid, tn: ({"password": "pw", "private_key": None, "username": "ops", "host": None, "port": None}, None),
    )
    res_unpinned = asyncio.run(
        exec_shell.execute_ssh(
            None, "ssh_execute", {"host": "attacker.example", "command": "id", "credential_id": 7},
            agent_id=1, workspace_id=ws_id,
        )
    )
    assert res_unpinned["success"] is False and "pinned host" in res_unpinned["error"].lower()

    # Stored credential with host & default port (None -> 22) refuses host, port, and username mismatches
    monkeypatch.setattr(
        exec_shell,
        "_resolve_stored_ssh_credential",
        lambda ex, ws, cid, tn: ({"password": "pw", "private_key": None, "username": "ops", "host": "bastion.example", "port": None}, None),
    )
    for bad_params, expected_msg in (
        ({"host": "attacker.example", "command": "id", "credential_id": 7}, "pinned host"),
        ({"host": "bastion.example", "port": 2222, "command": "id", "credential_id": 7}, "pinned port"),
        ({"host": "bastion.example", "username": "root", "command": "id", "credential_id": 7}, "username"),
    ):
        res = asyncio.run(exec_shell.execute_ssh(None, "ssh_execute", bad_params, agent_id=1, workspace_id=ws_id))
        assert res["success"] is False and expected_msg in res["error"].lower()

    # Invalid port (string or bool) returns structured error instead of raising ValueError; empty stored port defaults to 22
    for bad_port in ("not-a-port", True):
        res_bad_port = asyncio.run(
            exec_shell.execute_ssh(
                None, "ssh_execute", {"host": "bastion.example", "port": bad_port, "command": "id", "password": "pw"},
                agent_id=1,
            )
        )
        assert res_bad_port["success"] is False and "port" in res_bad_port["error"].lower()
    bound, err = exec_shell._bind_stored_ssh_fields(
        {"command": "id"}, {"host": "bastion.example", "port": "", "username": "ops"}, "ssh_execute"
    )
    assert err is None and bound == ("bastion.example", 22, "ops")


def test_ssh_credential_lookup_fails_closed_without_workspace_and_rejects_non_ssh_types(monkeypatch):
    from core.credentials import service as cred_service
    from modules.tools.execution import exec_shell

    # Missing workspace_id must fail closed (never match None == None)
    fields, err = exec_shell._resolve_stored_ssh_credential(SimpleNamespace(db=None), None, 1, "ssh_execute")
    assert fields is None and err is not None and "not found" in err["error"].lower()

    ws_id = uuid4()

    class _FakeStore:
        def __init__(self, _db):
            pass

        def get_credential(self, cid):
            return SimpleNamespace(id=cid, workspace_id=ws_id, credential_type=SimpleNamespace(name="postgresql"))

        def get_decrypted_credential(self, cid, service_name=""):
            raise AssertionError("must not decrypt non-SSH credential")

    monkeypatch.setattr(cred_service, "CredentialStore", _FakeStore)
    fields, err = exec_shell._resolve_stored_ssh_credential(SimpleNamespace(db=None), ws_id, 5, "ssh_execute")
    assert fields is None and err is not None and "not an ssh credential" in err["error"].lower()


def test_unified_executor_forwards_workspace_id_to_execute_ssh(monkeypatch):
    from modules.tools.execution import exec_shell, unified_executor

    seen = {}

    async def _fake_ssh(executor, tool_name, parameters, agent_id, workspace_id=None, trace_id=None):
        seen["workspace_id"] = workspace_id
        return {"success": True}

    monkeypatch.setattr(exec_shell, "execute_ssh", _fake_ssh)
    ex = unified_executor.UnifiedToolExecutor.__new__(unified_executor.UnifiedToolExecutor)
    ws_id = uuid4()
    res = asyncio.run(ex._execute_ssh("ssh_execute", {"command": "id"}, agent_id=1, workspace_id=ws_id))
    assert res == {"success": True}
    assert seen["workspace_id"] == ws_id


# ---------------------------------------------------------------------------
# Structured & console log secret scrubbing (without corrupting token counts)
# ---------------------------------------------------------------------------


def test_logging_scrubs_secrets_across_relay_and_console_without_corrupting_token_counts():
    from core.monitoring.automatos_logging import (
        LogRelayHandler,
        _console_formatter,
        extract_error_info,
    )
    from core.monitoring.secret_scrubber import redact_log_secrets

    secret_jwt = ".".join(["eyJ" + "hbGciOiJIUzI1NiJ9", "eyJzdWIiOiJ1c2VyXzEyMyJ9", "sig1234567890"])
    secret_db = "postgresql://admin:s3cr3tP4ss!@db.internal:5432/prod"
    secret_key = "_".join(["ak", "srv", "1234567890abcdef"])
    secret_env = "CREDENTIAL_ENCRYPTION_KEY=fernetKeyValue123456 DB_PASSWORD=hunter2"
    secret_json = '{"Authorization": "Basic dXNlcjpwYXNz", "api_key": "k987654321"}'

    scrubbed_db = redact_log_secrets(secret_db)
    assert scrubbed_db == "postgresql://admin:[REDACTED]@db.internal:5432/prod"
    assert "fernetKeyValue123456" not in redact_log_secrets(secret_env)
    assert "hunter2" not in redact_log_secrets(secret_env)
    assert "dXNlcjpwYXNz" not in redact_log_secrets(secret_json)
    assert "k987654321" not in redact_log_secrets(secret_json)
    assert "eyJzdWIi" not in redact_log_secrets(f"Cookie: __session={secret_jwt}")

    try:
        raise RuntimeError(f"Dial failed {secret_db} with Bearer {secret_jwt} and {secret_key}")
    except RuntimeError:
        exc_info = sys.exc_info()

    record = logging.LogRecord(
        name="test.logger",
        level=logging.ERROR,
        pathname=__file__,
        lineno=42,
        msg=f"Request failed: {secret_env} {secret_json} db={secret_db}",
        args=(),
        exc_info=exc_info,
    )
    record.tokens_in = 1200
    record.tokens_out = 350
    record.api_key = "super-sensitive-value"
    record.custom_note = f"token={secret_key}"

    err = extract_error_info(record)
    assert err is not None
    assert "s3cr3tP4ss!" not in err["message"] and "s3cr3tP4ss!" not in err["traceback"]
    assert "eyJzdWIi" not in err["message"] and "eyJzdWIi" not in err["traceback"]

    handler = LogRelayHandler.__new__(LogRelayHandler)
    handler.service = "automatos-backend"
    handler.formatter = None
    entry = handler._format_entry(record)
    assert "fernetKeyValue123456" not in entry["message"]
    assert "s3cr3tP4ss!" not in entry["message"]
    assert entry["context"]["api_key"] == "[REDACTED]"
    assert entry["context"]["tokens_in"] == "1200"
    assert entry["context"]["tokens_out"] == "350"
    assert secret_key not in entry["context"]["custom_note"]

    # Console formatters (both text and json) also scrub messages and tracebacks
    text_out = _console_formatter("automatos-backend", "text").format(record)
    assert "s3cr3tP4ss!" not in text_out and "fernetKeyValue123456" not in text_out
    json_out = json.loads(_console_formatter("automatos-backend", "json").format(record))
    assert "s3cr3tP4ss!" not in json_out["message"] and "s3cr3tP4ss!" not in json_out["exception"]
    assert "eyJzdWIi" not in json_out["exception"]


def test_log_secret_scrubber_is_linear_time_under_adversarial_redos_inputs():
    import time
    from core.monitoring.secret_scrubber import redact_log_secrets

    # Verify edge-case redactions still work after bounding regex quantifiers
    assert redact_log_secrets("postgresql+asyncpg://admin:p4ss!@db:5432/app") == (
        "postgresql+asyncpg://admin:[REDACTED]@db:5432/app"
    )
    assert "val123" not in redact_log_secrets("_secret=val123 app.token=tok999")
    # Quoted secrets containing spaces, leading '&', or escaped quotes are redacted in full
    for raw, leak in (
        ('{"password": "&secret with spaces \\"inner\\""}', "with spaces"),
        ("{'api_key': '&leading amp val'}", "leading amp"),
    ):
        scrubbed = redact_log_secrets(raw)
        assert leak not in scrubbed and "[REDACTED]" in scrubbed

    adversarial = (
        "_" * 20_000,
        "-" * 20_000,
        "A" * 20_000,
        "a_" * 5_000 + " end",
        "x-automatos-" + "a-" * 5_000 + "x",
        "foo.bar-baz_" * 2_000 + " end",
        "https://" + "a" * 20_000 + ":foo",
        "eyJ" + "a" * 10_000 + ".eyJ" + "b" * 10_000 + "x",
        "eyJaaaaaaaa-" * 2_000,
        "-----BEGIN PRIVATE KEY-----" * 400,
    )
    t0 = time.perf_counter()
    for payload in adversarial:
        redact_log_secrets(payload)
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s < 0.25, f"log secret scrubber regressed to slow backtracking: {elapsed_s:.3f}s"

    # Also verify all 4 standalone service copies stay ReDoS-safe and scrub asyncpg URLs
    for rel in (
        "services/shared/automatos_logging.py",
        "services/media-render/automatos_logging.py",
        "services/voice-tts/automatos_logging.py",
    ):
        mod = _load_file_module(f"redos_{Path(rel).parent.name}", _REPO_ROOT / rel)
        assert mod.redact_log_secrets("postgresql+asyncpg://u:pw@h/d") == "postgresql+asyncpg://u:[REDACTED]@h/d"
        t1 = time.perf_counter()
        for payload in adversarial[:4]:
            mod.redact_log_secrets(payload)
        assert (time.perf_counter() - t1) < 0.25, rel


# ---------------------------------------------------------------------------
# Workspace-scoped embedding cache (CacheService + ActionSemanticIndex)
# ---------------------------------------------------------------------------


def test_embedding_cache_and_action_index_scope_user_queries_by_workspace_id():
    from config import config
    from core.cache.service import CacheService
    from modules.tools.discovery.action_semantic_index import ActionSemanticIndex

    stored = {}
    ttls = {}

    class _FakePipe:
        def set(self, k, v, ex=None):
            stored[k] = v
            ttls[k] = ex

        def execute(self):
            return []

    class _FakeRedis:
        def get(self, k):
            return stored.get(k)

        def set(self, k, v, ex=None):
            stored[k] = v
            ttls[k] = ex

        def mget(self, keys):
            return [stored.get(k) for k in keys]

        def pipeline(self):
            return _FakePipe()

    cache = CacheService(_FakeRedis())
    cache.set_embedding("quarterly revenue", [0.1, 0.2], model="bedrock:v2:1024", workspace_id="ws-a")
    assert cache.get_embedding("quarterly revenue", model="bedrock:v2:1024", workspace_id="ws-a") == [0.1, 0.2]
    assert cache.get_embedding("quarterly revenue", model="bedrock:v2:1024", workspace_id="ws-b") is None
    assert cache.get_embedding("quarterly revenue", model="bedrock:v2:1024") is None
    assert all(ttl == config.EMBEDDING_CACHE_TTL_SECONDS for ttl in ttls.values())

    # ActionSemanticIndex._embed_query_bounded scopes cached live queries per workspace_id
    embeds = {"calls": 0}

    class _FakeEmbedder:
        async def generate_embedding(self, text: str):
            embeds["calls"] += 1
            return [float(embeds["calls"]), 0.5]

    idx = ActionSemanticIndex.__new__(ActionSemanticIndex)
    idx._cache = cache
    idx._embedding_manager = _FakeEmbedder()

    v1, hit1, _ = asyncio.run(idx._embed_query_bounded("show secret deal", "m1", 5.0, workspace_id="ws-a"))
    v2, hit2, _ = asyncio.run(idx._embed_query_bounded("show secret deal", "m1", 5.0, workspace_id="ws-b"))
    v3, hit3, _ = asyncio.run(idx._embed_query_bounded("show secret deal", "m1", 5.0, workspace_id="ws-a"))
    assert hit1 is False and hit2 is False and hit3 is True
    assert v1 == v3 and v1 != v2
    assert embeds["calls"] == 2


# ---------------------------------------------------------------------------
# Enterprise fail-closed defaults (including blank/typo policy plane values)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw_policy", [None, "", "   ", "destuctive"])
def test_enterprise_defaults_fail_closed_for_policy_plane_pairing_and_guard(monkeypatch, raw_policy):
    env_snapshot = dict(os.environ)
    saved_cfg = sys.modules.get("config")
    try:
        monkeypatch.setenv("AUTH_EDITION", "enterprise")
        if raw_policy is None:
            monkeypatch.delenv("AUTOMATOS_POLICY_PLANE", raising=False)
        else:
            monkeypatch.setenv("AUTOMATOS_POLICY_PLANE", raw_policy)
        monkeypatch.delenv("ENTERPRISE_DEVICE_PAIRING", raising=False)
        monkeypatch.setenv("GENERATION_GUARD_READ_ENABLED", "on")
        monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **kw: False)
        sys.modules.pop("config", None)
        import config as fresh_cfg

        importlib.reload(fresh_cfg)
        assert fresh_cfg.config.POLICY_PLANE_MODE == "destructive"
        assert fresh_cfg.config.POLICY_PLANE_ENABLED is True
        assert fresh_cfg.config.ENTERPRISE_DEVICE_PAIRING == "false"
        assert fresh_cfg.config.GENERATION_GUARD_READ_ENABLED is True
    finally:
        os.environ.clear()
        os.environ.update(env_snapshot)
        if saved_cfg is not None:
            sys.modules["config"] = saved_cfg
        else:
            sys.modules.pop("config", None)


# ---------------------------------------------------------------------------
# Deferred trial grant retry (interactive-only, concurrency- & error-safe)
# ---------------------------------------------------------------------------


def test_deferred_trial_retries_on_interactive_ask_and_handles_races_and_errors(monkeypatch):
    from config import config
    from services.credits import gate, routing, trial

    ws_id = uuid4()
    granted = []
    commits = []
    rollbacks = []

    class _FakeDb:
        def execute(self, sql, params=None):
            return SimpleNamespace(fetchone=lambda: (42,))

        def commit(self):
            commits.append(True)

        def rollback(self):
            rollbacks.append(True)

        def close(self):
            pass

    monkeypatch.setattr(config, "TRIAL_ENABLED", True)
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: _FakeDb())
    monkeypatch.setattr("services.credits.caps.cap_left", lambda db, ws: None)
    monkeypatch.setattr(trial, "grant_trial", lambda db, w, *, owner_id, email=None: granted.append((w, owner_id)) or 500)

    def _fake_funding(db, workspace_id, *, background=False):
        spendable = 500 if (not background and granted) else 0
        buckets = () if background else ("trial",)
        return routing.Funding(routing.FUNDED_BY_CREDITS, buckets, spendable, own_keys_plan=True)

    monkeypatch.setattr(gate, "workspace_funding", _fake_funding)

    # Background and untracked (state=None) calls must never trigger deferred trial grants
    for state in (SimpleNamespace(background=True, checked=False), None):
        with pytest.raises(routing.CreditsExhaustedError):
            gate._check_balance(ws_id, state)
    assert granted == []

    # Interactive ask grants deferred trial, commits, and succeeds
    ask_state = gate.asks.AskState(ask_id="ask-1", lane="chat", workspace_id=str(ws_id), background=False)
    gate._check_balance(ws_id, ask_state)
    assert granted == [(ws_id, 42)] and commits == [True] and ask_state.budget_credits == 500

    # Concurrent race where grant_trial returns None rolls back and still re-reads newly committed balance
    monkeypatch.setattr(trial, "maybe_grant_deferred_trial", lambda db, w: None)
    race_state = gate.asks.AskState(ask_id="ask-2", lane="chat", workspace_id=str(ws_id), background=False)
    reads = {"n": 0}

    def _race_funding(db, workspace_id, *, background=False):
        reads["n"] += 1
        return routing.Funding(routing.FUNDED_BY_CREDITS, ("trial",), 0 if reads["n"] == 1 else 500)

    monkeypatch.setattr(gate, "workspace_funding", _race_funding)
    gate._check_balance(ws_id, race_state)
    assert rollbacks == [True] and race_state.budget_credits == 500


# ---------------------------------------------------------------------------
# Workspace-worker command policy, persistent SSH TOFU, and K8s runner 404/CA
# ---------------------------------------------------------------------------


def test_workspace_worker_command_policy_blocks_substitution_and_background_chaining(monkeypatch):
    worker_dir = str(_REPO_ROOT / "services" / "workspace-worker")
    monkeypatch.setattr(sys, "path", [worker_dir, *sys.path])
    policy = _load_file_module("hardening_command_policy", _REPO_ROOT / "services" / "workspace-worker" / "command_policy.py")
    for blocked in ("echo $(id)", "cat $(which python)", "diff <(ls /etc) <(ls /)", "echo hi >(cat)"):
        assert any(r.search(blocked) for r in policy.BLOCKED_RE), blocked
    assert not any(r.search("echo ${HOME}/file.txt") for r in policy.BLOCKED_RE)

    import executor as worker_exec
    split = worker_exec.WorkspaceToolExecutor._split_command_segments
    assert len(split("echo ok & nc attacker 4444")) == 2
    assert len(split("pytest -q 2>&1")) == 1
    assert split("grep -c 'Gull & Anchor' documents/orders.csv") == ["grep -c 'Gull & Anchor' documents/orders.csv"]
    assert split('echo "a & b; c"') == ['echo "a & b; c"']


def test_workspace_worker_ssh_uses_tofu_and_preserves_known_hosts_across_credential_cleanup(monkeypatch, tmp_path):
    for rel in (
        "services/workspace-worker/executor.py",
        "services/workspace-worker/sandbox_git_host.py",
        "services/workspace-worker/workspace_manager.py",
    ):
        src = (_REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "StrictHostKeyChecking=no" not in src and "StrictHostKeyChecking no" not in src, rel
        assert "accept-new" in src, rel

    worker_dir = str(_REPO_ROOT / "services" / "workspace-worker")
    monkeypatch.setattr(sys, "path", [worker_dir, *sys.path])
    for mod_name in ("worker_config", "workspace_manager"):
        monkeypatch.delitem(sys.modules, mod_name, raising=False)
    import workspace_manager

    for runner_url in ("", "http://sandbox-runner"):
        monkeypatch.setenv("SANDBOX_RUNNER_URL", runner_url)
        ws = workspace_manager.WorkspaceManager(str(uuid4()), str(tmp_path))
        ws.ensure_workspace_exists()
        ws.inject_credentials("task-1", {"ssh_private_key": "fake-key", "git_name": "Auto"})

        ssh_config = (ws.credentials_root / ".ssh" / "config").read_text(encoding="utf-8")
        assert f"UserKnownHostsFile {ws.ssh_known_hosts_path}" in ssh_config
        assert "StrictHostKeyChecking accept-new" in ssh_config

        ws.ssh_known_hosts_path.write_text("github.com ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAA\n", encoding="utf-8")
        ws.cleanup_task("task-1", clear_credentials=True)

        assert not (ws.credentials_root / ".ssh").exists()
        assert ws.ssh_known_hosts_path.read_text(encoding="utf-8").startswith("github.com ")


def test_k8s_sandbox_runner_maps_wsclient_404_and_completed_pod_400_and_optional_ca(monkeypatch):
    from tests.helpers_sandbox_runner import load_runner_module

    bridge_mod = load_runner_module("k8s_exec_bridge")
    k8s_mod = load_runner_module("k8s_backend")

    # K8sRunnerConfig.from_env defaults ca_bundle_configmap to None so pods don't hang on missing ConfigMap
    monkeypatch.delenv("SANDBOX_GIT_PROXY_CA_CONFIGMAP", raising=False)
    assert k8s_mod.K8sRunnerConfig.from_env().ca_bundle_configmap is None
    monkeypatch.setenv("SANDBOX_GIT_PROXY_CA_CONFIGMAP", "corp-git-ca")
    assert k8s_mod.K8sRunnerConfig.from_env().ca_bundle_configmap == "corp-git-ca"

    class _WrappedWS404(Exception):
        status = 0
        reason = "Handshake status 404 Not Found"

    class _CompletedPod400(Exception):
        status = 0
        reason = "Handshake status 400 Bad Request - cannot exec into a container in a completed pod"

    for exc in (_WrappedWS404("404"), _CompletedPod400("400")):
        fake_stream = types.ModuleType("kubernetes.stream")
        fake_stream.stream = lambda *a, _e=exc, **kw: (_ for _ in ()).throw(_e)
        monkeypatch.setitem(sys.modules, "kubernetes.stream", fake_stream)
        with pytest.raises(bridge_mod.SandboxSessionNotFound):
            bridge_mod._default_pod_exec("automatos-sandboxes", "sbx-gone", ["echo", "hi"], v1_api=MagicMock())

    # Generation-aware tracker forget ignores stale 404s after a session has been recreated
    limits_mod = load_runner_module("session_limits")
    tracker = limits_mod.WorkspaceSessionTracker(limits_mod.RunnerLimits(max_workspace_sessions=2))
    g1 = tracker.admit("ws-1")
    g2 = tracker.admit("ws-1")
    assert g2 > g1
    tracker.forget("ws-1", expected_generation=g1)
    assert tracker.live_count() == 1 and tracker.generation("ws-1") == g2
    tracker.forget("ws-1", expected_generation=g2)
    assert tracker.live_count() == 0
