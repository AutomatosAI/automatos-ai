"""EXP-010 (IDEA-033) local spike: live loopback AI Gateway proxy, attribution headers, and lock enforcement."""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List

import httpx
import pytest

from core import editions
from core.edition_start_up import EditionNotReady
from core.llm.ai_gateway_lock import AttributionContext, build_attribution_headers, validate_ai_gateway_lock
from core.llm.model_policy_install import AI_GATEWAY, validate_install_model_settings


def test_ai_gateway_lock_validation_rejects_non_https_and_accepts_enterprise_config():
    ent_caps = editions.capabilities_for(editions.EDITION_ENTERPRISE)
    valid_env = {
        "ENTERPRISE_LLM_PROVIDER": AI_GATEWAY,
        "ENTERPRISE_AI_GATEWAY_URL": "https://foundry-gw.bank.internal/openai/v1",
        "ENTERPRISE_AI_GATEWAY_MCP_URL": "https://foundry-gw.bank.internal/mcp",
        "ENTERPRISE_AI_GATEWAY_AUTH_MODE": "managed_identity",
        "ENTERPRISE_ALLOWED_MODELS": "gpt-5-mini,claude-sonnet-4-6",
        "ENTERPRISE_DEFAULT_MODEL": "gpt-5-mini",
    }
    validate_install_model_settings(ent_caps, valid_env)
    cfg = validate_ai_gateway_lock(valid_env)
    assert cfg.base_url == "https://foundry-gw.bank.internal/openai/v1"
    assert cfg.mcp_base_url == "https://foundry-gw.bank.internal/mcp"

    # Non-HTTPS off loopback fails startup loudly.
    bad_http = {**valid_env, "ENTERPRISE_AI_GATEWAY_URL": "http://gateway.bank.internal/v1"}
    with pytest.raises(EditionNotReady, match="https://"):
        validate_install_model_settings(ent_caps, bad_http)

    # Embedded credentials in URL fail startup loudly.
    bad_creds = {**valid_env, "ENTERPRISE_AI_GATEWAY_URL": "https://user:pass@gateway.bank.internal/v1"}
    with pytest.raises(EditionNotReady, match="embedded credentials"):
        validate_install_model_settings(ent_caps, bad_creds)


def test_live_loopback_ai_gateway_receives_100pct_llm_and_mcp_attribution_with_low_latency():
    seen: List[Dict[str, Any]] = []

    class _GatewayHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
            payload = {"id": "chatcmpl-1", "choices": [{"message": {"content": "ok"}}]} if self.path.endswith("/chat/completions") else {"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *_args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _GatewayHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        cfg = validate_ai_gateway_lock({
            "ENTERPRISE_LLM_PROVIDER": AI_GATEWAY,
            "ENTERPRISE_AI_GATEWAY_URL": f"http://127.0.0.1:{port}/v1",
            "ENTERPRISE_AI_GATEWAY_MCP_URL": f"http://127.0.0.1:{port}/mcp",
            "ENTERPRISE_ALLOWED_MODELS": "gpt-5-mini",
            "ENTERPRISE_DEFAULT_MODEL": "gpt-5-mini",
        })
        tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
        headers = build_attribution_headers(
            AttributionContext(
                workspace_id="ws-payments",
                agent_id="agent-warroom-kube",
                role="war_room_specialist",
                actor_id="user:42\r\ninjected",  # CRLF must be stripped!
                traceparent=tp,
            )
        )
        assert "\r" not in headers["X-Automatos-Actor"] and "\n" not in headers["X-Automatos-Actor"]

        latencies_ms: List[float] = []
        with httpx.Client(timeout=5.0) as client:
            for _ in range(5):
                t0 = time.perf_counter()
                r_llm = client.post(f"{cfg.base_url}/chat/completions", json={"model": "gpt-5-mini"}, headers=headers)
                r_mcp = client.post(cfg.mcp_base_url, json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, headers=headers)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                assert r_llm.status_code == 200 and r_mcp.status_code == 200

        assert len(seen) == 10
        for rec in seen:
            assert rec["headers"]["x-automatos-workspace"] == "ws-payments"
            assert rec["headers"]["x-automatos-agent"] == "agent-warroom-kube"
            assert rec["headers"]["x-automatos-role"] == "war_room_specialist"
            assert rec["headers"]["x-automatos-actor"] == "user:42injected"
            assert rec["headers"]["traceparent"] == tp
        assert max(latencies_ms) < 100.0
    finally:
        server.shutdown()
        server.server_close()
