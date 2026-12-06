"""Zero-dependency Streamable HTTP MCP-Out client (PRD-295 Wave 2 · S2.1).

Built purely on ``httpx`` + ``core.security.web_access.resolve_outbound_async(url, purpose="mcp")``
and ``build_pinned_request()``:
- ``trust_env=False``, ``follow_redirects=False``, TLS verified
- 30 s per-call timeout, 1 MB response byte cap
- Supports both JSON and ``text/event-stream`` Streamable HTTP responses + ``Mcp-Session-Id``
- Strips ``icons`` fields on ``tools/list`` ingestion to eliminate schema bloat
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Dict, List, Mapping, Optional
from urllib.parse import urlparse

import httpx

from core.security.web_access import OutboundTarget, build_pinned_request, resolve_outbound_async

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = "2025-03-26"
TIMEOUT_SECONDS = 30.0
MAX_RESPONSE_BYTES = 1_000_000
USER_AGENT = "Automatos-MCP-Out/1.0"
_IDENTITY_ENCODINGS = ("", "identity")


class MCPClientError(RuntimeError):
    """Raised when an MCP-Out transport, SSRF, size, or JSON-RPC error occurs."""

    def __init__(self, code: str, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def strip_icons(obj: Any) -> Any:
    """Recursively remove ``icon`` / ``icons`` keys from MCP tool metadata/schemas."""
    if isinstance(obj, dict):
        return {k: strip_icons(v) for k, v in obj.items() if k not in ("icon", "icons")}
    if isinstance(obj, list):
        return [strip_icons(item) for item in obj]
    return obj


def _validate_endpoint_url(url: str) -> str:
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise MCPClientError("mcp_bad_url", "MCP server endpoint_url must be a valid https:// URL.")
    if parsed.username or parsed.password:
        raise MCPClientError("mcp_bad_url", "MCP server endpoint_url must not contain embedded credentials.")
    return cleaned


async def _read_capped(response: httpx.Response, max_bytes: int) -> bytes:
    chunks: List[bytes] = []
    received = 0
    async for chunk in response.aiter_bytes():
        received += len(chunk)
        if received > max_bytes:
            raise MCPClientError(
                "mcp_response_too_large",
                f"MCP response exceeded {max_bytes} bytes and was aborted.",
                response.status_code,
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _parse_sse_rpc(text: str, request_id: int) -> Dict[str, Any]:
    last_msg: Optional[Dict[str, Any]] = None
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload:
            continue
        try:
            parsed = json.loads(payload)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            last_msg = parsed
            if parsed.get("id") == request_id:
                return parsed
    if last_msg is not None:
        return last_msg
    raise MCPClientError("mcp_invalid_sse", "MCP SSE response contained no JSON-RPC payload.")


def _parse_rpc_body(content_type: str, raw: bytes, request_id: int) -> Dict[str, Any]:
    text = raw.decode("utf-8", errors="replace").strip()
    if "text/event-stream" in (content_type or "").lower():
        return _parse_sse_rpc(text, request_id)
    try:
        parsed = json.loads(text)
    except ValueError as exc:
        raise MCPClientError("mcp_invalid_json", f"MCP server returned invalid JSON: {exc}") from None
    if not isinstance(parsed, dict):
        raise MCPClientError("mcp_invalid_json", "MCP JSON-RPC payload must be an object.")
    return parsed


class McpClient:
    """Stateless-friendly Streamable HTTP MCP client over DNS-pinned HTTPS."""

    def __init__(
        self,
        endpoint_url: str,
        *,
        headers: Optional[Mapping[str, str]] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.endpoint_url = _validate_endpoint_url(endpoint_url)
        self.base_headers = dict(headers or {})
        self.transport = transport
        self.session_id: Optional[str] = None
        self._req_id = 0

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _request_headers(self, target: Optional[OutboundTarget]) -> Dict[str, str]:
        hdrs = {
            "User-Agent": USER_AGENT,
            "Accept": "application/json, text/event-stream",
            "Accept-Encoding": "identity",
            "Content-Type": "application/json",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
            **self.base_headers,
        }
        if self.session_id:
            hdrs["Mcp-Session-Id"] = self.session_id
        if target is not None and target.port != 443:
            hdrs["Host"] = f"{target.host}:{target.port}"
        return hdrs

    async def _send_rpc(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        req_id = self._next_id()
        body: Dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            body["params"] = params

        target: Optional[OutboundTarget] = None
        if self.transport is None:
            target = await resolve_outbound_async(self.endpoint_url, purpose="mcp", enforce_switch=False)
            if not target.ok or target.scheme != "https":
                raise MCPClientError("mcp_host_refused", f"MCP endpoint refused by outbound policy: {target.reason}")

        hdrs = self._request_headers(target)
        try:
            async with asyncio.timeout(TIMEOUT_SECONDS):
                client_kwargs: Dict[str, Any] = {
                    "follow_redirects": False,
                    "verify": True,
                    "trust_env": False,
                    "timeout": httpx.Timeout(TIMEOUT_SECONDS),
                }
                if self.transport is not None:
                    client_kwargs["transport"] = self.transport
                async with httpx.AsyncClient(**client_kwargs) as client:
                    if target is not None:
                        req = build_pinned_request(client, "POST", self.endpoint_url, target, headers=hdrs, json=body)
                    else:
                        req = client.build_request("POST", self.endpoint_url, headers=hdrs, json=body)
                    resp = await client.send(req, stream=True)
                    try:
                        return await self._decode_response(resp, req_id)
                    finally:
                        await resp.aclose()
        except MCPClientError:
            raise
        except (TimeoutError, httpx.TimeoutException):
            raise MCPClientError("mcp_timeout", "MCP server did not answer in time.") from None
        except httpx.HTTPError as exc:
            raise MCPClientError("mcp_unreachable", f"MCP server could not be reached ({type(exc).__name__}).") from None

    async def _decode_response(self, resp: httpx.Response, req_id: int) -> Dict[str, Any]:
        if 300 <= resp.status_code < 400:
            raise MCPClientError("mcp_redirect_refused", "MCP server returned a redirect, which is refused.", resp.status_code)
        if not 200 <= resp.status_code < 300:
            raise MCPClientError("mcp_http_error", f"MCP server returned HTTP {resp.status_code}.", resp.status_code)
        if (resp.headers.get("content-encoding") or "").strip().lower() not in _IDENTITY_ENCODINGS:
            raise MCPClientError("mcp_compressed", "MCP server sent a compressed response after identity was requested.")
        sid = resp.headers.get("mcp-session-id")
        if sid:
            self.session_id = sid.strip()
        raw = await _read_capped(resp, MAX_RESPONSE_BYTES)
        msg = _parse_rpc_body(resp.headers.get("content-type", ""), raw, req_id)
        if "error" in msg and msg["error"] is not None:
            err = msg["error"]
            detail = err.get("message") if isinstance(err, dict) else str(err)
            raise MCPClientError("mcp_rpc_error", f"MCP RPC error: {detail}")
        result = msg.get("result")
        return result if isinstance(result, dict) else {"value": result}

    async def initialize(self) -> Dict[str, Any]:
        """Run the MCP ``initialize`` handshake."""
        return await self._send_rpc(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "automatos", "version": "1.0.0"},
            },
        )

    async def list_tools(self) -> List[Dict[str, Any]]:
        """Call ``tools/list`` and strip all ``icons`` fields from returned tool schemas."""
        if not self.session_id:
            await self.initialize()
        result = await self._send_rpc("tools/list", {})
        raw_tools = result.get("tools")
        if not isinstance(raw_tools, list):
            return []
        cleaned = [strip_icons(t) for t in raw_tools if isinstance(t, dict) and t.get("name")]
        return cleaned

    async def call_tool(self, name: str, arguments: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """Invoke ``tools/call`` for one remote MCP tool."""
        if not self.session_id:
            await self.initialize()
        return await self._send_rpc(
            "tools/call",
            {"name": str(name), "arguments": dict(arguments or {})},
        )
