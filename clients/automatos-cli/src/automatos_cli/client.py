"""Thin Streamable HTTP JSON-RPC 2.0 client for ``POST /api/v1/mcp`` (PRD-302 §5.1)."""
from __future__ import annotations

import itertools
import json
import math
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional

import httpx

from automatos_cli import __version__
from automatos_cli.config import normalize_mcp_url, redact_secret, validate_api_key
from automatos_cli.errors import (
    ActionError,
    AuthError,
    PayloadTooLargeError,
    PermissionDeniedError,
    RouteUnavailableError,
    ToolResult,
    TransientError,
    TruncatedResponseError,
    WaitingApproval,
)

MAX_BODY_BYTES = 1024 * 1024
MAX_ARGUMENTS_CHARS = 8_000
MAX_WRITE_ARGUMENTS_CHARS = 200_000
MAX_CHAT_ARGUMENTS_CHARS = 100_000
TRUNCATION_SUFFIX = "\n…(truncated)"
SAFE_5XX_RETRY_TOOLS = frozenset({"find_action", "list_approvals", "get_approval"})
MAX_RETRIES = 3
MAX_RETRY_AFTER_SECONDS = 30.0
USER_AGENT = f"automatos-cli/{__version__}"
CLIENT_HEADER = f"cli/{__version__}"


def _parse_retry_after(header_val: Optional[str], attempt: int) -> float:
    if header_val:
        try:
            parsed = float(header_val)
            if math.isfinite(parsed):
                return min(max(parsed, 0.1), MAX_RETRY_AFTER_SECONDS)
        except ValueError:
            pass
    return min(float(2**attempt), MAX_RETRY_AFTER_SECONDS)


def _rpc_error_message(err: Any) -> str:
    if isinstance(err, Mapping) and err.get("message"):
        return str(err["message"])
    return str(err)


def _check_http_status(resp: httpx.Response, url: str, *, allow_5xx_retry: bool = True) -> None:
    code = resp.status_code
    if code == 401:
        raise AuthError("Authentication failed (401): missing or invalid server key.")
    if code == 403:
        raise PermissionDeniedError(
            "Access denied (403): token must be a server key holding the 'mcp:connect' scope."
        )
    if code in (404, 405):
        raise RouteUnavailableError(
            f"MCP endpoint unavailable ({code}) at {url}: either MCP_SERVER_ENABLED is off "
            "or this install predates PRD-299."
        )
    if code == 413:
        raise PayloadTooLargeError("Request rejected (413): payload exceeds server's 1 MiB limit.")
    if code == 429:
        raise TransientError("Rate limit exceeded (429).")
    if 300 <= code < 400:
        raise RouteUnavailableError(f"Unexpected redirect ({code}) from {url}; check your Automatos URL.")
    if code >= 500:
        note = "" if allow_5xx_retry else " The action may already have run; check before repeating."
        raise TransientError(f"Server error ({code}) from {url}.{note}")
    if code >= 400:
        raise ActionError(f"Unexpected HTTP {code} from {url}.")


def _extract_content_text(result_obj: Mapping[str, Any]) -> str:
    content = result_obj.get("content")
    if isinstance(content, list):
        parts = [item.get("text", "") for item in content if isinstance(item, Mapping) and "text" in item]
        if parts:
            return "\n".join(str(p) for p in parts)
    return json.dumps(result_obj, ensure_ascii=False)


def _detect_waiting(data: Any, fallback_action: str) -> Optional[WaitingApproval]:
    if not (isinstance(data, Mapping) and data.get("waiting_on_a_person") is True):
        return None
    approval_id = data.get("approval_id")
    if not isinstance(approval_id, int) or isinstance(approval_id, bool):
        return None
    return WaitingApproval(
        approval_id=approval_id,
        status=str(data.get("status") or "pending"),
        action=str(data.get("action") or fallback_action),
        message=str(data.get("message") or "A person must approve this in Studio before it runs."),
        payload=dict(data),
    )


def _parse_tool_result(rpc: Dict[str, Any], tool_name: str, *, allow_truncated: bool = False) -> ToolResult:
    if "error" in rpc:
        raise ActionError(f"Protocol error calling '{tool_name}': {_rpc_error_message(rpc['error'])}")
    result_obj = rpc.get("result")
    if not isinstance(result_obj, Mapping):
        raise ActionError(f"Malformed RPC result calling '{tool_name}'.")
    raw_text = _extract_content_text(result_obj)
    if result_obj.get("isError"):
        raise ActionError(raw_text or f"Action '{tool_name}' failed.")
    if raw_text.endswith(TRUNCATION_SUFFIX):
        if allow_truncated:
            return ToolResult(data=raw_text, raw_text=raw_text, raw_rpc=rpc)
        raise TruncatedResponseError(
            "Server truncated response at 40,000 characters. Ask for less (a smaller --limit or a "
            "narrower filter), or re-run with --raw."
        )
    try:
        data: Any = json.loads(raw_text)
    except ValueError:
        data = raw_text  # Legitimate plain-text tool output (PRD-302 §5.1)
    return ToolResult(data=data, raw_text=raw_text, raw_rpc=rpc, waiting=_detect_waiting(data, tool_name))


def _argument_bound_for(tool_name: str) -> int:
    if tool_name in SAFE_5XX_RETRY_TOOLS:
        return MAX_ARGUMENTS_CHARS
    if tool_name == "chat_with_agent":
        return MAX_CHAT_ARGUMENTS_CHARS
    return MAX_WRITE_ARGUMENTS_CHARS


class McpClient:
    """Stateless JSON-RPC 2.0 client for ``POST /api/v1/mcp``."""

    def __init__(
        self,
        url: str,
        api_key: str,
        *,
        timeout: float = 30.0,
        allow_insecure_http: bool = False,
        verbose: bool = False,
        transport: Optional[httpx.BaseTransport] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.url = normalize_mcp_url(url, allow_insecure_http=allow_insecure_http)
        self._api_key = validate_api_key(api_key)
        self.timeout = timeout
        self.verbose = verbose
        self._sleep = sleep_fn
        self._ids = itertools.count(1)
        self._client = httpx.Client(
            timeout=timeout,
            follow_redirects=False,
            transport=transport,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": USER_AGENT,
                "X-Automatos-Client": CLIENT_HEADER,
            },
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "McpClient":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _log(self, message: str) -> None:
        if self.verbose:
            sys.stderr.write(f"[automatos-cli] {redact_secret(message, self._api_key)}\n")

    def _encode_body(self, payload: Mapping[str, Any]) -> bytes:
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(raw) > MAX_BODY_BYTES:
            raise PayloadTooLargeError(
                f"Request body ({len(raw):,} bytes) exceeds server limit ({MAX_BODY_BYTES:,} bytes)."
            )
        return raw

    def _send_once(self, target_url: str, body: bytes, timeout: Optional[float]) -> httpx.Response:
        self._log(f"POST {target_url} ({len(body)} bytes)")
        effective_timeout = timeout if timeout is not None else self.timeout
        return self._client.post(target_url, content=body, timeout=effective_timeout)

    def _post_with_retries(
        self, target_url: str, body: bytes, *, allow_5xx_retry: bool, timeout: Optional[float],
    ) -> httpx.Response:
        for attempt in range(MAX_RETRIES + 1):
            try:
                resp = self._send_once(target_url, body, timeout)
            except httpx.TransportError as exc:
                if allow_5xx_retry and attempt < MAX_RETRIES:
                    self._sleep(_parse_retry_after(None, attempt))
                    continue
                raw_detail = "" if isinstance(exc, httpx.LocalProtocolError) else redact_secret(str(exc), self._api_key).strip()
                detail = raw_detail or type(exc).__name__
                sep = "" if detail.endswith((".", "!", "?")) else "."
                note = "" if allow_5xx_retry else " The action may already have run; check before repeating."
                raise TransientError(f"Network error contacting {target_url}: {detail}{sep}{note}") from exc
            if resp.status_code == 429 and attempt < MAX_RETRIES:
                self._sleep(_parse_retry_after(resp.headers.get("Retry-After"), attempt))
                continue
            if allow_5xx_retry and resp.status_code in (502, 503, 504) and attempt < MAX_RETRIES:
                self._sleep(_parse_retry_after(resp.headers.get("Retry-After"), attempt))
                continue
            return resp
        raise TransientError(f"Exhausted retries contacting {target_url}.")  # pragma: no cover

    def _rpc(
        self,
        method: str,
        params: Optional[Mapping[str, Any]] = None,
        *,
        query: Optional[str] = None,
        allow_5xx_retry: bool = False,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"jsonrpc": "2.0", "id": next(self._ids), "method": method}
        if params is not None:
            payload["params"] = dict(params)
        body = self._encode_body(payload)
        target_url = f"{self.url}?{query}" if query else self.url
        resp = self._post_with_retries(target_url, body, allow_5xx_retry=allow_5xx_retry, timeout=timeout)
        _check_http_status(resp, target_url, allow_5xx_retry=allow_5xx_retry)
        try:
            decoded = resp.json()
        except ValueError as exc:
            raise ActionError(f"Server returned non-JSON body ({resp.status_code}).") from exc
        if not isinstance(decoded, dict):
            raise ActionError("Server returned malformed JSON-RPC envelope.")
        return decoded

    def ping(self) -> Dict[str, Any]:
        """Verify reachability and server-key authentication."""
        rpc = self._rpc("ping", allow_5xx_retry=True)
        if "error" in rpc:
            raise ActionError(f"Ping failed: {_rpc_error_message(rpc['error'])}")
        return rpc.get("result") or {}

    def list_tools(self, *, all_tools: bool = False) -> List[Dict[str, Any]]:
        """List MCP tools callable by this server key (short list or ``?tools=all``)."""
        rpc = self._rpc("tools/list", query="tools=all" if all_tools else None, allow_5xx_retry=True)
        if "error" in rpc:
            raise ActionError(f"tools/list failed: {_rpc_error_message(rpc['error'])}")
        tools = (rpc.get("result") or {}).get("tools")
        return list(tools) if isinstance(tools, list) else []

    def call_tool(
        self,
        name: str,
        arguments: Optional[Mapping[str, Any]] = None,
        *,
        timeout: Optional[float] = None,
        allow_truncated: bool = False,
    ) -> ToolResult:
        """Invoke an MCP tool (route tool or offered action) with pre-flight bounds and safe retry."""
        args = dict(arguments or {})
        args_len = len(json.dumps(args, separators=(",", ":"), ensure_ascii=False))
        limit = _argument_bound_for(name)
        if args_len > limit:
            raise PayloadTooLargeError(
                f"Arguments for '{name}' ({args_len:,} chars) exceed server bound ({limit:,} chars)."
            )
        rpc = self._rpc(
            "tools/call",
            {"name": name, "arguments": args},
            allow_5xx_retry=name in SAFE_5XX_RETRY_TOOLS,
            timeout=timeout,
        )
        return _parse_tool_result(rpc, name, allow_truncated=allow_truncated)

    def find_action(
        self, query: str, *, limit: Optional[int] = None, allow_truncated: bool = False,
    ) -> ToolResult:
        """Search all actions this key may call via ``find_action``."""
        args: Dict[str, Any] = {"query": query}
        if limit is not None:
            args["limit"] = limit
        return self.call_tool("find_action", args, allow_truncated=allow_truncated)

    def run_action(
        self, action: str, params: Optional[Mapping[str, Any]] = None, *, allow_truncated: bool = False,
    ) -> ToolResult:
        """Run any offered action by name via ``run_action`` (or direct route tool if scoped)."""
        if action in ("list_approvals", "get_approval", "chat_with_agent", "find_action"):
            return self.call_tool(action, params or {}, allow_truncated=allow_truncated)
        return self.call_tool(
            "run_action", {"action": action, "params": dict(params or {})}, allow_truncated=allow_truncated,
        )


__all__ = [
    "CLIENT_HEADER",
    "MAX_ARGUMENTS_CHARS",
    "MAX_BODY_BYTES",
    "MAX_CHAT_ARGUMENTS_CHARS",
    "MAX_WRITE_ARGUMENTS_CHARS",
    "McpClient",
    "SAFE_5XX_RETRY_TOOLS",
    "TRUNCATION_SUFFIX",
    "USER_AGENT",
]
