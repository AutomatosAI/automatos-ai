"""One OpenAI SDK client per key and address, shared by the clients that speak its protocol.

OpenAI, Azure, Grok and every OpenAI-compatible provider (OpenRouter, NVIDIA, DeepSeek, your own
model server) call through the ``openai`` SDK. A provider object is built per ``LLMManager``, so
each built an SDK client with an empty connection pool, and its first call paid for a new TLS
connection. With ``LLM_CLIENT_REUSE`` on they ask ``shared_clients`` for the client kept for the
same arguments, as the Anthropic client does.

A client built on an ``http_client`` of its own is never shared: that is how a call to an address a
workspace saved is held to that address and its limits (``byok_endpoint.pinned_kwargs``).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Hashable, Optional, Tuple

from config import config

from .shared_clients import shared_client

# How long a client is kept, as the Anthropic ones are.
KEEP_SECONDS = 300.0
# The SDK's own pool numbers (openai DEFAULT_CONNECTION_LIMITS), kept when
# LLM_CLIENT_KEEPALIVE_SECONDS lengthens the pool's idle time.
_POOL_CONNECTIONS = 1000
_POOL_KEPT_ALIVE = 100


def _frozen(value: Any) -> Hashable:
    """A client argument as part of the store's key: a dict of headers as its sorted items."""
    return tuple(sorted(value.items())) if isinstance(value, dict) else value


def _client_key(arguments: Dict[str, Any], credential: Optional[str]) -> Tuple[Hashable, ...]:
    """What two providers must have in common to share a client: every argument it is built with."""
    named = {**arguments, "api_key": credential or arguments.get("api_key")}
    return tuple((name, _frozen(named[name])) for name in sorted(named))


def _with_keepalive(arguments: Dict[str, Any], keepalive: float) -> Dict[str, Any]:
    if keepalive <= 0:
        return arguments
    import httpx2
    from openai import DefaultHttpxClient

    limits = httpx2.Limits(max_connections=_POOL_CONNECTIONS, max_keepalive_connections=_POOL_KEPT_ALIVE,
                           keepalive_expiry=keepalive)
    return {**arguments, "http_client": DefaultHttpxClient(limits=limits)}


def openai_client(sdk: Callable[..., Any], *, credential: Optional[str] = None, **arguments: Any) -> Any:
    """``sdk(**arguments)``, or with ``LLM_CLIENT_REUSE`` on the client kept for the same arguments.
    Never close it: it may be shared.

    ``credential`` names an ``api_key`` that is a function giving a token (Azure's workload
    identity): a new one is made every time, and they all give the same install's token."""
    if not config.LLM_CLIENT_REUSE or "http_client" in arguments:
        return sdk(**arguments)
    keepalive = config.LLM_CLIENT_KEEPALIVE_SECONDS

    def build() -> Any:
        return sdk(**_with_keepalive(arguments, keepalive))

    return shared_client(build, sdk, keepalive, *_client_key(arguments, credential), keep_seconds=KEEP_SECONDS)


__all__ = ["KEEP_SECONDS", "openai_client"]
