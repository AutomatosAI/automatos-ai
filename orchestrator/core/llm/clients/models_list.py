"""The one models-list call to an OpenAI-compatible server (PRD-285 §5.3, §5.4).

The key check and the "models on your server" list both ask a server for its model list. The SDK
client for that call is built here, in the folder that holds every third-party model client
(PRD-284 US-103), so ``core.llm.endpoint_check`` only turns a failure into a plain sentence.
"""
from __future__ import annotations

from typing import Any


def fetch_model_list(address: str, api_key: str, timeout: float, http_client: Any = None) -> Any:
    """The SDK's answer to ``GET {address}/models``, with a timeout and no retries. Raises what the
    SDK raises; the caller words the failure. The SDK client is closed when the call ends, pass or fail
    (closing an ``http_client`` the caller also closes is harmless: closing twice does nothing more)."""
    import openai

    kwargs = {"api_key": api_key, "base_url": address, "timeout": timeout, "max_retries": 0}
    if http_client:
        kwargs["http_client"] = http_client
    client = openai.OpenAI(**kwargs)
    try:
        return client.models.list()
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()


__all__ = ["fetch_model_list"]
