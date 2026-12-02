"""What the key check says when the address a key carries does not answer (PRD-285 §5.3).

A key for your own model server is checked by asking the server at its address for its model
list. When that fails, the person sees one plain sentence that names the server (scheme, host
and port only: never a path, never a credential) and the reason: it could not be reached, it
refused the key, or it answered with something that is not a model list. Only a refused key is
the key's fault, so none of them reads "Invalid key".
"""
from __future__ import annotations

from typing import Any, Tuple
from urllib.parse import urlsplit

HTTP_UNAUTHORIZED = 401
HTTP_FORBIDDEN = 403
KEY_REFUSED_STATUSES = frozenset({HTTP_UNAUTHORIZED, HTTP_FORBIDDEN})
# The two sentences a model call to the same server says too (``own_server_errors``, PRD-285 US-105).
KEY_REFUSED_SENTENCE = "The model server at {host} refused the key (HTTP {status})."
CANNOT_CONNECT_SENTENCE = "Could not connect to the model server at {host}."
# PRD-285 §5.12: the pin (``core.security.pinned_http``) refused a workspace's address before connecting,
# where the edition guards a workspace's endpoint: not https, private, denied, or not found in DNS.
ADDRESS_REFUSED_SENTENCE = (
    "This install did not call the model server at {host}: it calls only public https:// addresses it can "
    "look up. Change the address in Settings → Model keys."
)


class KeyCheckFailed(ValueError):
    """The key check failed for a reason written for the person: shown as it is."""


def address_label(url: str) -> str:
    """``url``'s scheme, host and port (``http://10.0.0.5:8000``): what a message may name."""
    parts = urlsplit(url or "")
    host = parts.hostname or ""
    if ":" in host:
        host = f"[{host}]"  # an IPv6 address
    try:
        port = parts.port
    except ValueError:
        port = None
    return f"{parts.scheme}://{host}" + (f":{port}" if port else "")


def _connection_errors(openai_module: Any) -> Tuple[type, ...]:
    """The SDK's "could not connect" error class (timeouts included), when the module has one."""
    found = getattr(openai_module, "APIConnectionError", None)
    return (found,) if isinstance(found, type) else ()


def not_a_model_list(url: str, status: Any = None) -> str:
    """The sentence for a server that answered, but not with a model list."""
    answered = f" (HTTP {status})" if status is not None else ""
    return f"The model server at {address_label(url)} did not answer with a model list{answered}."


def failure_sentence(url: str, exc: BaseException, openai_module: Any) -> str:
    """The plain sentence for a models-list call to ``url`` that raised ``exc``. A call the pin refused
    (``ADDRESS_REFUSED_SENTENCE``) was never sent, so it is not "could not connect"; a call that reached a
    limit on calls to a workspace's own server says which (``own_server_errors.limit_sentence``)."""
    from core.llm.own_server_errors import limit_sentence
    from core.security.pinned_http import refused_by_the_pin

    limited = limit_sentence(exc, url)
    if limited is not None:
        return limited
    if refused_by_the_pin(exc):
        return ADDRESS_REFUSED_SENTENCE.format(host=address_label(url))
    status = getattr(exc, "status_code", None)
    if status in KEY_REFUSED_STATUSES:
        return KEY_REFUSED_SENTENCE.format(host=address_label(url), status=status)
    if status is None and isinstance(exc, _connection_errors(openai_module)):
        return CANNOT_CONNECT_SENTENCE.format(host=address_label(url))
    return not_a_model_list(url, status)


def lists_models(answer: Any) -> bool:
    """Is ``answer`` a model list (the SDK's page, whose ``data`` is a list)?"""
    return isinstance(getattr(answer, "data", None), list)


def list_models_at(address: str, api_key: str, timeout: float, http_client: Any = None) -> list:
    """The models the server at ``address`` lists (``GET {address}/models``), with a timeout and no
    retries: the key check and the "models on your server" list both ask this way (PRD-285 §5.3,
    §5.4). Raises ``KeyCheckFailed`` with the plain sentence for a failure."""
    import openai

    from core.llm.clients.models_list import fetch_model_list

    try:
        answer = fetch_model_list(address, api_key, timeout, http_client)
    except Exception as exc:  # the reason goes to the person; nothing from the key is in it
        raise KeyCheckFailed(failure_sentence(address, exc, openai)) from exc
    if not lists_models(answer):
        raise KeyCheckFailed(not_a_model_list(address))
    return answer.data


__all__ = ["ADDRESS_REFUSED_SENTENCE", "CANNOT_CONNECT_SENTENCE", "KEY_REFUSED_SENTENCE", "KeyCheckFailed", "address_label", "failure_sentence",
           "list_models_at", "lists_models", "not_a_model_list"]
