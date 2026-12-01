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
    """The plain sentence for a models-list call to ``url`` that raised ``exc``."""
    status = getattr(exc, "status_code", None)
    if status in KEY_REFUSED_STATUSES:
        return f"The model server at {address_label(url)} refused the key (HTTP {status})."
    if status is None and isinstance(exc, _connection_errors(openai_module)):
        return f"Could not connect to the model server at {address_label(url)}."
    return not_a_model_list(url, status)


def lists_models(answer: Any) -> bool:
    """Is ``answer`` a model list (the SDK's page, whose ``data`` is a list)?"""
    return isinstance(getattr(answer, "data", None), list)


__all__ = ["KeyCheckFailed", "address_label", "failure_sentence", "lists_models", "not_a_model_list"]
