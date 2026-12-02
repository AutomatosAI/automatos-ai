"""A workspace key's own endpoint, for providers that live at the customer's URL (#873).

Azure OpenAI (Microsoft Foundry) has no fixed address: every resource has its own
(``https://<resource>.openai.azure.com``). A workspace key saved without one could
only reach the API service's ``AZURE_OPENAI_ENDPOINT``, which on the hosted edition
is not the customer's resource. The endpoint is now saved with the key
(``user_api_keys.base_url``), and a BYOK ``LLMManager`` hands it to the client.
Your own model server (PRD-285) keeps its address the same way.

The server calls that URL, so where the edition guards a workspace's endpoint
(``guards_user_endpoints``: saas and enterprise):
- it must be https, and must not resolve into a private, loopback, link-local or
  metadata range, or a ``WEB_ACCESS_DENY`` host, when the key is saved;
- every request to it goes through ``core.security.pinned_http``, which checks the
  address again and connects to exactly that one, over https, with redirects off.

That guard at save and that pin at call are the whole network rule for both providers
(PRD-285 §5.12). The ``local`` edition skips both: the operator is the user, and a bank's
Azure private endpoint, or a model server on the same machine, is private on purpose.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Optional
from urllib.parse import urlsplit

from config import config
from core import editions
from core.llm import providers
from core.llm.clients.azure_v1 import v1_base_url


# PRD-285 §5.2: an address kept as typed must name its scheme; the server calls nothing else.
_ADDRESS_SCHEMES = ("http://", "https://")
MALFORMED_ADDRESS = "That address can't be read. Check it and try again."
# A key in the address's query would be stored and logged in clear; the key field is encrypted.
QUERY_REFUSED = "The address can't have a ? or # part. Put the key in the key field."


class EndpointRefused(ValueError):
    """The endpoint can't be used. The message is written for the user."""


def _guarded(guarded: Optional[bool] = None) -> bool:
    """``guarded`` when given, else whether this edition guards a workspace's endpoint
    (``guards_user_endpoints``: saas), read now."""
    return editions.current().guards_user_endpoints if guarded is None else guarded


def takes_endpoint(provider: Optional[str]) -> bool:
    """Does a key for this provider carry its own endpoint?"""
    spec = providers.get_spec(provider)
    return bool(spec and spec.endpoint_placeholder)


def endpoint_required(provider: Optional[str], guarded: Optional[bool] = None) -> bool:
    """Must a key for this provider be saved with an endpoint?

    On saas the env endpoint belongs to the platform, never to a workspace, so the
    key needs its own. Self-hosted, the install's own endpoint for the provider
    (``providers.install_endpoint``: Azure's ``AZURE_OPENAI_ENDPOINT``, your own model
    server's ``OWN_MODEL_BASE_URL``) can stand in.
    """
    if not takes_endpoint(provider):
        return False
    return _guarded(guarded) or not providers.install_endpoint(provider)


def clean_endpoint(provider: Optional[str], raw: Optional[str], guarded: Optional[bool] = None) -> Optional[str]:
    """The endpoint to store with a key, normalised by the provider's ``endpoint_form``: Azure's
    to its v1 base URL, any other kept as typed (PRD-285 §5.2); None when blank.

    Raises ``EndpointRefused`` for a provider that takes no endpoint, a URL with a credential
    in it or with no host, or (where the edition guards it) one the server may not call, in a
    sentence that calls it by the provider's own word (``providers.endpoint_noun``).
    """
    text = (raw or "").strip()
    if not text:
        return None
    if not takes_endpoint(provider):
        raise EndpointRefused(f"A {provider} key takes no endpoint.")
    if "@" in _split(text if "://" in text else f"https://{text}").netloc:
        # A credential in the URL would be stored and logged in clear; the key field is encrypted.
        raise EndpointRefused("Put the key in the key field, not in the endpoint URL.")
    url = _normalised(provider, text)
    refusal = endpoint_refusal(url, guarded, noun=providers.endpoint_noun(provider))
    if refusal:
        raise EndpointRefused(refusal)
    return url


def _normalised(provider: Optional[str], text: str) -> str:
    """``text`` in the form the provider's spec names (``endpoint_form``)."""
    spec = providers.get_spec(provider)
    if spec is not None and spec.endpoint_form == providers.ENDPOINT_AZURE_V1:
        try:
            return v1_base_url(text)
        except ValueError as exc:
            raise EndpointRefused(str(exc)) from exc
    parts = _split(text)
    if not text.lower().startswith(_ADDRESS_SCHEMES) or not parts.hostname:
        raise EndpointRefused("The address must start with http:// or https:// and name a host.")
    if parts.query or parts.fragment:
        raise EndpointRefused(QUERY_REFUSED)
    return text


def _split(text: str) -> Any:
    """``urlsplit(text)``; a malformed address (``http://[::1``) is an ``EndpointRefused``, not a crash."""
    try:
        return urlsplit(text)
    except ValueError as exc:
        raise EndpointRefused(MALFORMED_ADDRESS) from exc


def endpoint_refusal(url: str, guarded: Optional[bool] = None, *, noun: str = providers.ENDPOINT_NOUN) -> Optional[str]:
    """Why the server may not call ``url`` in this edition, or None when it may. The sentence calls the
    URL ``noun``: "endpoint" (Azure), or "address" for your own model server."""
    if not _guarded(guarded):
        return None
    if not url.lower().startswith("https://"):
        return f"The {noun} must start with https://."
    from core.security.web_access import resolve_outbound

    target = resolve_outbound(url, enforce_switch=False)
    return None if target.ok else f"The {noun} can't be used: {target.reason}."


def endpoint_http_client(timeout: float, guarded: Optional[bool] = None) -> Any:
    """The httpx client for calls to a key's own endpoint: pinned (``pinned_http.pinned_client``) where
    the edition guards a workspace's endpoint, else None (the SDK's own)."""
    if not _guarded(guarded):
        return None
    from core.security.pinned_http import pinned_client

    return pinned_client(timeout)


def with_key_endpoint(llm_config: Any, workspace_id: Any) -> Any:
    """``llm_config`` with the endpoint saved with the workspace's key, when its provider takes one.

    Called for a BYOK ``LLMManager`` whose config has no base URL: the mission and the
    chat paths both build their config from the key alone.
    """
    if not workspace_id or not takes_endpoint(llm_config.provider.value):
        return llm_config
    from core.llm.key_resolver import byok_endpoint

    endpoint = byok_endpoint(llm_config.provider.value, workspace_id)
    return replace(llm_config, base_url=endpoint, endpoint_from_key=True) if endpoint else llm_config


__all__ = [
    "EndpointRefused", "clean_endpoint", "endpoint_http_client", "endpoint_refusal",
    "endpoint_required", "takes_endpoint", "with_key_endpoint",
]
