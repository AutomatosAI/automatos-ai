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

import logging
import re
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, Dict, Iterator, Optional
from urllib.parse import urlsplit

from config import config
from core import editions
from core.llm import providers
from core.llm.clients.azure_v1 import v1_base_url

logger = logging.getLogger(__name__)

# PRD-285 §5.2: an address kept as typed must name its scheme; the server calls nothing else.
_ADDRESS_SCHEMES = ("http://", "https://")
MALFORMED_ADDRESS = "That address can't be read. Check it and try again."
# A key in the address's query would be stored and logged in clear; the key field is encrypted.
QUERY_REFUSED = "The address can't have a ? or # part. Put the key in the key field."
# PRD-285 §5.12: your own model server's one sentence for an address the guard refuses at save; the
# reason (how the name resolved, and into which range) goes to the server log only.
OWN_ADDRESS_REFUSED = "The address can't be used: this install calls only a public https:// address it can look up."
# #1173: Bedrock stores an AWS region name (never a URL) in ``base_url``; reject anything else to prevent host injection.
_AWS_REGION_RE = re.compile(r"\A(?:[a-z]{2}|eusc)(-[a-z]+)+-[0-9]+\Z")
MAX_AWS_REGION_LENGTH = 32
INVALID_AWS_REGION = "Enter a valid AWS region, e.g. eu-west-1 or us-east-1."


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
    server's ``OWN_MODEL_BASE_URL``) can stand in. An AWS region (Bedrock, #1173) is
    always optional so existing keys keep defaulting to ``AWS_REGION`` or ``us-east-1``.
    """
    spec = providers.get_spec(provider)
    if not (spec and spec.endpoint_placeholder):
        return False
    if spec.endpoint_form == providers.ENDPOINT_AWS_REGION:
        return False
    return _guarded(guarded) or not providers.install_endpoint(provider)


def _clean_aws_region(raw: Optional[str]) -> Optional[str]:
    """Validate and lower-case an AWS region name (#1173); never treated as a URL."""
    if raw is None:
        return None
    if "\r" in raw or "\n" in raw:
        raise EndpointRefused(INVALID_AWS_REGION)
    region = raw.strip(" \t").lower()
    if not region:
        return None
    if len(region) > MAX_AWS_REGION_LENGTH or not _AWS_REGION_RE.fullmatch(region):
        raise EndpointRefused(INVALID_AWS_REGION)
    return region


def clean_endpoint(provider: Optional[str], raw: Optional[str], guarded: Optional[bool] = None) -> Optional[str]:
    """The endpoint to store with a key, normalised by the provider's ``endpoint_form``: Azure's
    to its v1 base URL, Bedrock's to a validated lower-case AWS region (#1173), any other kept
    as typed (PRD-285 §5.2); None when blank.

    Raises ``EndpointRefused`` for a provider that takes no endpoint, an invalid region, a URL
    with a credential in it or with no host, or (where the edition guards it) one the server may
    not call, in a sentence that calls it by the provider's own word (``providers.endpoint_noun``).
    """
    spec = providers.get_spec(provider)
    if spec is not None and spec.endpoint_form == providers.ENDPOINT_AWS_REGION:
        return _clean_aws_region(raw)
    text = (raw or "").strip()
    if not text:
        return None
    if not takes_endpoint(provider):
        raise EndpointRefused(f"A {provider} key takes no endpoint.")
    if "@" in _split(text if "://" in text else f"https://{text}").netloc:
        # A credential in the URL would be stored and logged in clear; the key field is encrypted.
        raise EndpointRefused("Put the key in the key field, not in the endpoint URL.")
    url = _normalised(provider, text)
    refusal = endpoint_refusal(url, guarded, noun=providers.endpoint_noun(provider), general=_general_refusal(provider))
    if refusal:
        raise EndpointRefused(refusal)
    return url


def _general_refusal(provider: Optional[str]) -> Optional[str]:
    """The one sentence a provider answers in place of the guard's reason, or None to give the reason:
    your own model server's (``OWN_ADDRESS_REFUSED``, PRD-285 §5.12); Azure's sentences are unchanged."""
    spec = providers.get_spec(provider)
    return OWN_ADDRESS_REFUSED if spec is not None and spec.kind == providers.KIND_OWN else None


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


def endpoint_refusal(url: str, guarded: Optional[bool] = None, *, noun: str = providers.ENDPOINT_NOUN,
                     general: Optional[str] = None) -> Optional[str]:
    """Why the server may not call ``url`` in this edition, or None when it may. The sentence calls the
    URL ``noun``: "endpoint" (Azure), or "address" for your own model server. With ``general``, a name
    the guard refuses is answered with that one sentence, and the guard's reason is logged instead.

    It looks the name up: never call it on the event loop."""
    if not _guarded(guarded):
        return None
    if not url.lower().startswith("https://"):
        return f"The {noun} must start with https://."
    from core.security.web_access import resolve_outbound

    target = resolve_outbound(url, purpose="model", enforce_switch=False)
    if target.ok:
        return None
    if general is None:
        return f"The {noun} can't be used: {target.reason}."
    logger.info("A workspace's %s was refused: %s", noun, target.reason)
    return general


def endpoint_http_client(timeout: float, guarded: Optional[bool] = None, limits: Any = None) -> Any:
    """The httpx client for calls to a key's own endpoint: pinned (``pinned_http.pinned_client``) where
    the edition guards a workspace's endpoint, else None (the SDK's own). ``limits``
    (``call_limits.CallLimits``): the limits each call is held to; None for none (Azure)."""
    if not _guarded(guarded):
        return None
    from core.security.pinned_http import pinned_client

    return pinned_client(timeout, limits=limits)


def pinned_kwargs(from_key: bool, timeout: float, limits: Any = None) -> Dict[str, Any]:
    """The SDK client's ``http_client`` argument for a provider's client: the pinned client, with the
    call's own timeout and ``limits``, when its address came with a workspace's key (``from_key``) and the
    edition guards a workspace's endpoint; else nothing, and the SDK keeps its own (#873, PRD-285 §5.12).
    The install's address and any provider's fixed one are the operator's, never pinned."""
    http_client = endpoint_http_client(timeout, limits=limits) if from_key else None
    return {"http_client": http_client} if http_client else {}


@contextmanager
def endpoint_client(timeout: float, limits: Any = None) -> Iterator[Any]:
    """``endpoint_http_client`` for one short call (a key check, a models list), closed when it ends."""
    http_client = endpoint_http_client(timeout, limits=limits)
    try:
        yield http_client
    finally:
        if http_client is not None:
            http_client.close()


def with_key_endpoint(llm_config: Any, workspace_id: Any) -> Any:
    """``llm_config`` with the endpoint saved with the workspace's key, when its provider takes one.

    Called for a BYOK ``LLMManager`` whose config has no base URL: the mission and the
    chat paths both build their config from the key alone.

    A key saved with no address keeps the config as it is (the install's address). For your own model
    server, when the key cannot be read for its address (``OwnKeyUnreadable``), the config is marked as a
    workspace's address with none (``endpoint_from_key`` and no ``base_url``): the client then refuses the
    call with the key-unreadable sentence, and the workspace's key is never sent to the install's server
    (PRD-285 §5.6). Azure keeps its config as it is.

    A workspace's address carries its workspace (``endpoint_owner``): the calls in flight are counted
    for that workspace (``own_server_limits``).
    """
    if not workspace_id or not takes_endpoint(llm_config.provider.value):
        return llm_config
    from core.llm.key_resolver import OwnKeyUnreadable, byok_endpoint

    owner = str(workspace_id)
    try:
        endpoint = byok_endpoint(llm_config.provider.value, workspace_id)
    except OwnKeyUnreadable:
        return replace(llm_config, base_url=None, endpoint_from_key=True, endpoint_owner=owner)
    if not endpoint:
        return llm_config
    return replace(llm_config, base_url=endpoint, endpoint_from_key=True, endpoint_owner=owner)


__all__ = [
    "OWN_ADDRESS_REFUSED", "EndpointRefused", "clean_endpoint", "endpoint_client", "endpoint_http_client",
    "endpoint_refusal", "endpoint_required", "pinned_kwargs", "takes_endpoint", "with_key_endpoint",
]
