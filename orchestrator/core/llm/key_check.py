"""The live check of a provider key: one small call that proves the key works (PRD-222 US-006).

Save (``POST /api/keys``) and Test (``POST /api/keys/{id}/test``) run the same check, so the two can
never disagree. A provider with no live check is never claimed as checked. The check never raises: a
failed call becomes ``valid=False`` carrying the provider's own words.

Each check is a models-list call, with the key's own endpoint where the provider takes one (Azure's,
#873; your own model server's address, PRD-285 §5.3) and, for an organization-level Anthropic key,
the Anthropic workspace it bills. The routes that run it hold the install model lock first
(``api.user_api_keys._enforce_install_provider``).
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager, nullcontext
from datetime import datetime
from typing import Any, Callable, Iterator, Optional

from pydantic import BaseModel, Field

from config import config
from core.llm import providers as provider_registry
from core.llm.anthropic_workspace import workspace_headers
from core.llm.endpoint_check import KEY_REFUSED_STATUSES, KeyCheckFailed
from core.llm.key_cut import cut_key

# A customer's endpoint (Azure's, your own model server's) must answer the key check quickly or the save fails.
AZURE_CHECK_TIMEOUT_SECONDS = 15.0
KEY_VALID = "API key is valid"
INVALID_KEY_CHARS = 200
# A plain sentence (``KeyCheckFailed``) is ours and short, but names a host the person typed: room for the
# longest one whole, and never more of the text than this is searched for the key (``key_cut``).
PLAIN_SENTENCE_CHARS = 600

# Why a check failed (PRD-287 R4), which decides the state it may write (``core.llm.key_state``):
FAILED_KEY = "key"  # the provider refused the key itself (HTTP 401 or 403)
FAILED_CHECK = "check"  # a plain sentence that says the key may not be at fault (``KeyCheckFailed``)
FAILED_ERROR = "error"  # any other error: the SDK's words, with no status that refuses the key


class NotChecked(str):
    """A message that saves a key without checking it: no live check, no address or endpoint to ask,
    or an endpoint with no models list. It reads as the plain sentence it is."""


NO_LIVE_CHECK = NotChecked("Key saved (live validation not available for this provider)")
NO_ADDRESS = NotChecked("Key saved (no address to check it against)")
NO_ENDPOINT = NotChecked("Key saved (no endpoint to check it against)")
NO_MODELS_LIST = NotChecked("Key saved (this endpoint has no models list, so the key was not checked)")

KeyCheck = Callable[[str, str, Optional[str], Optional[str]], str]


class ApiKeyValidation(BaseModel):
    """Live provider-test result carried on a key save (PRD-222 US-006).

    The badge must never lie: a key is only trusted (``is_active`` / BYOK-enabled)
    when ``valid`` is True. The save response embeds this so the power-up card
    (US-013) renders the outcome in-flow, provider error text and all.

    PRD-287 R4: ``checked`` is False when nothing was asked (``NotChecked``), and ``failure`` says why a
    check failed (``FAILED_KEY``, ``FAILED_CHECK``, ``FAILED_ERROR``). Both stay on the server: the state
    they decide is the key's own (``ApiKeyOut.check_status``).
    """
    valid: bool
    message: str
    tested_at: Optional[datetime] = None
    checked: bool = Field(default=True, exclude=True)
    failure: Optional[str] = Field(default=None, exclude=True)


def refusal_status(exc: BaseException) -> Optional[int]:
    """The HTTP status (401 or 403) with which the provider refused the key, read from the SDK error's
    typed ``status_code`` on ``exc`` or the error it was raised from; None for any other failure."""
    for link in (exc, exc.__cause__):
        status = getattr(link, "status_code", None)
        if isinstance(status, int) and status in KEY_REFUSED_STATUSES:
            return status
    return None


def _failed(exc: Exception, tested_at: datetime, raw_key: Optional[str]) -> ApiKeyValidation:
    """``valid=False`` in the provider's words, saying whether the key itself was refused. The key is cut
    from the provider's text and the text shortened in one step (``key_cut``)."""
    refused = refusal_status(exc) is not None
    if isinstance(exc, KeyCheckFailed):  # PRD-285 §5.3: already a plain sentence; the key may not be at fault
        return ApiKeyValidation(valid=False, message=cut_key(str(exc), raw_key, PLAIN_SENTENCE_CHARS),
                                tested_at=tested_at, failure=FAILED_KEY if refused else FAILED_CHECK)
    said = cut_key(str(exc), raw_key, INVALID_KEY_CHARS)
    return ApiKeyValidation(valid=False, message=f"Invalid key: {said}", tested_at=tested_at,
                            failure=FAILED_KEY if refused else FAILED_ERROR)


def _openai_compatible_models_list(provider: str) -> bool:
    """True for registry providers validated by a models-list call on the OpenAI SDK."""
    spec = provider_registry.get_spec(provider)
    return bool(
        spec
        and spec.adapter == provider_registry.ADAPTER_OPENAI_COMPATIBLE
        and spec.validation == provider_registry.VALIDATION_MODELS_LIST
    )


@contextmanager
def _closing(client: Any) -> Iterator[Any]:
    """``client`` for one check, closed when the check ends, pass or fail: an SDK client holds an HTTP
    connection pool, and the daily check runs many checks with nobody watching. A client with no
    ``close`` is left as it is."""
    try:
        yield client
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()


def _check_openai(_provider: str, raw_key: str, _base_url: Optional[str], _workspace_id: Optional[str] = None) -> str:
    from openai import OpenAI
    with _closing(OpenAI(api_key=raw_key)) as client:
        client.models.list()
    return KEY_VALID


def _check_anthropic(_provider: str, raw_key: str, _base_url: Optional[str], workspace_id: Optional[str] = None) -> str:
    """A models-list call, naming the workspace for an organization-level key (9 Oct 2026)."""
    import anthropic
    with _closing(anthropic.Anthropic(api_key=raw_key, default_headers=workspace_headers(workspace_id))) as client:
        client.models.list()
    return KEY_VALID


def _check_google(_provider: str, raw_key: str, _base_url: Optional[str], _workspace_id: Optional[str] = None) -> str:
    """A models-list call with this key's own client, never a process-wide one (#1169)."""
    from core.llm.clients.google_client import gemini_client

    with gemini_client(raw_key) as client:
        client.models.list()
    return KEY_VALID


def _check_openai_compatible(
    provider: str, raw_key: str, base_url: Optional[str], _workspace_id: Optional[str] = None,
) -> str:
    """OpenRouter, NVIDIA, DeepSeek: a models-list call against the provider's own base URL (PRD-236 S0.3).
    A provider whose key carries its own address (your own model server) is asked there instead
    (``_check_key_address``, PRD-285 §5.3)."""
    spec = provider_registry.get_spec(provider)
    if spec.endpoint_placeholder:
        return _check_key_address(spec, raw_key, base_url)
    from openai import OpenAI
    kwargs = {"api_key": raw_key, "base_url": provider_registry.base_url_for(spec.slug)}
    headers = provider_registry.headers_for(spec.slug)
    if headers:
        kwargs["default_headers"] = headers
    with _closing(OpenAI(**kwargs)) as client:
        client.models.list()
    return KEY_VALID


def _check_key_address(spec: Any, raw_key: str, base_url: Optional[str]) -> str:
    """A models-list call at the address saved with the key, else the install's own, with a
    timeout and no retries, as Azure's check (PRD-285 §5.3). The saved address goes through the pinned
    client where the edition guards a workspace's endpoint (§5.12), on the save and on the Test button
    alike, held to the check's own limits (``own_server_limits.check_limits``, counted for the workspace
    the route named with ``checks_for``) and closed when the check ends. A failure raises
    ``KeyCheckFailed`` with a plain sentence naming the host and the reason; with no address there is
    nothing to ask."""
    from core.llm.byok_endpoint import endpoint_client
    from core.llm.endpoint_check import list_models_at
    from core.llm.own_server_limits import check_limits

    address = base_url or provider_registry.install_endpoint(spec.slug)
    if not address:
        return NO_ADDRESS
    if not base_url:  # the install's own address: the operator's, never pinned
        list_models_at(address, raw_key, AZURE_CHECK_TIMEOUT_SECONDS)
        return KEY_VALID
    with endpoint_client(AZURE_CHECK_TIMEOUT_SECONDS, limits=check_limits()) as http_client:
        list_models_at(address, raw_key, AZURE_CHECK_TIMEOUT_SECONDS, http_client)
    return KEY_VALID


def _check_azure(_provider: str, raw_key: str, base_url: Optional[str], _workspace_id: Optional[str] = None) -> str:
    """A models-list call on the key's own v1 endpoint, pinned on saas (#873).

    The key's own endpoint goes through the pinned client where the edition guards it, held to the check's
    own limits on total time and answer size (``own_server_limits.check_limits``, counted for the workspace
    the caller named with ``checks_for``), as the check of your own model server's address is, and closed
    when the check ends. An endpoint that answers 404 to the list has accepted the key and simply has no
    list to give, so the key is saved and the message says it wasn't checked.
    """
    endpoint = base_url or config.AZURE_OPENAI_ENDPOINT
    if not endpoint:
        return NO_ENDPOINT
    from openai import OpenAI
    from core.llm.byok_endpoint import endpoint_client
    from core.llm.clients.azure_v1 import v1_base_url
    from core.llm.own_server_limits import check_limits

    kwargs = {"api_key": raw_key, "base_url": v1_base_url(endpoint), "timeout": AZURE_CHECK_TIMEOUT_SECONDS,
              "max_retries": 0}
    pinned = endpoint_client(AZURE_CHECK_TIMEOUT_SECONDS, limits=check_limits()) if base_url else nullcontext()
    with pinned as http_client:
        if http_client:
            kwargs = {**kwargs, "http_client": http_client}
        try:
            with _closing(OpenAI(**kwargs)) as client:
                client.models.list()
        except Exception as exc:  # noqa: BLE001 — answered or re-raised by _azure_failure
            return _azure_failure(exc, endpoint)
    return KEY_VALID


def _azure_failure(exc: Exception, endpoint: str) -> str:
    """What a failed Azure models list says: 404 is an endpoint with no list (the key was not checked); a
    limit the check is held to is a plain sentence (``KeyCheckFailed``), never a refused key; anything else
    is raised as it is."""
    from core.llm.own_server_errors import limit_sentence

    if getattr(exc, "status_code", None) == 404:
        return NO_MODELS_LIST
    limited = limit_sentence(exc, endpoint)
    if limited is not None:
        raise KeyCheckFailed(limited) from exc
    raise exc


_LIVE_CHECKS = {"openai": _check_openai, "anthropic": _check_anthropic, "google": _check_google, "azure": _check_azure}


def live_check_for(provider: str) -> Optional[KeyCheck]:
    """The provider's live key check, or None when there is none to run."""
    if provider in _LIVE_CHECKS:
        return _LIVE_CHECKS[provider]
    return _check_openai_compatible if _openai_compatible_models_list(provider) else None


async def validate_provider_key(
    provider: str, raw_key: str, base_url: Optional[str] = None, workspace_id: Optional[str] = None,
) -> ApiKeyValidation:
    """Make a real, minimal provider call to prove a BYOK key works (PRD-222 US-006).

    Shared by ``add_api_key`` (validate-on-save — the fix for the 2026-07-29
    dead-key incident where a provider-deleted key showed a healthy badge) and the
    manual ``test_api_key`` endpoint, so both speak one truth. A provider we have
    no live check for returns ``valid=True`` with an honest "not available"
    message — we never CLAIM a validation we did not run. Never raises: a failed
    call becomes ``valid=False`` carrying the provider's own error text.
    ``base_url`` is the key's own endpoint, for a provider that takes one (#873);
    ``workspace_id`` the Anthropic workspace an organization-level key bills.
    """
    provider = (provider or "").lower()
    tested_at = datetime.utcnow()
    check = live_check_for(provider)
    if check is None:
        return ApiKeyValidation(valid=True, message=NO_LIVE_CHECK, tested_at=tested_at, checked=False)
    try:
        # The check is a blocking network call (up to AZURE_CHECK_TIMEOUT_SECONDS at a dead address):
        # it runs in a worker thread so the event loop keeps serving every other request.
        message = await asyncio.to_thread(check, provider, raw_key, base_url, workspace_id)
    except Exception as e:  # noqa: BLE001 — a failed check is the answer: valid=False, in the provider's words
        return _failed(e, tested_at, raw_key)
    return ApiKeyValidation(valid=True, message=message, tested_at=tested_at,
                            checked=not isinstance(message, NotChecked))


__all__ = [
    "AZURE_CHECK_TIMEOUT_SECONDS", "ApiKeyValidation", "FAILED_CHECK", "FAILED_ERROR", "FAILED_KEY", "KEY_VALID",
    "NO_LIVE_CHECK", "NotChecked", "live_check_for", "refusal_status", "validate_provider_key",
]
