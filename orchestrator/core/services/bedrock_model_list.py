"""Bedrock's own model list, read with the install's own AWS credentials (PRD-287 R8, US-203, D27).

Two operations of Bedrock's control plane (service ``bedrock``, API version 2023-04-20), read through
``core.llm.clients.bedrock_client.list_client`` (the install's own credentials only, never a key):

- ``ListFoundationModels`` with ``byOutputModality=TEXT`` (one answer, no paging): ``modelSummaries``,
  each with ``modelId``, ``modelName``, ``outputModalities``, ``inferenceTypesSupported`` and
  ``modelLifecycle.status``;
- ``ListInferenceProfiles`` with ``typeEquals=SYSTEM_DEFINED`` and ``maxResults``, paged by ``nextToken``:
  ``inferenceProfileSummaries``, each with ``inferenceProfileId``, ``inferenceProfileName``, ``status``,
  ``type`` and ``models[].modelArn``.

What the install's account can call for chat in its region, in this order:

- each **system-defined inference profile** (``eu.…``, ``global.…``) that is active and whose every model
  is a text model listed here;
- each **foundation model** that supports on-demand inference (``ON_DEMAND``).

A text model is active (``modelLifecycle.status`` ``ACTIVE``), outputs text and nothing else, and is not
a reranker or an embeddings model by its id. Image and embeddings models, legacy models, application
profiles and models served only through a profile or provisioned throughput are left out.

Every read is bounded: the client's connect and read timeouts and capped retries, a deadline across the
whole read, a cap on profile pages and a cap on entries. A read that reaches any of them, an answer not in
the form expected, missing credentials or a refusal raises ``BedrockListError`` worded for the owner, with
no text from AWS and no credential in it; nothing is written then. An entry without a usable id is skipped.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

try:
    from botocore import exceptions as aws_errors
except ImportError:  # the client refuses to start without the SDK; nothing here is reached then
    aws_errors = None

logger = logging.getLogger(__name__)

TEXT = "TEXT"
ON_DEMAND = "ON_DEMAND"
ACTIVE = "ACTIVE"
SYSTEM_DEFINED = "SYSTEM_DEFINED"
PROFILE_PAGE_SIZE = 1000  # ListInferenceProfiles' largest ``maxResults``
LIST_MAX_PAGES = 10
LIST_MAX_ENTRIES = 2000  # foundation models and profiles together
LIST_DEADLINE_SECONDS = 60.0  # the whole read (R4: a check nobody watches has 60 seconds)
MAX_ID_CHARS = 255  # ``llm_models.model_id``
MAX_NAME_CHARS = 255  # ``llm_models.display_name``
MAX_PAGE_TOKEN_CHARS = 2048  # ``PaginationToken``
MAX_ERROR_CODE_CHARS = 64
FOUNDATION_MODEL_ARN_MARKER = ":foundation-model/"
# Ids that name no chat model though their output is text (lower-case substrings).
NON_CHAT_ID_MARKERS: Tuple[str, ...] = ("rerank", "embed")
LIST_PERMISSIONS = ("bedrock:ListFoundationModels", "bedrock:ListInferenceProfiles")

_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.:/_-]*$")
_ERROR_CODE = re.compile(r"^[A-Za-z]+$")

ACCESS_DENIED = ("AWS refused to list Bedrock's models for this install's credentials. The install's role "
                 "or AWS user needs the permissions " + " and ".join(LIST_PERMISSIONS) + ".")
NO_CREDENTIALS = ("No AWS credentials were found for this install, so Bedrock's model list could not be "
                  "read. Set up the pod's role or the server's AWS credentials, then sync again.")
REFUSED = "Bedrock refused the model list ({code}). Try again later."
THROTTLED = "Bedrock is limiting requests just now, so its model list was not read. Try again later."
UNREACHABLE = "Bedrock could not be reached, so its model list was not read. Try again later."
TOO_SLOW = "Bedrock took too long to send its model list, so it was not used. Try again later."
TOO_MANY_PAGES = f"Bedrock's inference profiles ran past {LIST_MAX_PAGES} pages, so the list was not used."
TOO_MANY_ENTRIES = f"Bedrock listed more than {LIST_MAX_ENTRIES} models and profiles, so the list was not used."
MALFORMED = "Bedrock's model list was not in the form expected, so it was not used."
THROTTLING_CODES = ("ThrottlingException", "TooManyRequestsException")
ACCESS_DENIED_CODES = ("AccessDeniedException", "UnauthorizedOperation", "UnrecognizedClientException")

# What the SDK raises for AWS's refusals (``ClientError``) and its own failures (``BotoCoreError``: no
# credentials, a timeout, no connection); none without the SDK, whose client then refuses to start.
_AWS_FAILURES: Tuple[type, ...] = (aws_errors.ClientError, aws_errors.BotoCoreError) if aws_errors else ()
_clock: Callable[[], float] = time.monotonic  # tests replace it


class BedrockListError(RuntimeError):
    """Bedrock's model list could not be read or used; the message is worded for the owner."""


@dataclass(frozen=True)
class BedrockListedModel:
    """One id the install can call for chat, with the name Bedrock gives it."""

    model_id: str
    display_name: str


# --------------------------------------------------------------------------- #
# The read
# --------------------------------------------------------------------------- #


def _client(region: str) -> Any:
    """The install's ``bedrock`` client (``bedrock_client.list_client``); tests replace it."""
    from core.llm.clients.bedrock_client import list_client

    return list_client(region)


def read_bedrock_list(region: str) -> List[BedrockListedModel]:
    """Every id the install's account can call for chat in ``region``: its system-defined profiles of
    text models, then its on-demand text models. Raises ``BedrockListError``."""
    deadline = _clock() + LIST_DEADLINE_SECONDS
    client = _client(region)
    answer = _call(client.list_foundation_models, byOutputModality=TEXT)
    summaries = _entries(answer, "modelSummaries")
    _check_entries(len(summaries))
    texts = text_models(summaries)
    profiles = _read_profiles(client, deadline, len(summaries))
    return chat_list(texts, profiles)


def _read_profiles(client: Any, deadline: float, already: int) -> List[Dict[str, Any]]:
    """Every system-defined profile, page by page, within the deadline and the caps."""
    profiles: List[Dict[str, Any]] = []
    token: Optional[str] = None
    for _page in range(LIST_MAX_PAGES):
        _check_deadline(deadline)
        params = {"typeEquals": SYSTEM_DEFINED, "maxResults": PROFILE_PAGE_SIZE,
                  **({"nextToken": token} if token else {})}
        answer = _call(client.list_inference_profiles, **params)
        profiles = [*profiles, *_entries(answer, "inferenceProfileSummaries")]
        _check_entries(already + len(profiles))
        token = _page_token(answer)
        if token is None:
            return profiles
    raise BedrockListError(TOO_MANY_PAGES)


def _call(operation: Callable[..., Any], **params: Any) -> Any:
    """One call to Bedrock; a failure of the SDK or of AWS becomes ``BedrockListError``, with no text
    from AWS (it can name the account and role)."""
    try:
        return operation(**params)
    except _AWS_FAILURES as exc:
        plain = plain_failure(exc)
        logger.warning("[CatalogSync] Bedrock's model list: %s (%s)", plain, type(exc).__name__)
        raise BedrockListError(plain) from None


def plain_failure(exc: Exception) -> str:
    """What a failure of the SDK or of AWS (``_AWS_FAILURES``) means for the owner."""
    if isinstance(exc, aws_errors.ClientError):
        return _refusal(exc)
    if isinstance(exc, (aws_errors.NoCredentialsError, aws_errors.PartialCredentialsError)):
        return NO_CREDENTIALS
    if isinstance(exc, (aws_errors.ConnectTimeoutError, aws_errors.ReadTimeoutError)):
        return TOO_SLOW
    return UNREACHABLE


def _refusal(exc: Exception) -> str:
    """AWS's refusal by its error code alone."""
    error = (getattr(exc, "response", None) or {}).get("Error") or {}
    code = error.get("Code") if isinstance(error, dict) else None
    if code in ACCESS_DENIED_CODES:
        return ACCESS_DENIED
    if code in THROTTLING_CODES:
        return THROTTLED
    safe = isinstance(code, str) and len(code) <= MAX_ERROR_CODE_CHARS and _ERROR_CODE.match(code)
    return REFUSED.format(code=code if safe else "an error")


# --------------------------------------------------------------------------- #
# The answer, validated
# --------------------------------------------------------------------------- #


def _entries(answer: Any, key: str) -> List[Dict[str, Any]]:
    """The answer's entries under ``key``: absent is none; anything but a list is malformed. An entry
    that is not an object is skipped."""
    if not isinstance(answer, dict):
        raise BedrockListError(MALFORMED)
    entries = answer.get(key, [])
    if not isinstance(entries, list):
        raise BedrockListError(MALFORMED)
    return [entry for entry in entries if isinstance(entry, dict)]


def _page_token(answer: Dict[str, Any]) -> Optional[str]:
    """The next page's token, or None for the last page; a token not in the form expected is malformed."""
    token = answer.get("nextToken")
    if token is None or token == "":
        return None
    if not isinstance(token, str) or len(token) > MAX_PAGE_TOKEN_CHARS:
        raise BedrockListError(MALFORMED)
    return token


def _check_entries(count: int) -> None:
    if count > LIST_MAX_ENTRIES:
        raise BedrockListError(TOO_MANY_ENTRIES)


def _check_deadline(deadline: float) -> None:
    if _clock() > deadline:
        raise BedrockListError(TOO_SLOW)


def _model_id(value: Any) -> Optional[str]:
    """A usable model or profile id, or None."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > MAX_ID_CHARS or "." not in text or not _MODEL_ID.match(text):
        return None
    return text


def _name(value: Any, fallback: str) -> str:
    text = value.strip() if isinstance(value, str) else ""
    return (text or fallback)[:MAX_NAME_CHARS]


def _strings(value: Any) -> frozenset:
    return frozenset(item for item in value if isinstance(item, str)) if isinstance(value, list) else frozenset()


def _lifecycle_status(entry: Dict[str, Any]) -> Any:
    lifecycle = entry.get("modelLifecycle")
    return lifecycle.get("status") if isinstance(lifecycle, dict) else None


# --------------------------------------------------------------------------- #
# Which ids are chat
# --------------------------------------------------------------------------- #


def is_text_chat_model(entry: Dict[str, Any]) -> bool:
    """Active, text out and nothing else, and no reranker or embeddings model by its id."""
    model_id = _model_id(entry.get("modelId"))
    if model_id is None or _lifecycle_status(entry) != ACTIVE:
        return False
    if _strings(entry.get("outputModalities")) != frozenset({TEXT}):
        return False
    return not any(marker in model_id.lower() for marker in NON_CHAT_ID_MARKERS)


def text_models(summaries: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """The text chat models listed, by id, first entry of each id kept."""
    found: Dict[str, Dict[str, Any]] = {}
    for entry in summaries:
        if is_text_chat_model(entry):
            found.setdefault(_model_id(entry.get("modelId")), entry)
    return found


def profile_model_ids(entry: Dict[str, Any]) -> frozenset:
    """The foundation model ids a profile routes to, from ``models[].modelArn``; an ARN not of a
    foundation model gives none."""
    models = entry.get("models")
    if not isinstance(models, list):
        return frozenset()
    arns = (model.get("modelArn") for model in models if isinstance(model, dict))
    ids = (arn.partition(FOUNDATION_MODEL_ARN_MARKER)[2] for arn in arns if isinstance(arn, str))
    return frozenset(filter(None, (_model_id(model_id) for model_id in ids)))


def is_chat_profile(entry: Dict[str, Any], texts: Dict[str, Dict[str, Any]]) -> bool:
    """A system-defined, active profile whose every model is a text chat model listed here."""
    if entry.get("type") != SYSTEM_DEFINED or entry.get("status") != ACTIVE:
        return False
    routed = profile_model_ids(entry)
    return bool(routed) and routed <= texts.keys()


def chat_list(texts: Dict[str, Dict[str, Any]],
              profiles: Iterable[Dict[str, Any]]) -> List[BedrockListedModel]:
    """The profiles of text chat models, then the on-demand text chat models, each id once."""
    listed = [
        BedrockListedModel(model_id, _name(entry.get("inferenceProfileName"), model_id))
        for entry in profiles
        if is_chat_profile(entry, texts) and (model_id := _model_id(entry.get("inferenceProfileId")))
    ]
    listed += [
        BedrockListedModel(model_id, _name(entry.get("modelName"), model_id))
        for model_id, entry in texts.items()
        if ON_DEMAND in _strings(entry.get("inferenceTypesSupported"))
    ]
    unique: Dict[str, BedrockListedModel] = {}
    for model in listed:
        unique.setdefault(model.model_id, model)
    return list(unique.values())


__all__ = [
    "ACCESS_DENIED", "BedrockListError", "BedrockListedModel", "LIST_PERMISSIONS", "chat_list",
    "is_chat_profile", "is_text_chat_model", "plain_failure", "profile_model_ids", "read_bedrock_list",
    "text_models",
]
