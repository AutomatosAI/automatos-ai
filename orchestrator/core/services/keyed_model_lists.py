"""The models lists read with a key: OpenAI, Google, DeepSeek and Grok / xAI (PRD-287 R8, US-201).

Each provider's own list of models is read with the key that pays for the workspace's calls, sent the
way that provider's key check sends it (``core.llm.key_check``): a bearer token for OpenAI, DeepSeek and
xAI, the ``x-goog-api-key`` header for Google (what the Gen AI SDK the Google check uses sends). The key
never goes in a URL, a log line, an error message or a stored row. No URL comes from a request: DeepSeek's
base is the registry's (``DEEPSEEK_BASE_URL``); OpenAI, Google and xAI have none in the registry, so their
list addresses are the named constants below, xAI's built on the Grok client's own base.

Every read is bounded: a timeout on each connect and read, a deadline for the whole read across its pages,
a cap on the bytes of each page, a cap on pages and a cap on models. A read that reaches any of them, an
answer that is not a list in the form expected, or a refusal raises ``ModelListError`` worded for the
owner, and changes nothing: the caller records the failure and writes no row.

What each provider states is read defensively; every field is optional and an entry without a usable id
is skipped. A provider's stated size (Google's ``inputTokenLimit`` / ``outputTokenLimit``, any context
or output field another provider sends) is kept as stated, never guessed.

Which ids are chat models: an id carrying a non-chat marker (images, audio, realtime, speech,
transcription, embeddings, moderation, video) is left out, and so is a fine-tune (``ft:``, D25). Google
lists only models whose methods include ``generateContent``.
"""
from __future__ import annotations

import json
import logging
import time
import unicodedata
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import httpx

from core.llm import providers as registry

logger = logging.getLogger(__name__)

OPENAI = "openai"
GOOGLE = "google"
DEEPSEEK = "deepseek"
GROK = "grok"
KEYED_LIST_PROVIDERS: Tuple[str, ...] = (OPENAI, GOOGLE, DEEPSEEK, GROK)

OPENAI_MODELS_URL = "https://api.openai.com/v1/models"
GOOGLE_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
MODELS_PATH = "/models"
XAI_LANGUAGE_MODELS_PATH = "/language-models"

LIST_TIMEOUT_SECONDS = 30.0  # each connect and each read
LIST_DEADLINE_SECONDS = 60.0  # the whole read, every page (R4: a check nobody watches has 60 seconds)
LIST_MAX_BYTES = 4 * 1024 * 1024  # one page
LIST_MAX_PAGES = 10
LIST_MAX_MODELS = 2000
GOOGLE_PAGE_SIZE = 1000  # Google's largest page
MAX_ID_CHARS = 255  # ``llm_models.model_id``
MAX_NAME_CHARS = 255  # ``llm_models.display_name``
CONTROL_CATEGORIES = frozenset({"Cc", "Cf"})  # never in an id; taken out of a name
MAX_PAGE_TOKEN_CHARS = 2048

GOOGLE_MODEL_PREFIX = "models/"
GOOGLE_CHAT_METHOD = "generateContent"
# The answer's key that holds the entries, by provider: OpenAI-shaped lists use ``data``; xAI's language
# models list and Google's use ``models``.
DATA_KEY = "data"
MODELS_KEY = "models"

# Ids that name no chat model (lower-case substrings), and the prefix of a fine-tune (D25: a workspace's
# private models wait for rows that belong to a workspace).
NON_CHAT_ID_MARKERS: Tuple[str, ...] = (
    "image", "dall-e", "sora", "video", "veo",
    "audio", "realtime", "live", "tts", "speech", "transcribe", "whisper",
    "embed", "moderation",
)
# OpenAI's completion-only models answer no chat call.
OPENAI_COMPLETION_ONLY_MARKERS: Tuple[str, ...] = ("babbage", "davinci", "-instruct")
FINE_TUNE_PREFIXES: Tuple[str, ...] = ("ft:",)

# A provider's stated size, by the field names a models list may use; the first present wins.
CONTEXT_FIELDS: Tuple[str, ...] = ("inputTokenLimit", "context_window", "context_length", "max_input_tokens")
OUTPUT_FIELDS: Tuple[str, ...] = ("outputTokenLimit", "max_output_tokens", "max_completion_tokens")

NO_BASE_URL_MESSAGE = "{label}'s address is not configured, so its models list cannot be read."
REFUSED_KEY_MESSAGE = "{label} refused the API key (HTTP {status}). Check the {label} key in Settings > Model keys."
HTTP_ERROR_MESSAGE = "{label}'s models list answered HTTP {status}."
UNREACHABLE_MESSAGE = "Could not reach {label}'s models list ({error})."
TOO_LARGE_MESSAGE = "{label}'s models list was larger than {limit} bytes; nothing was changed."
TOO_SLOW_MESSAGE = "{label}'s models list took longer than {seconds:.0f} seconds; nothing was changed."
TOO_MANY_PAGES_MESSAGE = "{label}'s models list kept paging past {pages} pages; nothing was changed."
TOO_MANY_MODELS_MESSAGE = "{label}'s models list named more than {limit} models; nothing was changed."
MALFORMED_MESSAGE = "{label}'s models list was not in the form expected; nothing was changed."

_REFUSED_STATUSES = (401, 403)
_FIRST_ERROR_STATUS = 400
# Asked uncompressed, so the byte cap counts what is held in memory.
_PLAIN_BODY = {"Accept-Encoding": "identity", "Accept": "application/json"}
_clock: Callable[[], float] = time.monotonic


class ModelListError(RuntimeError):
    """A models list could not be read, worded for the owner; it never carries the key."""


@dataclass(frozen=True)
class ListedModel:
    """One model as the provider's list names it; a field the list does not state is None."""

    model_id: str
    display_name: Optional[str] = None
    context_window: Optional[int] = None
    max_output_tokens: Optional[int] = None
    aliases: Tuple[str, ...] = ()


@dataclass(frozen=True)
class KeyedList:
    """Where a provider's list is, how its key is sent, where its entries sit and how one is read."""

    slug: str
    url: Callable[[], Optional[str]]
    auth: Callable[[str], Dict[str, str]]
    entries_key: str
    entry: Callable[[Dict[str, Any]], Optional[ListedModel]]
    paged: bool = False
    markers: Tuple[str, ...] = NON_CHAT_ID_MARKERS


# --------------------------------------------------------------------------- #
# Reading one entry
# --------------------------------------------------------------------------- #


def _positive_int(value: Any) -> Optional[int]:
    """A whole number above zero, given as an int or as its digits. A float is not a token count (1.5
    would be stored as 1, and an infinite one cannot be turned into an int at all), nor is a bool."""
    if isinstance(value, (bool, float)):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if number > 0 else None


def _first_int(entry: Dict[str, Any], fields: Iterable[str]) -> Optional[int]:
    return next((n for n in (_positive_int(entry.get(f)) for f in fields) if n is not None), None)


def _is_control(char: str) -> bool:
    """A control or format character (Unicode ``Cc``/``Cf``: line breaks, escapes, direction overrides)."""
    return unicodedata.category(char) in CONTROL_CATEGORIES


def _valid_id(value: Any) -> Optional[str]:
    """The id as the provider sent it, or None when it is empty, too long, or holds any whitespace or a control
    character (an id is used as it is, so it is never cleaned into a different one)."""
    if not isinstance(value, str) or not 0 < len(value) <= MAX_ID_CHARS:
        return None
    return None if any(char.isspace() or _is_control(char) for char in value) else value


def _name(value: Any) -> Optional[str]:
    """A display name with its control characters taken out and its whitespace runs made one space; None when
    nothing is left."""
    if not isinstance(value, str):
        return None
    shown = "".join(" " if char.isspace() else char for char in value if char.isspace() or not _is_control(char))
    return " ".join(shown.split())[:MAX_NAME_CHARS].rstrip() or None


def _stated(model_id: str, entry: Dict[str, Any], name: Any = None, aliases: Tuple[str, ...] = ()) -> ListedModel:
    return ListedModel(model_id=model_id, display_name=_name(name), context_window=_first_int(entry, CONTEXT_FIELDS),
                       max_output_tokens=_first_int(entry, OUTPUT_FIELDS), aliases=aliases)


def openai_shaped_entry(entry: Dict[str, Any]) -> Optional[ListedModel]:
    """An OpenAI-shaped entry (``id``, and any size it states), or None without a usable id."""
    model_id = _valid_id(entry.get("id"))
    return _stated(model_id, entry) if model_id else None


def xai_entry(entry: Dict[str, Any]) -> Optional[ListedModel]:
    """An xAI language model: its ``id`` and the ``aliases`` xAI answers to for it."""
    model_id = _valid_id(entry.get("id"))
    if not model_id:
        return None
    raw = entry.get("aliases")
    aliases = tuple(a for a in (_valid_id(v) for v in raw) if a) if isinstance(raw, list) else ()
    return _stated(model_id, entry, aliases=aliases)


def google_entry(entry: Dict[str, Any]) -> Optional[ListedModel]:
    """A Gemini model that answers ``generateContent``: ``models/<id>``, its name and its stated limits."""
    methods = entry.get("supportedGenerationMethods")
    if not isinstance(methods, list) or GOOGLE_CHAT_METHOD not in methods:
        return None
    name = entry.get("name")
    if not isinstance(name, str) or not name.startswith(GOOGLE_MODEL_PREFIX):
        return None
    model_id = _valid_id(name[len(GOOGLE_MODEL_PREFIX):])
    return _stated(model_id, entry, name=entry.get("displayName")) if model_id else None


def is_chat_id(model_id: str, markers: Tuple[str, ...] = NON_CHAT_ID_MARKERS) -> bool:
    """False for a fine-tune (``ft:``) and for an id carrying a non-chat marker."""
    lowered = model_id.lower()
    if lowered.startswith(FINE_TUNE_PREFIXES):
        return False
    return not any(marker in lowered for marker in markers)


# --------------------------------------------------------------------------- #
# Where each list is, and how its key is sent
# --------------------------------------------------------------------------- #


def _bearer(api_key: str) -> Dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"}


def _google_key(api_key: str) -> Dict[str, str]:
    return {"x-goog-api-key": api_key}


def _deepseek_url() -> Optional[str]:
    base = registry.base_url_for(DEEPSEEK)
    return f"{base.rstrip('/')}{MODELS_PATH}" if base else None


def _xai_url() -> Optional[str]:
    from core.llm.clients.grok_client import GrokProvider

    return f"{GrokProvider.API_BASE_URL.rstrip('/')}{XAI_LANGUAGE_MODELS_PATH}"


KEYED_LISTS: Dict[str, KeyedList] = {
    OPENAI: KeyedList(OPENAI, lambda: OPENAI_MODELS_URL, _bearer, DATA_KEY, openai_shaped_entry,
                      markers=NON_CHAT_ID_MARKERS + OPENAI_COMPLETION_ONLY_MARKERS),
    GOOGLE: KeyedList(GOOGLE, lambda: GOOGLE_MODELS_URL, _google_key, MODELS_KEY, google_entry, paged=True),
    DEEPSEEK: KeyedList(DEEPSEEK, _deepseek_url, _bearer, DATA_KEY, openai_shaped_entry),
    GROK: KeyedList(GROK, _xai_url, _bearer, MODELS_KEY, xai_entry),
}


def label_for(slug: str) -> str:
    """The provider's name as the registry gives it, for a message."""
    spec = registry.get_spec(slug)
    return spec.label if spec else slug


# --------------------------------------------------------------------------- #
# The bounded read
# --------------------------------------------------------------------------- #


def _client() -> httpx.Client:
    """A client of its own for one list: a timeout on each step, no redirects followed."""
    return httpx.Client(timeout=httpx.Timeout(LIST_TIMEOUT_SECONDS), follow_redirects=False)


def _check_deadline(deadline: float, label: str) -> None:
    if _clock() > deadline:
        raise ModelListError(TOO_SLOW_MESSAGE.format(label=label, seconds=LIST_DEADLINE_SECONDS))


def _read_capped(response: httpx.Response, deadline: float, label: str) -> bytes:
    """The body, at most ``LIST_MAX_BYTES``, read before the deadline."""
    chunks: List[bytes] = []
    size = 0
    for chunk in response.iter_bytes():
        size += len(chunk)
        if size > LIST_MAX_BYTES:
            raise ModelListError(TOO_LARGE_MESSAGE.format(label=label, limit=LIST_MAX_BYTES))
        _check_deadline(deadline, label)
        chunks.append(chunk)
    return b"".join(chunks)


def _raise_for_status(status: int, label: str) -> None:
    if status in _REFUSED_STATUSES:
        raise ModelListError(REFUSED_KEY_MESSAGE.format(label=label, status=status))
    if status >= _FIRST_ERROR_STATUS:
        raise ModelListError(HTTP_ERROR_MESSAGE.format(label=label, status=status))


def _get_page(client: httpx.Client, url: str, headers: Dict[str, str], params: Dict[str, Any],
              deadline: float, label: str) -> Dict[str, Any]:
    """One page of the list as a JSON object, or ``ModelListError``."""
    _check_deadline(deadline, label)
    try:
        with client.stream("GET", url, headers=headers, params=params) as response:
            _raise_for_status(response.status_code, label)
            body = _read_capped(response, deadline, label)
    except httpx.HTTPError as exc:
        raise ModelListError(UNREACHABLE_MESSAGE.format(label=label, error=type(exc).__name__)) from exc
    try:
        page = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ModelListError(MALFORMED_MESSAGE.format(label=label)) from exc
    if not isinstance(page, dict):
        raise ModelListError(MALFORMED_MESSAGE.format(label=label))
    return page


def _entries(page: Dict[str, Any], source: KeyedList, label: str) -> List[Dict[str, Any]]:
    entries = page.get(source.entries_key)
    if entries is None:
        return []
    if not isinstance(entries, list):
        raise ModelListError(MALFORMED_MESSAGE.format(label=label))
    return [entry for entry in entries if isinstance(entry, dict)]


def _next_token(page: Dict[str, Any], source: KeyedList, label: str) -> Optional[str]:
    """The next page's token, or None at the end of the list. A token that is not text, or is longer
    than ``MAX_PAGE_TOKEN_CHARS``, fails the read: ending the list there would leave pages unread, and a
    list read with the install's key retires what it does not name."""
    token = page.get("nextPageToken") if source.paged else None
    if token is None or token == "":
        return None
    if not isinstance(token, str) or len(token) > MAX_PAGE_TOKEN_CHARS:
        raise ModelListError(MALFORMED_MESSAGE.format(label=label))
    return token


def _read_pages(client: httpx.Client, source: KeyedList, url: str, headers: Dict[str, str],
                label: str) -> List[Dict[str, Any]]:
    """Every entry of every page, held to the page, model and time caps."""
    deadline = _clock() + LIST_DEADLINE_SECONDS
    entries: List[Dict[str, Any]] = []
    token: Optional[str] = None
    for _ in range(LIST_MAX_PAGES):
        params: Dict[str, Any] = {"pageSize": GOOGLE_PAGE_SIZE} if source.paged else {}
        if token:
            params = {**params, "pageToken": token}
        page = _get_page(client, url, headers, params, deadline, label)
        entries = entries + _entries(page, source, label)
        if len(entries) > LIST_MAX_MODELS:
            raise ModelListError(TOO_MANY_MODELS_MESSAGE.format(label=label, limit=LIST_MAX_MODELS))
        token = _next_token(page, source, label)
        if not token:
            return entries
    raise ModelListError(TOO_MANY_PAGES_MESSAGE.format(label=label, pages=LIST_MAX_PAGES))


def fetch_listed(slug: str, api_key: str) -> List[ListedModel]:
    """Every model ``slug``'s own list names for ``api_key``, chat or not, in the list's order, each id
    once. Raises ``ModelListError`` (no list, a refusal, an unreadable or oversized answer, a cap)."""
    source = KEYED_LISTS[slug]
    label = label_for(slug)
    url = source.url()
    if not url:
        raise ModelListError(NO_BASE_URL_MESSAGE.format(label=label))
    headers = {**_PLAIN_BODY, **source.auth(api_key)}
    with _client() as client:
        entries = _read_pages(client, source, url, headers, label)
    listed = [model for model in (source.entry(entry) for entry in entries) if model is not None]
    skipped = len(entries) - len(listed)
    if skipped:
        logger.info("[CatalogSync] %s: %d list entries were not models it reads and were skipped", label, skipped)
    return _first_of_each(listed)


def _first_of_each(listed: List[ListedModel]) -> List[ListedModel]:
    """Each id once, as the list first names it, in the list's order."""
    seen: Dict[str, ListedModel] = {}
    for model in listed:
        seen.setdefault(model.model_id, model)
    return list(seen.values())


def chat_models(slug: str, listed: List[ListedModel]) -> List[ListedModel]:
    """The listed models that are chat models, by ``slug``'s markers (``is_chat_id``)."""
    markers = KEYED_LISTS[slug].markers
    return [model for model in listed if is_chat_id(model.model_id, markers)]


__all__ = [
    "FINE_TUNE_PREFIXES", "KEYED_LISTS", "KEYED_LIST_PROVIDERS", "LIST_DEADLINE_SECONDS", "LIST_MAX_BYTES",
    "LIST_MAX_MODELS", "LIST_MAX_PAGES", "LIST_TIMEOUT_SECONDS", "ListedModel", "ModelListError",
    "NON_CHAT_ID_MARKERS", "OPENAI_COMPLETION_ONLY_MARKERS", "chat_models", "fetch_listed", "google_entry",
    "is_chat_id", "label_for", "openai_shaped_entry", "xai_entry",
]
