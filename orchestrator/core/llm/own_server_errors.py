"""Plain sentences for a call to your own model server that failed (PRD-285 §5.6, §5.7, US-105).

A call to ``own_server`` that fails for one of six reasons gets its own sentence, naming the server
by its scheme, host and port only (``endpoint_check.address_label``: never a path, never a key):

- **no such model**: the server has no model by that name (a 404, or a 400 that says so). It is
  never a lasting refusal: a mistyped name, or a server that loaded another model, must not retire
  the catalogue row or mark the agent (PRD-285 B11), so the client types it as not ``definitive``;
- **cannot connect** and **key refused** (401/403): ``endpoint_check``'s own sentences;
- **timeout**: the server did not answer in time;
- **tools refused**: the server refused the request because it carried tools. There is no silent
  retry without them for your own server: the sentence says what to check;
- **request too large**: the server answered that the request is larger than the model reads, with
  the size the platform holds for the model when it can be read off the event loop.

Two more come from the same answers:

- **address not found**: a 404 that names no model. The address is wrong (often ``/v1`` left
  off), so the sentence sends the person to where the address is set, never to the model picker;
- **connection dropped**: the connection was lost after a streamed reply had started.

And one from the pin (PRD-285 §5.12):

- **address refused**: where the edition guards a workspace's endpoint, the call to a workspace's own
  address is pinned (``core.security.pinned_http``), and the pin refused it before connecting: not
  https, inside a private, loopback, link-local or metadata range, on ``WEB_ACCESS_DENY``, or not found
  in DNS. Nothing was sent, so it is never "could not connect"; the sentence says where to change it.

Three from the limits on a call to a workspace's own server on a guarded edition (PRD-285 §5.12,
``own_server_limits``; ``call_limits.CallLimitReached``):

- **took too long**: the exchange (connecting, sending, the answer) was still going when its total
  time limit ran out;
- **answer too large**: the answer was larger than its size limit, or came compressed and so was not
  read;
- **too many calls**: as many calls from that workspace as allowed were already in progress; this one
  was not sent.

And one before any call: **key unreadable**, the workspace's key could not be read for the address
saved with it, so there is no address to call (``own_server_models.KEY_UNREADABLE``).

None of them is retried against another provider, remembered as a refusal, or reworded by the
manager. A refusal that matches nothing here keeps the client's existing handling.

Every sentence fits the 200 characters a chat turn's error keeps (``turn_errors.RAW_MESSAGE_CHARS``)
with a 40-character host and a 40-character model name.

How servers word the last two differs. The phrases matched are below, by server. They are inferred
from each server's published behaviour and source, not observed against a running server.
"""
from __future__ import annotations

import asyncio
import contextvars
import logging
from contextlib import contextmanager
from typing import Any, Iterator, Optional, Tuple

from core.llm import endpoint_check

logger = logging.getLogger(__name__)

OWN_SERVER = "own_server"

# The route (``core.llm.model_size.CallRoute``) of the manager's call to your own server in flight, set
# by ``LLMManager`` around its provider call (:func:`calls_by`): "too large" then gives the size of the
# row the context guard sized that call by. None: no manager said (a provider used directly).
_CALL_ROUTE: contextvars.ContextVar[Any] = contextvars.ContextVar("prd285_own_server_call_route", default=None)

# The reasons, one per sentence.
NO_SUCH_MODEL = "no_such_model"
CANNOT_CONNECT = "cannot_connect"
KEY_REFUSED = "key_refused"
TIMEOUT = "timeout"
TOOLS_REFUSED = "tools_refused"
TOO_LARGE = "too_large"
ADDRESS_NOT_FOUND = "address_not_found"
CONNECTION_DROPPED = "connection_dropped"
ADDRESS_REFUSED = "address_refused"
TOOK_TOO_LONG = "took_too_long"
ANSWER_TOO_LARGE = "answer_too_large"
TOO_MANY_CALLS = "too_many_calls"
KEY_UNREADABLE = "key_unreadable"

HTTP_BAD_REQUEST = 400
HTTP_NOT_FOUND = 404
# A gateway in front of the server answers 504 when the server does not; 408 is the server's own.
TIMEOUT_STATUSES = frozenset({408, 504})
# "No such model" is read only from these; tools and size from any error status (TGI answers 422,
# and a server may answer a refused option with a 500).
NO_SUCH_MODEL_STATUSES = frozenset({HTTP_BAD_REQUEST, HTTP_NOT_FOUND})

# ── "tools refused": the server will not take a request that carries tools ──────────────────
# vLLM, started without tool calling: '"auto" tool choice requires --enable-auto-tool-choice and
# --tool-call-parser to be set'.
VLLM_TOOLS_REFUSED = ("enable-auto-tool-choice", "tool-call-parser")
# Ollama, for a model whose template has no tools: '<model> does not support tools'.
OLLAMA_TOOLS_REFUSED = ("does not support tools",)
# llama.cpp's llama-server, started without its chat templates: 'tools param requires --jinja flag'.
LLAMA_CPP_TOOLS_REFUSED = ("requires --jinja",)
# OpenRouter's wording, which the client's retry without tools matches. A gateway in front of your
# own server may pass it on; matched here so that retry is never taken for your own server.
OPENROUTER_TOOLS_REFUSED = ("not support tool use", "no endpoints found that support tool")
TOOLS_REFUSED_PHRASES = (VLLM_TOOLS_REFUSED + OLLAMA_TOOLS_REFUSED + LLAMA_CPP_TOOLS_REFUSED
                         + OPENROUTER_TOOLS_REFUSED)

# ── "request too large": more than the model reads ──────────────────────────────────────────
# vLLM (and OpenAI's own wording, which vLLM copies): "This model's maximum context length is
# 32768 tokens. However, you requested ..."; OpenAI's error code.
VLLM_TOO_LARGE = ("maximum context length", "context_length_exceeded")
# llama.cpp's llama-server: "the request exceeds the available context size, try increasing it"
# (error type ``exceed_context_size_error``).
LLAMA_CPP_TOO_LARGE = ("exceeds the available context size", "exceed_context_size")
# Hugging Face TGI: "Input validation error: `inputs` tokens + `max_new_tokens` must be <= 4096."
# (matched with the backticks taken out).
TGI_TOO_LARGE = ("max_new_tokens must be <=",)
# LM Studio: "... the model is loaded with context length of only 4096 tokens ...".
LM_STUDIO_TOO_LARGE = ("context length of only",)
TOO_LARGE_PHRASES = VLLM_TOO_LARGE + LLAMA_CPP_TOO_LARGE + TGI_TOO_LARGE + LM_STUDIO_TOO_LARGE
# Ollama cuts a long prompt to its window without an error, so it has no phrase here.

# ── "no such model": on a 400 (a 404 that names a model is enough) ─────────────────────────
# vLLM: "The model `x` does not exist."; Ollama: 'model "x" not found, try pulling it first';
# a LiteLLM-style gateway: "Invalid model name passed in model=x".
NO_SUCH_MODEL_PHRASES = ("does not exist", "not found", "no such model", "unknown model", "is not a valid model",
                         "invalid model")

NO_SUCH_MODEL_SENTENCE = "The model server at {host} has no model called {model}."
TIMEOUT_SENTENCE = "The model server at {host} did not answer in time."
TOOLS_REFUSED_SENTENCE = ("The model server at {host} refused the tools in this request. Turn on tool calling "
                          "there, or turn off \"Can use tools\" for {model}.")
TOO_LARGE_SENTENCE = "The model server at {host} says this request is larger than {model} reads."
TOO_LARGE_HELD = " Its size here is {window:,} tokens: check the server's."
ADDRESS_NOT_FOUND_SENTENCE = "The model server at {host} answered \"not found\" for this address."
WORKSPACE_ADDRESS_HINT = " Check the address in Settings → Model keys, including /v1 where the server needs it."
INSTALL_ADDRESS_HINT = " Check {setting} on the API service, including /v1 where the server needs it."
CONNECTION_DROPPED_SENTENCE = "The model server at {host} closed the connection before the reply was finished."
TOOK_TOO_LONG_SENTENCE = "The answer from the model server at {host} took longer than this install allows."
ANSWER_TOO_LARGE_SENTENCE = "The answer from the model server at {host} was larger than this install allows."
TOO_MANY_CALLS_SENTENCE = ("Too many requests from this workspace to the model server at {host} are already "
                           "in progress. Try again in a moment.")
# The sentences that need only the host and the model's name.
_PLAIN_SENTENCES = {
    NO_SUCH_MODEL: NO_SUCH_MODEL_SENTENCE,
    TIMEOUT: TIMEOUT_SENTENCE,
    TOOLS_REFUSED: TOOLS_REFUSED_SENTENCE,
    CANNOT_CONNECT: endpoint_check.CANNOT_CONNECT_SENTENCE,
    CONNECTION_DROPPED: CONNECTION_DROPPED_SENTENCE,
    ADDRESS_REFUSED: endpoint_check.ADDRESS_REFUSED_SENTENCE,
    TOOK_TOO_LONG: TOOK_TOO_LONG_SENTENCE,
    ANSWER_TOO_LARGE: ANSWER_TOO_LARGE_SENTENCE,
    TOO_MANY_CALLS: TOO_MANY_CALLS_SENTENCE,
}


class OwnServerCallFailed(ValueError):
    """A call to your own model server failed for a reason written for the person (``reason``).

    ``names_the_server``: the message is the person's sentence, shown as it is, never reworded.
    """

    names_the_server = True

    def __init__(self, message: str, *, reason: str, model: str = "") -> None:
        super().__init__(message)
        self.provider = OWN_SERVER
        self.reason = reason
        self.model = model


def _sdk_errors(name: str) -> Tuple[type, ...]:
    """The OpenAI SDK's error class ``name``, when the SDK has one."""
    try:
        import openai
    except ImportError:  # pragma: no cover - the SDK is a hard dependency
        return ()
    found = getattr(openai, name, None)
    return (found,) if isinstance(found, type) else ()


def _transport_errors(name: str) -> Tuple[type, ...]:
    """httpx's error class ``name``: what a streamed reply raises when its connection fails while it is
    read, which the SDK may pass on unwrapped."""
    try:
        import httpx
    except ImportError:  # pragma: no cover - the SDK's own transport
        return ()
    found = getattr(httpx, name, None)
    return (found,) if isinstance(found, type) else ()


def _body_text(exc: BaseException) -> str:
    """The answer's raw body, when the SDK error carries a response that was read."""
    response = getattr(exc, "response", None)
    try:
        text = getattr(response, "text", "")
    except Exception:  # noqa: BLE001 - a body not read is no text; the error itself is still matched
        return ""
    return text if isinstance(text, str) else ""


def _said(exc: BaseException) -> str:
    """What the server said: its error body's message, the raw body and the error's text, lower case,
    on one line, backticks taken out (only ever matched against, never shown)."""
    body = getattr(exc, "body", None)
    message = body.get("message") if isinstance(body, dict) else None
    text = f"{message if isinstance(message, str) else ''} {_body_text(exc)} {exc}".replace("`", "")
    return " ".join(text.split()).lower()


def _says_any(said: str, phrases: Tuple[str, ...]) -> bool:
    return any(phrase in said for phrase in phrases)


def _no_such_model(status: Any, said: str, model: str) -> bool:
    """A 404 that names a model, or a 400 that says the model is not there."""
    if status not in NO_SUCH_MODEL_STATUSES:
        return False
    names_a_model = "model" in said or bool(model and model.lower() in said)
    if status == HTTP_NOT_FOUND:
        return names_a_model
    return names_a_model and _says_any(said, NO_SUCH_MODEL_PHRASES)


def _refused_request(exc: BaseException, status: Any, model: str, tools_sent: bool) -> Optional[str]:
    """Why the server refused the request's content, or None when nothing here matches."""
    if not isinstance(status, int) or status < HTTP_BAD_REQUEST:
        return None
    said = _said(exc)
    if tools_sent and _says_any(said, TOOLS_REFUSED_PHRASES):
        return TOOLS_REFUSED
    if _says_any(said, TOO_LARGE_PHRASES):
        return TOO_LARGE
    if _no_such_model(status, said, model):
        return NO_SUCH_MODEL
    if status == HTTP_NOT_FOUND:  # a 404 that names no model: nothing answers at this address
        return ADDRESS_NOT_FOUND
    return None


def _timed_out(exc: BaseException, status: Any) -> bool:
    if status in TIMEOUT_STATUSES:
        return True
    return status is None and isinstance(exc, _sdk_errors("APITimeoutError") + _transport_errors("TimeoutException"))


def _lost_connection(exc: BaseException, status: Any) -> bool:
    return status is None and isinstance(exc, _sdk_errors("APIConnectionError") + _transport_errors("TransportError"))


def limit_reason(exc: Optional[BaseException]) -> Optional[str]:
    """The reason for a limit on calls to a workspace's own server that ``exc`` reached (or was raised
    from), else None."""
    from core.security import pinned_http

    reached = pinned_http.limit_reached(exc)
    if isinstance(reached, pinned_http.AnswerTookTooLong):
        return TOOK_TOO_LONG
    if isinstance(reached, pinned_http.AnswerTooLarge):
        return ANSWER_TOO_LARGE
    if isinstance(reached, pinned_http.TooManyCalls):
        return TOO_MANY_CALLS
    return None


def limit_sentence(exc: Optional[BaseException], address: str) -> Optional[str]:
    """The person's sentence for a limit ``exc`` reached on a call to ``address``, else None: the key check,
    the Test button and the models list say it too (``endpoint_check.failure_sentence``)."""
    reason = limit_reason(exc)
    return None if reason is None else _PLAIN_SENTENCES[reason].format(host=endpoint_check.address_label(address))


def key_unreadable(model: str = "") -> OwnServerCallFailed:
    """The refusal of a call whose workspace key could not be read for its address: there is none to call,
    and the install's server is not the workspace's choice (PRD-285 §5.6)."""
    from core.llm.own_server_models import KEY_UNREADABLE as KEY_UNREADABLE_SENTENCE

    return OwnServerCallFailed(KEY_UNREADABLE_SENTENCE, reason=KEY_UNREADABLE, model=model)


def reason_for(exc: BaseException, model: str, *, tools_sent: bool, after_start: bool = False) -> Optional[str]:
    """Which reason ``exc`` is, or None. ``after_start``: it was raised while a streamed reply was read,
    so a lost connection was dropped, not refused. Pure: no lookups."""
    from core.security.pinned_http import refused_by_the_pin

    limit = limit_reason(exc)
    if limit is not None:
        return limit
    if refused_by_the_pin(exc):
        return ADDRESS_REFUSED
    status = getattr(exc, "status_code", None)
    if _timed_out(exc, status):
        return TIMEOUT
    if status in endpoint_check.KEY_REFUSED_STATUSES:
        return KEY_REFUSED
    if _lost_connection(exc, status):
        return CONNECTION_DROPPED if after_start else CANNOT_CONNECT
    return _refused_request(exc, status, model, tools_sent)


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


@contextmanager
def calls_by(llm_manager: Any) -> Iterator[None]:
    """Around ``llm_manager``'s provider call: on your own server, the call's route (its model and the
    server its workspace sends to, as ``route_of`` reads it for the context guard) is the one
    :func:`held_window` reads. Any other provider: nothing is set."""
    from core.llm.model_size import route_of

    route = route_of(llm_manager)
    token = _CALL_ROUTE.set(route if route is not None and route.provider == OWN_SERVER else None)
    try:
        yield
    finally:
        _CALL_ROUTE.reset(token)


def _held_route(llm_config: Any) -> Optional[Tuple[str, Any]]:
    """(model, serving) of the row to read: the manager's route when it set one, else the config's,
    with the workspace of the usage scope. None when a workspace's own server is not known."""
    route = _CALL_ROUTE.get()
    if route is not None:
        return route.model, route.serving
    from core.llm import own_server_models as own
    from core.llm.usage_context import current_usage_scope

    serving = own.serving_for_call(llm_config, current_usage_scope().get("workspace_id"))
    if getattr(llm_config, "endpoint_from_key", False) and serving is None:
        return None
    return getattr(llm_config, "model", "") or "", serving


def held_window(llm_config: Any) -> Optional[int]:
    """The context window the platform holds for this call's model, on the server that received it:
    the row the context guard sized the call by, when a manager made it (:func:`calls_by`).

    Read only off the event loop (the client's blocking call runs in a worker thread): on the loop,
    None. None too when the server is a workspace's own and the workspace is not known, when there
    is no row, and when the lookup fails (logged): the sentence is then said without the number.
    """
    if _on_event_loop():
        return None
    held = _held_route(llm_config)
    if held is None:
        return None
    from core.database.database import SessionLocal
    from core.llm import own_server_models as own

    db = SessionLocal()
    try:
        window = getattr(own.row_for_call(db, held[0], held[1]), "context_window", None)
    except Exception:
        logger.exception("Could not read the size held for a model on your own model server")
        return None
    finally:
        db.close()
    return window if isinstance(window, int) and not isinstance(window, bool) and window > 0 else None


def _address_hint(from_key: bool) -> str:
    """Where the address is set: Settings for a workspace's own server, the install's setting otherwise."""
    if from_key:
        return WORKSPACE_ADDRESS_HINT
    from core.llm.providers import get_spec  # at call time: the registry imports the clients, which import this

    spec = get_spec(OWN_SERVER)
    return INSTALL_ADDRESS_HINT.format(setting=(spec.base_url_key if spec else None) or "the server's address")


def sentence(reason: str, exc: BaseException, *, address: str, model: str, window: Optional[int] = None,
             from_key: bool = False) -> str:
    """The person's sentence for ``reason``, naming the server at ``address`` by its host only.
    ``from_key``: the address is a workspace's own (Settings), not the install's."""
    host = endpoint_check.address_label(address)
    if reason == KEY_REFUSED:
        return endpoint_check.KEY_REFUSED_SENTENCE.format(host=host, status=getattr(exc, "status_code", None))
    if reason == ADDRESS_NOT_FOUND:
        return ADDRESS_NOT_FOUND_SENTENCE.format(host=host) + _address_hint(from_key)
    if reason == TOO_LARGE:
        held = TOO_LARGE_HELD.format(window=window) if window else ""
        return TOO_LARGE_SENTENCE.format(host=host, model=model) + held
    return _PLAIN_SENTENCES[reason].format(host=host, model=model)


def plain_failure(exc: BaseException, llm_config: Any, *, address: str, tools_sent: bool,
                  after_start: bool = False) -> Optional[Tuple[str, str]]:
    """``(reason, sentence)`` for a failed call to your own model server, or None when ``exc`` is none
    of the reasons. The size for "request too large" is read here, off the event loop only."""
    model = getattr(llm_config, "model", "") or ""
    reason = reason_for(exc, model, tools_sent=tools_sent, after_start=after_start)
    if reason is None:
        return None
    window = held_window(llm_config) if reason == TOO_LARGE else None
    return reason, sentence(reason, exc, address=address, model=model, window=window,
                            from_key=bool(getattr(llm_config, "endpoint_from_key", False)))


def names_the_server(exc: BaseException) -> bool:
    """Is ``exc``'s message a sentence written for the person about your own model server?"""
    return getattr(exc, "names_the_server", False) is True


__all__ = [
    "ADDRESS_NOT_FOUND", "ADDRESS_REFUSED", "ANSWER_TOO_LARGE", "CANNOT_CONNECT", "CONNECTION_DROPPED", "KEY_REFUSED",
    "KEY_UNREADABLE", "NO_SUCH_MODEL", "NO_SUCH_MODEL_PHRASES", "OWN_SERVER", "OwnServerCallFailed",
    "TIMEOUT", "TOOK_TOO_LONG", "TOOLS_REFUSED", "TOOLS_REFUSED_PHRASES", "TOO_LARGE", "TOO_LARGE_PHRASES",
    "TOO_MANY_CALLS", "calls_by", "held_window", "key_unreadable", "limit_reason", "limit_sentence",
    "names_the_server", "plain_failure", "reason_for", "sentence",
]
