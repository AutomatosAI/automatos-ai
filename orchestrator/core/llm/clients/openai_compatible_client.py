"""
OpenAI-compatible provider adapter (PRD-236 S0.2)
=================================================

One client for every provider that speaks the OpenAI chat-completions
protocol behind its own base URL: OpenRouter, NVIDIA (build.nvidia.com),
DeepSeek. Which one is decided by ``LLMConfig.provider`` through the
registry (``core/llm/providers.py``): base URL, env key, attribution headers
and the rate-limit note all come from the spec, never from a per-provider
subclass. This file is the former ``openrouter_client.py`` generalised; the
OpenRouter-specific behaviours (Referer/Title headers, the ``images`` field
on image models, the two tool-choice retries) are kept because they are
harmless on the other providers.

Rate limits are honest: a 429 raises ``ProviderRateLimitError`` carrying the
spec's note. There is no retry and no reroute here — the manager has no
silent fallbacks (PRD-236 Q2: free must never silently become paid).
"""

import logging
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from .base import BaseLLMProvider, LLMConfig, LLMResponse, accepts_sampling_params, start_blocking
from .live_read import read_live
from .openai_chat_request import chat_kwargs, level_off_kwargs
from .openai_shared import openai_client
from core.llm import providers as registry
from core.llm.reasoning import coalesce_reasoning, reasoning_from_fields, split_think_tags
from core.llm.reasoning_openrouter import StreamedDetails, details_of
from core.llm.reasoning_request import create_without_refused

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover — the SDK is a hard dependency in production
    OpenAI = None

from core.llm.web_citations import citations_from_annotations, sources_markdown  # PRD-240
from core.llm.clients.search_recovery import SearchRecoveringClient  # F264
from core.llm.no_key import no_key_sentence
from core.llm import own_server_errors
from core.llm.own_server_messages import system_first

logger = logging.getLogger(__name__)


def _extra(obj: Any, key: str) -> Any:
    """A field the SDK did not type (OpenRouter's ``cost``) — pydantic keeps it
    in ``model_extra``; a plain namespace keeps it as an attribute."""
    value = getattr(obj, key, None)
    if value is None:
        extra = getattr(obj, "model_extra", None)
        if isinstance(extra, dict):
            value = extra.get(key)
    return value


def usage_dict(usage: Any) -> Dict[str, Any]:
    """The platform's usage dict from an OpenAI-shaped ``usage`` object.

    ``prompt_tokens`` already INCLUDES cached prompt tokens
    (``prompt_tokens_details.cached_tokens``) — reported beside it, with the
    cache writes. OpenRouter adds ``cost`` (the credits it charged for THIS
    call, in USD) when the request asked for it (``usage: {include: true}``) —
    that exact figure beats every price estimate downstream (2026-09-09). The
    provider-side ``upstream_inference_cost`` is added only on a BYOK call.
    """
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    details = getattr(usage, "prompt_tokens_details", None)
    cached = int(getattr(details, "cached_tokens", 0) or 0) if details is not None else 0
    # OpenRouter reports Anthropic cache writes beside the reads (2026-09-16).
    written = int(_extra(details, "cache_write_tokens") or 0) if details is not None else 0
    out: Dict[str, Any] = {
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
        "cache_read_tokens": cached,
        "cache_write_tokens": written,
    }
    cost = _extra(usage, "cost")
    if isinstance(cost, (int, float)):
        # ``cost`` is what OpenRouter charged the account. ``cost_details.
        # upstream_inference_cost`` is documented as the provider's own charge on
        # a BYOK request (the account pays OpenRouter a fee, the provider bills
        # the user's key) — but on a plain request OpenRouter returns it EQUAL to
        # ``cost`` (observed 2026-09-16: cost 4.6e-06, upstream 4.6e-06,
        # is_byok false), so adding the two doubled every OpenRouter row since
        # 2026-09-09. Add the upstream figure only when the call really was BYOK.
        upstream = 0.0
        if bool(_extra(usage, "is_byok")):
            cost_details = _extra(usage, "cost_details")
            if isinstance(cost_details, dict):
                upstream = float(cost_details.get("upstream_inference_cost") or 0)
            elif cost_details is not None:
                upstream = float(_extra(cost_details, "upstream_inference_cost") or 0)
        out["cost"] = float(cost) + upstream
    return out

DEFAULT_TIMEOUT_SECONDS = 180.0
# A call to a workspace's own model server on a guarded edition is tried once (PRD-285 §5.12).
WORKSPACE_SERVER_RETRIES = 0
# The one route whose answer's reasoning_details go back on the next tool round (core.llm.reasoning_openrouter).
OPENROUTER = "openrouter"


class ProviderRateLimitError(ValueError):
    """The serving provider refused the call with HTTP 429."""


# The words of a rate limit, for an error that carries no HTTP status.
_SAYS_RATE_LIMIT = re.compile(r"error code:\s*429\b|rate[ _-]limit|too many requests", re.IGNORECASE)


def _is_rate_limited(exc: Exception) -> bool:
    """A refusal is a rate limit by its HTTP status when it has one: "429" can stand in any error's
    text (a request id, a token count). Without a status, by its code or its words."""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status == 429
    return str(getattr(exc, "code", None)) == "429" or bool(_SAYS_RATE_LIMIT.search(str(exc)))


# The answers of a route whose model takes no tools.
_NO_TOOLS_PHRASES = ("not support tool use", "No endpoints found that support tool")


def _refuses_tools(exc: Exception, kwargs: Dict[str, Any]) -> bool:
    """Whether ``exc`` refuses the tools of the request ``kwargs``. The OUTGOING tools count: a call
    the caller gave none may still carry the provider's own search tool (PRD-240)."""
    return bool(kwargs.get("tools")) and any(phrase in str(exc) for phrase in _NO_TOOLS_PHRASES)


def _without_tools(kwargs: Dict[str, Any], model: Optional[str]) -> Dict[str, Any]:
    """The request without its tools (a new dict), logged: the model answers without them."""
    logger.warning("Model %s does not support tool use — retrying without tools", model)
    return {key: value for key, value in kwargs.items() if key not in ("tools", "tool_choice")}


class ProviderModelUnavailableError(ValueError):
    """The serving provider does not offer the requested model (a 404, or a 400
    that says the id is not a valid / known model). PRD-239 S4.

    F141: ``definitive`` when the provider's own answer names THIS model and says
    it does not offer it (``_refused_for_good``). Only a definitive refusal is
    remembered (core.llm.model_refusals); the looser markers below still word
    the chat's message.

    PRD-285 US-105: ``names_the_server`` when the message is your own model server's plain
    sentence, shown as it is (never reworded, never remembered: ``definitive`` is False)."""

    def __init__(self, message: str, *, provider: str = "", model: str = "",
                 definitive: bool = False, said: str = "", names_the_server: bool = False) -> None:
        super().__init__(message)
        self.provider = provider
        self.model = model
        self.definitive = definitive
        self.said = said
        self.names_the_server = names_the_server


# F141: the answers that say the provider does not offer the named model...
_NOT_OFFERED_PHRASES = (
    "is not a valid model",
    "model not found",
    "no such model",
    "unknown model",
    "does not exist",
)
# ...and the ones that never do, whatever else they say: the model exists, but not
# for this request's features, this account's policy or this key's access.
_NOT_A_CATALOG_ANSWER = (
    "that support",
    "requested parameters",
    "context length",
    "image input",
    "data policy",
    "providers are available",
    "access",
    "permission",
    "not allowed",
)


def _provider_said(exc: Exception) -> str:
    """The provider's own error message: the body's ``message``, else the text."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict) and isinstance(body.get("message"), str):
        return body["message"]
    return str(exc)


def _refused_for_good(exc: Exception, model: str) -> bool:
    """A 400/404 whose answer names ``model`` and says the provider does not offer
    it. A bare 404 (a wrong base URL) and a feature, policy or access refusal
    never count, nor does a rate limit, a 5xx or a timeout (no 400/404)."""
    if getattr(exc, "status_code", None) not in (400, 404) or not model:
        return False
    said = " ".join(_provider_said(exc).split()).lower()
    wanted = model.lower()
    if wanted not in said:
        return False
    words = said.replace(wanted, " ")          # the provider's words, not the id's
    if any(marker in words for marker in _NOT_A_CATALOG_ANSWER):
        return False
    if said.rstrip(" .") == f"no endpoints found for {wanted}":
        return True
    return any(phrase in words for phrase in _NOT_OFFERED_PHRASES)


_MODEL_UNAVAILABLE_MARKERS = (
    "not a valid model",
    "model not found",
    "no such model",
    "does not exist",
    "unknown model",
    "is not available",
    "not supported model",
)


def _is_model_unavailable(exc: Exception) -> bool:
    text = str(exc).lower()
    if "model" not in text:
        return False
    if getattr(exc, "status_code", None) == 404:
        return True
    return any(marker in text for marker in _MODEL_UNAVAILABLE_MARKERS)


class _StreamAssembler:
    """Folds chat-completion stream chunks into one ``LLMResponse``.

    Text and reasoning deltas are yielded as they arrive; tool-call argument
    fragments (keyed by ``index``) are concatenated; the last chunk's usage and
    finish_reason win. Inline ``<think>`` tags are lifted out of the final text
    for models that think in-band.
    """

    def __init__(self) -> None:
        self.text: List[str] = []
        self.reasoning: List[str] = []
        self.tool_calls: Dict[int, Dict[str, Any]] = {}
        self.finish_reason: Optional[str] = None
        self.usage: Dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        self.model: Optional[str] = None
        # PRD-240: url_citation annotations ride the delta that closes a
        # provider-side web search; collected here, rendered once at the end.
        self.annotations: List[Any] = []
        self.details = StreamedDetails()  # OpenRouter's reasoning_details, joined by block (PRD-293)

    def feed(self, chunk: Any) -> List[Tuple[str, str]]:
        """Absorb one chunk; return the (kind, text) deltas to deliver live."""
        out: List[Tuple[str, str]] = []
        self.model = getattr(chunk, "model", None) or self.model
        usage = getattr(chunk, "usage", None)
        if usage is not None:
            self.usage = usage_dict(usage)
        choices = getattr(chunk, "choices", None) or []
        if not choices:
            return out
        choice = choices[0]
        self.finish_reason = getattr(choice, "finish_reason", None) or self.finish_reason
        delta = getattr(choice, "delta", None)
        if delta is None:
            return out
        try:
            raw = delta.model_dump()
        except Exception:
            raw = {k: getattr(delta, k, None) for k in ("content", "reasoning_content", "reasoning", "tool_calls")}
        reasoning = reasoning_from_fields(raw)
        if reasoning:
            self.reasoning.append(reasoning)
            out.append(("reasoning", reasoning))
        content = raw.get("content")
        if isinstance(content, str) and content:
            self.text.append(content)
            out.append(("text", content))
        for ann in raw.get("annotations") or []:
            self.annotations.append(ann)
        self.details.add(raw.get("reasoning_details"))
        for tc in raw.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            index = int(tc.get("index") or 0)
            slot = self.tool_calls.setdefault(index, {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
            if tc.get("id"):
                slot["id"] = tc["id"]
            if tc.get("type"):
                slot["type"] = tc["type"]
            fn = tc.get("function") or {}
            if fn.get("name"):
                slot["function"]["name"] += fn["name"]
            if fn.get("arguments"):
                slot["function"]["arguments"] += fn["arguments"]
        return out

    def sources(self) -> str:
        """The Sources footer for the citations seen so far ("" when none)."""
        return sources_markdown(citations_from_annotations(self.annotations))

    def response(self, provider: str, *, streamed: bool) -> LLMResponse:
        content, inline_reasoning = split_think_tags("".join(self.text))
        reasoning = coalesce_reasoning("".join(self.reasoning) or None, inline_reasoning)
        calls = [self.tool_calls[i] for i in sorted(self.tool_calls)] or None
        citations = citations_from_annotations(self.annotations) or None
        if citations:
            content += sources_markdown(citations)
        return LLMResponse(
            content=content,
            usage=self.usage,
            model=self.model,
            provider=provider,
            tool_calls=calls,
            finish_reason=self.finish_reason,
            reasoning=reasoning,
            reasoning_blocks=self.details.blocks() if provider == OPENROUTER else None,
            streamed=streamed,
            citations=citations,
        )


class OpenAICompatibleProvider(BaseLLMProvider):
    """Chat completions against any OpenAI-compatible base URL, spec-driven."""

    # True when the client calls a workspace's own model server through the pinned client (PRD-285 §5.12),
    # set by ``_initialize_client``.
    _workspace_server_call = False

    def __init__(self, config: LLMConfig):
        self.spec = registry.get_spec(config.provider.value if config.provider else None)
        if self.spec is None or self.spec.adapter != registry.ADAPTER_OPENAI_COMPATIBLE:
            raise ValueError(
                f"Provider '{getattr(config.provider, 'value', config.provider)}' is not an "
                "OpenAI-compatible provider in the registry (core/llm/providers.py)"
            )
        super().__init__(config)

    # ------------------------------------------------------------------ #
    # Client
    # ------------------------------------------------------------------ #

    def _initialize_client(self):
        if OpenAI is None:
            raise ImportError("OpenAI package not installed. Run: pip install openai")

        api_key = self._api_key()
        base_url = self._base_url()

        if not api_key:
            logger.warning(
                "%s API key not configured. Set %s or add a key in Settings → Models.",
                self.spec.label, self.spec.env_key or "the provider key",
            )
            self.client = None
            return
        if self.spec.endpoint_placeholder and not base_url:
            # PRD-285: a provider that lives at the customer's address has no default of its own;
            # the SDK's would send the call out of the network. No client: _require_client says why.
            logger.warning("%s has no address. Add one in Settings → Models or set %s.",
                           self.spec.label, self.spec.base_url_key or "its address")
            self.client = None
            return

        from core.llm.byok_endpoint import pinned_kwargs

        timeout = float(self.config.timeout) if self.config.timeout else DEFAULT_TIMEOUT_SECONDS
        pinned = pinned_kwargs(self.config.endpoint_from_key, timeout, limits=self._own_limits())
        self._workspace_server_call = bool(pinned) and self.spec.kind == registry.KIND_OWN
        client_kwargs: Dict[str, Any] = {"api_key": api_key, "base_url": base_url, "timeout": timeout, **pinned}
        if self._workspace_server_call:
            client_kwargs["max_retries"] = WORKSPACE_SERVER_RETRIES  # tried once: see _own_limits
        headers = registry.headers_for(self.spec.slug)
        if headers:
            client_kwargs["default_headers"] = headers
        self.client = SearchRecoveringClient(openai_client(OpenAI, **client_kwargs))  # F264: a failed web search fails no call
        logger.info("Initialized %s client with model: %s", self.spec.label, self.config.model)

    def _base_url(self) -> Optional[str]:
        """The address the client calls: a workspace's own when its key carried one (``endpoint_from_key``,
        never then the install's: PRD-285 §5.6), else the config's, else the provider's."""
        if self.config.endpoint_from_key:
            return self.config.base_url or None
        return self.config.base_url or registry.base_url_for(self.spec.slug)

    def _own_limits(self) -> Any:
        """The limits a call to a workspace's own model server is held to on a guarded edition (PRD-285
        §5.12, ``own_server_limits``); None for any other provider. Every request to an address a
        workspace saved goes through the pinned client (``byok_endpoint.pinned_kwargs``), streamed or not,
        with the call's own timeout; the install's address and any provider's fixed one keep the SDK's.

        A call to a workspace's own server on a guarded edition is tried once: its client is built with no
        retries (``WORKSPACE_SERVER_RETRIES``), so a refused address, a reached limit or a server that does
        not answer is one attempt. Its calls in flight are counted for the workspace the address belongs
        to (``LLMConfig.endpoint_owner``)."""
        if self.spec.kind != registry.KIND_OWN:
            return None
        from core.llm.own_server_limits import workspace_call_limits

        return workspace_call_limits(getattr(self.config, "endpoint_owner", None))

    def _call_pool(self) -> Any:
        """The executor this provider's blocking calls run on: the bounded pool of calls to a workspace's
        own model server (``own_server_limits.call_pool``) for such a call, else None (``start_blocking``'s own)."""
        if not self._workspace_server_call:
            return None
        from core.llm.own_server_limits import call_pool

        return call_pool()

    def _api_key(self) -> Optional[str]:
        """The key the client sends: the config's own; else the install's env key, but never to an
        address a workspace saved with its key (PRD-285 §5.2: the install's key stays with the
        install's server); else, for a provider whose key is optional, the no-key placeholder."""
        key = self.config.api_key
        if not key and not self.config.endpoint_from_key:
            key = registry.env_api_key(self.spec.slug)
        if not key and self.spec.key_optional:
            key = registry.NO_KEY_PLACEHOLDER
        return key or None

    def _require_client(self):
        if self.client is not None:
            return
        if getattr(self.config, "endpoint_from_key", False) and not self.config.base_url:
            # PRD-285 §5.6: the workspace's key could not be read for its address; never the install's.
            raise own_server_errors.key_unreadable(self.config.model or "")
        raise ValueError(no_key_sentence(self.spec.slug, self.config.model))

    def _rate_limit_error(self, exc: Exception) -> ProviderRateLimitError:
        note = self.spec.rate_limit_note or "The provider's rate limit was reached."
        return ProviderRateLimitError(
            f"{self.spec.label} rate limit reached for model '{self.config.model}'. {note}"
        )

    def _model_unavailable_error(self, exc: Exception) -> ProviderModelUnavailableError:
        return ProviderModelUnavailableError(
            f"{self.spec.label} does not offer the model '{self.config.model}' (any more). "
            "Pick another model in the agent's Model tab.",
            provider=self.spec.slug,
            model=self.config.model or "",
            definitive=_refused_for_good(exc, self.config.model or ""),
            said=" ".join(_provider_said(exc).split())[:300],
        )

    def _own_server_error(self, exc: Exception, tools_sent: bool, after_start: bool = False) -> Optional[ValueError]:
        """PRD-285 US-105: your own model server's plain sentence for ``exc`` (no such model, cannot
        connect, key refused, timeout, tools refused, request too large, an address that answers
        "not found", a connection dropped after a streamed reply started: ``after_start``), else
        None. Any other provider: None, so nothing changes for it."""
        if getattr(self.spec, "kind", None) != registry.KIND_OWN:
            return None
        address = self.config.base_url or registry.base_url_for(self.spec.slug) or ""
        found = own_server_errors.plain_failure(exc, self.config, address=address, tools_sent=tools_sent,
                                                after_start=after_start)
        if found is None:
            return None
        reason, sentence = found
        model = self.config.model or ""
        if reason == own_server_errors.NO_SUCH_MODEL:  # never definitive: the row and the agent stay (B11)
            return ProviderModelUnavailableError(sentence, provider=self.spec.slug, model=model, definitive=False,
                                                 said=" ".join(_provider_said(exc).split())[:300],
                                                 names_the_server=True)
        return own_server_errors.OwnServerCallFailed(sentence, reason=reason, model=model)

    def _classified(self, exc: Exception, tools_sent: bool = False) -> Optional[ValueError]:
        """The typed error for a provider refusal we recognise, else None. ``tools_sent``: the
        refused request carried tools (your own model server says so in its sentence)."""
        own_server = self._own_server_error(exc, tools_sent)
        if own_server is not None:
            return own_server
        if _is_rate_limited(exc):
            return self._rate_limit_error(exc)
        # F141: OpenRouter's "No endpoints found for <model>." never says "model".
        if _is_model_unavailable(exc) or _refused_for_good(exc, self.config.model or ""):
            return self._model_unavailable_error(exc)
        return None

    # ------------------------------------------------------------------ #
    # Requests
    # ------------------------------------------------------------------ #

    def _base_kwargs(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        """PRD-256 US-008: the shared chat request, sampling only for a model that
        takes it (``accepts_sampling_params``: no temperature to a Claude 4.6+ id). Your own model server
        gets its system text only at the start (``own_server_messages.system_first``)."""
        if getattr(getattr(self, "spec", None), "kind", None) == registry.KIND_OWN:
            messages = system_first(messages)
        return chat_kwargs(self.config, messages, sampling=accepts_sampling_params(self.config.model),
                           completion_tokens=False)

    def _request_kwargs(self, messages: List[Dict[str, str]], tools: Optional[List[Dict]]) -> Dict[str, Any]:
        """The chat-completions request for ``messages`` (+ tools and tool_choice)."""
        from config import config as platform_config
        from core.llm.prompt_cache import apply_openai_cache_control

        # Prompt caching (2026-09-16): on a provider that passes Anthropic
        # breakpoints through, an Anthropic model's first system message becomes
        # content parts with the marker on the assembler's stable prefix, and the
        # request asks for automatic caching of the conversation tail.
        # (``chat_kwargs`` keeps the assembler's hint in the process on every route.)
        auto_cache: Optional[Dict[str, str]] = None
        if getattr(self.spec, "prompt_cache_control", False):
            messages, auto_cache = apply_openai_cache_control(
                messages,
                getattr(self.config, "model", None),
                ttl_1h=bool(getattr(platform_config, "PROMPT_CACHE_TTL_1H", False)),
            )
        kwargs = self._base_kwargs(messages)
        if tools:
            kwargs["tools"] = self._sanitize_tools(tools)
            kwargs["tool_choice"] = "auto"
        if getattr(self.spec, "reports_cost", False) or auto_cache is not None:
            body = dict(kwargs.get("extra_body") or {})
            if getattr(self.spec, "reports_cost", False):
                body["usage"] = {"include": True}
            if auto_cache is not None:
                body["cache_control"] = auto_cache
            kwargs["extra_body"] = body
        server_tool = self._web_search_server_tool(kwargs.get("tools"))
        if server_tool is not None:
            kwargs["tools"] = [*(kwargs.get("tools") or []), server_tool]
        return kwargs

    def _create(self, kwargs: Dict[str, Any]) -> Any:
        """One Chat Completions call; a route that refuses the thinking level is asked once more as it
        would have been with the level off (PRD-293 US-204, ``reasoning_request.create_without_refused``)."""
        return create_without_refused(self.client.chat.completions.create, kwargs, self.config, self._level_off)

    def _level_off(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        return level_off_kwargs(kwargs, self.config, sampling=accepts_sampling_params(self.config.model),
                                completion_tokens=False)

    def _web_search_server_tool(self, tools: Optional[List[Dict]]) -> Optional[Dict[str, Any]]:
        """PRD-240 S4: the route's provider-executed web search, when allowed.

        Attached only when ``WEB_ACCESS`` is on and this provider offers one
        (``ProviderSpec.web_search_tool``); never twice — a caller that already
        put one on the request (the web_search action) keeps its own settings.
        The model decides when to search; the provider bills each search on
        the user's account; the operator's denylist rides as excluded domains.
        """
        from config import config
        from core.security.web_access import denied_hosts, web_access_enabled

        tool_type = getattr(self.spec, "web_search_tool", None)
        if not tool_type or not web_access_enabled():
            return None
        for t in tools or []:
            if isinstance(t, dict) and str(t.get("type", "")).startswith("openrouter:"):
                return None
        tool: Dict[str, Any] = {
            "type": tool_type,
            "max_uses": int(config.WEB_SEARCH_MAX_USES_PER_TURN),
            "max_results": int(config.WEB_SEARCH_MAX_RESULTS),
        }
        deny = list(denied_hosts())
        if deny:
            tool["excluded_domains"] = deny
        return tool

    async def generate_response(self, messages: List[Dict[str, str]], tools: List[Dict] = None) -> LLMResponse:
        """Generate a response (OpenAI-compatible chat completions)."""
        self._require_client()

        try:
            def _call():
                kwargs = self._request_kwargs(messages, tools)

                try:
                    return self._create(kwargs)
                except Exception as exc:
                    typed = self._classified(exc, tools_sent=bool(kwargs.get("tools")))
                    if typed is not None:
                        raise typed from exc
                    if _refuses_tools(exc, kwargs):
                        return self._create(_without_tools(kwargs, self.config.model))
                    raise

            response = await start_blocking(_call, executor=self._call_pool())

            if not response.choices:
                raise ValueError(
                    f"{self.spec.label} returned empty choices (model={self.config.model}). "
                    "This usually means the provider rejected the request."
                )

            tool_calls = None
            finish_reason = response.choices[0].finish_reason

            # Multipart/image content (OpenRouter image models return an
            # `images` field on the message; content may be a list of parts).
            content = ""
            additional_blocks = []
            msg = response.choices[0].message

            try:
                raw_msg = msg.model_dump()
            except Exception:
                raw_msg = {}

            raw_content = raw_msg.get("content")
            if isinstance(raw_content, list):
                text_parts = []
                for part in raw_content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        text_parts.append(part.get("text", ""))
                content = "\n".join(text_parts)
            else:
                content = msg.content or ""

            # PRD-238 S1: the reasoning channel — a dedicated field on the
            # message (DeepSeek/Kimi/NVIDIA NIM) or inline <think> tags — is
            # lifted out so it is never the answer.
            content, inline_reasoning = split_think_tags(content)
            reasoning = coalesce_reasoning(reasoning_from_fields(raw_msg), inline_reasoning)

            raw_images = raw_msg.get("images") or []
            for img in raw_images:
                if not isinstance(img, dict):
                    continue
                url = ""
                if img.get("type") == "image_url":
                    url = (img.get("image_url") or {}).get("url", "")
                elif "url" in img:
                    url = img["url"]
                if url:
                    content += f"\n\n![Generated Image]({url})\n\n"
                    additional_blocks.append({"type": "image", "url": url})

            if isinstance(raw_content, list):
                for part in raw_content:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        url = (part.get("image_url") or {}).get("url", "")
                        if url:
                            content += f"\n\n![Generated Image]({url})\n\n"
                            additional_blocks.append({"type": "image", "url": url})

            if additional_blocks:
                logger.info("Extracted %d image(s) from %s response", len(additional_blocks), self.spec.label)

            if hasattr(response.choices[0].message, 'tool_calls') and response.choices[0].message.tool_calls:
                tool_calls = []
                for tc in response.choices[0].message.tool_calls:
                    tool_calls.append({
                        "id": tc.id,
                        "type": tc.type,
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments
                        }
                    })

            citations = citations_from_annotations(raw_msg.get("annotations")) or None
            if citations:
                content = (content or "") + sources_markdown(citations)

            return LLMResponse(
                content=content or "",
                usage=self._usage(response),
                model=response.model,
                provider=self.spec.slug,
                tool_calls=tool_calls,
                finish_reason=finish_reason,
                additional_blocks=additional_blocks or None,
                reasoning=reasoning,
                reasoning_blocks=details_of(raw_msg) if self.spec.slug == OPENROUTER else None,
                citations=citations,
            )
        except Exception as e:
            logger.error("%s API error: %s", self.spec.label, e)
            raise

    # ------------------------------------------------------------------ #
    # Streaming (PRD-238 S2)
    # ------------------------------------------------------------------ #

    async def stream_response(
        self,
        messages: List[Dict[str, str]],
        tools: List[Dict] = None,
        on_delta=None,
    ) -> LLMResponse:
        """Generate with ``stream=True``, handing every text / reasoning delta to
        ``on_delta(kind, text)`` (``kind`` is ``"text"`` or ``"reasoning"``) as it
        arrives, and return the same ``LLMResponse`` the non-streaming path
        would — tool calls re-assembled from their argument fragments, the
        reasoning channel separated, ``streamed=True`` when anything was
        delivered live. The sync SDK iterator runs in a worker thread
        (``live_read``): when this call is cancelled, or ``on_delta`` raises, the
        thread closes the response at its next chunk, which ends the generation.
        """
        self._require_client()
        assembler, streamed = _StreamAssembler(), False

        async def _heard(chunk: Any) -> None:
            nonlocal streamed
            for kind, text in assembler.feed(chunk):
                streamed = True
                if on_delta is not None:
                    await on_delta(kind, text)

        def _read(emit: Callable[[Any], None], stopped: Callable[[], bool]) -> None:
            self._read_chunks(messages, tools, emit, stopped)

        await read_live(_read, _heard, executor=self._call_pool())
        # PRD-240: the citations arrive with the closing chunk — the live
        # reader gets the same Sources footer the persisted text carries.
        sources = assembler.sources()
        if sources and streamed and on_delta is not None:
            await on_delta("text", sources)
        return assembler.response(self.spec.slug, streamed=streamed)

    def _read_chunks(self, messages: List[Dict[str, str]], tools: Optional[List[Dict]],
                     emit: Callable[[Any], None], stopped: Callable[[], bool]) -> None:
        """Open the streamed call and hand each chunk to ``emit``, in the calling (worker) thread, until
        it ends or ``stopped()`` says nobody listens; the response is closed either way. A call nobody
        listens to before a thread was free for it is never sent."""
        if stopped():
            return
        kwargs = {**self._request_kwargs(messages, tools), "stream": True, "stream_options": {"include_usage": True}}
        chunks = self._open_stream(kwargs)
        try:
            for chunk in chunks:
                if stopped():
                    return
                emit(chunk)
        except Exception as exc:  # PRD-285 US-105: your own server failing while its reply is read
            self._raise_own_server(exc, kwargs, after_start=True)
            raise
        finally:
            close = getattr(chunks, "close", None)
            if close is not None:
                close()

    def _raise_own_server(self, exc: Exception, kwargs: Dict[str, Any], after_start: bool = False) -> None:
        """Raise your own model server's plain sentence for ``exc`` when there is one; else return.
        Any other provider: always returns, so its error is left exactly as it was."""
        plain = self._own_server_error(exc, bool(kwargs.get("tools")), after_start=after_start)
        if plain is not None:
            raise plain from exc

    def _open_stream(self, kwargs: Dict[str, Any]) -> Any:
        """Open a streamed call. A model that takes no tools is asked once more without them, as the
        whole call is; a server that refuses ``stream_options`` is asked once more without it. The
        first call's refusals are typed as before; the second call's failure is your own server's plain
        sentence too (PRD-285 US-105), and any other provider's is left as it was."""
        try:
            return self._create(kwargs)
        except Exception as exc:
            typed = self._classified(exc, tools_sent=bool(kwargs.get("tools")))
            if typed is not None:
                raise typed from exc
            if _refuses_tools(exc, kwargs):
                retry = _without_tools(kwargs, self.config.model)
            elif "stream_options" in str(exc):
                retry = {key: value for key, value in kwargs.items() if key != "stream_options"}
            else:
                raise
        try:
            return self._create(retry)
        except Exception as exc:
            self._raise_own_server(exc, retry)
            raise

    def generate_response_sync(self, messages: List[Dict[str, str]]) -> LLMResponse:
        """Generate a response (synchronous)."""
        self._require_client()
        try:
            try:
                response = self._create(self._base_kwargs(messages))
            except Exception as exc:
                typed = self._classified(exc)
                if typed is not None:
                    raise typed from exc
                raise
            return LLMResponse(
                content=response.choices[0].message.content,
                usage=self._usage(response),
                model=response.model,
                provider=self.spec.slug,
            )
        except Exception as e:
            logger.error("%s API error: %s", self.spec.label, e)
            raise

    @staticmethod
    def _usage(response: Any) -> Dict[str, Any]:
        return usage_dict(getattr(response, "usage", None))
