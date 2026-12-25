"""
Base LLM Provider Interface
===========================

Abstract base class for all LLM provider implementations.
Now also includes embedding provider support.
"""

import asyncio
import contextvars
import functools
import logging
import re
from concurrent.futures import Executor
from typing import Any, Awaitable, Callable, Dict, List, Optional, TypeVar
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum

from .call_pool import model_call_pool

logger = logging.getLogger(__name__)


def _get_system_dimension() -> int:
    """Get embedding dimension from system settings"""
    try:
        from core.database.database import SessionLocal
        from core.models.system_settings import SystemSetting
        db = SessionLocal()
        try:
            # PRD-197 S2: PRD-136 renamed the row to (embeddings, dimensions);
            # the old key-only lookup missed on every read since.
            setting = db.query(SystemSetting).filter(
                SystemSetting.category == "embeddings",
                SystemSetting.key == "dimensions",
            ).first()
            if setting and setting.value:
                return int(setting.value)
        finally:
            db.close()
    except Exception:
        pass
    return 2048  # Fallback if DB unavailable (Qwen3-8B Matryoshka truncated to 2048)


class LLMProvider(Enum):
    """Supported LLM providers"""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    AZURE = "azure"
    HUGGINGFACE = "huggingface"
    AWS_BEDROCK = "aws_bedrock"  # Cost-effective gateway to multiple models
    GROK = "grok"  # xAI Grok models
    OPENROUTER = "openrouter"  # OpenRouter aggregator (200+ models)
    # PRD-236: OpenAI-compatible providers served by the generic adapter
    # (core/llm/clients/openai_compatible_client.py); specs in core/llm/providers.py.
    NVIDIA = "nvidia"  # build.nvidia.com hosted open models (trial endpoint, BYO key)
    DEEPSEEK = "deepseek"  # DeepSeek direct API
    OWN_SERVER = "own_server"  # PRD-285: a model server the organisation runs (vLLM, Ollama, ...)


class EmbeddingProvider(Enum):
    """Supported embedding providers"""
    OPENAI = "openai"
    AZURE = "azure"  # Microsoft Foundry over the v1 route (#1174)
    GOOGLE = "google"
    COHERE = "cohere"
    HUGGINGFACE_LOCAL = "huggingface_local"
    HUGGINGFACE_API = "huggingface_api"
    OPENROUTER = "openrouter"  # OpenRouter aggregator (20+ embedding models)
    BEDROCK = "bedrock"  # bedrock-runtime, with the Bedrock chat client's credentials (PRD-278 US-501)
    OWN_SERVER = "own_server"  # your own model server, at an install address (PRD-285 §5.10)
    DISABLED = "disabled"  # Deterministic fallback


@dataclass
class LLMConfig:
    """Configuration for LLM provider"""
    provider: LLMProvider
    model: str
    temperature: float = 0.7
    max_tokens: int = 3000
    api_key: str = None
    base_url: Optional[str] = None  # For custom endpoints
    organization_id: Optional[str] = None  # For OpenAI
    secret_key: Optional[str] = None  # For AWS Bedrock IAM auth
    top_p: Optional[float] = None  # Nucleus sampling (0.0-1.0)
    frequency_penalty: Optional[float] = None  # Reduce repetition (0.0-2.0)
    presence_penalty: Optional[float] = None  # Encourage new topics (0.0-2.0)
    stop: Optional[list] = None  # Stop sequences
    timeout: Optional[int] = None  # Request timeout in seconds
    output_ceiling: Optional[int] = None  # The model's own output maximum, when known (F196)
    endpoint_from_key: bool = False  # base_url is a workspace key's own endpoint: user input (#873)
    endpoint_owner: Optional[str] = None  # the workspace whose key's endpoint it is (PRD-285 §5.12)
    # PRD-278 US-103: sign with the install's own role (the SDK's default chain), set only when the
    # key resolver answered with the install's workload identity (key_resolver.is_workload_identity).
    workload_identity: bool = False
    # PRD-293 US-204 / #2110: the agent's thinking level ("off", "low", "medium", "high"; None: unset),
    # set by agent activation. core.llm.reasoning_request decides what each route sends.
    reasoning_effort: Optional[str] = None
    # PRD-293 US-204: the max_tokens this config had before its thinking level enlarged it (None: not
    # enlarged). A request that goes without the level asks for this (request_max_tokens).
    max_tokens_level_off: Optional[int] = None


# The key the tool loop carries an answer's own reasoning blocks under, on an assistant message.
REASONING_BLOCKS = "reasoning_blocks"


def request_max_tokens(config: Any, *, with_level: bool = False) -> int:
    """F196: the max_tokens a request sends. It is this call's budget when the
    manager set one (core.llm.output_budget), else the config's own value.

    PRD-293 US-204: ``with_level`` says the request carries the thinking level, and so asks for the
    budget its level enlarged. Without it a request asks for what it would with the level off
    (``output_budget.level_off_budget``)."""
    from core.llm.output_budget import current_call_budget, level_off_budget

    budget = current_call_budget() or config.max_tokens
    return budget if with_level else level_off_budget(budget, config)


def without_reasoning_blocks(messages: List[Any]) -> List[Any]:
    """``messages`` with no ``reasoning_blocks`` key (an answer's own blocks, which only the client of
    the provider that wrote them reads); ``messages`` itself when none has one. Every client that
    passes message dicts on as they are calls this first: no provider takes the key."""
    if not any(isinstance(message, dict) and REASONING_BLOCKS in message for message in messages or []):
        return messages
    return [{key: value for key, value in message.items() if key != REASONING_BLOCKS}
            if isinstance(message, dict) else message for message in messages]


# Claude 4.6 and later go out with no temperature/top_p/top_k (PRD-256 US-008):
# Opus 4.7+, Sonnet 5+, Haiku 5+, Fable and Mythos answer them with a 400; Opus and
# Sonnet 4.6 take them, but the model switch is one line only when the whole 4.6+
# family shares one request shape. Matches API, Bedrock and OpenRouter ids
# ("claude-sonnet-5", "anthropic.claude-opus-4-7", "anthropic/claude-sonnet-4.6").
# Haiku 5.5 sent temperature and got "`temperature` is deprecated for this model" (9 Oct).
# Amazon Ergo on Bedrock ("amazon.ergo-1.0", "global.amazon.ergo-1.0", etc.) also
# rejects temperature with ValidationException ("This model doesn't support the
# temperature field").
_REJECTS_SAMPLING = re.compile(
    r"claude-((opus|sonnet)-4[.-][6-9]|(opus|sonnet|haiku)-[5-9]|fable|mythos)"
    r"|(?:^|[./])amazon[./]ergo-"
)
# The older Claude 4 models (Haiku 4.5, Sonnet 4.5) answer temperature AND top_p
# together with a 400: they take one of the two.
_CLAUDE = re.compile(r"claude-")

# #873: OpenAI's reasoning models refuse temperature, top_p and the penalties,
# and take max_completion_tokens instead of max_tokens: the o-series, codex-mini
# and the first GPT-5 family (gpt-5, -mini, -nano, -pro, -codex). gpt-5-chat and
# the later gpt-5.N models are left out: at their default reasoning effort they
# take temperature. Matches a bare id, a dated id ("o3-mini-2025-01-31") and an
# OpenRouter id ("openai/o3").
_OPENAI_REASONING = re.compile(
    r"(?:^|/)(?:o[134](?:-[a-z]+)*|codex-mini(?:-[a-z]+)*|gpt-5(?:-(?:mini|nano|pro|codex))?)"
    r"(?:-\d{4}-\d{2}-\d{2})?$"
)


def accepts_sampling_params(model: Optional[str]) -> bool:
    """Whether a request to ``model`` may carry temperature, top_p or top_k.

    False for the Claude models and Amazon Ergo models that answer them with a
    400, and since #873 for OpenAI's reasoning models (which also need
    ``max_completion_tokens``).
    """
    name = (model or "").strip().lower()
    return not (_REJECTS_SAMPLING.search(name) or _OPENAI_REASONING.search(name))


def takes_one_sampling_param(model: Optional[str]) -> bool:
    """Whether ``model`` takes temperature or top_p but never both (any Claude id
    that takes sampling at all): the request keeps temperature and drops top_p."""
    return bool(_CLAUDE.search((model or "").strip().lower()))


_T = TypeVar("_T")


def start_blocking(fn: Callable[..., _T], *args: Any, executor: Optional[Executor] = None) -> "asyncio.Future[_T]":
    """Start a provider's blocking SDK call on ``executor`` (the model calls' own
    pool when None, ``call_pool``), in a copy of the caller's context, and return its future.

    The one place a provider hops to a thread. ``run_blocking`` awaits it; a
    caller that needs the future itself, to time a call from the moment a thread
    takes it, calls this with its own executor.

    F196, reopened after the refresh-6 build: loop.run_in_executor does not
    carry context variables into its thread. The request, built in the thread,
    read no per-call budget (core.llm.output_budget) and sent the config's
    max_tokens. The digest asked 8,000 instead of 1,024. The log context
    (req/ws/agent) was empty on the same lines.
    """
    loop = asyncio.get_running_loop()
    return loop.run_in_executor(executor or model_call_pool(), functools.partial(contextvars.copy_context().run, fn, *args))


async def run_blocking(fn: Callable[..., _T], *args: Any) -> _T:
    """Run a provider's blocking SDK call on the model calls' own pool, in a copy
    of the caller's context (``start_blocking``)."""
    return await start_blocking(fn, *args)


def live_stream(provider: Any, on_delta: Any) -> Optional[Callable[..., Awaitable[Any]]]:
    """The provider's ``stream_response`` when the caller listens (``on_delta``) and the provider
    streams this call; None when the call answers whole. A provider with no ``streams_now``
    streams whenever it can; one that has it (Anthropic: ``ANTHROPIC_STREAMING`` and the turn's
    surface) is asked here, on the event loop, before any thread hop."""
    stream = getattr(provider, "stream_response", None) if on_delta is not None else None
    if stream is None:
        return None
    streams_now = getattr(provider, "streams_now", None)
    return stream if streams_now is None or streams_now() else None


@dataclass
class EmbeddingConfig:
    """Configuration for embedding provider - reads dimension from system settings"""
    provider: EmbeddingProvider
    model: str
    dimension: int = field(default_factory=_get_system_dimension)
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    cache_dir: Optional[str] = "./model_cache"  # For local models
    endpoint_from_key: bool = False  # base_url is a workspace key's own endpoint: user input (#873)
    workload_identity: bool = False  # Entra / role-based auth on the install endpoint (#1174)


@dataclass
class LLMResponse:
    """Response from LLM provider"""
    content: str
    usage: Dict[str, int] = None
    model: str = None
    provider: str = None
    tool_calls: List[Dict[str, Any]] = None  # PRD-17: Support function calling
    finish_reason: str = None  # PRD-17: Track if stopped for tool use
    additional_blocks: List[Dict[str, Any]] = None  # Additional content blocks (images, documents, etc.)
    # PRD-238 S1: the model's deliberation, separated from the answer — never
    # part of ``content``. None for models without a reasoning channel.
    reasoning: Optional[str] = None
    # Opaque provider-native reasoning blocks (e.g. Bedrock Converse reasoningContent
    # with redactedContent or reasoningText+signature) to replay verbatim in assistant
    # turns during multi-turn tool loops.
    reasoning_blocks: Optional[List[Dict[str, Any]]] = None
    # PRD-238 S2: True when the text/reasoning were already delivered live to
    # an ``on_delta`` callback, so the caller must not emit them a second time.
    streamed: bool = False
    # PRD-240 S4: sources a provider-executed web search cited for this reply
    # ([{title, url}]), when the route carried a server-side search tool.
    citations: Optional[List[Dict[str, Any]]] = None
    # PRD-268 US-C12b (K12): the replies a turn offered as taps (platform_offer_replies), set on the
    # tool loop's final response by modules.tools.execution.reply_chips_turn; None for any other.
    reply_chips: Optional[List[str]] = None


class BaseLLMProvider(ABC):
    """Abstract base class for LLM providers"""

    # Fields that only OpenAI's API actually supports on function defs.
    # Other providers (xAI, Anthropic, Google, etc.) reject or ignore them.
    _OPENAI_ONLY_FUNCTION_FIELDS = {"strict"}

    def __init__(self, config: LLMConfig):
        self.config = config
        self.client = None
        self._initialize_client()

    @abstractmethod
    def _initialize_client(self):
        """Initialize the provider-specific client"""
        pass

    @abstractmethod
    async def generate_response(self, messages: List[Dict[str, str]], tools: List[Dict] = None) -> LLMResponse:
        """Generate response from the LLM (async)"""
        pass

    @abstractmethod
    def generate_response_sync(self, messages: List[Dict[str, str]]) -> LLMResponse:
        """Generate response from the LLM (synchronous)"""
        pass

    # ------------------------------------------------------------------
    # Shared tool sanitisation
    # ------------------------------------------------------------------
    @staticmethod
    def _wrap_tool(tool: Dict) -> Dict:
        """Ensure a tool definition is wrapped in {"type": "function", "function": {...}}."""
        if "type" not in tool:
            return {"type": "function", "function": tool}
        return tool

    @classmethod
    def _sanitize_tools(cls, tools: List[Dict], *, keep_strict: bool = False) -> List[Dict]:
        """
        Normalise tool definitions for safe delivery to any LLM provider.

        - Wraps bare function dicts in the {"type":"function","function":{…}} envelope.
        - Removes ``strict`` when it is ``None`` (always invalid).
        - Removes ``strict`` entirely unless *keep_strict* is True (only
          real OpenAI endpoints honour it; xAI, Anthropic, Google reject it).

        Call this in every client's ``generate_response`` before building the
        API request.  For OpenAI-native calls pass ``keep_strict=True``.
        """
        if not tools:
            return tools
        sanitized = []
        for t in tools:
            t = cls._wrap_tool(t)
            fn = t.get("function")
            if isinstance(fn, dict):
                if "strict" in fn:
                    if fn["strict"] is None or not keep_strict:
                        fn = {k: v for k, v in fn.items() if k != "strict"}
                        t = {**t, "function": fn}
            sanitized.append(t)
        return sanitized


class BaseEmbeddingProvider(ABC):
    """Abstract base class for embedding providers"""
    
    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self.client = None
        self._initialize_client()
    
    @abstractmethod
    def _initialize_client(self):
        """Initialize the provider-specific client"""
        pass
    
    @abstractmethod
    async def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding vector for text (async)"""
        pass
    
    def generate_embedding_sync(self, text: str) -> List[float]:
        """Generate embedding vector for text (synchronous)"""
        import asyncio
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        return loop.run_until_complete(self.generate_embedding(text))
    
    @abstractmethod
    def get_dimension(self) -> int:
        """Return embedding dimension"""
        pass


class EmbeddingUnavailableError(RuntimeError):
    """Raised when no real embedding provider is configured/reachable (PRD-185 S3).

    The old fallback returned hash-seeded RANDOM vectors, so similarity search ran
    over noise and returned confident-but-meaningless matches with nothing on any
    dashboard. Failing loud lets selection paths return a typed EMPTY result
    (honest "no grounding") instead of silent noise.
    """


class DeterministicEmbeddingProvider(BaseEmbeddingProvider):
    """Degraded no-op provider used when no real embedding provider is available.

    Intentionally does NOT produce vectors — ``generate_embedding`` raises
    ``EmbeddingUnavailableError`` so callers fail loud / return empty rather than
    searching over random noise.
    """

    is_degraded = True
    
    def __init__(self, dimension: Optional[int] = None):
        import numpy as np
        self.dimension = dimension or _get_system_dimension()
        self.config = EmbeddingConfig(
            provider=EmbeddingProvider.DISABLED,
            model="deterministic",
            dimension=dimension
        )
        self.client = None
        logger.warning(
            f"Using DeterministicEmbeddingProvider ({dimension}d). "
            "No semantic meaning - configure a real embedding provider in Settings → Models"
        )
    
    def _initialize_client(self):
        pass  # No client needed
    
    async def generate_embedding(self, text: str) -> List[float]:
        """No real provider configured — fail loud instead of returning noise."""
        raise EmbeddingUnavailableError(
            "No embedding provider configured/reachable; refusing to return random vectors."
        )
    
    def get_dimension(self) -> int:
        return self.dimension


class UnusableEmbeddingProvider(BaseEmbeddingProvider):
    """A provider is set but cannot be used (PRD-278 US-503).

    It is not the stand-in: the stand-in is for an install with no provider at all. This one
    names the provider that was set and why it cannot be used, and every embedding call raises
    ``EmbeddingUnavailableError`` with that reason, so nothing is written to an index from it.
    It reports itself degraded (``is_degraded``) like the stand-in, so readiness and the memory
    surfaces say that memory and knowledge search are off. The reason is a fixed sentence or an
    exception's class, never a credential; the detail is in the server log.
    """

    is_degraded = True

    def __init__(self, provider: str, reason: str, dimension: int):
        self.dimension = dimension
        self.wanted = provider
        self.reason = reason
        self.config = EmbeddingConfig(provider=EmbeddingProvider.DISABLED, model=f"unusable:{provider}",
                                      dimension=dimension)
        self.client = None
        logger.warning("The embedding provider '%s' is set but cannot be used: %s. Nothing is embedded "
                       "until it is fixed.", provider, reason)

    def _initialize_client(self):
        pass  # No client: it could not be built

    async def generate_embedding(self, text: str) -> List[float]:
        """Raise: the provider that was set cannot be used."""
        raise EmbeddingUnavailableError(
            f"The embedding provider '{self.wanted}' is set but cannot be used: {self.reason}."
        )

    def get_dimension(self) -> int:
        return self.dimension
