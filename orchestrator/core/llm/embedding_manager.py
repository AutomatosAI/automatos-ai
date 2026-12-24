"""
Embedding Manager
================

Centralized manager for all embedding operations.
Reads configuration from General Settings and provides unified interface.
"""

import asyncio
import functools
import inspect
import logging
import threading
import time
from dataclasses import dataclass
from typing import Optional, List, Tuple

from core.loop_scoped_clients import adopt
from core.observability.genai import traced_embedding_call
from . import own_server_embeddings
from .embed_once import embed_once
from .embedding_batches import BatchCall, batch_call
from .embedding_options import LOCAL_EMBEDDER_MISSING, local_embedder_installed
from .clients.base import (
    BaseEmbeddingProvider,
    EmbeddingConfig,
    EmbeddingProvider,
    DeterministicEmbeddingProvider,
    UnusableEmbeddingProvider,
    run_blocking,
)
from .clients.azure_embedding import AzureEmbeddingProvider
from .clients.bedrock_embedding import BedrockEmbeddingProvider, DEFAULT_BEDROCK_EMBEDDING_MODEL
from .clients.openai_embedding import OpenAIEmbeddingProvider
from .clients.huggingface_embedding import HuggingFaceLocalEmbeddingProvider
from .clients.openrouter_embedding import OpenRouterEmbeddingProvider
from .settings_snapshot import settings_snapshot

logger = logging.getLogger(__name__)

# Thread-safe singleton lock
_embedding_lock = threading.Lock()
_embedding_manager: Optional["EmbeddingManager"] = None
_init_logged = False

# The seeded size; a stored "2048" means "not chosen here": VECTOR_STORE_DIMENSIONS decides.
DEFAULT_DIMENSION = "2048"
DISABLED = EmbeddingProvider.DISABLED.value
AZURE = EmbeddingProvider.AZURE.value
BEDROCK = EmbeddingProvider.BEDROCK.value
OWN_SERVER = EmbeddingProvider.OWN_SERVER.value
HUGGINGFACE_LOCAL = EmbeddingProvider.HUGGINGFACE_LOCAL.value
# Providers the manager looks up no API key for: the local model; Bedrock, whose provider takes
# the Bedrock chat client's credentials itself (PRD-278 US-501); and your own model server, whose
# key is an install setting chosen by its address (PRD-285 §5.10, own_server_embeddings).
NO_KEY_PROVIDERS = frozenset({HUGGINGFACE_LOCAL, BEDROCK, OWN_SERVER})
# Providers whose vectors' size comes from the environment, never the stored 'dimensions' setting.
SIZE_FROM_ENVIRONMENT = frozenset({BEDROCK, OWN_SERVER})
# Where the size the provider cuts to came from, as the start-up check names it (PRD-278 US-502).
DIMENSION_FROM_CONFIG = "VECTOR_STORE_DIMENSIONS"
DIMENSION_FROM_SETTING = "the embeddings 'dimensions' system setting (Settings → Models)"
DIMENSION_FROM_OWN_SERVER = "OWN_MODEL_EMBEDDING_DIMENSION"
# Why a set provider with no key cannot be used. A failed key lookup reads the same as no key.
NO_KEY_FOUND = "no API key was found for it"
# How long a worker keeps a provider it could not load properly before an embed tries again.
UNREAD_SETTINGS_RETRY_SECONDS = 30.0
NO_KEY_RETRY_SECONDS = 300.0


@dataclass(frozen=True)
class EmbeddingChoice:
    """What the settings choose: the provider (None when none is set), its model, the size its
    vectors are cut to and which setting gave that size, and the local model cache."""

    provider: Optional[str]
    model: Optional[str]
    dimension: int
    dimension_setting: str
    cache_dir: str

    @property
    def is_set(self) -> bool:
        """A real provider is set (not unset, not ``disabled``)."""
        return bool(self.provider) and self.provider != DISABLED


def get_system_setting(key: str, default_value: Optional[str] = None) -> Optional[str]:
    """Get embedding system setting from database (category='embeddings')."""
    try:
        from .manager import get_system_setting as _get_setting
        return _get_setting("embeddings", key, default_value)
    except Exception:
        return default_value


def get_credential_field(provider_type: str, field: str = "api_key") -> Optional[str]:
    """Get credential from credential resolver using the same multi-strategy
    lookup that LLM manager uses (settings mapping, name variations, type-based, env fallback)."""
    try:
        from core.llm.manager import get_credential_data
        cred_data = get_credential_data(provider_type, service_name="embeddings")
        if cred_data and field in cred_data:
            return cred_data[field]
        return None
    except Exception as e:
        logger.debug(f"Failed to get credential for {provider_type}: {e}")
        return None


def _chosen_in_environment() -> Optional[Tuple[str, Optional[str]]]:
    """The provider and model ``EMBEDDING_PROVIDER`` chooses ahead of the stored settings, or None.

    ``bedrock`` (PRD-278 US-501), with ``EMBEDDING_MODEL`` (Titan Text Embeddings V2 when unset),
    ``azure`` (#1174), with ``EMBEDDING_MODEL`` as the Foundry deployment name, and
    ``own_server`` (PRD-285 §5.10), with ``EMBEDDING_MODEL`` only: a seeded install's
    ``embeddings.provider`` row says ``openrouter`` and would otherwise hide them, and its seeded
    model is not one your own server or Foundry deployment serves."""
    from config import config as _config

    named = (_config.EMBEDDING_PROVIDER or "").strip().lower()
    if named == BEDROCK:
        return BEDROCK, _config.EMBEDDING_MODEL or DEFAULT_BEDROCK_EMBEDDING_MODEL
    if named == AZURE:
        return AZURE, _config.EMBEDDING_MODEL
    if named == OWN_SERVER:
        return OWN_SERVER, _config.EMBEDDING_MODEL
    return None


def _provider_and_model() -> Tuple[Optional[str], Optional[str]]:
    """The provider and model the settings choose.

    The ``embeddings`` system settings (PRD-197 S2: the canonical short keys), else
    ``EMBEDDING_PROVIDER`` / ``EMBEDDING_MODEL``. ``EMBEDDING_PROVIDER=bedrock`` and
    ``EMBEDDING_PROVIDER=own_server`` are read first (``_chosen_in_environment``).
    PRD-284: an active install model lock pins embeddings to the locked provider/model
    unless an explicit env override contradicts it (which ``_create_provider`` refuses).
    """
    from config import config as _config
    from core.llm.model_policy_install import current_install_policy

    policy = current_install_policy()
    if policy is not None:
        env_provider = (_config.EMBEDDING_PROVIDER or "").strip()
        env_model = (_config.EMBEDDING_MODEL or "").strip()
        if not env_provider or policy.allows_provider(env_provider):
            return policy.provider, env_model or policy.embedding_model
        return env_provider, env_model or policy.embedding_model
    chosen = _chosen_in_environment()
    if chosen is not None:
        return chosen
    provider = get_system_setting("provider") or _config.EMBEDDING_PROVIDER
    model = get_system_setting("model") or _config.EMBEDDING_MODEL
    return provider, model


def configured_provider() -> Optional[str]:
    """The embedding provider the settings choose, read as the manager reads it (None: unset)."""
    return _provider_and_model()[0]


@functools.lru_cache(maxsize=None)
def _unreadable_size(stored: str) -> None:
    """Log, once per process and value, a stored size that is not a number."""
    logger.warning("The embeddings 'dimensions' system setting is %r, not a number: VECTOR_STORE_DIMENSIONS "
                   "is used instead", stored[:40])


def _cut_size(provider: Optional[str]) -> Tuple[int, str]:
    """The size the provider's vectors are cut to, and the setting that gave it.

    ``VECTOR_STORE_DIMENSIONS``, unless the ``dimensions`` system setting names another size
    than its seeded 2048. For Bedrock, always ``VECTOR_STORE_DIMENSIONS``: its every setting
    comes from the environment, so an operator can fix a size without the API (PRD-278 Wave 5).
    For your own model server, always its declared ``OWN_MODEL_EMBEDDING_DIMENSION`` (0: not
    declared), never guessed (PRD-285 §5.10).
    A stored size that is not a number is logged once and ``VECTOR_STORE_DIMENSIONS`` used.
    """
    from config import config as _config

    if provider == OWN_SERVER:
        return own_server_embeddings.declared_size(), DIMENSION_FROM_OWN_SERVER
    from_config = int(_config.VECTOR_STORE_DIMENSIONS or DEFAULT_DIMENSION), DIMENSION_FROM_CONFIG
    if provider == BEDROCK:
        return from_config
    stored = str(get_system_setting("dimensions") or DEFAULT_DIMENSION).strip()
    if stored == DEFAULT_DIMENSION:
        return from_config
    try:
        return int(stored), DIMENSION_FROM_SETTING
    except ValueError:
        _unreadable_size(stored)
        return from_config


def read_embedding_choice() -> EmbeddingChoice:
    """What the settings choose, read as the manager loads its provider: a settings read, so
    call it off the event loop."""
    provider, model = _provider_and_model()
    dimension, source = _cut_size(provider)
    cache_dir = get_system_setting("cache_dir") or "./model_cache"
    return EmbeddingChoice(provider=provider, model=model, dimension=dimension, dimension_setting=source,
                           cache_dir=cache_dir)


def _api_key_for(provider_type: str) -> Optional[str]:
    """The API key for a provider that needs one: the operator workspace's key first (the
    credential-store copy can drift: a dead openrouter_api row served for months, 2026-07-30),
    then the credential store, then the env key."""
    from config import config as _config
    from core.llm.workspace_keys import get_platform_workspace_key

    api_key = get_platform_workspace_key(provider_type) or get_credential_field(provider_type)
    if api_key:
        return api_key
    env_map = {
        "openai": "OPENAI_API_KEY",
        "azure": "AZURE_OPENAI_API_KEY",
        "google": "GOOGLE_API_KEY",
        "cohere": "COHERE_API_KEY",
        "huggingface_api": "HUGGINGFACE_API_KEY",
        "openrouter": "OPENROUTER_API_KEY"
    }
    env_var = env_map.get(provider_type)
    return getattr(_config, env_var, None) if env_var else None


def _provider_classes() -> dict:
    """The provider each built client serves, read when a provider is created."""
    return {
        EmbeddingProvider.OPENAI: OpenAIEmbeddingProvider,
        EmbeddingProvider.AZURE: AzureEmbeddingProvider,
        EmbeddingProvider.OPENROUTER: OpenRouterEmbeddingProvider,
        EmbeddingProvider.HUGGINGFACE_LOCAL: HuggingFaceLocalEmbeddingProvider,
        EmbeddingProvider.BEDROCK: BedrockEmbeddingProvider,
        EmbeddingProvider.OWN_SERVER: OpenAIEmbeddingProvider,  # with an address (PRD-285 §5.10)
    }


def _refused_before_build(choice: EmbeddingChoice) -> Optional[str]:
    """Why the provider ``choice`` sets cannot be built, read from settings alone (no call, no key
    lookup); None when nothing stops it. Your own model server with no address, no declared size or no
    model; the in-process embedder where its library is missing (PRD-285 D-10)."""
    if choice.provider == OWN_SERVER:
        return own_server_embeddings.refusal(choice.model)
    if choice.provider == HUGGINGFACE_LOCAL and not local_embedder_installed():
        return LOCAL_EMBEDDER_MISSING
    return None


def _azure_workload_identity_on() -> bool:
    from core.azure_identity import azure_workload_identity_enabled

    return azure_workload_identity_enabled()


def _azure_embedding_config(choice: EmbeddingChoice, api_key: Optional[str]) -> EmbeddingConfig:
    """Azure Foundry v1 embedding config reusing AZURE_OPENAI_ENDPOINT and Workload Identity."""
    from config import config as _config

    endpoint = (_config.AZURE_OPENAI_ENDPOINT or "").strip() or None
    use_wi = bool(not api_key and _azure_workload_identity_on())
    return EmbeddingConfig(
        provider=EmbeddingProvider.AZURE,
        model=choice.model,
        dimension=choice.dimension,
        api_key=api_key,
        base_url=endpoint,
        cache_dir=choice.cache_dir,
        workload_identity=use_wi,
    )


def _embedding_config(choice: EmbeddingChoice, api_key: Optional[str]) -> EmbeddingConfig:
    """The client settings for ``choice``. Your own model server's come from its install settings only
    (``own_server_embeddings``): its address and the key that address is given. Azure carries the
    install endpoint and Entra Workload Identity flag when no static key is set. Every other provider's
    are built as before."""
    if choice.provider == OWN_SERVER:
        return own_server_embeddings.embedding_config(choice.model, cache_dir=choice.cache_dir)
    if choice.provider == AZURE:
        return _azure_embedding_config(choice, api_key)
    return EmbeddingConfig(provider=EmbeddingProvider(choice.provider), model=choice.model,
                           dimension=choice.dimension, api_key=api_key, cache_dir=choice.cache_dir)


def _environment_decides() -> bool:
    """The environment or the install's model lock names the provider, so the stored settings do not."""
    from core.llm.model_policy_install import current_install_policy

    return current_install_policy() is not None or _chosen_in_environment() is not None


class EmbeddingManager:
    """
    Centralized manager for all embedding operations.
    
    Reads configuration from General Settings and provides
    a unified interface for generating embeddings.
    """

    _load_again_at: Optional[float] = None  # when a load that went wrong is tried again

    def __init__(self):
        self.provider: Optional[BaseEmbeddingProvider] = None
        self._provider_loaded = False
        self._loading = threading.Lock()
        adopt(self)  # #837: made inside a closes_its_clients call, it is closed on that call's loop

    async def aclose(self) -> None:
        """Close the provider's async HTTP client on the running loop (#837).

        Left open, the OpenAI SDK's client closes itself when it is garbage-collected,
        with a task on whatever loop runs then, which for a client made on a worker
        thread's loop is one it never ran on. The shared manager
        (``get_embedding_manager``) serves every loop and is never closed here.
        """
        if self is _embedding_manager:
            return
        close = getattr(getattr(self.provider, "client", None), "close", None)
        if close is not None and inspect.iscoroutinefunction(close):
            await close()
        elif close is not None:
            await run_blocking(close)
    
    def _load_provider(self):
        """Load the embedding provider the settings choose (``read_embedding_choice``).

        No provider set (unset or ``disabled``): the deterministic stand-in, which refuses to
        embed. A provider set but unusable (no key, not built, or its set-up failed): a provider
        that names it and raises on every call (PRD-278 US-503), never the stand-in.

        Settings that could not be read are not "no provider set": the stand-in answers meanwhile and
        the load is tried again (``_ensure_provider``), as it is for a provider whose key was not found.
        A provider the environment names is used at once, and loaded again when its vectors' size is a
        stored setting.
        """
        size_unread = False
        try:
            with settings_snapshot(one_try=True) as settings:
                choice = read_embedding_choice()
                unread = settings.failed and not _environment_decides()
                size_unread = settings.failed and choice.provider not in SIZE_FROM_ENVIRONMENT
        except Exception:
            logger.exception("Could not read the embedding settings; no provider is used")
            choice, unread = None, True
        if unread:
            logger.error("The embedding settings could not be read; nothing is embedded until they are, and they "
                         "are read again in %.0f seconds", UNREAD_SETTINGS_RETRY_SECONDS)
            self._use_until_loaded_again(DeterministicEmbeddingProvider(dimension=int(DEFAULT_DIMENSION)),
                                         UNREAD_SETTINGS_RETRY_SECONDS)
            return
        logger.debug("Loaded embedding settings: provider=%s, model=%s, dim=%s",
                     choice.provider, choice.model, choice.dimension)
        if not choice.is_set:
            logger.debug("Embedding provider disabled - using deterministic fallback")
            self.provider = DeterministicEmbeddingProvider(dimension=choice.dimension)
            return
        provider = self._set_provider(choice)
        if isinstance(provider, UnusableEmbeddingProvider) and provider.reason == NO_KEY_FOUND:
            self._use_until_loaded_again(provider, NO_KEY_RETRY_SECONDS)
            return
        if size_unread:
            self._use_until_loaded_again(provider, UNREAD_SETTINGS_RETRY_SECONDS)
            return
        self.provider = provider

    def _use_until_loaded_again(self, provider: BaseEmbeddingProvider, seconds: float) -> None:
        self.provider = provider
        self._load_again_at = time.monotonic() + seconds

    def _set_provider(self, choice: EmbeddingChoice) -> BaseEmbeddingProvider:
        """The provider ``choice`` sets, or ``UnusableEmbeddingProvider`` saying why it cannot be used."""
        from core.llm.model_policy_install import DisallowedModelError, enforce_install_embedding_model

        enforce_install_embedding_model(choice.provider, choice.model)
        refused = _refused_before_build(choice)
        if refused:
            return UnusableEmbeddingProvider(choice.provider, refused, choice.dimension)
        try:
            api_key = None
            if choice.provider not in NO_KEY_PROVIDERS:
                api_key = _api_key_for(choice.provider)
                if not api_key and not (choice.provider == AZURE and _azure_workload_identity_on()):
                    return UnusableEmbeddingProvider(choice.provider, NO_KEY_FOUND, choice.dimension)
            provider = self._create_provider(_embedding_config(choice, api_key))
        except DisallowedModelError:
            raise
        except Exception as exc:
            logger.exception("The embedding provider '%s' could not be set up", choice.provider)
            return UnusableEmbeddingProvider(choice.provider, f"it could not be set up ({type(exc).__name__})",
                                             choice.dimension)
        logger.debug("Initialized %s embedding provider (model: %s, dimension: %s)",
                     choice.provider, choice.model, choice.dimension)
        return provider

    def _create_provider(self, config: EmbeddingConfig) -> BaseEmbeddingProvider:
        """Create embedding provider from config"""
        from core.llm.model_policy_install import enforce_install_embedding_model

        if config.provider == EmbeddingProvider.DISABLED:
            return DeterministicEmbeddingProvider(config.dimension)
        enforce_install_embedding_model(config.provider.value if config.provider else None, config.model)
        provider_class = _provider_classes().get(config.provider)
        if provider_class is None:
            return UnusableEmbeddingProvider(config.provider.value, "no embedding client is built for it",
                                             config.dimension)
        return provider_class(config)
    
    def _load_is_due(self) -> bool:
        """Nothing is loaded yet, or the last load missed something and its wait is over."""
        again_at = self._load_again_at
        return not self._provider_loaded or (again_at is not None and time.monotonic() >= again_at)

    def _ensure_provider(self):
        """Lazy-load provider on first use (when database is ready), and again when the last load could
        not read what it needed and its wait is over: one database fault must not turn memory and
        search off in this worker until it restarts. It reads the database: on the event loop, await
        ``ready`` first. One thread loads; during a later load the others keep the provider there is."""
        if not self._load_is_due():
            return
        with self._loading:
            if self._load_is_due():
                self._load_again_at = None
                self._load_provider()
                self._provider_loaded = True

    async def ready(self) -> None:
        """Load the provider if a load is due, in a thread: every other request of the worker goes on."""
        if self._load_is_due():
            await asyncio.to_thread(self._ensure_provider)

    @traced_embedding_call
    async def _call_provider_embedding(self, text: str) -> List[float]:
        return await self.provider.generate_embedding(text)

    @traced_embedding_call
    async def _call_provider_batch(self, many_at_once: BatchCall, texts: List[str],
                                   max_concurrent: int) -> List[List[float]]:
        """The provider's own call for many texts, as one span."""
        return await many_at_once(texts, max_concurrent)

    async def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for text using configured provider.
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector
        """
        await self.ready()  # Lazy-load on first use
        
        if self.provider is None:
            raise ValueError("Embedding provider not initialized")
        
        # Inside a chat turn's scope (TURN_EMBED_ONCE) a repeat of the same text is answered
        # from the turn's memo; with no scope open this is the provider's call, as before.
        return await embed_once(self._model_key(), text, self._call_provider_embedding)

    def space_key(self) -> str:
        """What the vectors this manager makes are, for a cache to key them by: the provider, its
        model and the size they come back at (as the action index keys its cache). Loads the
        provider first when a load is due: a settings read, so on the event loop await ``ready``
        before it. A vector cached under another key never answers for
        this one (PRD-278 Wave 5: a switch of model must not serve the old model's vectors)."""
        self._ensure_provider()
        info = self.get_provider_info()
        return f"{info['provider']}:{info['model']}:{info['dimension']}"

    def _model_key(self) -> str:
        """What tells one embedding space from another: the provider's class, model and dimension."""
        provider_config = getattr(self.provider, "config", None)
        model = getattr(provider_config, "model", None)
        dimension = getattr(provider_config, "dimension", None)
        return f"{type(self.provider).__name__}:{model}:{dimension}"

    @traced_embedding_call
    def _call_provider_embedding_sync(self, text: str) -> List[float]:
        return self.provider.generate_embedding_sync(text)

    def generate_embedding_sync(self, text: str) -> List[float]:
        """
        Generate embedding for text (synchronous).
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector
        """
        self._ensure_provider()  # Lazy-load on first synchronous use

        if self.provider is None:
            raise ValueError("Embedding provider not initialized")
        
        return self._call_provider_embedding_sync(text)
    
    async def generate_embeddings_batch(
        self,
        texts: List[str],
        max_concurrent: int = 5
    ) -> List[List[float]]:
        """
        Generate embeddings for multiple texts with parallel processing.

        A provider that takes many texts at once (``embedding_batches.batch_call``) gets them in few
        requests. Otherwise falls back to parallel individual calls with semaphore.

        Args:
            texts: List of texts to embed
            max_concurrent: Max concurrent API calls

        Returns:
            List of embedding vectors in same order as input texts
        """
        await self.ready()

        if self.provider is None:
            raise ValueError("Embedding provider not initialized")

        many_at_once = batch_call(self.provider)
        if many_at_once is not None:
            return await self._call_provider_batch(many_at_once, texts, max_concurrent)

        # Fallback: parallel individual calls
        semaphore = asyncio.Semaphore(max_concurrent)
        results = [None] * len(texts)

        async def embed_one(idx: int, text: str):
            async with semaphore:
                results[idx] = await self._call_provider_embedding(text)

        tasks = [embed_one(i, t) for i, t in enumerate(texts)]
        await asyncio.gather(*tasks)

        logger.info(f"Batch embedded {len(texts)} texts (concurrency={max_concurrent})")
        return results

    def get_dimension(self) -> int:
        """Get embedding dimension from provider, active install policy, or system settings."""
        if self.provider is None:
            from core.llm.model_policy_install import current_install_policy

            policy = current_install_policy()
            if policy is not None:
                policy_dim = policy.expected_embedding_dimension()
                if policy_dim is not None:
                    return policy_dim
            # Read from system settings (canonical short key — PRD-197 S2)
            dimension_str = get_system_setting("dimensions")
            if dimension_str:
                return int(dimension_str)
            return 2048  # Last resort fallback
        return self.provider.get_dimension()
    
    def get_provider_info(self) -> dict:
        """Get information about configured provider"""
        if self.provider is None:
            return {"provider": "none", "status": "not_initialized"}
        
        return {
            "provider": self.provider.config.provider.value,
            "model": self.provider.config.model,
            "dimension": self.get_dimension(),
            "status": "active"
        }


def create_embedding_manager() -> EmbeddingManager:
    """
    Create or get singleton embedding manager (thread-safe).

    Returns:
        EmbeddingManager instance
    """
    global _embedding_manager, _init_logged

    # Fast path - already initialized
    if _embedding_manager is not None:
        return _embedding_manager

    # Thread-safe initialization
    with _embedding_lock:
        # Double-check after acquiring lock
        if _embedding_manager is None:
            _embedding_manager = EmbeddingManager()
            if not _init_logged:
                logger.info("EmbeddingManager singleton initialized")
                _init_logged = True

    return _embedding_manager


def get_embedding_manager() -> EmbeddingManager:
    """Alias for create_embedding_manager"""
    return create_embedding_manager()
