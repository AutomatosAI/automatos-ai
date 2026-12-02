"""
LLM Manager
===========

Main LLM manager that handles provider selection and configuration.
Supports per-service configuration via system settings.
"""

import re
import time
import asyncio
import logging
from dataclasses import dataclass, replace
from typing import Tuple, Dict, Any, List, Optional
from functools import lru_cache

from config import config
from core.llm.owner_words_stream import in_owner_words

from .clients.base import LLMProvider, LLMConfig, live_stream
from .clients.openai_client import OpenAIProvider
from .clients.anthropic_client import AnthropicProvider
from .clients.google_client import GoogleProvider
from .turn_order import reprompts_in_the_users_turn
from .clients.azure_client import AzureProvider
from .clients.huggingface_client import HuggingFaceProvider
from .clients.bedrock_client import BedrockProvider, DEFAULT_REGION as BEDROCK_DEFAULT_REGION
from .clients.grok_client import GrokProvider
from .clients.openai_compatible_client import OpenAICompatibleProvider
from .providers import (get_spec, env_api_key, runs_on_workload_identity, stored_provider_enum, base_url_for,
                        ADAPTER_OPENAI_COMPATIBLE, KIND_OWN, env_key_counts_for_chat)
from .byok_endpoint import with_key_endpoint
from .vendor_fit import fitted, keyless_via_openrouter
from .key_resolver import with_workload_identity
from .list_prices import list_rates

from core.llm import failover, key_refusals, last_call, output_budget, own_server_errors, tool_use, usage_status
from core.llm.usage_counts import UsageCounts, usage_counts
from core.observability.genai import traced_llm_call

logger = logging.getLogger(__name__)

# Canonical mapping from service name to LLM tier (PRD-136).
# Three tiers only — Auto (orchestrator_llm), System (system_llm), Embeddings.
# Service identity is preserved for cost-audit tagging; tier dictates which
# settings block configures the LLM.
SERVICE_CATEGORY_MAP = {
    # Auto tier — the brain. User-facing reasoning, planning, chat orchestration.
    "orchestrator": "orchestrator_llm",
    "heartbeat": "orchestrator_llm",

    # System tier — internal calls. Cheap-fast model, high volume.
    "chatbot": "system_llm",
    "codegraph": "system_llm",
    "document_processing": "system_llm",
    "rag": "system_llm",
    "memory_integration": "system_llm",
    "nl2sql": "system_llm",
    "complexity_assessor": "system_llm",
    "planner": "system_llm",
    "verifier": "system_llm",
    "consistency_verifier": "system_llm",
    "graph_extraction": "system_llm",
    # PRD-248: the decision seam's LLM-backed baseline answers typed questions
    # on the cheap tier, never the orchestrator seat.
    "decision_adapter": "system_llm",

    # Embeddings tier — vectorization only.
    "embeddings": "embeddings",
}


def read_system_setting(category: str, key: str) -> Optional[str]:
    """
    Read a system setting's stored value, strictly.

    Returns the value as stored, or None when there is no row. Raises when the
    read cannot complete (the database module, the pool, the connection or the
    query), so a caller that must tell "not set" apart from "could not read" —
    a guard that fails closed — can. ``get_system_setting`` is the lenient
    wrapper: any failure becomes its default.
    """
    from core.database.database import SessionLocal
    from core.models.system_settings import SystemSetting

    db = SessionLocal()
    try:
        setting = db.query(SystemSetting).filter(
            SystemSetting.category == category,
            SystemSetting.key == key
        ).first()
        return setting.value if setting else None
    finally:
        db.close()


def get_system_setting(
    category: str,
    key: str,
    default_value: Optional[str] = None
) -> Optional[str]:
    """
    Get a system setting value from database.

    Args:
        category: Setting category (e.g., 'orchestrator_llm', 'codegraph')
        key: Setting key (e.g., 'provider', 'model')
        default_value: Default value if setting not found

    Returns:
        Setting value or default — also the default when the read fails
        (use ``read_system_setting`` to tell the two apart)
    """
    try:
        return read_system_setting(category, key) or default_value
    except ImportError:
        # Database module not available yet - return default during startup
        logger.debug(f"Database module not available yet for {category}.{key}")
        return default_value
    except Exception as e:
        # Database might not be ready - log but don't fail
        logger.debug(f"Failed to get system setting {category}.{key}: {e}")
        return default_value


def get_provider_and_model_from_settings(service_name: str = "orchestrator") -> tuple:
    """
    Get provider and model from system settings.
    
    Args:
        service_name: Service name ('orchestrator', 'codegraph', etc.)
        
    Returns:
        Tuple of (provider_str, model_str)
    """
    category = SERVICE_CATEGORY_MAP.get(service_name, "orchestrator_llm")
    
    # Get provider and model from settings (NO hardcoded defaults)
    provider_str = get_system_setting(category, "provider") or get_system_setting(category, "llm_provider")
    model_str = get_system_setting(category, "model") or get_system_setting(category, "llm_model")
    
    # Require provider to be set - no fallback
    if not provider_str:
        raise ValueError(
            f"LLM provider not configured for service '{service_name}'. "
            f"Please set {category}.provider in system settings."
        )
    
    # Require model to be set - no fallback
    if not model_str:
        raise ValueError(
            f"LLM model not configured for service '{service_name}' with provider '{provider_str}'. "
            f"Please set {category}.model in system settings."
        )
    
    return provider_str, model_str


from cachetools import TTLCache, cached as ttl_cached
_credential_cache = TTLCache(maxsize=32, ttl=300)

@ttl_cached(cache=_credential_cache)
def get_credential_data(provider: str, environment: str = None, service_name: str = "orchestrator") -> Dict[str, Any]:
    """
    Get credential data for a provider from credential system.
    
    Uses prioritized credential resolution with multiple fallback strategies:
    1. Check system settings for explicit credential name mapping (MVP: orchestrator_llm.credential_name_{provider})
    2. Try standard pattern: {environment}_{provider}_api
    3. Try without _api suffix: {environment}_{provider}
    4. Try provider name directly (case variations)
    5. Try by credential type (find any credential of matching type)
    6. Fallback to environment variables
    
    Args:
        provider: Provider name ('openai', 'anthropic', etc.)
        environment: Environment name ('development', 'production', etc.)
        service_name: Service name ('orchestrator', 'codegraph', etc.) for settings lookup
        
    Returns:
        Dictionary of credential data
    """
    if environment is None:
        environment = config.ENVIRONMENT or 'development'
    
    try:
        from core.credentials.resolver import get_credential_resolver
        
        resolver = get_credential_resolver()
        
        # MVP: Strategy 0 - Check system settings for explicit credential name mapping
        # e.g., orchestrator_llm.credential_name_openai = "development_openai"
        category = SERVICE_CATEGORY_MAP.get(service_name, "orchestrator_llm")
        credential_name_setting_key = f"credential_name_{provider.lower()}"
        
        # Try to get explicit credential name from system settings
        explicit_credential_name = get_system_setting(category, credential_name_setting_key, None)
        
        # Check if explicit credential name is set (not None and not empty string)
        if explicit_credential_name and explicit_credential_name.strip():
            try:
                cred_data = resolver.get_dict(explicit_credential_name, environment=environment, silent=True)
                if cred_data and len(cred_data) > 0:
                    logger.info(
                        f"Found credential '{explicit_credential_name}' for provider '{provider}' "
                        f"(via system setting {category}.{credential_name_setting_key})"
                    )
                    return cred_data
            except Exception as e:
                logger.debug(
                    f"Explicit credential name '{explicit_credential_name}' from settings not found: {e}"
                )
        else:
            logger.debug(
                f"No explicit credential mapping found in {category}.{credential_name_setting_key}, "
                f"falling back to flexible lookup"
            )
        
        # Map provider names to credential type names (for type-based lookup)
        credential_type_map = {
            "openai": "openai_api",
            "anthropic": "anthropic_api",
            "google": "google_api",
            "azure": "azure_openai",
            "huggingface": "huggingface_api",
            "aws_bedrock": "aws_bedrock_api",
            "bedrock": "aws_bedrock_api",
            "grok": "xai_api",
            "xai": "xai_api",
            "openrouter": "openrouter_api"
        }
        
        credential_type = credential_type_map.get(provider.lower())
        if not credential_type:
            logger.warning(f"Unknown provider for credential lookup: {provider}")
            return {}
        
        # Strategy 1: Try standard naming pattern with _api suffix
        credential_name_variations = [
            f"{environment}_{provider}_api",      # production_openai_api (standard)
            f"{environment}_{provider}",          # production_openai (user's format)
            f"{provider}_api",                     # openai_api (simple)
            provider,                              # openai (provider name only)
            provider.lower(),                      # openai (lowercase)
            provider.capitalize(),                 # Openai (capitalized)
            provider.title(),                      # HuggingFace → Huggingface
        ]
        
        # Also try case-insensitive variations
        if provider.lower() == "huggingface":
            credential_name_variations.extend([
                "HuggingFace",
                "huggingface",
                "Huggingface",
                f"{environment}_HuggingFace",
                f"{environment}_huggingface",
            ])
        
        # If not in development, also try development environment variations early
        if environment != 'development':
            credential_name_variations.extend([
                f"development_{provider}_api",
                f"development_{provider}",
            ])
            if provider.lower() == "huggingface":
                credential_name_variations.extend([
                    "development_HuggingFace",
                    "development_huggingface",
                ])
        
        # AWS Bedrock credential variations
        if provider.lower() in ["aws_bedrock", "bedrock"]:
            credential_name_variations.extend([
                f"{environment}_aws_bedrock",
                f"{environment}_bedrock",
                f"{environment}_aws",
                "aws_bedrock",
                "bedrock",
                "aws",
            ])
        
        # Try each credential name variation in the current environment
        for cred_name in credential_name_variations:
            try:
                # If credential name starts with 'development_', try in development environment
                lookup_env = 'development' if cred_name.startswith('development_') else environment
                cred_data = resolver.get_dict(cred_name, environment=lookup_env, silent=True)
                if cred_data and len(cred_data) > 0:
                    logger.info(f"Found credential '{cred_name}' for provider '{provider}' (env: {lookup_env})")
                    return cred_data
            except Exception as e:
                logger.debug(f"Credential name '{cred_name}' not found: {e}")
                continue
        
        # Strategy 2: Try to find by credential type (if name-based lookup failed)
        # Search for any active credential of the matching type in the environment
        try:
            from core.database.database import SessionLocal
            from core.credentials.service import CredentialStore
            from core.models.credentials import CredentialType
            
            db = SessionLocal()
            try:
                store = CredentialStore(db)
                
                # Find credential type ID
                cred_type = store.get_credential_type_by_name(credential_type)
                if cred_type:
                    # Find any active credential of this type in the environment
                    credentials = store.list_credentials(
                        credential_type_id=cred_type.id,
                        environment=environment,
                        active_only=True
                    )
                    
                    if credentials:
                        # Use the first active credential found
                        cred = credentials[0]
                        logger.info(
                            f"Found credential '{cred.name}' (type: {credential_type}) "
                            f"for provider '{provider}'"
                        )
                        decrypted = store.get_decrypted_credential(
                            cred.id,
                            service_name="llm_provider"
                        )
                        return decrypted
            finally:
                db.close()
        except Exception as e:
            logger.debug(f"Type-based credential lookup failed: {e}")
        
        # Strategy 3: If current environment failed, try 'development' as fallback
        if environment != 'development':
            logger.debug(f"Trying 'development' environment as fallback for provider '{provider}'")
            
            # First try name-based lookup in development
            try:
                for cred_name in credential_name_variations:
                    try:
                        cred_data = resolver.get_dict(cred_name, environment='development', silent=True)
                        if cred_data and len(cred_data) > 0:
                            logger.info(f"Found credential '{cred_name}' in 'development' environment for provider '{provider}'")
                            return cred_data
                    except Exception as e:
                        logger.debug(f"Credential name '{cred_name}' not found in development: {e}")
                        continue
            except Exception as e:
                logger.debug(f"Name-based lookup in development failed: {e}")
            
            # Then try type-based lookup in development
            try:
                from core.database.database import SessionLocal
                from core.credentials.service import CredentialStore
                
                db = SessionLocal()
                try:
                    store = CredentialStore(db)
                    cred_type = store.get_credential_type_by_name(credential_type)
                    if cred_type:
                        credentials = store.list_credentials(
                            credential_type_id=cred_type.id,
                            environment='development',
                            active_only=True
                        )
                        
                        if credentials:
                            cred = credentials[0]
                            logger.info(
                                f"Found credential '{cred.name}' in 'development' environment "
                                f"(type: {credential_type}) for provider '{provider}'"
                            )
                            decrypted = store.get_decrypted_credential(
                                cred.id,
                                service_name="llm_provider"
                            )
                            return decrypted
                finally:
                    db.close()
            except Exception as e:
                logger.debug(f"Type-based lookup in development failed: {e}")
        
        logger.debug(
            f"No stored credential for provider '{provider}' (tried: {credential_name_variations}), "
            f"falling back to env var"
        )
        return {}
        
    except Exception as e:
        logger.debug(f"Credential resolver not available: {e}")
        return {}


@dataclass(frozen=True)
class _CredentialFields:
    """What a settings tier's stored credential gives its config (``_credential_fields``)."""

    api_key: Optional[str] = None
    base_url: Optional[str] = None  # a Bedrock config's region
    organization_id: Optional[str] = None
    secret_key: Optional[str] = None  # for AWS Bedrock IAM auth


def _settings_provider(provider_str: str, model_override: Optional[str]) -> LLMProvider:
    """The provider a settings tier names (``providers.stored_provider_enum``; with
    ``AWS_USE_WORKLOAD_IDENTITY`` on, Bedrock under either stored name: PRD-278 US-105).

    An unknown provider with a slash-format model runs on OpenRouter (provider="qwen" +
    model="qwen/qwen3-coder-next"); any other unknown provider is an error.
    """
    provider = stored_provider_enum(provider_str)
    if provider is not None:
        return provider
    if model_override and "/" in model_override:
        logger.info(f"Unknown provider '{provider_str}', routing '{model_override}' through OpenRouter")
        return LLMProvider.OPENROUTER
    raise ValueError(
        f"Unknown LLM provider: '{provider_str}'. "
        f"Supported providers: {[p.value for p in LLMProvider]}"
    )


def _settings_model(service_name: str) -> str:
    """The model a service's settings tier names; an error when none is set."""
    _, model = get_provider_and_model_from_settings(service_name)
    if not model:
        raise ValueError(
            f"No model configured for service '{service_name}'. "
            f"Please set the model in Settings > System LLM."
        )
    return model


def _bedrock_fields(cred_data: Dict[str, Any]) -> _CredentialFields:
    """AWS Bedrock: a Bedrock API key (the recommended single key), else an IAM key pair.
    The region rides in ``base_url`` for compatibility with LLMConfig. With
    ``AWS_USE_WORKLOAD_IDENTITY`` on, a credential that names no region is given none here:
    ``key_resolver.with_workload_identity`` gives it the install's (PRD-278 US-105)."""
    api_key = cred_data.get("bedrock_api_key")
    secret_key = None
    if not api_key:
        api_key = cred_data.get("aws_access_key_id")
        secret_key = cred_data.get("aws_secret_access_key")
    unnamed = None if runs_on_workload_identity(LLMProvider.AWS_BEDROCK.value) else BEDROCK_DEFAULT_REGION
    return _CredentialFields(api_key=api_key, base_url=cred_data.get("aws_region", unnamed), secret_key=secret_key)


_FIELDS_BY_PROVIDER = {
    LLMProvider.OPENAI: lambda c: _CredentialFields(c.get("api_key"), c.get("base_url"), c.get("organization_id")),
    LLMProvider.ANTHROPIC: lambda c: _CredentialFields(c.get("api_key"), c.get("base_url")),
    LLMProvider.GOOGLE: lambda c: _CredentialFields(c.get("api_key")),
    LLMProvider.AZURE: lambda c: _CredentialFields(c.get("api_key"), c.get("endpoint_url") or c.get("base_url")),
    LLMProvider.HUGGINGFACE: lambda c: _CredentialFields(c.get("api_token") or c.get("api_key")),
    LLMProvider.AWS_BEDROCK: _bedrock_fields,
    LLMProvider.GROK: lambda c: _CredentialFields(c.get("api_key") or c.get("api_token")),
}


def _credential_fields(provider: LLMProvider, cred_data: Dict[str, Any]) -> _CredentialFields:
    """The key, base URL, organization and secret a stored credential gives ``provider``.
    OpenRouter / NVIDIA / DeepSeek (PRD-236): the key, and the credential's base URL if it
    carries one (else the registry's, in the client)."""
    read = _FIELDS_BY_PROVIDER.get(provider)
    if read is not None:
        return read(cred_data)
    spec = get_spec(provider.value)
    if spec is not None and spec.adapter == ADAPTER_OPENAI_COMPATIBLE:
        return _CredentialFields(api_key=cred_data.get("api_key") or cred_data.get("api_token"),
                                 base_url=cred_data.get("base_url") or None)
    return _CredentialFields()


def _with_platform_keys(provider: LLMProvider, fields: _CredentialFields, for_chat: bool = False) -> _CredentialFields:
    """``fields`` with the operator workspace's key over a drifted credential-store copy (the
    stored platform slot held a provider-side-deleted key for months while every background
    LLM call 401'd, 2026-07-30), then the env key when there is still none (PRD-236: the
    registry knows each provider's config attribute; ``for_chat``: only where it counts for chat, PRD-287
    R7). HuggingFace has no env key: a missing credential is an error."""
    from core.llm.workspace_keys import get_platform_workspace_key

    ws_key = get_platform_workspace_key(provider.value)
    if ws_key:
        fields = _CredentialFields(api_key=ws_key)
    if not fields.api_key and provider != LLMProvider.HUGGINGFACE and (env_key_counts_for_chat(provider.value) or not for_chat):
        fields = replace(fields, api_key=env_api_key(provider.value))
    if not fields.api_key and provider == LLMProvider.HUGGINGFACE:
        raise ValueError(
            "HuggingFace credential not found. Create an active credential such as "
            "'development_huggingface' (or environment-specific variation) in the credential store."
        )
    return fields


def settings_credential_fields(provider: LLMProvider, service_name: str, for_chat: bool = False) -> _CredentialFields:
    """The credentials a settings tier's calls to ``provider`` use: the stored credential's fields, then the
    operator workspace's key and the env key (``_with_platform_keys``; a chat call passes ``for_chat``). The
    Bedrock embedding provider reads its credentials here too, with ``for_chat`` off (PRD-278 US-501).

    Your own model server (kind ``own``, PRD-285 §5.3), locked or not, reads no stored credential and
    no ``credential_name_*`` mapping: a stored address would send ``OWN_MODEL_API_KEY`` to a server the
    install did not name. Its key is ``OWN_MODEL_API_KEY`` (the client sends the no-key placeholder
    without one) and its address ``OWN_MODEL_BASE_URL``, as the resolver's path has it."""
    if getattr(get_spec(provider.value), "kind", None) == KIND_OWN:
        return _CredentialFields(api_key=env_api_key(provider.value), base_url=base_url_for(provider.value))
    cred_data = get_credential_data(provider.value, service_name=service_name)
    return _with_platform_keys(provider, _credential_fields(provider, cred_data), for_chat)


class LLMManager:
    """Main LLM manager that handles provider selection and configuration"""
    
    def __init__(
        self,
        config: LLMConfig = None,
        service_name: str = "orchestrator",
        provider: Optional[str] = None,
        model: Optional[str] = None,
        workspace_id=None,
        agent_id: Optional[int] = None,
        execution_id: Optional[str] = None,
        request_type: Optional[str] = None,
        is_byok: bool = False,
    ):
        """
        Initialize LLM Manager.

        Args:
            config: Optional LLMConfig (if None, loads from settings/env)
            service_name: Service name for per-service configuration ('orchestrator', 'codegraph', etc.)
            provider: Optional provider override
            model: Optional model override
            workspace_id: Workspace ID for usage tracking
            agent_id: Agent ID for usage tracking
            execution_id: Execution ID for usage tracking
            request_type: Request type label (chat, recipe, orchestrator, etc.)
            is_byok: Whether this uses a BYOK key (never gated or charged credits)
        """
        self.service_name = service_name
        self._tracking_ctx: Dict[str, Any] = {
            "workspace_id": workspace_id,
            "agent_id": agent_id,
            "execution_id": execution_id,
            "request_type": request_type or service_name,
            "is_byok": is_byok,
        }
        
        built_from_settings = config is None
        if config is None:
            config = with_workload_identity(  # PRD-278: a keyless Bedrock tier on the install's role
                keyless_via_openrouter(self._load_config_from_settings, service_name, provider, model))
        elif not config.api_key and not config.workload_identity:
            config = self._with_stored_credential(config, service_name)
        if is_byok and not config.base_url:
            config = with_key_endpoint(config, workspace_id)  # #873: Azure's own resource URL

        self.config = config
        self.provider = None  # Lazy initialization

        self._own_purpose = request_type or service_name
        self._from_settings = built_from_settings
        self._service_budget, self._long_budget = output_budget.manager_budgets(
            self._own_purpose, config, from_settings=built_from_settings)

        # Don't create provider immediately - lazy loading
        logger.debug(f"LLMManager initialized for service '{service_name}' with provider '{config.provider.value}', model '{config.model}'")
    
    @staticmethod
    def _with_stored_credential(config: LLMConfig, service_name: str) -> LLMConfig:
        """A config given without an api_key, with the credential store's key
        for its provider (unchanged when the store has none)."""
        logger.debug(f"Config provided without api_key, looking up credential for {config.provider.value}")
        cred_data = get_credential_data(config.provider.value, service_name=service_name)
        if config.provider == LLMProvider.HUGGINGFACE:
            api_key = cred_data.get("api_token") or cred_data.get("api_key")
        else:
            api_key = cred_data.get("api_key") or cred_data.get("api_token")
        if not api_key:
            return config
        logger.info(f"Credential found for {config.provider.value}")
        return LLMConfig(
            provider=config.provider,
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            api_key=api_key,
            base_url=config.base_url,
            output_ceiling=config.output_ceiling,
        )

    def _load_config_from_settings(
        self,
        service_name: str,
        provider_override: Optional[str] = None,
        model_override: Optional[str] = None
    ) -> LLMConfig:
        """
        Load LLM configuration from system settings or environment.

        Args:
            service_name: Service name for per-service settings
            provider_override: Optional provider override
            model_override: Optional model override

        Returns:
            LLMConfig instance
        """
        # Get provider and model from settings (or overrides)
        if provider_override:
            provider_str = provider_override.lower()
        else:
            provider_str, _ = get_provider_and_model_from_settings(service_name)
        provider = _settings_provider(provider_str, model_override)
        model = model_override if model_override else _settings_model(service_name)

        # Get other settings with defaults
        category = SERVICE_CATEGORY_MAP.get(service_name, "orchestrator_llm")
        temperature = float(get_system_setting(category, "temperature", "0.7"))
        max_tokens = int(get_system_setting(category, "max_tokens", "2000"))

        fields = settings_credential_fields(provider, service_name, for_chat=True)
        return LLMConfig(
            provider=provider,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=fields.api_key,
            base_url=fields.base_url,
            organization_id=fields.organization_id,
            secret_key=fields.secret_key if provider == LLMProvider.AWS_BEDROCK else None
        )
    
    # Patterns that indicate the configured model is dead/removed, not a transient error
    _DEAD_MODEL_PATTERNS = [
        re.compile(r"no endpoints found", re.IGNORECASE),
        re.compile(r"model not found", re.IGNORECASE),
        re.compile(r"does not exist", re.IGNORECASE),
        re.compile(r"model .+ is not available", re.IGNORECASE),
        re.compile(r"invalid model", re.IGNORECASE),
    ]

    # No default fallback models — fail clearly so user picks the right model.

    def _ensure_provider_initialized(self):
        """Ensure provider is initialized (lazy loading)"""
        if self.provider is None:
            self.provider = self._create_provider(self.config)

    @staticmethod
    def _create_provider(config: LLMConfig):
        """Create the appropriate provider instance from a config."""
        from core.llm.model_policy_install import enforce_install_chat_model

        enforce_install_chat_model(config.provider.value if config.provider else None, config.model)
        if config.provider == LLMProvider.OPENAI:
            return OpenAIProvider(config)
        elif config.provider == LLMProvider.ANTHROPIC:
            return AnthropicProvider(config)
        elif config.provider == LLMProvider.GOOGLE:
            return GoogleProvider(config)
        elif config.provider == LLMProvider.AZURE:
            return AzureProvider(config)
        elif config.provider == LLMProvider.HUGGINGFACE:
            return HuggingFaceProvider(config)
        elif config.provider == LLMProvider.AWS_BEDROCK:
            return BedrockProvider(config)
        elif config.provider == LLMProvider.GROK:
            return GrokProvider(config)
        spec = get_spec(config.provider.value if config.provider else None)
        if spec is not None and spec.adapter == ADAPTER_OPENAI_COMPATIBLE:
            # OpenRouter / NVIDIA / DeepSeek — one adapter, spec-driven (PRD-236)
            return OpenAICompatibleProvider(config)
        raise ValueError(f"Unsupported provider: {config.provider}")

    def _is_retriable_model_error(self, exc: Exception) -> bool:
        """Return True if the exception indicates a dead/removed model (not transient)."""
        error_text = str(exc)
        # Also check for 404 status codes embedded in exception messages
        if "404" in error_text:
            return True
        return any(p.search(error_text) for p in self._DEAD_MODEL_PATTERNS)

    @reprompts_in_the_users_turn  # F295 (8): a re-prompt after the model's reply is the user's turn
    @traced_llm_call  # PRD-256 O3: one GenAI span per call
    async def generate_response(
        self,
        messages: List[Dict[str, str]],
        tools: List[Dict] = None,
        on_delta=None,
    ) -> Any:
        """Generate response using the configured provider, with automatic usage tracking.

        No silent fallbacks — errors surface directly to the user with
        actionable messages so they can fix their configuration.

        PRD-238 S2: pass ``on_delta(kind, text)`` to receive text and reasoning deltas live when the
        provider streams this call (F264: in Auto's words); any other call answers whole (``live_stream``).
        """
        # PRD-265: the credit gate may read the database (an ask's first call), so it
        # runs off the event loop (F105); to_thread carries the ask's context with it.
        await asyncio.to_thread(self._credit_gate)
        tools = await tool_use.tools_for_the_call(self, tools)  # PRD-285 §5.7: none to a model that can't use them
        self._ensure_provider_initialized()
        start = time.monotonic()
        budget = self._call_budget()
        try:  # PRD-282: /health watches the call; PRD-285: "too large" reads the guard's row (calls_by)
            with output_budget.call_budget(budget), last_call.watching(self) as call, own_server_errors.calls_by(self):
                stream = live_stream(self.provider, on_delta)
                if stream is not None:
                    response = await in_owner_words(stream, messages, tools, on_delta)
                else:
                    response = await self.provider.generate_response(messages, tools)
                call.answered(response)
            self._track_usage(response, start, status=usage_status.call_status(response))  # F295
            self._note_success(budget)
            self._note_cut(response, budget)
            return response
        except Exception as exc:
            self._call_failed(exc, start, budget)
            target = failover.failover_for(exc, self.config.model)  # PRD-256 US-008: none by default (D5)
            if target is None:
                self._raise_unavailable(exc)
                raise
            return await failover.answer_on_failover(self, target, messages, tools)

    def _call_failed(self, exc: Exception, start: float, budget: Optional[int]) -> None:
        self._track_usage(getattr(exc, "partial_response", None), start, status="error")
        self._remember_refusal(exc)
        self._note_refusal(exc, budget)

    def _raise_unavailable(self, exc: Exception) -> None:
        if getattr(exc, "names_the_server", False) is True:  # PRD-285 US-105: your own server's sentence stays
            return
        if self._is_retriable_model_error(exc):
            raise ValueError(f"Model '{self.config.model}' is unavailable or has been removed. "
                             "Please select a different model in Settings.") from exc

    @traced_llm_call  # PRD-256 O3: the same span as the async path
    def generate_response_sync(self, messages: List[Dict[str, str]]) -> Any:
        """Generate response using the configured provider (synchronous), with usage tracking."""
        self._credit_gate()
        self._ensure_provider_initialized()
        start = time.monotonic()
        budget = self._call_budget()
        try:
            with output_budget.call_budget(budget), last_call.watching(self) as call, own_server_errors.calls_by(self):
                response = call.answered(self.provider.generate_response_sync(messages))
            self._track_usage(response, start, status=usage_status.call_status(response))  # F295
            self._note_cut(response, budget)
            return response
        except Exception as exc:
            self._call_failed(exc, start, budget)
            self._raise_unavailable(exc)
            raise

    def _call_budget(self) -> Optional[int]:
        """F196: the max_tokens this call reserves (see core.llm.output_budget);
        None leaves the config's own value."""
        from .usage_context import current_usage_scope

        configured = getattr(getattr(self, "config", None), "max_tokens", None)
        if not configured:
            return None
        return output_budget.for_call(
            current_usage_scope().get("request_type"), configured,
            own_purpose=getattr(self, "_own_purpose", None),
            service_budget=getattr(self, "_service_budget", None),
            long_budget=getattr(self, "_long_budget", None),
        )

    def _credit_workspace(self) -> Any:
        from .usage_context import current_usage_scope

        ctx = getattr(self, "_tracking_ctx", None) or {}
        return ctx.get("workspace_id") or current_usage_scope().get("workspace_id")

    def _credit_purpose(self) -> Optional[str]:
        return getattr(self, "_own_purpose", None) or getattr(self, "service_name", None)

    def _credit_gate(self) -> None:
        """PRD-265 US-004: platform-funded customer work needs credits — the one
        gate every construction site passes (services.credits.gate). Raises
        ``CreditsExhaustedError`` BEFORE any provider call (no credits, or the ask's
        running cost has reached the workspace's balance).

        PRD-285 §5.5 rule 1 runs first, on the same thread: a call to your own model
        server for a model with no row for the server that receives it, or to a workspace's
        named Azure deployment off its own key, is refused (``ModelNotAdded``) first."""
        from core.llm.own_server_models import refuse_a_model_not_added
        from services.credits.gate import before_platform_call

        ctx = getattr(self, "_tracking_ctx", None) or {}
        refuse_a_model_not_added(getattr(self, "config", None), ctx.get("workspace_id"), bool(ctx.get("is_byok")))
        before_platform_call(
            workspace_id=self._credit_workspace(), is_byok=bool(ctx.get("is_byok")),
            purpose=self._credit_purpose(),
        )

    def _note_ask_cost(self, counts: UsageCounts) -> None:
        """PRD-265: the call's cost counts against its ask's budget (the balance
        read at the ask's first call)."""
        try:
            from services.credits.gate import after_platform_call

            cost, _source = self.call_cost(counts.input_tokens, counts.output_tokens, counts.reported_cost)
            after_platform_call(
                workspace_id=self._credit_workspace(), is_byok=bool(self._tracking_ctx.get("is_byok")),
                purpose=self._credit_purpose(), cost_usd=cost,
            )
        except Exception:  # noqa: BLE001 — the call already happened; the settle job has its row
            logger.warning("[credits] ask cost not noted", exc_info=True)

    def _reserved(self, budget: Optional[int]) -> Optional[int]:
        return budget or getattr(getattr(self, "config", None), "max_tokens", None)

    def _note_success(self, budget: Optional[int] = None) -> None:
        """F197: a call that worked, reserving ``budget``, can end a workspace's
        credit outage when it reserved as much as the refused calls did."""
        try:
            from .credit import note_model_success

            note_model_success(self._credit_workspace(), reserved=self._reserved(budget))
        except Exception:  # noqa: BLE001 — never breaks the call it follows
            logger.debug("[F197] success note skipped", exc_info=True)

    def _note_refusal(self, exc: Exception, budget: Optional[int]) -> None:
        """F197: a call refused for credit records how much it reserved."""
        try:
            from .credit import is_out_of_credit, note_refused

            if is_out_of_credit(exc):
                note_refused(self._credit_workspace(), self._reserved(budget))
        except Exception:  # noqa: BLE001 — never breaks the failure it follows
            logger.debug("[F197] refusal note skipped", exc_info=True)

    def _note_cut(self, response: Any, budget: Optional[int]) -> None:
        from .usage_context import current_usage_scope

        if not budget:
            return
        purpose = output_budget.call_purpose(
            current_usage_scope().get("request_type"),
            own_purpose=getattr(self, "_own_purpose", None),
            from_settings=getattr(self, "_from_settings", False),
        )
        output_budget.note_cut(response, purpose=purpose, budget=budget,
                                      model=getattr(getattr(self, "config", None), "model", "unknown"))

    def _remember_refusal(self, exc: Exception) -> None:
        """F141: the provider refused this model for good (the typed error says so):
        record it for the route and for the agent that asked, whatever lane the
        call came from (core.llm.model_refusals); any other failure, perhaps of the key (PRD-287 R4: key_refusals)."""
        if getattr(exc, "definitive", False) is not True:
            return key_refusals.note_failed_call(self, exc)  # checks a refused workspace key once more
        try:
            from .model_refusals import record_model_refusal
            from .usage_context import current_usage_scope

            record_model_refusal(
                agent_id=self._tracking_ctx.get("agent_id") or current_usage_scope().get("agent_id"),
                provider=exc.provider,
                model=exc.model,
                said=exc.said,
            )
        except Exception:  # noqa: BLE001 — never mask the refusal itself
            logger.warning("[model-refusal] not recorded", exc_info=True)

    def _track_usage(self, response: Any, start: float, status: str = "success") -> None:
        """Track LLM usage via UsageTracker and cost audit logger.

        Attribution: the task-local ``usage_scope`` (the lane that is spending —
        chat, board_task, mission, heartbeat… — and its execution id) wins over
        what this manager was constructed with, because one manager serves every
        run of an agent. Cache tokens and a provider-reported cost ride the
        client's ``usage`` dict when the provider gives them.
        """
        latency_ms = int((time.monotonic() - start) * 1000)
        counts = usage_counts(response)
        self._log_cost_audit(  # cost audit logging: always, whatever the workspace
            input_tokens=counts.input_tokens,
            output_tokens=counts.output_tokens,
            latency_ms=latency_ms,
            status=status,
            reported_cost=counts.reported_cost,
        )
        self._record_usage(counts, latency_ms, status)
        self._note_ask_cost(counts)

    def _record_usage(self, counts: UsageCounts, latency_ms: int, status: str) -> None:
        """Usage tracking — the scope's lane/execution over the constructor's.
        PRD-265: the row is written under its charge class (customer work or
        absorbed overhead, ``services.credits.classification``) for the meter."""
        try:
            from services.credits.classification import call_class

            from .usage_context import current_usage_scope, usage_scope
            from .usage_tracker import UsageTracker, resolve_workspace_id

            scope = current_usage_scope()
            ws = resolve_workspace_id(self._tracking_ctx.get("workspace_id") or scope.get("workspace_id"))
            if not ws:
                return
            with usage_scope(charge_class=call_class(self._credit_purpose())):
                UsageTracker.track(
                    workspace_id=ws,
                    model_id=self.config.model or "unknown",
                    provider=self.config.provider.value if self.config.provider else "unknown",
                    input_tokens=counts.input_tokens,
                    output_tokens=counts.output_tokens,
                    agent_id=self._tracking_ctx.get("agent_id") or scope.get("agent_id"),
                    execution_id=scope.get("execution_id") or self._tracking_ctx.get("execution_id"),
                    request_type=(
                        scope.get("request_type")
                        or self._tracking_ctx.get("request_type")
                        or self.service_name
                    ),
                    latency_ms=latency_ms,
                    status=status,
                    is_byok=self._tracking_ctx.get("is_byok", False),
                    cache_read_tokens=counts.cache_read_tokens,
                    cache_write_tokens=counts.cache_write_tokens,
                    reported_cost=counts.reported_cost,
                )
        except Exception as e:  # noqa: BLE001 — usage tracking never breaks the call it records
            logger.debug(f"Usage tracking failed: {e}")

    # ------------------------------------------------------------------
    # Cost Audit Logger
    # ------------------------------------------------------------------
    # Dedicated logger so cost lines can be grepped / forwarded to alerts.
    _cost_logger = logging.getLogger("llm.cost_audit")

    def _estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Rough USD cost estimate for logging. Not for billing (see F059 note
        on ``estimate_cost_usd``, which holds the shared price map).

        PRD-236: the estimate is per ROUTE — a call served by a free provider
        (NVIDIA's trial endpoint) is $0 whatever the vendor model's list price,
        so the audit line and COST_ALERT never report a free call as spend.
        """
        from core.llm.providers import price_multiplier_for

        provider = self.config.provider.value if self.config.provider else None
        return estimate_cost_usd(self.config.model, input_tokens, output_tokens) * price_multiplier_for(provider)

    def call_cost(self, input_tokens: int, output_tokens: int,
                  reported_cost: Optional[float] = None) -> Tuple[float, str]:
        """One call's USD cost and its source: the provider's own figure when it reported
        one (``reported``), else the route's price-map estimate (``estimate``)."""
        if isinstance(reported_cost, (int, float)) and reported_cost > 0:
            return float(reported_cost), "reported"
        return self._estimate_cost(input_tokens, output_tokens), "estimate"

    def _log_cost_audit(
        self,
        input_tokens: int,
        output_tokens: int,
        latency_ms: int,
        status: str,
        reported_cost: Optional[float] = None,
    ) -> None:
        """Emit a structured cost audit log line for every LLM call.

        ``reported_cost`` is the provider's own figure for the call (OpenRouter
        returns the credits it charged); when present it IS the number — the
        static-map estimate is only for routes that report nothing. The line
        says which (``cost_source=reported|estimate``): on 2026-09-16 the
        estimate priced an Opus 4.6 turn at a third of the recorded figure.
        """
        try:
            cost_usd, cost_source = self.call_cost(input_tokens, output_tokens, reported_cost)
            model = self.config.model or "unknown"
            provider = self.config.provider.value if self.config.provider else "unknown"
            agent_id = self._tracking_ctx.get("agent_id")
            execution_id = self._tracking_ctx.get("execution_id")

            self._cost_logger.info(
                "LLM_CALL service=%s provider=%s model=%s "
                "input_tokens=%d output_tokens=%d total_tokens=%d "
                "est_cost_usd=%.4f latency_ms=%d status=%s "
                "agent_id=%s execution_id=%s cost_source=%s",
                self.service_name, provider, model,
                input_tokens, output_tokens, input_tokens + output_tokens,
                cost_usd, latency_ms, status,
                agent_id, execution_id, cost_source,
            )

            # Budget alert: warn if single call is expensive
            if cost_usd > 0.50:
                self._cost_logger.warning(
                    "COST_ALERT single_call_cost=%.4f USD exceeds $0.50 threshold — "
                    "service=%s model=%s tokens=%d",
                    cost_usd, self.service_name, model,
                    input_tokens + output_tokens,
                )
        except Exception:
            pass  # Never let audit logging break the LLM call
    
    def get_provider_info(self) -> Dict[str, Any]:
        """Get information about the current provider configuration"""
        return {
            "provider": self.config.provider.value,
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "service_name": self.service_name
        }


# Convenience function for quick usage
def create_llm_manager(
    service_name: str = "orchestrator",
    provider: str = None,
    model: str = None,
    workspace_id=None,
    agent_id=None,
    request_type: str = None,
) -> LLMManager:
    """
    Create an LLM manager with optional overrides.

    If workspace_id is not provided, falls back to the request-scoped
    ContextVar set by auth middleware so that usage is always tracked.
    A model given without a provider is checked against the service's settings
    provider first (``vendor_fit.fitted``, P256-FIX-T1): never another vendor's id.

    Args:
        service_name: Service name for per-service settings
        provider / model: Optional overrides
        workspace_id / agent_id / request_type: Usage tracking
    """
    if not workspace_id:
        try:
            from core.monitoring.automatos_logging import workspace_id_var
            workspace_id = workspace_id_var.get() or None
        except Exception:
            pass
    if model and not provider:
        provider, model = fitted(service_name, model)

    return LLMManager(
        service_name=service_name,
        provider=provider,
        model=model,
        workspace_id=workspace_id,
        agent_id=agent_id,
        request_type=request_type,
    )



# =============================================================================
# Shared cost estimation (audit log + PRD-223 turn cost governor)
# =============================================================================
# Approximate $/1K-token rates for common models (input, output). Used ONLY
# for log estimates and the chat turn governor — never billing. The
# authoritative, model-aware dollars are written by ``UsageTracker.track``
# from the ``llm_models`` DB registry, and PRD-174 F059's *enforcement* fix
# prices off that same registry via ``modules.policy.pricing``. Deliberately
# NO DB session here: this runs on every LLM call — a per-call price query
# would add a round-trip + pool checkout to the hottest path in the system.
# Per 1k tokens (input, output). Substring-matched against the model id, so the
# lookup below orders keys longest-first: a more specific key ("gpt-4.1-mini")
# is tried before the one it contains ("gpt-4.1") — the reverse priced
# gpt-4.1-mini at five times its rate (2026-09-16). Add entries in any order.
_MODEL_COST_ENTRIES: Dict[str, Tuple[float, float]] = {
    "claude-3-opus":       (0.015, 0.075),
    "claude-3.5-sonnet":   (0.003, 0.015),
    "claude-sonnet-4":     (0.003, 0.015),
    "claude-3-haiku":      (0.00025, 0.00125),
    "claude-haiku-4":      (0.0008, 0.004),
    "gpt-4o":              (0.0025, 0.010),
    "gpt-4o-mini":         (0.00015, 0.0006),
    "gpt-4.1":             (0.002, 0.008),
    "gpt-4.1-mini":       (0.0004, 0.0016),
    "gpt-4.1-nano":       (0.0001, 0.0004),
    "gemini-2.0-flash":    (0.0001, 0.0004),
    "glm-5.1":             (0.0005, 0.001),
    "deepseek-chat":       (0.00014, 0.00028),
    "claude-opus-4": (0.005, 0.025),
    "gemini-2.5-flash": (0.0003, 0.0025),
    "gemini-2.5-pro": (0.00125, 0.01),
    "gpt-5.5": (0.005, 0.03),
    # The Claude 5-era arms are priced by core/llm/list_prices (P256-FIX-T2), tried first.
    # Anthropic's list price (9 Oct 2026). OpenRouter has no twin for it yet, so without this
    # entry its catalogue row stayed unpriced and the Anthropic sync had no price to give it.
    "claude-opus-5-5": (0.004, 0.020),
}
MODEL_COST_MAP: Dict[str, Tuple[float, float]] = dict(
    sorted(_MODEL_COST_ENTRIES.items(), key=lambda kv: -len(kv[0]))
)


def estimate_cost_usd(model: Optional[str], input_tokens: int, output_tokens: int) -> float:
    """Rough USD estimate for one LLM call; conservative default for unknown models."""
    from core.llm.bedrock_catalog import bedrock_model_rates

    listed = list_rates(model, input_tokens)
    if listed is not None:
        return (input_tokens / 1000 * listed[0]) + (output_tokens / 1000 * listed[1])
    bedrock = bedrock_model_rates(model)
    if bedrock is not None:
        return (input_tokens / 1000 * bedrock[0]) + (output_tokens / 1000 * bedrock[1])
    model_lower = (model or "").lower()
    for key, (inp_rate, out_rate) in MODEL_COST_MAP.items():
        if key in model_lower:
            return (input_tokens / 1000 * inp_rate) + (output_tokens / 1000 * out_rate)
    # Unknown model — conservative middle estimate (matches the audit log's
    # behaviour; how the 2026-07-31 gpt-5.6 turns were priced).
    return (input_tokens + output_tokens) / 1000 * 0.003
