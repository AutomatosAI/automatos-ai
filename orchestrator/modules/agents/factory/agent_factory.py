"""
Agent Factory — Clean Rewrite
==============================

Pure execution layer for agents. Users define their own agent types.
The orchestrator handles all prompt engineering using Context Engineering.
Multiple agents of different types can run simultaneously.

Tool Source: ONE path — get_tools_for_agent() from tool_router.py.
No hardcoded tool schemas, no legacy JSON action format, no mid-execution discovery.
"""

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

from sqlalchemy.orm import Session

from config import config
from core.llm import LLMConfig, LLMManager
from core.llm.defaults import DEFAULT_MAX_OUTPUT_TOKENS
from core.llm.key_resolver import ResolvedKey, carries_calls, is_workload_identity, resolve_provider_key  # noqa: F401  # ResolvedKey: re-exported
from core.llm.no_key import not_set_up_sentence
from core.llm.providers import (
    model_is_deployment_name, never_rerouted, platform_key_allowed, runs_on_workload_identity, stored_provider_enum,
    workload_identity_region,
)
from core.models import Agent, Base, PriorityLevel, Skill
from core.models.composio_cache import AgentAppAssignment, ComposioAppCache
from core.security.memory_audience import reads_memory_as_its_agent
from modules.agents.factory.answer_check import said_plainly  # F297
from core.llm.taken_out import reports_the_claims_it_took_out  # N15-CI: the owner is told what was taken out
from core.observability.genai import traced_agent_run

logger = logging.getLogger(__name__)


def no_key_error(provider: str, model: Optional[str] = None) -> ValueError:
    """The error an agent gets when no key can pay for ``provider``'s calls: on creation, and
    on activation for a provider the install's role signs for (PRD-278 US-105) or one whose calls
    are never rerouted (your own model server, PRD-285 §5.6: what it lacks is an address)."""
    not_set_up = not_set_up_sentence(provider, model)
    if not_set_up:
        return ValueError(not_set_up)
    return ValueError(
        f"No API key available for {provider}. "
        f"Add one in Settings → Model keys, or set platform fallback "
        f"({provider.upper()}_API_KEY env var on the API service)."
    )


# F040: statuses that mean "the owner has switched this agent off". Anything
# else runs — a new status word should not silently disable a fleet.
INACTIVE_AGENT_STATUSES = frozenset({"inactive", "disabled", "paused", "archived", "suspended"})


# Lazy imports (avoid circular deps)

def get_monitoring_service():
    from core.services.monitoring_service import get_monitoring_service as _get_monitor
    return _get_monitor()


def get_unified_tool_executor(db_session: Session, workspace_dir: str = "/tmp/automatos_workspace"):
    from modules.tools import UnifiedToolExecutor
    return UnifiedToolExecutor(db_session, workspace_dir=workspace_dir)


# ---------------------------------------------------------------------------
# Enums & Dataclasses (KEPT — battle-tested)
# ---------------------------------------------------------------------------

class AgentLifecycle(Enum):
    INITIALIZING = "initializing"
    ACTIVE = "active"
    BUSY = "busy"
    LEARNING = "learning"
    HIBERNATING = "hibernating"
    RETIRED = "retired"


@dataclass
class ModelConfiguration:
    """Complete model configuration for an agent (PRD-15)."""
    provider: str
    model_id: str
    temperature: float = 0.7
    max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    fallback_model_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "model_id": self.model_id,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
            "fallback_model_id": self.fallback_model_id,
        }

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "ModelConfiguration":
        from core.llm.new_agent_model import DEFAULT_LLM_PROVIDER, default_route  # N13-8: no model → the workspace's
        given = data.get("model_id")
        provider, model_id = (data.get("provider") or DEFAULT_LLM_PROVIDER, given) if given else default_route()
        return ModelConfiguration(provider=provider, model_id=model_id,
            temperature=data.get("temperature", 0.7),
            max_tokens=data.get("max_tokens", DEFAULT_MAX_OUTPUT_TOKENS),
            top_p=data.get("top_p", 1.0),
            frequency_penalty=data.get("frequency_penalty", 0.0),
            presence_penalty=data.get("presence_penalty", 0.0),
            fallback_model_id=data.get("fallback_model_id"),
        )

    @staticmethod
    def get_default() -> "ModelConfiguration":
        from core.llm.new_agent_model import default_route  # N13-8: the workspace's default
        return ModelConfiguration(*default_route())


@dataclass
class AgentMetadata:
    """User-defined agent metadata — completely flexible."""
    name: str
    agent_type: str
    description: Optional[str] = None
    persona: Optional[str] = None
    skills: List[str] = field(default_factory=list)
    model_config: Optional[ModelConfiguration] = None
    # Deprecated — keep for backward compat
    preferred_model: Optional[str] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    context_window: Optional[int] = None
    custom_metadata: Dict[str, Any] = field(default_factory=dict)

    def get_model_config(self) -> ModelConfiguration:
        if self.model_config:
            return self.model_config
        if self.preferred_model:
            from core.llm.defaults import DEFAULT_LLM_PROVIDER
            provider = DEFAULT_LLM_PROVIDER
            if "claude" in self.preferred_model.lower():
                provider = "anthropic"
            elif "llama" in self.preferred_model.lower() or "mistral" in self.preferred_model.lower():
                provider = "huggingface"
            return ModelConfiguration(
                provider=provider,
                model_id=self.preferred_model,
                temperature=self.temperature or 0.7,
                max_tokens=self.max_tokens or DEFAULT_MAX_OUTPUT_TOKENS,
            )
        return ModelConfiguration.get_default()

    def get_llm_config(self) -> Dict[str, Any]:
        mc = self.get_model_config()
        return {
            "provider": mc.provider,
            "model": mc.model_id,
            "temperature": mc.temperature,
            "max_tokens": mc.max_tokens,
            "context_window": self.context_window or 8192,
        }


@dataclass
class AgentRuntime:
    """Runtime representation of an agent."""
    agent_id: int
    metadata: AgentMetadata
    llm_manager: LLMManager
    lifecycle_state: AgentLifecycle
    created_at: datetime
    execution_count: int = 0
    total_tokens_used: int = 0
    last_execution: Optional[datetime] = None
    performance_metrics: Dict[str, Any] = field(default_factory=dict)
    memory: List[Dict[str, Any]] = field(default_factory=list)
    tools: List[Dict[str, Any]] = field(default_factory=list)  # Composio app assignments
    tool_executor: Any = None
    is_byok: bool = False
    resolved_provider: str = ""
    workspace_id: Optional[Any] = None

    def update_metrics(self, execution_time: float, tokens_used: int, success: bool):
        self.execution_count += 1
        self.total_tokens_used += tokens_used
        self.last_execution = datetime.now()
        if "avg_execution_time" not in self.performance_metrics:
            self.performance_metrics["avg_execution_time"] = execution_time
        else:
            avg = self.performance_metrics["avg_execution_time"]
            self.performance_metrics["avg_execution_time"] = (
                (avg * (self.execution_count - 1) + execution_time) / self.execution_count
            )
        if "success_count" not in self.performance_metrics:
            self.performance_metrics["success_count"] = 0
        if success:
            self.performance_metrics["success_count"] += 1
        self.performance_metrics["success_rate"] = (
            self.performance_metrics["success_count"] / self.execution_count
        )


# ---------------------------------------------------------------------------
# AgentFactory
# ---------------------------------------------------------------------------

class AgentFactory:
    """
    Creates and manages user-defined agents.
    Pure execution layer — the orchestrator handles all prompt engineering.
    """

    def __init__(self, db_session: Session = None):
        if db_session:
            self.db_session = db_session
        else:
            from core.database.database import SessionLocal
            self.db_session = SessionLocal()
        self.active_agents: Dict[int, AgentRuntime] = {}
        self.logger = logging.getLogger(__name__)

    async def _call_model(self, agent_runtime: "AgentRuntime", messages: List[Dict[str, Any]],
                          tools: Optional[List[Dict[str, Any]]] = None):
        """F105-B: every model call of an agent run goes through here. A
        transaction that has only read ends first, so the run holds no pool
        connection while the model thinks (night 3: agent runs sat "idle in
        transaction" 55–57 s). One that wrote is kept. Dial:
        chatbot.release_db_between_model_calls, read once per factory."""
        from core.database.read_release import release_if_read_only

        if getattr(self, "_release_db_dial", None) is None:
            from config import config as _config

            self._release_db_dial = _config.CHATBOT_RELEASE_DB_BETWEEN_MODEL_CALLS
        if self._release_db_dial:
            release_if_read_only(self.db_session)
        return await agent_runtime.llm_manager.generate_response(messages, tools=tools)

    # ==================================================================
    # LLM Config Resolution
    # ==================================================================

    def _get_default_llm_config_from_settings(self, workspace_id: Any = None) -> Dict[str, Any]:
        """Get default LLM config — used when agent has no model_config.

        PRD-285 §5.4: the model's size is read from the row for the server that receives a call
        from ``workspace_id`` (``core.llm.model_size.sizing_row``).

        The single source of truth is Settings > Orchestrator (Auto agent row).
        This fallback is only hit for non-Auto agents without their own config.
        We use safe defaults (OpenRouter/Gemini Flash) instead of reading from
        system_settings which may have stale cached values.
        """
        try:
            from core.llm.manager import get_system_setting

            provider = get_system_setting("orchestrator_llm", "provider")
            if not provider:
                provider = get_system_setting("orchestrator_llm", "llm_provider")
            model = get_system_setting("orchestrator_llm", "model")
            if not model:
                model = get_system_setting("orchestrator_llm", "llm_model")
            from core.llm.defaults import DEFAULT_LLM_PROVIDER, DEFAULT_LLM_MODEL
            if not provider:
                provider = DEFAULT_LLM_PROVIDER
            if not model:
                model = DEFAULT_LLM_MODEL
            if not provider or not model:
                self.logger.warning("LLM provider/model not in system settings, using defaults")
                return {
                    "provider": DEFAULT_LLM_PROVIDER,
                    "model": DEFAULT_LLM_MODEL,
                    "temperature": 0.7,
                    "max_tokens": DEFAULT_MAX_OUTPUT_TOKENS,
                    "context_window": 8192,
                }

            # Lookup context window from LLM models registry
            context_window = 8192
            ceiling = None
            try:
                from core.llm.model_size import sizing_row
                llm_model = sizing_row(self.db_session, model, provider, workspace_id)
                if llm_model:
                    context_window = llm_model.context_window
                    ceiling = llm_model.max_output_tokens
            except Exception as e:
                self.logger.warning(f"Could not get context window from registry: {e}")

            self.logger.info(f"Using model from settings: {model} (context: {context_window})")
            return {
                "provider": provider,
                "model": model,
                "temperature": 0.7,
                # F196: Settings' Max Output Tokens for the tier, never the model's ceiling.
                "max_tokens": self._output_budget(get_system_setting("orchestrator_llm", "max_tokens"), ceiling),
                "output_ceiling": ceiling,
                "context_window": context_window,
            }
        except Exception as e:
            from core.llm.defaults import DEFAULT_LLM_PROVIDER, DEFAULT_LLM_MODEL
            self.logger.warning(f"Could not get LLM config from settings: {e}, using defaults")
            return {
                "provider": DEFAULT_LLM_PROVIDER,
                "model": DEFAULT_LLM_MODEL,
                "temperature": 0.7,
                "max_tokens": DEFAULT_MAX_OUTPUT_TOKENS,
                "context_window": 8192,
            }

    def _get_system_llm_config_from_settings(self, workspace_id: Any = None) -> Dict[str, Any]:
        """Get System LLM config — the cheap/fast tier for Light power mode. PRD-285 §5.4: sized by
        the row for the server that receives a call from ``workspace_id``."""
        try:
            from core.llm.manager import get_system_setting
            from core.llm.defaults import DEFAULT_LLM_PROVIDER, DEFAULT_LLM_MODEL

            provider = get_system_setting("system_llm", "provider") or get_system_setting("system_llm", "llm_provider")
            model = get_system_setting("system_llm", "model") or get_system_setting("system_llm", "llm_model")

            if not provider:
                provider = DEFAULT_LLM_PROVIDER
            if not model:
                model = DEFAULT_LLM_MODEL

            context_window = 8192
            ceiling = None
            try:
                from core.llm.model_size import sizing_row
                llm_model = sizing_row(self.db_session, model, provider, workspace_id)
                if llm_model:
                    context_window = llm_model.context_window
                    ceiling = llm_model.max_output_tokens
            except Exception as e:
                self.logger.warning(f"Could not get context window for system_llm: {e}")

            self.logger.info(f"System LLM from settings: {model} (context: {context_window})")
            return {
                "provider": provider,
                "model": model,
                "temperature": 0.7,
                # F196: Settings' Max Output Tokens for the tier, never the model's ceiling.
                "max_tokens": self._output_budget(get_system_setting("system_llm", "max_tokens"), ceiling),
                "output_ceiling": ceiling,
                "context_window": context_window,
            }
        except Exception as e:
            from core.llm.defaults import DEFAULT_LLM_PROVIDER, DEFAULT_LLM_MODEL
            self.logger.warning(f"Could not get system_llm config: {e}, using defaults")
            return {
                "provider": DEFAULT_LLM_PROVIDER,
                "model": DEFAULT_LLM_MODEL,
                "temperature": 0.7,
                "max_tokens": DEFAULT_MAX_OUTPUT_TOKENS,
                "context_window": 8192,
            }

    def _model_ceiling(self, model_id: Optional[str], provider: Any = None, workspace_id: Any = None) -> Optional[int]:
        """The selected model's own output maximum from the LLM registry, or None
        when the model isn't found. It caps a budget; it is never the budget.

        PRD-285 §5.4: on ``own_server`` the row for the server that receives a call from
        ``workspace_id``; otherwise the row by name, never an ``own_server`` row."""
        if model_id and self.db_session is not None:
            try:
                from core.llm.model_size import sizing_row
                m = sizing_row(self.db_session, model_id, provider, workspace_id)
                if m and m.max_output_tokens:
                    return m.max_output_tokens
            except Exception as e:
                self.logger.warning(f"max_output_tokens lookup failed for {model_id}: {e}")
        return None

    @staticmethod
    def _output_budget(explicit: Any, ceiling: Optional[int]) -> int:
        """F196: an agent's output budget. Its own Max Output Tokens (or the
        tier's in Settings), else an agent run's budget, capped by the model's
        ceiling. Night 6: an agent that set nothing reserved 65,535 per call."""
        from core.llm import output_budget

        try:
            value = int(explicit) if explicit not in (None, "") else 0
        except (TypeError, ValueError):
            value = 0
        if value <= 0:
            value = output_budget.budget_for(output_budget.AGENT_RUN) or DEFAULT_MAX_OUTPUT_TOKENS
        return min(value, ceiling) if ceiling else value

    def _openrouter_model_id(self, vendor_provider: str, model_id: str) -> str:
        """Vendor model id -> its OpenRouter form (no-op when already prefixed); a
        direct Claude id -> its dotted twin. The rule lives in the provider registry
        (``providers.openrouter_model_id``, PRD-236)."""
        from core.llm.providers import openrouter_model_id
        return openrouter_model_id(vendor_provider, model_id)

    def _resolve_provider_for_model(self, provider_str: str, model_id: str) -> tuple[str, str]:
        """Auto-detect and correct provider-model mismatches.

        Returns (provider, model_id) — both may be rewritten.
        """
        # PRD-236: every provider the factory can route to (slugs, aliases, enum
        # values of registry entries with a chat adapter).
        from core.llm.providers import routable_provider_names, hosts_vendor_models, mismatched_vendor
        DIRECT_PROVIDERS = routable_provider_names()
        # Known OpenRouter vendor prefixes for bare model-id recovery
        VENDOR_PREFIX_RULES = (
            ("llama", "meta-llama"),
            ("qwen", "qwen"),
            ("deepseek", "deepseek-ai"),
            ("mistral", "mistralai"),
            ("mixtral", "mistralai"),
            ("gemma", "google"),
            ("phi", "microsoft"),
            ("yi-", "01-ai"),
        )
        model_lower = model_id.lower()

        # Unknown/deprecated provider (e.g. legacy 'aiml') → route through OpenRouter
        if provider_str not in DIRECT_PROVIDERS:
            # Already slash-format: pass straight to OpenRouter
            if "/" in model_id:
                self.logger.info(
                    f"Provider '{provider_str}' not recognized, routing '{model_id}' through OpenRouter"
                )
                return "openrouter", model_id
            # Bare id → infer vendor prefix so OpenRouter can resolve it
            for needle, vendor in VENDOR_PREFIX_RULES:
                if model_lower.startswith(needle):
                    rewritten = f"{vendor}/{model_id}"
                    self.logger.warning(
                        f"Provider '{provider_str}' unknown and model '{model_id}' has no slash; "
                        f"rewriting to '{rewritten}' and routing through OpenRouter"
                    )
                    return "openrouter", rewritten
            # Last resort: assume OpenRouter can handle it
            self.logger.warning(
                f"Provider '{provider_str}' unknown; routing bare model '{model_id}' through OpenRouter"
            )
            return "openrouter", model_id

        # PRD-278 US-105: with AWS_USE_WORKLOAD_IDENTITY on, a Bedrock agent's model ID is
        # Bedrock's own (an inference profile's ARN carries a slash; a bare id names no other
        # vendor): it is never moved. An ID Bedrock does not serve fails there, in Bedrock's words.
        # PRD-285 §5.1: a provider whose model field is the server's own name (``names_as_given``:
        # Azure, your own model server) keeps it, slash or vendor-like prefix and all.
        if runs_on_workload_identity(provider_str) or model_is_deployment_name(provider_str):
            return provider_str, model_id

        # Slash-format model IDs belong to a provider that hosts vendor-prefixed
        # ids (OpenRouter, NVIDIA — registry ``hosts_vendor_models``). Any other
        # provider paired with a slash id is a mismatch → OpenRouter (legacy rule).
        if "/" in model_id and not hosts_vendor_models(provider_str):
            prefix = model_id.split("/")[0].lower()
            if prefix == provider_str.lower() or prefix not in DIRECT_PROVIDERS:
                self.logger.info(
                    f"Slash-format model '{model_id}' with provider='{provider_str}' "
                    f"detected as OpenRouter marketplace model. Routing through OpenRouter."
                )
                return "openrouter", model_id

        inferred = mismatched_vendor(provider_str, model_lower, DIRECT_PROVIDERS)
        if inferred:
            self.logger.warning(
                f"Provider-model mismatch: provider='{provider_str}' but model='{model_id}' "
                f"suggests '{inferred}'. Auto-correcting."
            )
            return inferred, model_id

        return provider_str, model_id

    async def _resolve_api_key(
        self, provider_name: str, agent_name: str = "", workspace_id=None, own_keys_only: bool = False,
    ) -> Optional[ResolvedKey]:
        """The key that pays for ``provider_name``'s calls: BYOK, the operator workspace's,
        the credential store's, the env's (``core.llm.key_resolver``, which the
        Analytics credit card reads too, F244). ``own_keys_only`` (PRD-265): the
        workspace's own key, or None."""
        return resolve_provider_key(
            self.db_session, provider_name, workspace_id=workspace_id,
            agent_name=agent_name, own_keys_only=own_keys_only,
        )

    def _platform_unfunded(self, workspace_id) -> Optional[Any]:
        """PRD-265 US-004 — the key-resolution half of the credit gate, shared by
        the agent-creation path (``_create_llm_manager``) and the chat path
        (``activate_agent``). One check, no drift.

        Returns the workspace's ``Funding`` when its credits can't pay for a
        platform-key call right now, so only the workspace's own keys may run the
        agent (direct, then via its own OpenRouter key); None when the platform's
        keys may (local edition, an allowance plan, or credits left). The
        call-time gate (``services.credits.gate``) is the backstop for every other
        call site, and stops an ask once its cost reaches the balance.
        """
        if not workspace_id:
            return None
        from services.credits import asks
        from services.credits.routing import FUNDED_BY_CREDITS, can_pay, workspace_funding

        state = asks.current_ask()
        funding = workspace_funding(self.db_session, workspace_id, background=bool(state and state.background))
        if funding.funded_by != FUNDED_BY_CREDITS or can_pay(funding, 1):
            return None
        return funding

    async def _create_llm_manager(
        self, model_config: ModelConfiguration, agent_name: str = "", workspace_id=None, agent_id: Optional[int] = None,
    ) -> Tuple[LLMManager, ResolvedKey]:
        """Create LLM manager with API key resolution (PRD-15, PRD-54).

        ``agent_id`` rides into usage tracking — without it every call booked
        through this path had a NULL agent and the agent's counters never moved.
        """
        from core.llm import LLMConfig

        provider, effective_provider, effective_model_id, resolved = await self._creation_key(
            model_config, agent_name, workspace_id,
        )
        llm_config = LLMConfig(
            provider=provider,
            model=effective_model_id,
            temperature=model_config.temperature,
            max_tokens=model_config.max_tokens,
            api_key=resolved.api_key,
            top_p=getattr(model_config, 'top_p', None),
            frequency_penalty=getattr(model_config, 'frequency_penalty', None),
            presence_penalty=getattr(model_config, 'presence_penalty', None),
            stop=getattr(model_config, 'stop', None),
            timeout=getattr(model_config, 'timeout', None),
            workload_identity=is_workload_identity(resolved),
        )

        # Bedrock uses IAM auth. On the pod's role (PRD-278) the server holds no secret to give.
        if effective_provider in ("aws_bedrock", "bedrock"):
            llm_config.secret_key = None if config.AWS_USE_WORKLOAD_IDENTITY else config.AWS_SECRET_ACCESS_KEY
            llm_config.base_url = config.AWS_REGION or "us-east-1"

        self.logger.info(
            f"Creating LLM manager for {agent_name or 'agent'}: "
            f"provider={effective_provider}, model={model_config.model_id}, source={resolved.source}"
        )

        manager = LLMManager(
            config=llm_config,
            workspace_id=workspace_id,
            agent_id=agent_id,
            is_byok=resolved.is_byok,
        )
        return manager, resolved

    async def _creation_key(
        self, model_config: ModelConfiguration, agent_name: str, workspace_id,
    ) -> Tuple[Any, str, str, ResolvedKey]:
        """The provider enum, provider, model and key a created agent runs on.

        PRD-265 US-004: without credits for the platform's keys, only the
        workspace's own keys are tried (``_platform_unfunded``, the same check as
        ``activate_agent``); finding none stops with ``CreditsExhaustedError``.
        """
        from core.llm import LLMProvider as LLMProviderEnum
        from core.llm.providers import enum_for

        effective_provider, effective_model_id = self._resolve_provider_for_model(
            model_config.provider, model_config.model_id
        )
        provider = enum_for(effective_provider)
        if provider is None:
            raise ValueError(f"Unsupported provider: {effective_provider}")
        unfunded = self._platform_unfunded(workspace_id)
        own_only = unfunded is not None
        resolved = await self._resolve_api_key(
            effective_provider, agent_name, workspace_id=workspace_id, own_keys_only=own_only,
        )
        if not resolved and effective_provider != "openrouter" and not self._stays_put(effective_provider):
            # PRD-278 US-105: a provider the install's role signs for, with
            # AWS_USE_WORKLOAD_IDENTITY on, is never moved to OpenRouter; nor is
            # your own model server (PRD-285 §5.6).
            # 2026-08-29 (Gerard, the Harbourline failure): provider resolution is
            # KEY-AVAILABILITY-DRIVEN. A vendor model with no direct vendor key
            # must route via OpenRouter when that key exists — never error while
            # a capable key sits in the chain. Direct vendor keys, when a user
            # adds them, still win (this branch only runs when they are absent).
            or_resolved = await self._resolve_api_key(
                "openrouter", agent_name, workspace_id=workspace_id, own_keys_only=own_only,
            )
            if or_resolved:
                effective_model_id = self._openrouter_model_id(effective_provider, effective_model_id)
                self.logger.info(
                    f"[KeyRouting] no {effective_provider} key — routing {effective_model_id} "
                    f"via OpenRouter (source={or_resolved.source})"
                )
                effective_provider = "openrouter"
                provider = LLMProviderEnum.OPENROUTER
                resolved = or_resolved
        if not resolved and own_only:
            from services.credits.routing import paused_error

            raise paused_error(unfunded)  # no credits, and no key of its own
        if not resolved:
            raise no_key_error(effective_provider, effective_model_id)
        return provider, effective_provider, effective_model_id, resolved

    @staticmethod
    def _stays_put(provider: str) -> bool:
        """Is a keyless call for ``provider`` never moved to OpenRouter: one the install's role
        signs for (PRD-278 US-105), or one whose calls are never rerouted (PRD-285 §5.6)?"""
        return runs_on_workload_identity(provider) or never_rerouted(provider)

    async def _verify_llm_connection(self, llm_manager: LLMManager) -> Dict[str, Any]:
        """Verify LLM connection with minimal test."""
        try:
            start_time = time.time()
            messages = [{"role": "user", "content": "Respond with 'OK' to confirm connection."}]
            response = await llm_manager.generate_response(messages)
            response_time = time.time() - start_time
            if response and response.content:
                return {
                    "success": True,
                    "response_time": response_time,
                    "tokens_used": response.usage.get("total_tokens", 0) if response.usage else 0,
                }
            return {"success": False, "error": "No response from LLM"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    # ==================================================================
    # Agent Lifecycle
    # ==================================================================

    async def create_agent(
        self,
        metadata: Union[AgentMetadata, Dict[str, Any]],
        auto_verify: bool = True,
    ) -> AgentRuntime:
        """Create an agent from user-defined metadata."""
        start_time = time.time()

        if isinstance(metadata, dict):
            model_config = None
            if "model_config" in metadata:
                model_config = ModelConfiguration.from_dict(metadata["model_config"])
            metadata = AgentMetadata(
                name=metadata.get("name", "Unnamed Agent"),
                agent_type=metadata.get("type", "generic"),
                description=metadata.get("description"),
                skills=metadata.get("skills", []),
                model_config=model_config,
                preferred_model=metadata.get("preferred_model"),
                temperature=metadata.get("temperature"),
                max_tokens=metadata.get("max_tokens"),
                context_window=metadata.get("context_window"),
                custom_metadata=metadata.get("metadata", {}),
            )

        model_config = metadata.get_model_config()

        db_agent = Agent(
            name=metadata.name,
            description=metadata.description or f"User-defined {metadata.agent_type} agent",
            agent_type=metadata.agent_type,
            status=AgentLifecycle.INITIALIZING.value,
            configuration={
                "skills": metadata.skills,
                "llm_config": metadata.get_llm_config(),
                "custom_metadata": metadata.custom_metadata,
            },
            model_config=model_config.to_dict(),
            priority_level=PriorityLevel.MEDIUM.value,
            max_concurrent_tasks=5,
            auto_start=False,
            created_by="agent_factory",
        )

        self.db_session.add(db_agent)
        self.db_session.commit()

        try:
            llm_manager, resolved = await self._create_llm_manager(
                model_config, db_agent.name, workspace_id=db_agent.workspace_id, agent_id=db_agent.id,
            )

            if auto_verify:
                verification_result = await self._verify_llm_connection(llm_manager)
                if not verification_result["success"] and model_config.fallback_model_id:
                    self.logger.warning(
                        f"Primary model '{model_config.model_id}' failed, trying fallback '{model_config.fallback_model_id}'"
                    )
                    fallback_config = ModelConfiguration(
                        provider=model_config.provider,
                        model_id=model_config.fallback_model_id,
                        temperature=model_config.temperature,
                        max_tokens=model_config.max_tokens,
                    )
                    llm_manager, resolved = await self._create_llm_manager(
                        fallback_config, db_agent.name, workspace_id=db_agent.workspace_id, agent_id=db_agent.id,
                    )
                    verification_result = await self._verify_llm_connection(llm_manager)
                    if verification_result["success"]:
                        db_agent.model_config = fallback_config.to_dict()
                        self.db_session.commit()

                if not verification_result["success"]:
                    self.db_session.delete(db_agent)
                    self.db_session.commit()
                    raise Exception(f"LLM verification failed: {verification_result['error']}")

            agent_tools = await self._load_agent_tools(db_agent.id)

            agent_runtime = AgentRuntime(
                agent_id=db_agent.id,
                metadata=metadata,
                llm_manager=llm_manager,
                lifecycle_state=AgentLifecycle.ACTIVE,
                created_at=datetime.now(),
                tools=agent_tools,
                is_byok=resolved.is_byok,
                resolved_provider=resolved.provider,
                workspace_id=db_agent.workspace_id,
            )

            db_agent.status = AgentLifecycle.ACTIVE.value
            self.db_session.commit()
            self.active_agents[db_agent.id] = agent_runtime

            self.logger.info(
                f"Agent '{metadata.name}' (type: {metadata.agent_type}) created in {time.time() - start_time:.2f}s"
            )
            return agent_runtime

        except Exception as e:
            self.logger.error(f"Failed to create agent: {e}")
            if db_agent.id:
                self.db_session.delete(db_agent)
                self.db_session.commit()
            raise

    async def activate_agent(
        self,
        agent_id: int,
        workspace_dir: str = "/tmp/automatos_workspace",
        use_orchestrator_llm: bool = False,
        force_llm_tier: Optional[str] = None,
        workspace_id: Optional[Any] = None,
    ) -> Optional[AgentRuntime]:
        """Load an agent from database and activate it in runtime.

        PRD-137 Fix #2: parameter renamed from ``use_system_llm`` to
        ``use_orchestrator_llm`` to match what the code actually does.

        ``force_llm_tier``: when set to ``"orchestrator_llm"`` or
        ``"system_llm"``, overrides the agent's own model with the
        corresponding tier from system_settings. Used by mission
        power modes (Light → system_llm, Max → orchestrator_llm).

        ``workspace_id`` (PRD-230 US-001): the CONVERSATION's workspace, threaded
        from the chatbot. Auto the system agent carries no ``workspace_id`` of its
        own, so without this the credit gate and BYOK lookup no-op on chat — the
        primary surface ran unmetered/unpinned. Falls back to the agent's own
        workspace for mission and other callers (unchanged behavior there).
        """
        from services.credits.routing import CreditsExhaustedError

        self._warn_foreign_workspace(agent_id, workspace_id)
        try:
            if agent_id in self.active_agents:
                self.logger.info(f"Agent {agent_id} already active in runtime")
                return self.active_agents[agent_id]

            from modules.agents.queries import get_agent_with_context

            db_agent = get_agent_with_context(self.db_session, agent_id)
            if not db_agent:
                self.logger.error(f"Agent {agent_id} not found in database")
                return None
            if self._runs_as_cli_session(db_agent, agent_id):
                return None

            effective_ws_id = self._effective_workspace(workspace_id, db_agent)
            llm_config_dict = self._activation_llm_config(
                db_agent, agent_id, use_orchestrator_llm, force_llm_tier, workspace_id=effective_ws_id)
            llm_manager, resolved, provider_str = await self._activation_llm_manager(
                llm_config_dict, db_agent, agent_id, effective_ws_id,
            )
            agent_runtime = AgentRuntime(
                agent_id=agent_id,
                metadata=self._activation_metadata(db_agent),
                llm_manager=llm_manager,
                lifecycle_state=AgentLifecycle.ACTIVE,
                created_at=datetime.now(),
                tools=await self._load_agent_tools(agent_id),
                tool_executor=get_unified_tool_executor(self.db_session, workspace_dir or "/tmp/automatos_workspace"),
                is_byok=resolved.is_byok if resolved else False,
                resolved_provider=resolved.provider if resolved else provider_str,
                workspace_id=db_agent.workspace_id,
            )

            self.active_agents[agent_id] = agent_runtime
            db_agent.status = AgentLifecycle.ACTIVE.value
            self.db_session.commit()

            self.logger.info(f"Activated agent {agent_id} ({db_agent.name}) with {llm_config_dict.get('model')}")
            return agent_runtime

        except CreditsExhaustedError:
            # PRD-265 US-004 — the typed paused error must reach the caller so the
            # chat/mission surface renders the stable error_code. Never swallow it
            # into a generic "failed to activate" None.
            raise
        except Exception as e:
            self.logger.error(f"Failed to activate agent {agent_id}: {e}")
            return None

    def _warn_foreign_workspace(self, agent_id: int, workspace_id: Optional[Any]) -> None:
        """F149 (log-only until the logs show no caller hits it): an agent run
        for a workspace is that workspace's own or a platform system agent."""
        if workspace_id is None:
            return
        from core.security.workspace_scope import agent_in_workspace

        if not agent_in_workspace(self.db_session, agent_id, workspace_id):
            self.logger.warning(
                "[F149] agent %s activated for workspace %s it does not belong to",
                agent_id, workspace_id, stack_info=True,
            )

    def _runs_as_cli_session(self, db_agent: Any, agent_id: int) -> bool:
        """PRD-234 S1a: a ``runtime: cli`` agent (session mode) is never
        activated into the LLM runtime — its tickets are claimed by the
        paired CLI host. Loud, and before any key resolution happens."""
        from core.cli_runtime import is_cli_agent

        if not is_cli_agent(getattr(db_agent, "configuration", None)):
            return False
        self.logger.warning(
            "Agent %s runs as a cli session (session mode) — not activated "
            "in the LLM runtime; file a board ticket for it", agent_id,
        )
        return True

    @staticmethod
    def _effective_workspace(workspace_id: Optional[Any], db_agent: Any) -> Any:
        """PRD-230 US-001 — the effective workspace for key resolution, the credit
        gate, and usage tracking. The chat path passes the conversation's
        workspace (Auto carries none of its own); every other caller falls back
        to the agent's workspace, so their behavior is unchanged."""
        effective_ws_id = workspace_id or getattr(db_agent, "workspace_id", None)
        if isinstance(effective_ws_id, str):
            try:
                effective_ws_id = uuid.UUID(effective_ws_id)
            except (ValueError, AttributeError):
                effective_ws_id = getattr(db_agent, "workspace_id", None)
        return effective_ws_id

    def _activation_llm_config(
        self, db_agent: Any, agent_id: int, use_orchestrator_llm: bool, force_llm_tier: Optional[str],
        *, workspace_id: Any = None,
    ) -> Dict[str, Any]:
        """The agent's LLM config: its own model_config → the forced or
        orchestrator tier from settings, then the orchestrator-seat policy. Sized for
        ``workspace_id``'s calls (PRD-285 §5.4)."""
        llm_config_dict = self._tier_llm_config(
            db_agent, agent_id, use_orchestrator_llm, force_llm_tier, workspace_id=workspace_id)
        is_orchestrator_seat = (
            use_orchestrator_llm
            or force_llm_tier == "orchestrator_llm"
            or (
                getattr(db_agent, "name", "") == "Auto"
                and bool(getattr(db_agent, "is_system_agent", False))
            )
        )
        if is_orchestrator_seat:
            llm_config_dict = self._seat_policy_config(db_agent, agent_id, llm_config_dict)
        return llm_config_dict

    def _settings_tier_config(self, tier_config: Dict[str, Any], agent_llm_config: Dict[str, Any]) -> Dict[str, Any]:
        """An agent on the orchestrator tier from settings (its own temperature wins)."""
        return {
            "provider": tier_config.get("provider"),
            "model": tier_config.get("model"),
            "temperature": agent_llm_config.get("temperature", tier_config.get("temperature", 0.7)),
            "max_tokens": self._output_budget(
                agent_llm_config.get("max_tokens") or tier_config.get("max_tokens"),
                tier_config.get("output_ceiling"),
            ),
            "output_ceiling": tier_config.get("output_ceiling"),
        }

    def _tier_llm_config(
        self, db_agent: Any, agent_id: int, use_orchestrator_llm: bool, force_llm_tier: Optional[str],
        *, workspace_id: Any = None,
    ) -> Dict[str, Any]:
        """Resolve LLM config: agent's own model_config → orchestrator-tier defaults. A model's
        size is read for the server that receives ``workspace_id``'s calls (PRD-285 §5.4)."""
        workspace_id = workspace_id or getattr(db_agent, "workspace_id", None)
        agent_model_config = db_agent.model_config or {}
        agent_config = db_agent.configuration or {}
        agent_llm_config = agent_config.get("llm_config") or {}

        agent_has_model = agent_model_config.get("model_id") and agent_model_config.get("provider")

        if force_llm_tier == "system_llm":
            tier_config = self._get_system_llm_config_from_settings(workspace_id)
            llm_config_dict = {
                "provider": tier_config.get("provider"),
                "model": tier_config.get("model"),
                "temperature": agent_llm_config.get("temperature", tier_config.get("temperature", 0.7)),
                "max_tokens": tier_config.get("max_tokens", DEFAULT_MAX_OUTPUT_TOKENS),
                "output_ceiling": tier_config.get("output_ceiling"),
            }
            reason = "force_llm_tier=system_llm"
        elif force_llm_tier == "orchestrator_llm" or use_orchestrator_llm:
            reason = f"force_llm_tier={force_llm_tier}" if force_llm_tier else "use_orchestrator_llm=True"
            llm_config_dict = self._settings_tier_config(
                self._get_default_llm_config_from_settings(workspace_id), agent_llm_config)
        elif agent_has_model:
            ceiling = self._model_ceiling(
                agent_model_config.get("model_id"), agent_model_config.get("provider"), workspace_id)
            llm_config_dict = {
                "provider": agent_model_config["provider"],
                "model": agent_model_config["model_id"],
                "temperature": agent_model_config.get("temperature", 0.7),
                "max_tokens": self._output_budget(agent_model_config.get("max_tokens"), ceiling),
                "output_ceiling": ceiling,
            }
            reason = "agent model_config"
        else:
            llm_config_dict = self._settings_tier_config(
                self._get_default_llm_config_from_settings(workspace_id), agent_llm_config)
            reason = "no agent model_config"
        self.logger.info(
            f"Agent {agent_id} using LLM: {llm_config_dict.get('provider')}/{llm_config_dict.get('model')} ({reason})"
        )
        return llm_config_dict

    def _seat_policy_config(self, db_agent: Any, agent_id: int, llm_config_dict: Dict[str, Any]) -> Dict[str, Any]:
        """PRD-223 W0: the orchestrator seat is policy-gated. This is the
        last-mile check — every writer path (settings route, per-agent
        route, chat tool, seeds) converges here, so a quarantined model
        cannot reach Auto's chair no matter how it was written. On a
        block, degrade to a trusted brain (orchestrator default, then
        platform default) — never a dead chat."""
        from core.llm.model_policy import check_model_for_agent, check_orchestrator_model

        allowed, reason = check_model_for_agent(
            self.db_session,
            getattr(db_agent, "workspace_id", None),
            llm_config_dict.get("model"),
            orchestrator_seat=True,
            provider=llm_config_dict.get("provider"),
        )
        if allowed:
            return llm_config_dict
        blocked_model = llm_config_dict.get("model")
        fallback = self._get_default_llm_config_from_settings()
        fb_ok, _ = check_orchestrator_model(fallback.get("model"))
        if not fb_ok:
            from core.llm.defaults import DEFAULT_LLM_PROVIDER, DEFAULT_LLM_MODEL
            fallback = {"provider": DEFAULT_LLM_PROVIDER, "model": DEFAULT_LLM_MODEL}
        substituted = {**llm_config_dict, "provider": fallback.get("provider"), "model": fallback.get("model")}
        self.logger.critical(
            f"[model-policy] Agent {agent_id} orchestrator-seat model "
            f"'{blocked_model}' BLOCKED ({reason}) — substituting "
            f"'{substituted['provider']}/{substituted['model']}' (PRD-223)"
        )
        return substituted

    def _activation_provider(self, llm_config_dict: Dict[str, Any]) -> Tuple[str, str]:
        """The provider and model the agent runs as, normalised by the resolver."""
        from core.llm.defaults import DEFAULT_LLM_PROVIDER, DEFAULT_LLM_MODEL

        provider_str = llm_config_dict.get("provider") or DEFAULT_LLM_PROVIDER
        model_id_str = llm_config_dict.get("model", DEFAULT_LLM_MODEL)
        provider_str, model_id_str = self._resolve_provider_for_model(provider_str, model_id_str)
        if stored_provider_enum(provider_str) is None:
            # Safety net: any provider that survived the resolver without being
            # normalised (e.g. stale enum value) is forced through OpenRouter.
            # With AWS_USE_WORKLOAD_IDENTITY on, Bedrock under either stored name
            # is a provider of its own here (PRD-278 US-105).
            self.logger.warning(
                f"Provider '{provider_str}' is not a valid LLMProvider enum; forcing OpenRouter"
            )
            provider_str = "openrouter"
            if "/" not in model_id_str:
                original = (llm_config_dict.get("provider") or "").lower()
                if original and original != provider_str:
                    model_id_str = f"{original}/{model_id_str}"
        return provider_str, model_id_str

    async def _activation_key(
        self, llm_config_dict: Dict[str, Any], agent_name: str, effective_ws_id: Any,
    ) -> Tuple[str, str, Optional[ResolvedKey]]:
        """The key that pays for the agent's calls, and the provider/model it runs as.

        PRD-265 US-004: without credits for the platform's keys, only the
        workspace's own keys may run the agent (``_platform_unfunded``, the same
        check as ``_create_llm_manager``); finding none of them stops the run with
        ``CreditsExhaustedError``.
        """
        provider_str, model_id_str = self._activation_provider(llm_config_dict)
        unfunded = self._platform_unfunded(effective_ws_id)
        own_only = unfunded is not None
        resolved = await self._resolve_api_key(
            provider_str, agent_name, workspace_id=effective_ws_id, own_keys_only=own_only,
        )

        # Fallback: if direct provider has no credential, try OpenRouter. With no OpenRouter key either the
        # agent keeps its own model, which its no-key error names (#1678); an own-keys-only provider never
        # does, as its client would read the env key the resolver refused. Not under PRD-278 US-105,
        # and never for your own model server (PRD-285 §5.6): its call is not sent anywhere else.
        if not carries_calls(resolved) and provider_str != "openrouter" and not self._stays_put(provider_str):
            routed = await self._resolve_api_key(
                "openrouter", agent_name, workspace_id=effective_ws_id, own_keys_only=own_only,
            )
            stays = not carries_calls(routed) and platform_key_allowed(provider_str)
            self.logger.warning(f"No credential for provider '{provider_str}'; "
                                f"{'no OpenRouter key either' if stays else 'falling back to OpenRouter'} for '{model_id_str}'")
            if not stays:
                model_id_str = self._openrouter_model_id((llm_config_dict.get("provider") or "").lower(), model_id_str)
                provider_str, resolved = "openrouter", routed
        if own_only and not carries_calls(resolved):
            from services.credits.routing import paused_error

            raise paused_error(unfunded)
        if not carries_calls(resolved) and self._stays_put(provider_str):
            raise no_key_error(provider_str, model_id_str)  # PRD-278 US-105, PRD-285 §5.6: never another provider
        return provider_str, model_id_str, resolved

    async def _activation_llm_manager(
        self, llm_config_dict: Dict[str, Any], db_agent: Any, agent_id: int, effective_ws_id: Any,
    ) -> Tuple[LLMManager, Optional[ResolvedKey], str]:
        """The agent's LLM manager on the key that pays for its calls."""
        provider_str, model_id_str, resolved = await self._activation_key(
            llm_config_dict, db_agent.name, effective_ws_id,
        )
        llm_config = LLMConfig(
            provider=stored_provider_enum(provider_str),
            model=model_id_str,
            base_url=workload_identity_region(provider_str),  # Bedrock's region; None leaves the client's
            temperature=llm_config_dict.get("temperature", 0.7),
            max_tokens=llm_config_dict.get("max_tokens", DEFAULT_MAX_OUTPUT_TOKENS),
            output_ceiling=llm_config_dict.get("output_ceiling"),
            api_key=resolved.api_key if resolved else None,
            top_p=llm_config_dict.get("top_p"),
            frequency_penalty=llm_config_dict.get("frequency_penalty"),
            presence_penalty=llm_config_dict.get("presence_penalty"),
            stop=llm_config_dict.get("stop"),
            timeout=llm_config_dict.get("timeout"),
            workload_identity=is_workload_identity(resolved),
        )
        llm_manager = LLMManager(
            config=llm_config,
            workspace_id=effective_ws_id,
            agent_id=agent_id,
            is_byok=resolved.is_byok if resolved else False,
        )
        return llm_manager, resolved, provider_str

    @staticmethod
    def _activation_metadata(db_agent: Any) -> AgentMetadata:
        """The runtime's metadata: name, type, persona, skills."""
        agent_config = db_agent.configuration or {}
        persona_text = ""
        if getattr(db_agent, "use_custom_persona", False) and getattr(db_agent, "custom_persona_prompt", None):
            persona_text = db_agent.custom_persona_prompt
        elif getattr(db_agent, "persona", None) and getattr(db_agent.persona, "system_prompt", None):
            persona_text = db_agent.persona.system_prompt

        return AgentMetadata(
            name=db_agent.name,
            agent_type=db_agent.agent_type,
            description=db_agent.description,
            persona=persona_text or None,
            skills=agent_config.get("skills", []),
            custom_metadata=agent_config.get("custom_metadata", {}),
        )

    # ==================================================================
    # execute_with_prompt — CLEAN REWRITE
    # ==================================================================
    # ONE tool source: get_tools_for_agent() from tool_router.py
    # Tool loop with max_tool_iterations (default 10)
    # No hardcoded schemas, no legacy JSON actions, no mid-execution discovery

    def _runtime_mismatch(self, agent: Union[int, "AgentRuntime"]):
        """PRD-234 S1a: ``RuntimeMismatchError`` if ``agent`` is a ``runtime: cli``
        agent, else ``None``. One DB read of the agent's configuration — the single
        choke point every execution lane passes through (review §B3: eight lanes,
        the PRD branched in one)."""
        from core.cli_runtime import RUNTIME_CLI, RuntimeMismatchError, runtime_kind_of

        agent_id = agent if isinstance(agent, int) else getattr(agent, "agent_id", None)
        session = getattr(self, "db_session", None)
        if agent_id is None or session is None or not hasattr(session, "query"):
            return None
        try:
            row = session.query(Agent.configuration).filter(Agent.id == agent_id).first()
        except Exception:  # noqa: BLE001 — a broken session fails at activation anyway
            self.logger.warning(
                "[AgentFactory] runtime guard could not read agent %s configuration — "
                "proceeding on the existing path", agent_id, exc_info=True,
            )
            return None
        configuration = row[0] if row else None
        if runtime_kind_of(configuration) == RUNTIME_CLI:
            return RuntimeMismatchError(agent_id, RUNTIME_CLI)
        return None

    def _inactive_refusal(self, agent: Union[int, "AgentRuntime"]) -> Optional[Dict[str, Any]]:
        """F040: refuse to run an agent the owner has switched OFF.

        Deactivating an agent changed ``agents.status`` and stopped nothing —
        every execution lane went straight past it, so the one control an owner
        has over an agent they no longer trust did nothing at all. "We built
        governance — says who?" This is the same choke point the runtime guard
        uses, so all eight lanes are covered by one check.

        Returns an executor-shaped error, or ``None`` to proceed. Fail-OPEN on a
        read problem: an unreadable row must not strand every agent.
        """
        agent_id = agent if isinstance(agent, int) else getattr(agent, "agent_id", None)
        session = getattr(self, "db_session", None)
        if agent_id is None or session is None or not hasattr(session, "query"):
            return None
        try:
            row = session.query(Agent.status, Agent.name).filter(Agent.id == agent_id).first()
        except Exception:  # noqa: BLE001
            self.logger.warning(
                "[AgentFactory] active guard could not read agent %s — proceeding",
                agent_id, exc_info=True,
            )
            return None
        if not row:
            return None
        status = str(row[0] or "").strip().lower()
        if status in INACTIVE_AGENT_STATUSES:
            name = row[1] or f"Agent {agent_id}"
            self.logger.warning(
                "[AgentFactory] refusing to execute '%s' (%s): the agent is %s",
                name, agent_id, status,
            )
            return {
                "status": "error",
                "error": (
                    f"'{name}' is {status} and cannot run work. Reactivate the agent "
                    "in the roster, or assign this to an active agent."
                ),
                "refused": "agent_inactive",
            }
        return None

    @traced_agent_run  # PRD-256 O4: one invoke_agent span per run, linked to its request
    @reads_memory_as_its_agent  # Wave 4b: the run reads (and writes) memory as its agent
    async def execute_with_prompt(
        self,
        agent: Union[int, AgentRuntime],
        prompt: str,
        system_prompt: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        use_memory: bool = True,
        max_retries: int = 2,
        max_tool_iterations: int = 10,
        composio_action_names: Optional[set] = None,
        context_mode: Optional[str] = None,  # ContextMode enum value — overrides default TASK_EXECUTION
        attachment_ids: Optional[List[str]] = None,  # PRD-127: ephemeral attachments
        # F182: a person's message (a channel), which recalls as a chat turn does;
        # autonomous work never reads another conversation as its facts.
        conversation: bool = False,
        # Legacy params — accepted but ignored (callers may still pass them)
        enable_actions: bool = True,
        action_executor: Optional[Any] = None,
        required_tools: Optional[List[str]] = None,
        workspace_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Execute a task with orchestrator-provided prompt.

        Tools are determined by agent assignments via get_tools_for_agent() —
        the single source of truth. No required_tools parameter needed.
        """
        start_time = time.time()

        # PRD-234 S1a: a ``cli`` agent (session mode) never runs through the LLM
        # factory — its tickets are claimed by the CLI host. Every lane that calls
        # this method fails HONESTLY here, with the actionable reason, before any
        # context is built or any model client is touched.
        mismatch = self._runtime_mismatch(agent)
        if mismatch is not None:
            self.logger.warning("[AgentFactory] %s", mismatch)
            return mismatch.as_result()

        # F040: an agent the owner switched off does not run. Checked here with
        # the runtime guard, before any context is built or model client touched.
        inactive = self._inactive_refusal(agent)
        if inactive is not None:
            return inactive

        # --- Resolve agent runtime ---
        if isinstance(agent, int):
            agent_runtime = self.active_agents.get(agent)
            if not agent_runtime:
                self.logger.info(f"Agent {agent} not in runtime, activating...")
                agent_runtime = await self.activate_agent(agent, workspace_dir=workspace_dir or "/tmp/automatos_workspace")
                if not agent_runtime:
                    return {"status": "error", "error": f"Agent {agent} could not be activated"}
        else:
            agent_runtime = agent

        agent_name = agent_runtime.metadata.name
        agent_id = agent_runtime.agent_id

        self.logger.info("=" * 80)
        self.logger.info(f"EXECUTING AGENT: {agent_name} (ID: {agent_id}, Type: {agent_runtime.metadata.agent_type})")
        self.logger.info("=" * 80)

        agent_runtime.lifecycle_state = AgentLifecycle.BUSY

        async def run(runtime: AgentRuntime) -> Dict[str, Any]:
            return await self._execute_with_prompt_scoped(
                runtime, runtime.agent_id, runtime.metadata.name, prompt, system_prompt, context, use_memory,
                max_retries, max_tool_iterations, composio_action_names, context_mode,
                attachment_ids, start_time, conversation,
            )

        return await self._run_as_ask(agent, agent_runtime, workspace_dir, context, run)

    async def _run_as_ask(self, agent, agent_runtime: AgentRuntime, workspace_dir, context, run) -> Dict[str, Any]:
        """Run ``execute_with_prompt``'s work in its usage scope and as one ask.

        Every LLM call of this run — the agent's own manager and any helper — is
        booked to the lane that asked (board_task / mission / heartbeat…) and to
        the thing it ran for, task-locally (2026-09-09 analytics). PRD-265 US-003:
        the run is one ask unless it runs inside one already (a sub-agent of a
        chat turn); its calls are metered at their real cost.
        """
        from core.llm.usage_context import execution_ref_for_context, lane_for_context, usage_scope
        from services.credits.asks import LANE_AGENT_RUN, ask_scope, is_background_lane
        from services.credits.routing import is_credit_stop

        lane = lane_for_context(context)
        with usage_scope(
            request_type=lane,
            execution_id=execution_ref_for_context(context),
            agent_id=agent_runtime.agent_id,
            workspace_id=agent_runtime.workspace_id,
        ), ask_scope(lane or LANE_AGENT_RUN, workspace_id=agent_runtime.workspace_id,
                     background=is_background_lane(lane)):
            try:
                agent_runtime = await self._runtime_for_funding(agent, agent_runtime, workspace_dir)
            except Exception as exc:
                if not is_credit_stop(exc):
                    raise
                return {"status": "error", "error": str(exc), "error_code": exc.error_code}
            return await run(agent_runtime)

    async def _runtime_for_funding(self, agent, agent_runtime: AgentRuntime, workspace_dir) -> AgentRuntime:
        """PRD-265: a cached runtime keeps the key it was activated with. When that
        is the platform's key and the workspace can no longer pay for it, activate
        the agent again, so the run resolves the workspace's own key — or stops
        with ``CreditsExhaustedError`` when it has none."""
        if not isinstance(agent, int) or agent_runtime.is_byok:
            return agent_runtime
        if self._platform_unfunded(agent_runtime.workspace_id) is None:
            return agent_runtime
        fresh = await self.activate_agent(agent, workspace_dir=workspace_dir or "/tmp/automatos_workspace")
        return fresh or agent_runtime

    @reports_the_claims_it_took_out  # N15-CI: an agent's text carries no not-done line; its result says it
    @said_plainly  # F297: a run's raw tool output is never its answer
    async def _execute_with_prompt_scoped(
        self,
        agent_runtime: AgentRuntime,
        agent_id: int,
        agent_name: str,
        prompt: str,
        system_prompt: Optional[str],
        context: Optional[Dict[str, Any]],
        use_memory: bool,
        max_retries: int,
        max_tool_iterations: int,
        composio_action_names: Optional[set],
        context_mode: Optional[str],
        attachment_ids: Optional[List[str]],
        start_time: float,
        conversation: bool = False,
    ) -> Dict[str, Any]:
        """The body of ``execute_with_prompt`` (unchanged), run inside its usage scope."""
        try:
            # --- Build messages ---
            messages = []

            # System prompt: explicit OR ContextService
            context_result = None  # Populated when ContextService builds the prompt

            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            else:
                # --- ContextService path (the single prompt builder) ---
                from modules.agents.queries import get_agent_with_context
                from modules.context import ContextService, ContextMode

                mode = ContextMode(context_mode) if context_mode else ContextMode.TASK_EXECUTION
                db_agent = get_agent_with_context(self.db_session, agent_runtime.agent_id)
                if db_agent:
                    # Note: attachment_ids intentionally NOT passed here. AgentFactory
                    # builds its own messages list and only consumes context_result's
                    # system_prompt/tools, so any attachment parts ContextService injects
                    # into context_result.messages would be discarded. Resolution happens
                    # below after the user prompt is appended — single chokepoint for
                    # both system_prompt-bypass and ContextService paths.
                    context_result = await ContextService(self.db_session).build_context(
                        mode=mode,
                        agent=db_agent,
                        workspace_id=agent_runtime.workspace_id,
                        task_description=prompt,
                        # Narrow the dispatcher enum to task-relevant actions —
                        # without a query this lane shipped all 137 every run.
                        query=prompt,
                        conversation=conversation,
                        llm_manager=agent_runtime.llm_manager,  # PRD-285 §5.5: sized to its own model
                    )
                    # PRD-201 S4: carry the assembler's cache-stable prefix on the
                    # system message so the Anthropic client can place its
                    # cache_control breakpoint there. Non-Anthropic providers
                    # ignore the extra key.
                    messages.append({
                        "role": "system",
                        "content": context_result.system_prompt,
                        "cache_prefix": context_result.cacheable_prefix,
                    })
                else:
                    # Last resort — should not happen
                    messages.append({"role": "system", "content": f"You are agent {agent_runtime.agent_id}."})

            # Short-term memory
            if use_memory and agent_runtime.memory:
                for mem in agent_runtime.memory[-3:]:
                    if "user_prompt" in mem:
                        messages.append({"role": "user", "content": mem["user_prompt"]})
                    if "assistant_response" in mem:
                        messages.append({"role": "assistant", "content": mem["assistant_response"]})

            # Preserve original prompt for Composio hint generation
            original_user_prompt = prompt

            # --- Build tools ---
            if context_result is not None:
                # ContextService already loaded tools via ToolsSection
                tool_schemas = list(context_result.tools)
            else:
                # Explicit system_prompt path: load tools directly
                from modules.tools.tool_router import get_tools_for_agent_async

                # PRD-138 US-009: pass the user prompt so the dispatcher
                # enum narrows in lockstep with the prompt summary. Falls
                # back to the full enum if SEMANTIC_TOOL_ROUTING is off,
                # the prompt is empty, or ranking fails. Awaited on this
                # loop — never bridged through a helper thread.
                tool_schemas = await get_tools_for_agent_async(
                    agent_id=agent_runtime.agent_id,
                    db_session=self.db_session,
                    workspace_id=agent_runtime.workspace_id,
                    query=prompt,
                )

            # F155: a task run under the widget mark (a widget-born mission's) is
            # offered only what the widget key's scopes allow and none of the
            # owner's connected apps, as the widget chat is.
            from core.security.surface import widget_scopes, widget_turn

            on_widget = widget_turn()
            if on_widget:
                from core.security.widget_scopes import widget_tool_surface

                tool_schemas = widget_tool_surface(tool_schemas, widget_scopes())

            # Composio hint injection (enriches composio_execute with action enum + hints)
            workspace_id = agent_runtime.workspace_id
            composio_apps = [] if on_widget else [
                t for t in (agent_runtime.tools or []) if t.get("provider") == "Composio"
            ]
            if composio_apps:
                if composio_action_names:
                    # Recipe path: pre-resolved action names
                    self._inject_composio_recipe_hints(
                        tool_schemas, messages, composio_apps, composio_action_names,
                    )
                else:
                    # Default path: hint service
                    await self._inject_composio_hints(
                        tool_schemas, messages, agent_runtime, original_user_prompt, workspace_id,
                    )

            all_tool_names = [t["function"]["name"] for t in tool_schemas]
            self.logger.info(f"Providing {len(tool_schemas)} tools to agent: {all_tool_names}")

            # Add user prompt
            messages.append({"role": "user", "content": prompt})

            # PRD-127: Single chokepoint for attachment resolution in non-chat LLM calls.
            # Works for both branches above (system_prompt bypass + ContextService path)
            # because it runs on the final messages list. Any entry point that forwards
            # attachment_ids through to execute_with_prompt gets multimodal support for
            # free — no per-handler wiring, no duplicated vision checks.
            if attachment_ids:
                try:
                    from uuid import UUID as _UUID
                    from modules.attachments.resolver import (
                        AttachmentResolver,
                        VisionNotSupportedError,
                        inject_parts_into_last_user_message,
                    )
                    _llm_cfg = getattr(agent_runtime.llm_manager, "config", None)
                    _model_id = getattr(_llm_cfg, "model", None) if _llm_cfg else None
                    _resolver = AttachmentResolver(db_session=self.db_session)
                    _parts, _att_failures = await _resolver.resolve(
                        attachment_ids=[_UUID(a) for a in attachment_ids],
                        workspace_id=_UUID(str(agent_runtime.workspace_id)),
                        model_id=_model_id or "",
                    )
                    if _parts:
                        messages = inject_parts_into_last_user_message(messages, _parts)
                        self.logger.info(
                            f"[PRD-127] AgentFactory resolved {len(_parts)} attachment parts "
                            f"from {len(attachment_ids)} ids for agent {agent_id}"
                        )
                    if _att_failures:
                        # PRD-223 S0.3: marker part already rides in _parts.
                        self.logger.warning(
                            f"[PRD-223] AgentFactory: {len(_att_failures)} attachment(s) "
                            f"unavailable for agent {agent_id}"
                        )
                except VisionNotSupportedError as _vne:
                    self.logger.warning(
                        f"[PRD-127] AgentFactory vision not supported for agent {agent_id}: {_vne}"
                    )
                except Exception as _att_err:
                    self.logger.error(
                        f"[PRD-127] AgentFactory attachment resolution failed: {_att_err}",
                        exc_info=True,
                    )

            # --- Execute with retries ---
            last_error = None
            messages_snapshot = list(messages)  # snapshot before retry loop

            # PRD-201 S5: generalise ContextGuard beyond chat — missions and
            # heartbeats now get the same model-aware compaction the chat path
            # already had, run once before the tool loop. Guarded: a compaction
            # fault must never fail the run.
            try:
                from core.context_guard import ContextGuard as _ContextGuard
                _guard_model = getattr(
                    getattr(agent_runtime.llm_manager, "config", None), "model", None
                ) or ""
                _compacted, _was_compacted, _guarded_tools = await _ContextGuard().check_and_compact(
                    messages=messages_snapshot,
                    model_name=_guard_model,
                    llm_manager=agent_runtime.llm_manager,
                    workspace_id=str(agent_runtime.workspace_id),
                    agent_id=agent_runtime.agent_id,
                    db_session=self.db_session,
                    tools=tool_schemas,
                )
                if _was_compacted:
                    messages_snapshot = _compacted
                    self.logger.info(
                        "[PRD-201 S5] ContextGuard compacted headless context for agent %s",
                        agent_id,
                    )
                if _guarded_tools is None and tool_schemas:
                    tool_schemas = []
                    self.logger.warning(
                        "[PRD-201 S5] ContextGuard dropped tools (over budget) for agent %s",
                        agent_id,
                    )
            except Exception as _cg_err:
                self.logger.debug("[PRD-201 S5] ContextGuard skipped: %s", _cg_err)

            from core.llm.request_scope import headless_run

            for attempt in range(max(1, max_retries)):
                try:
                    messages = list(messages_snapshot)  # reset each attempt
                    # PRD-201 S5: mark the Anthropic call as a headless run so the
                    # client seam emits context-editing + the memory tool.
                    with headless_run():
                        response = await self._call_model(agent_runtime, messages, tool_schemas)
                    execution_time = time.time() - start_time

                    # --- Converged tool loop (PRD-142 W3-S4 / G6): same executor as chat ---
                    from modules.tools.execution.tool_loop import ToolLoopExecutor

                    async def _agent_llm_cb(msgs, tls):
                        # PRD-201 S5: keep the headless scope across the tool loop's
                        # re-invocations so every iteration emits context-editing.
                        with headless_run():
                            return await self._call_model(agent_runtime, msgs, tls)

                    # PRD-178 S1 (F020): thread the calling task's field context
                    # so PlatformActionExecutor binds field tools to THIS run's
                    # field_id — never a `.first()` guess over concurrent missions.
                    # PRD-229: also thread it when the context carries the calling
                    # task/run identity (run_id) even without a field, so
                    # ask_orchestrator can resolve its subject from server context.
                    _field_caller_context = (
                        {"field_context": context}
                        if context and (context.get("field_id") or context.get("run_id"))
                        else None
                    )
                    # PRD-193 S1/S4 (P2-12): a confirmation ask fired on a
                    # board-task run must link its grant back to the task
                    # (details.board_task_id), so the grant API's existing
                    # board re-queue resumes the run into the now-active
                    # grant. api/board_tasks passes source/task_id in context.
                    if (
                        context
                        and context.get("source") == "board_task"
                        and context.get("task_id") is not None
                    ):
                        _field_caller_context = {
                            **(_field_caller_context or {}),
                            "board_task_id": context.get("task_id"),
                        }

                    async def _agent_tool_cb(name, args, call_id, ws_id):
                        # PRD-201 S5: the Anthropic memory tool is client-executed —
                        # run it against the durable store with the /memories
                        # traversal guard, never through the platform tool registry.
                        # F155: so the executor's widget gate never sees it; under
                        # the widget mark it is refused (the store is the owner's).
                        if name == "memory" and widget_turn():
                            from core.security.widget_scopes import WIDGET_REFUSAL

                            return {"success": False, "llm_context": json.dumps({"error": WIDGET_REFUSAL})}
                        if name == "memory":
                            from modules.memory.memory_tool import (
                                DurableMemoryStoreBackend,
                                MemoryToolBackend,
                            )
                            _mem_result = await MemoryToolBackend(
                                DurableMemoryStoreBackend(), workspace_id=ws_id
                            ).handle(args or {})
                            return {
                                "success": True,
                                "llm_context": _mem_result,
                                "raw_result": _mem_result,
                            }
                        # SLACK empty-params guard.
                        if not args and "SLACK" in name:
                            return {
                                "success": False,
                                "llm_context": json.dumps(
                                    {"error": "Empty parameters for tool requiring input"}
                                ),
                            }
                        try:
                            # PRD-192 S3: turn-level budget estimate on the
                            # agent lane (same shared estimator as chat) so
                            # the policy gate prices this call.
                            from core.context_guard import estimate_turn_budget
                            _turn_budget = estimate_turn_budget(
                                agent_runtime.llm_manager, messages
                            )
                            _cb_caller_context = (
                                {**(_field_caller_context or {}), **_turn_budget}
                                or None
                            )
                            raw = await agent_runtime.tool_executor.execute_tool(
                                tool_name=name,
                                parameters=args,
                                agent_id=agent_runtime.agent_id,
                                workspace_id=ws_id,
                                caller_context=_cb_caller_context,
                            )
                            return {
                                "success": True,
                                "llm_context": json.dumps(raw),
                                "raw_result": raw,
                            }
                        except Exception as tool_err:
                            self.logger.error(f"    [TRACE] {name} failed: {tool_err}")
                            return {
                                "success": False,
                                "llm_context": json.dumps({"error": str(tool_err)}),
                            }

                    loop_executor = ToolLoopExecutor(
                        llm_callback=_agent_llm_cb,
                        tool_callback=_agent_tool_cb,
                        max_iterations=max_tool_iterations,
                        content_truncate_tokens=0,  # agent path historically did not truncate
                    )
                    loop_result = await loop_executor.run(
                        initial_response=response,
                        messages=messages,
                        tools=tool_schemas,
                        workspace_id=workspace_id,
                    )
                    # F199: which actions worked, so a result can be checked against them.
                    succeeded_actions = sorted(loop_executor.tracker.succeeded)
                    response = loop_result.response
                    tool_iteration = loop_result.iterations
                    execution_time = time.time() - start_time

                    # Recover the last round's tool messages for empty-response synthesis.
                    tool_results: List[Dict[str, Any]] = []
                    for msg in reversed(messages):
                        if msg.get("role") == "tool":
                            tool_results.append(msg)
                        elif tool_results:
                            break
                    tool_results.reverse()

                    if loop_result.max_iterations_reached:
                        self.logger.warning(f"Hit max tool iterations ({max_tool_iterations}) for agent {agent_id}")

                    # Synthesize empty response from tool results
                    if response and (not response.content or not response.content.strip()):
                        if tool_results:
                            from services.result_substance import (
                                NOTHING_DONE_HEADER, TOOL_RESULTS_HEADER, is_skip_message,
                            )

                            tool_summary = "\n\n".join([
                                f"**{tr['name']}**: {tr['content'][:500]}"
                                for tr in tool_results
                                if tr.get("role") == "tool"
                            ])
                            # F093: skipped calls are not results — say the run did nothing
                            header = (NOTHING_DONE_HEADER
                                      if all(is_skip_message(tr.get("content", "")) for tr in tool_results)
                                      else TOOL_RESULTS_HEADER)
                            response.content = f"{header}\n\n{tool_summary}"

                    # Handle truncation: continue generating if output was cut off
                    max_continuations = 2
                    continuation = 0
                    while (
                        response
                        and getattr(response, "finish_reason", None) == "length"
                        and response.content
                        and continuation < max_continuations
                    ):
                        continuation += 1
                        completion_tokens = (response.usage or {}).get("completion_tokens", 0)
                        self.logger.info(
                            "Output truncated for agent %s (continuation %d/%d, %d tokens so far). "
                            "Requesting continuation...",
                            agent_id, continuation, max_continuations, completion_tokens,
                        )
                        # Append partial output and ask to continue
                        messages.append({"role": "assistant", "content": response.content})
                        messages.append({
                            "role": "user",
                            "content": "Your response was truncated. Continue exactly where you left off — do not repeat any content.",
                        })
                        continuation_response = await self._call_model(agent_runtime, messages, tool_schemas)
                        if continuation_response and continuation_response.content:
                            response.content += continuation_response.content
                            if continuation_response.usage:
                                prev_usage = response.usage or {}
                                response.usage = {
                                    "total_tokens": prev_usage.get("total_tokens", 0) + continuation_response.usage.get("total_tokens", 0),
                                    "completion_tokens": prev_usage.get("completion_tokens", 0) + continuation_response.usage.get("completion_tokens", 0),
                                    "prompt_tokens": continuation_response.usage.get("prompt_tokens", 0),
                                }
                            response.finish_reason = getattr(continuation_response, "finish_reason", None)
                            execution_time = time.time() - start_time
                        else:
                            break

                    if continuation > 0:
                        self.logger.info(
                            "Completed %d continuation(s) for agent %s. Total output: %d chars",
                            continuation, agent_id, len(response.content) if response and response.content else 0,
                        )

                    # F196: an answer still cut after its continuations says so.
                    from core.llm.output_budget import cut_note_for

                    _cut = cut_note_for(response)
                    if _cut:
                        response.content = f"{response.content}{_cut}"

                    if response and response.content:
                        tokens_used = response.usage.get("total_tokens", 0) if response.usage else 0
                        agent_runtime.update_metrics(execution_time, tokens_used, True)

                        # Store in short-term memory
                        agent_runtime.memory.append({
                            "task": prompt[:200],
                            "response": response.content[:500],
                            "summary": f"Executed: {prompt[:100]}",
                            "timestamp": datetime.now().isoformat(),
                            "tokens": tokens_used,
                            "execution_time": execution_time,
                        })
                        if len(agent_runtime.memory) > 20:
                            agent_runtime.memory = agent_runtime.memory[-20:]

                        agent_runtime.lifecycle_state = AgentLifecycle.ACTIVE

                        # Record monitoring
                        monitoring = get_monitoring_service()
                        monitoring.record_agent_execution(
                            agent_id=agent_runtime.agent_id,
                            agent_name=agent_runtime.metadata.name,
                            task=prompt[:100],
                            execution_time_ms=execution_time * 1000,
                            tokens_used=tokens_used,
                            success=True,
                        )

                        return {
                            "status": "success",
                            "result": response.content,
                            "agent": {
                                "id": agent_runtime.agent_id,
                                "name": agent_runtime.metadata.name,
                                "type": agent_runtime.metadata.agent_type,
                            },
                            "execution": {
                                "time": execution_time,
                                "tokens_used": tokens_used,
                                "model": response.model,
                                "provider": response.provider,
                                "attempt": attempt + 1,
                                "tool_iterations": tool_iteration,
                                "actions": succeeded_actions,
                            },
                            "metrics": {
                                "total_executions": agent_runtime.execution_count,
                                "success_rate": agent_runtime.performance_metrics.get("success_rate", 1.0),
                                "avg_execution_time": agent_runtime.performance_metrics.get("avg_execution_time", execution_time),
                            },
                        }
                    else:
                        last_error = "Empty response from LLM"

                except Exception as e:
                    last_error = str(e)
                    self.logger.warning(f"Attempt {attempt + 1} failed: {last_error}")
                    if attempt < max_retries - 1:
                        await asyncio.sleep(2 ** attempt)

            # All retries failed
            agent_runtime.update_metrics(time.time() - start_time, 0, False)
            agent_runtime.lifecycle_state = AgentLifecycle.ACTIVE
            # F197: the owner reads it in plain words; the raw text is in the log above.
            from core.llm.credit import is_out_of_credit, plain_failure

            failure = plain_failure(last_error)
            return {
                "status": "error",
                "error": failure if is_out_of_credit(last_error)
                else f"Task execution failed after {max_retries} attempts: {failure}",
                "agent": {
                    "id": agent_runtime.agent_id,
                    "name": agent_runtime.metadata.name,
                    "type": agent_runtime.metadata.agent_type,
                },
            }

        except Exception as e:
            agent_runtime.lifecycle_state = AgentLifecycle.ACTIVE
            self.logger.error(f"Task execution error: {e}")
            from core.llm.credit import plain_failure

            return {"status": "error", "error": plain_failure(e)}

    # ==================================================================
    # Composio Hint Injection
    # ------------------------------------------------------------------
    # These methods are COMPLEMENTARY to ComposioSection (modules/context/
    # sections/composio.py), NOT redundant. ComposioSection renders static
    # app-level descriptions in the system prompt. These methods do dynamic
    # per-request work: _inject_composio_hints() uses ComposioHintService
    # to semantically match user prompts to relevant actions AND constrains
    # the composio_execute tool schema enum. _inject_composio_recipe_hints()
    # does the same for recipe paths with pre-resolved action names.
    # Future: absorb hint logic into a ComposioHintSection or expand
    # ComposioSection with action-level detail. See PRD-81 Task 5.7.
    # ==================================================================

    def _inject_composio_recipe_hints(
        self,
        tool_schemas: List[Dict],
        messages: List[Dict],
        composio_apps: List[Dict],
        composio_action_names: set,
    ):
        """Inject pre-resolved Composio actions (recipe path)."""
        sorted_actions = sorted(composio_action_names)

        # Find composio_execute schema and constrain its action enum
        for schema in tool_schemas:
            if schema.get("function", {}).get("name") == "composio_execute":
                schema["function"]["parameters"]["properties"]["action"] = {
                    "type": "string",
                    "description": "Action name — must be one of these actions.",
                    "enum": sorted_actions,
                }
                break

        app_names = [t.get("name") for t in composio_apps]
        hint_lines = [
            f"You have Composio apps connected: {', '.join(app_names)}.",
            f"Available actions (use exactly these names): {', '.join(sorted_actions)}.",
            "Call composio_execute with the action name and required params.",
        ]
        insert_at = 1 if messages and messages[0].get("role") == "system" else 0
        messages.insert(insert_at, {"role": "system", "content": "\n".join(hint_lines)})

        self.logger.info(
            f"Composio (semantic): constrained to {len(sorted_actions)} actions: {sorted_actions}"
        )

    async def _inject_composio_hints(
        self,
        tool_schemas: List[Dict],
        messages: List[Dict],
        agent_runtime: AgentRuntime,
        original_user_prompt: str,
        workspace_id: Optional[Any],
    ):
        """Inject Composio per-action tools (primary) or hint fallback.

        Primary: ComposioToolService returns per-action OpenAI function schemas
        (e.g. TAVILY_SEARCH with typed params). Strips composio_execute and
        replaces with per-action tools.

        Fallback: ComposioHintService injects action names as system prompt
        hints and constrains composio_execute's action enum.

        F105: both lookups run off the loop (core.composio.off_loop).
        """
        from core.composio.off_loop import ComposioLookupTimeout, composio_lookup

        agent_id = agent_runtime.agent_id
        try:
            from modules.tools.services.composio_tool_service import ComposioToolService

            composio_result = await composio_lookup(
                lambda db: ComposioToolService(db).get_tools_for_step(
                    agent_id=agent_id,
                    workspace_id=workspace_id,
                    task_prompt=original_user_prompt,
                ),
                step=f"agent run (agent {agent_id}): tool search",
            )

            if composio_result and composio_result.tools:
                # Strip composio_execute, add per-action schemas
                tool_schemas[:] = [
                    t for t in tool_schemas
                    if t.get("function", {}).get("name") != "composio_execute"
                ] + composio_result.tools

                # Add scope message so the LLM knows which apps are available
                from api.recipe_executor import _composio_scope_message
                insert_at = 1 if messages and messages[0].get("role") == "system" else 0
                messages.insert(insert_at, {
                    "role": "system",
                    "content": _composio_scope_message(composio_result.app_names),
                })

                self.logger.info(
                    f"Composio (per-action): strategy={composio_result.strategy} "
                    f"actions={len(composio_result.action_set)} "
                    f"search_ms={composio_result.search_ms}"
                )
                return

        except ComposioLookupTimeout:
            return  # warned where it gave up; the hints would wait on the same SDK
        except Exception as e:
            self.logger.warning(f"ComposioToolService failed, falling back to hints: {e}")

        # Fallback: hint-based injection
        try:
            from modules.tools.services.composio_hint_service import ComposioHintService

            hint_result = await composio_lookup(
                lambda db: ComposioHintService(db).build_hints(
                    agent_id=agent_id,
                    prompt=original_user_prompt,
                    workspace_id=workspace_id,
                ),
                step=f"agent run (agent {agent_id}): action hints",
            )

            if hint_result.hint_lines:
                insert_at = 1 if messages and messages[0].get("role") == "system" else 0
                messages.insert(insert_at, {"role": "system", "content": "\n".join(hint_result.hint_lines)})

            if hint_result.matched_actions:
                for schema in tool_schemas:
                    if schema.get("function", {}).get("name") == "composio_execute":
                        schema["function"]["parameters"]["properties"]["action"] = {
                            "type": "string",
                            "description": "Action name — must be one of the candidate actions listed above.",
                            "enum": hint_result.matched_actions,
                        }
                        break

            self.logger.info(
                f"Composio (hints fallback): strategy={hint_result.strategy_used}, "
                f"constrained_actions={len(hint_result.matched_actions)}, "
                f"apps={hint_result.allowed_apps}"
            )
        except ComposioLookupTimeout:
            pass  # warned where it gave up; the run goes on without Composio tools
        except Exception as e:
            self.logger.warning(f"Failed to inject Composio hints: {e}")

    # ==================================================================
    # Composio App Loading
    # ==================================================================

    async def _load_agent_tools(self, agent_id: int) -> List[Dict[str, Any]]:
        """Load Composio apps assigned to an agent from the database."""
        try:
            assignments = (
                self.db_session.query(AgentAppAssignment)
                .filter(
                    AgentAppAssignment.agent_id == agent_id,
                    AgentAppAssignment.is_active.is_(True),
                    AgentAppAssignment.app_type == "EXTERNAL",
                )
                .all()
            )
            if not assignments:
                return []

            app_names = [a.app_name.upper() for a in assignments if a.app_name]
            cache = {
                a.app_name: a
                for a in self.db_session.query(ComposioAppCache).filter(ComposioAppCache.app_name.in_(app_names)).all()
            }

            tools: List[Dict[str, Any]] = []
            for assignment in assignments:
                app_name = (assignment.app_name or "").upper()
                app = cache.get(app_name)
                if not app_name:
                    continue
                tools.append({
                    "name": app_name,
                    "description": (app.description if app else "") or "",
                    "provider": "Composio",
                    "category": ((app.categories or [None])[0] if app else None),
                    "icon": app.logo_url if app else None,
                    "assigned_at": assignment.assigned_at.isoformat() if assignment.assigned_at else None,
                })

            self.logger.info(f"Loaded {len(tools)} Composio app(s) for agent {agent_id}")
            return tools
        except Exception as e:
            self.logger.warning(f"Failed to load Composio apps for agent {agent_id}: {e}")
            return []

    # ==================================================================
    # Status & Utility
    # ==================================================================

    async def get_agent_status(self, agent_id: int) -> Dict[str, Any]:
        """Get detailed status of an agent."""
        agent_runtime = self.active_agents.get(agent_id)

        if not agent_runtime:
            db_agent = self.db_session.query(Agent).filter_by(id=agent_id).first()
            if db_agent:
                return {
                    "status": "inactive",
                    "agent": {
                        "id": db_agent.id,
                        "name": db_agent.name,
                        "type": db_agent.agent_type,
                        "database_status": db_agent.status,
                    },
                    "runtime": None,
                    "message": "Agent exists in database but not in runtime.",
                }
            return {"status": "not_found", "error": f"Agent {agent_id} does not exist"}

        provider_info = agent_runtime.llm_manager.get_provider_info()
        return {
            "status": "active",
            "agent": {
                "id": agent_runtime.agent_id,
                "name": agent_runtime.metadata.name,
                "type": agent_runtime.metadata.agent_type,
                "lifecycle_state": agent_runtime.lifecycle_state.value,
                "skills": agent_runtime.metadata.skills,
            },
            "runtime": {
                "created_at": agent_runtime.created_at.isoformat(),
                "last_execution": agent_runtime.last_execution.isoformat() if agent_runtime.last_execution else None,
                "execution_count": agent_runtime.execution_count,
                "total_tokens_used": agent_runtime.total_tokens_used,
                "memory_size": len(agent_runtime.memory),
            },
            "llm": provider_info,
            "metrics": agent_runtime.performance_metrics,
        }

    def get_agent_tool_capability(self, agent_runtime: AgentRuntime, capability: str) -> bool:
        """Check if an agent has a specific tool capability."""
        for tool in agent_runtime.tools:
            tool_capabilities = tool.get("capabilities", {})
            if isinstance(tool_capabilities, dict):
                if capability in tool_capabilities.get("methods", []):
                    return True
        return False

    def get_agent_tools_summary(self, agent_runtime: AgentRuntime) -> Dict[str, Any]:
        """Get summary of agent's tools for display/logging."""
        return {
            "total_tools": len(agent_runtime.tools),
            "tools": [
                {"name": t.get("name"), "category": t.get("category"), "provider": t.get("provider")}
                for t in agent_runtime.tools
            ],
            "categories": list(set(t.get("category") for t in agent_runtime.tools if t.get("category"))),
        }

    def cleanup(self):
        """Clean up resources."""
        if self.db_session:
            self.db_session.close()
