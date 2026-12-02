"""PRD-284 US-101 / US-103: pure, DB-free install-wide enterprise model lock.

When ``ENTERPRISE_LLM_PROVIDER`` is unset (the default), every check here is a
no-op so ``local``, ``saas``, and unlocked ``enterprise`` installs keep their
existing behaviour.

When ``ENTERPRISE_LLM_PROVIDER`` names a member of ``LOCKED_PROVIDERS`` (``bedrock``, or
``own_server``, PRD-285 §5.9, whose own rules live in ``core.llm.own_server_lock``) in an
``enterprise`` install:

- ``validate_install_model_settings`` runs at start-up (via
  ``core.edition_start_up.check_start_up``) and raises ``EditionNotReady`` on
  any incomplete, contradictory, static-key, region-mismatched, or
  dimension-mismatched configuration.
- ``check_install_chat_model`` and ``check_install_embedding_model`` act as the
  outermost, always fail-closed runtime and API gate.
- ``check_system_setting_write`` is the single chokepoint guarding every
  ``system_settings`` writer (HTTP routes and Auto's platform tool).

This module stays pure standard library at import time (no DB, no heavy LLM
clients, no ``os.environ`` reads) so ``config.py``, ``edition_start_up.py``,
and ``core/seeds/`` can import it safely without pulling the LLM stack.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, FrozenSet, Mapping, Optional, Tuple

# Canonical Bedrock geographic inference-profile prefixes (PRD-284 D-1).
# Single source of truth reused by bedrock_client.py, start-up validation, and
# bedrock_catalog.py.
BEDROCK_PROFILE_PREFIXES: Tuple[str, ...] = ("us.", "eu.", "apac.", "au.", "jp.", "global.")

# Regional geography rules for inference-profile prefixes: None means allowed in
# any AWS region when explicitly listed in ENTERPRISE_ALLOWED_MODELS.
_PROFILE_REGION_PREFIXES: Mapping[str, Optional[Tuple[str, ...]]] = MappingProxyType({
    "eu.": ("eu-",),
    "us.": ("us-",),
    "apac.": ("ap-",),
    "au.": ("ap-southeast-",),
    "jp.": ("ap-northeast-",),
    "global.": None,
})

BEDROCK = "bedrock"
OWN_SERVER = "own_server"
# Providers an enterprise install may be locked to: Bedrock on the pod's workload identity (PRD-284),
# and the install's own model server (PRD-285 §5.9). One provider for one lock.
LOCKED_PROVIDERS: FrozenSet[str] = frozenset({BEDROCK, OWN_SERVER})

# Canonical provider aliases (lightweight copy of core.llm.providers._ALIAS_INDEX
# so this module never pulls core.llm.clients.base at import time).
_PROVIDER_ALIASES: Mapping[str, str] = MappingProxyType({
    "aws_bedrock": "bedrock",
    "azure_openai": "azure",
    "x-ai": "grok",
    "xai": "grok",
})

# Supported Bedrock embedding models and their native dimension.
# Pinned by unit test to core.llm.clients.bedrock_embedding.BEDROCK_EMBEDDING_MODELS.
BEDROCK_EMBEDDING_MODEL_DIMENSIONS: Mapping[str, int] = MappingProxyType({
    "amazon.titan-embed-text-v2:0": 1024,
})

# Known Bedrock embedding model prefixes refused inside ENTERPRISE_ALLOWED_MODELS.
_BEDROCK_EMBEDDING_PREFIXES: Tuple[str, ...] = ("amazon.titan-embed-", "cohere.embed-")

INSTALL_MODEL_SETTING_NAMES: Tuple[str, ...] = (
    "ENTERPRISE_LLM_PROVIDER",
    "ENTERPRISE_ALLOWED_MODELS",
    "ENTERPRISE_DEFAULT_MODEL",
    "ENTERPRISE_SYSTEM_MODEL",
    "ENTERPRISE_EMBEDDING_MODEL",
)

STATIC_AWS_CREDENTIAL_ENV_NAMES: Tuple[str, ...] = (
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_BEARER_TOKEN_BEDROCK",
)

DIMENSION_ENV_NAMES: Tuple[str, ...] = (
    "VECTOR_STORE_DIMENSIONS",
    "S3_VECTORS_DIMENSION",
    "FIELD_EMBEDDING_DIM",
)

REEMBED_RUNBOOK_PATH = "docs/deployment-infrastructure/bedrock-embeddings.md"
# Built-in config.py default for VECTOR_STORE_DIMENSIONS / S3_VECTORS_DIMENSION / FIELD_EMBEDDING_DIM.
DEFAULT_CONFIG_DIMENSION = "2048"

_SWITCH_TRUE: FrozenSet[str] = frozenset({"1", "true", "yes", "on"})
_TIER_CATEGORIES: FrozenSet[str] = frozenset({"orchestrator_llm", "system_llm"})
_PROVIDER_KEYS: FrozenSet[str] = frozenset({"provider", "llm_provider"})
_MODEL_KEYS: FrozenSet[str] = frozenset({"model", "llm_model"})
_LOCKED_DELETE_KEYS: Mapping[str, FrozenSet[str]] = MappingProxyType({
    "orchestrator_llm": _PROVIDER_KEYS | _MODEL_KEYS,
    "system_llm": _PROVIDER_KEYS | _MODEL_KEYS,
    "decision_engine": frozenset({"provider", "model"}),
    "embeddings": frozenset({"provider", "model", "dimensions"}),
})
# The model settings of the callers that choose their own model, each checked against the lock.
_CALLER_MODEL_SETTINGS: FrozenSet[Tuple[str, str]] = frozenset({
    ("memory", "distill_model"),
    ("content_creation", "blog_cover_model"),
    ("recipe", "empty_completion_fallback_model"),
    ("coordination", "verifier_fallback_model"),
})
# PRD-285 US-202: the provider settings beside two of them; a provider other than the lock's is refused.
_CALLER_PROVIDER_SETTINGS: FrozenSet[Tuple[str, str]] = frozenset({
    ("memory", "distill_provider"),
    ("content_creation", "blog_cover_provider"),
})


class DisallowedModelError(ValueError):
    """Raised fail-closed when a provider or model violates the active install lock."""


@dataclass(frozen=True)
class InstallModelPolicy:
    """Immutable snapshot of an active install-wide enterprise model lock."""

    provider: str
    allowed_models: Tuple[str, ...]
    default_model: str
    system_model: str
    embedding_model: str

    def allows_provider(self, provider: Optional[str]) -> bool:
        """True when ``provider`` matches this lock's canonical provider slug."""
        return canonical_provider(provider) == self.provider

    def allows_chat_model(self, provider: Optional[str], model_id: Optional[str]) -> bool:
        """True when both ``provider`` (if supplied) and ``model_id`` satisfy the lock."""
        if provider is not None and not self.allows_provider(provider):
            return False
        candidate = (model_id or "").strip()
        return bool(candidate) and candidate in self.allowed_models

    def allows_embedding_model(self, provider: Optional[str], model_id: Optional[str]) -> bool:
        """True when ``provider`` and ``model_id`` match the locked embedding route."""
        if not self.allows_provider(provider):
            return False
        candidate = (model_id or "").strip()
        return bool(self.embedding_model) and candidate == self.embedding_model

    def expected_embedding_dimension(self) -> Optional[int]:
        """Native vector dimension for this lock's embedding model, if known: Bedrock's from its table;
        your own model server's is the size declared for it (``OWN_MODEL_EMBEDDING_DIMENSION``, PRD-285
        §5.10), never guessed from the name."""
        if self.provider == OWN_SERVER:
            from core.llm.own_server_lock import declared_embedding_dimension

            return declared_embedding_dimension()
        return BEDROCK_EMBEDDING_MODEL_DIMENSIONS.get(self.embedding_model)

    def to_public_dict(self) -> Dict[str, Any]:
        """Public, secret-free JSON shape for ``GET /api/models/policy``."""
        return {
            "locked": True,
            "provider": self.provider,
            "allowed_models": list(self.allowed_models),
            "default_model": self.default_model,
            "system_model": self.system_model,
            "embedding_model": self.embedding_model,
        }


def unlocked_policy_dict() -> Dict[str, Any]:
    """Public JSON shape returned by ``GET /api/models/policy`` when unlocked."""
    return {
        "locked": False,
        "provider": None,
        "allowed_models": [],
        "default_model": None,
        "system_model": None,
        "embedding_model": None,
    }


def canonical_provider(provider: Optional[str]) -> str:
    """Trimmed, lower-cased canonical provider slug (``aws_bedrock`` -> ``bedrock``)."""
    raw = str(provider or "").strip().lower()
    return _PROVIDER_ALIASES.get(raw, raw)


def parse_allowed_models(raw: Optional[str]) -> Tuple[str, ...]:
    """Parse comma-separated model IDs, trimming blanks and deduplicating in order."""
    seen: Dict[str, None] = {}
    for item in str(raw or "").split(","):
        cleaned = item.strip()
        if cleaned:
            seen.setdefault(cleaned, None)
    return tuple(seen.keys())


def is_bedrock_embedding_model(model_id: str) -> bool:
    """True if ``model_id`` is a known Bedrock embedding model ID."""
    cleaned = (model_id or "").strip()
    lower = cleaned.lower()
    return cleaned in BEDROCK_EMBEDDING_MODEL_DIMENSIONS or lower.startswith(_BEDROCK_EMBEDDING_PREFIXES)


def policy_from_values(
    provider: Optional[str],
    allowed_models_raw: Optional[str],
    default_model: Optional[str],
    system_model: Optional[str],
    embedding_model: Optional[str],
) -> Optional[InstallModelPolicy]:
    """Construct an ``InstallModelPolicy`` from raw setting values, or ``None`` if unlocked."""
    canon = canonical_provider(provider)
    if not canon:
        return None
    allowed = parse_allowed_models(allowed_models_raw)
    default_clean = (default_model or "").strip()
    if not default_clean and len(allowed) == 1:
        default_clean = allowed[0]
    system_clean = (system_model or "").strip() or default_clean
    embedding_clean = (embedding_model or "").strip()
    return InstallModelPolicy(
        provider=canon,
        allowed_models=allowed,
        default_model=default_clean,
        system_model=system_clean,
        embedding_model=embedding_clean,
    )


def current_install_policy() -> Optional[InstallModelPolicy]:
    """Active install-wide model lock read from ``config``, or ``None`` when unlocked."""
    from config import config

    return policy_from_values(
        getattr(config, "ENTERPRISE_LLM_PROVIDER", ""),
        getattr(config, "ENTERPRISE_ALLOWED_MODELS", ""),
        getattr(config, "ENTERPRISE_DEFAULT_MODEL", ""),
        getattr(config, "ENTERPRISE_SYSTEM_MODEL", ""),
        getattr(config, "ENTERPRISE_EMBEDDING_MODEL", ""),
    )


# ---------------------------------------------------------------------------
# Runtime & policy-layer checks (fail-closed)
# ---------------------------------------------------------------------------


def check_install_provider(
    provider: Optional[str],
    *,
    policy: Optional[InstallModelPolicy] = None,
) -> Tuple[bool, str]:
    """Return ``(allowed, reason)`` for a provider under the active install lock."""
    active = policy if policy is not None else current_install_policy()
    if active is None:
        return True, "allowed"
    if active.allows_provider(provider):
        return True, "allowed"
    return False, (
        f"provider '{provider or ''}' is not allowed by the install model policy "
        f"(locked to '{active.provider}')"
    )


def check_install_chat_model(
    provider: Optional[str],
    model_id: Optional[str],
    *,
    policy: Optional[InstallModelPolicy] = None,
) -> Tuple[bool, str]:
    """Outermost fail-closed chat/orchestrator/system/agent model check."""
    active = policy if policy is not None else current_install_policy()
    if active is None:
        return True, "allowed"
    if provider is not None and not active.allows_provider(provider):
        return False, (
            f"provider '{provider}' is not allowed by the install model policy "
            f"(locked to '{active.provider}')"
        )
    candidate = (model_id or "").strip()
    if not candidate:
        return False, "no model id supplied"
    if candidate not in active.allowed_models:
        return False, (
            f"model '{candidate}' is not allowed by the install model policy "
            f"(allowed: {', '.join(active.allowed_models)})"
        )
    return True, "allowed"


def enforce_install_chat_model(
    provider: Optional[str],
    model_id: Optional[str],
    *,
    policy: Optional[InstallModelPolicy] = None,
) -> None:
    """Raise ``DisallowedModelError`` if ``(provider, model_id)`` violates the lock."""
    allowed, reason = check_install_chat_model(provider, model_id, policy=policy)
    if not allowed:
        raise DisallowedModelError(reason)


def check_install_embedding_model(
    provider: Optional[str],
    model_id: Optional[str],
    *,
    policy: Optional[InstallModelPolicy] = None,
) -> Tuple[bool, str]:
    """Outermost fail-closed embedding model check."""
    active = policy if policy is not None else current_install_policy()
    if active is None:
        return True, "allowed"
    if not active.allows_provider(provider):
        return False, (
            f"embedding provider '{provider or ''}' is not allowed by the install model policy "
            f"(locked to '{active.provider}')"
        )
    candidate = (model_id or "").strip()
    if not candidate or candidate != active.embedding_model:
        return False, (
            f"embedding model '{candidate}' is not allowed by the install model policy "
            f"(locked to '{active.embedding_model}')"
        )
    return True, "allowed"


def enforce_install_embedding_model(
    provider: Optional[str],
    model_id: Optional[str],
    *,
    policy: Optional[InstallModelPolicy] = None,
) -> None:
    """Raise ``DisallowedModelError`` if ``(provider, model_id)`` violates the embedding lock."""
    allowed, reason = check_install_embedding_model(provider, model_id, policy=policy)
    if not allowed:
        raise DisallowedModelError(reason)


# ---------------------------------------------------------------------------
# A workspace's own-key override (PRD-284 US-302, PRD-285 §5.9)
# ---------------------------------------------------------------------------


BYOK_OVERRIDE_REFUSED = (
    "BYOK override for provider '{provider}' cannot be enabled while this install's "
    "model policy is locked to '{locked}'."
)


def byok_override_refusal(provider: str, enabled: bool, policy: Optional[Any]) -> Optional[str]:
    """Why switching a workspace's own-key override for ``provider`` to ``enabled`` is refused, or None.

    The one rule for both doors (``PUT /api/workspaces/current/byok-preferences`` and Auto's
    ``platform_update_workspace_settings``): under any install lock (``policy``, Bedrock or the install's
    own model server) switching one on is refused; switching one off is always allowed, so a workspace
    can clear an override saved before the lock. Unlocked (``policy`` None), nothing is refused, unless the
    install keeps keys to itself (``WORKSPACE_KEYS_ALLOWED`` off, PRD-287 D14): then switching one on is
    refused with ``WORKSPACE_KEYS_REFUSED``, locked or not."""
    from core.llm.providers import WORKSPACE_KEYS_REFUSED, workspace_keys_allowed

    if not enabled:
        return None
    if not workspace_keys_allowed():
        return WORKSPACE_KEYS_REFUSED
    if policy is None:
        return None
    locked = getattr(policy, "provider", None) or "configured"
    return BYOK_OVERRIDE_REFUSED.format(provider=provider, locked=locked)


def byok_overrides_refusal(overrides: Mapping[str, Any], policy: Optional[Any]) -> Optional[str]:
    """The first refusal ``byok_override_refusal`` gives among ``overrides`` (provider -> on or off), or None."""
    for provider, enabled in overrides.items():
        refused = byok_override_refusal(provider, bool(enabled), policy)
        if refused:
            return refused
    return None


# ---------------------------------------------------------------------------
# Single system_settings write chokepoint (PRD-284 US-103)
# ---------------------------------------------------------------------------


def _check_tier_setting_write(key: str, value: str, policy: InstallModelPolicy) -> Tuple[bool, str]:
    if key in _PROVIDER_KEYS:
        return check_install_provider(value, policy=policy)
    if key in _MODEL_KEYS:
        return check_install_chat_model(None, value, policy=policy)
    if key.startswith("credential_name_") and value:
        suffix = key[len("credential_name_"):]
        return check_install_provider(suffix, policy=policy)
    return True, "allowed"


def _check_decision_engine_write(key: str, value: str, policy: InstallModelPolicy) -> Tuple[bool, str]:
    if key == "provider":
        cleaned = canonical_provider(value)
        if cleaned in (policy.provider, "llm"):
            return True, "allowed"
        return False, (
            f"decision_engine.provider '{value}' is not allowed by the install model policy "
            f"(use '{policy.provider}' or 'llm')"
        )
    if key == "model" and value:
        return check_install_chat_model(None, value, policy=policy)
    return True, "allowed"


def _check_embeddings_write(key: str, value: str, policy: InstallModelPolicy) -> Tuple[bool, str]:
    if key == "provider":
        return check_install_provider(value, policy=policy)
    if key == "model":
        return check_install_embedding_model(policy.provider, value, policy=policy)
    if key == "dimensions":
        expected = policy.expected_embedding_dimension()
        if expected is not None and value != str(expected):
            return False, (
                f"embeddings.dimensions '{value}' must match locked model "
                f"'{policy.embedding_model}' ({expected})"
            )
    return True, "allowed"


def _check_verifier_mapping_write(value: str, policy: InstallModelPolicy) -> Tuple[bool, str]:
    for entry in value.split(","):
        cleaned = entry.strip()
        if not cleaned:
            continue
        target = cleaned.split("=", 1)[1].strip() if "=" in cleaned else cleaned
        allowed, reason = check_install_chat_model(None, target, policy=policy)
        if not allowed:
            return False, reason
    return True, "allowed"


def _check_caller_setting_write(setting: Tuple[str, str], value: str,
                                policy: InstallModelPolicy) -> Tuple[bool, str]:
    """A caller's own model or provider setting under the lock: empty is allowed (the caller's
    default rule), a provider must be the lock's, a model must be one the lock allows."""
    if not value:
        return True, "allowed"
    if setting in _CALLER_PROVIDER_SETTINGS:
        return check_install_provider(value, policy=policy)
    return check_install_chat_model(None, value, policy=policy)


def check_system_setting_write(
    category: str,
    key: str,
    value: Optional[str],
    *,
    operation: str = "write",
    policy: Optional[InstallModelPolicy] = None,
) -> Tuple[bool, str]:
    """Single chokepoint validating any mutation of ``system_settings`` under an active lock.

    Locked or not, ``embeddings.provider=own_server`` is refused while the environment has no address
    or no declared size for it (PRD-285 §5.10, ``own_server_embeddings.save_refusal``)."""
    from core.llm.own_server_embeddings import save_refusal

    refused = None if operation == "delete" else save_refusal(category, key, value)
    if refused:
        return False, refused
    active = policy if policy is not None else current_install_policy()
    if active is None:
        return True, "allowed"
    cat = (category or "").strip()
    setting_key = (key or "").strip()
    if operation == "delete":
        if setting_key in _LOCKED_DELETE_KEYS.get(cat, frozenset()):
            return False, f"cannot delete locked model setting '{cat}.{setting_key}' under active install policy"
        return True, "allowed"

    val = str("" if value is None else value).strip()
    if cat in _TIER_CATEGORIES:
        return _check_tier_setting_write(setting_key, val, active)
    if cat == "decision_engine":
        return _check_decision_engine_write(setting_key, val, active)
    if cat == "embeddings":
        return _check_embeddings_write(setting_key, val, active)
    if (cat, setting_key) in _CALLER_MODEL_SETTINGS | _CALLER_PROVIDER_SETTINGS:
        return _check_caller_setting_write((cat, setting_key), val, active)
    if cat == "coordination" and setting_key == "verifier_model_mapping" and val:
        return _check_verifier_mapping_write(val, active)
    return True, "allowed"


def enforce_system_setting_write(
    category: str,
    key: str,
    value: Optional[str],
    *,
    operation: str = "write",
    policy: Optional[InstallModelPolicy] = None,
) -> None:
    """Raise ``DisallowedModelError`` when a ``system_settings`` mutation violates the lock."""
    allowed, reason = check_system_setting_write(
        category, key, value, operation=operation, policy=policy,
    )
    if not allowed:
        raise DisallowedModelError(reason)


# ---------------------------------------------------------------------------
# Start-up validation (PRD-284 US-101)
# ---------------------------------------------------------------------------


def _fail(message: str) -> None:
    from core.edition_start_up import EditionNotReady

    raise EditionNotReady(message)


def _trimmed(env: Mapping[str, Any], name: str) -> str:
    val = env.get(name)
    return str("" if val is None else val).strip()


def _is_true(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str("" if value is None else value).strip().lower() in _SWITCH_TRUE


def _validate_profile_region(model_id: str, aws_region: str) -> None:
    region_lower = aws_region.lower()
    model_lower = model_id.lower()
    for prefix, allowed_regions in _PROFILE_REGION_PREFIXES.items():
        if model_lower.startswith(prefix):
            if allowed_regions is not None and not region_lower.startswith(allowed_regions):
                expected = ", ".join(f"{r}*" for r in allowed_regions)
                _fail(
                    f"ENTERPRISE_ALLOWED_MODELS entry '{model_id}' uses inference-profile prefix "
                    f"'{prefix}', which requires AWS_REGION matching {expected} (got '{aws_region}')."
                )
            return


def profile_prefix_for_region(aws_region: Optional[str]) -> Optional[str]:
    """The geographic inference-profile prefix whose regions include ``aws_region`` (PRD-287 US-203): the
    first in ``_PROFILE_REGION_PREFIXES`` that names it, so the broad ``apac.`` before ``au.`` and ``jp.``.
    None for a region no geography names; ``global.`` is never chosen for a region."""
    region = (aws_region or "").strip().lower()
    if not region:
        return None
    for prefix, regions in _PROFILE_REGION_PREFIXES.items():
        if regions is not None and region.startswith(regions):
            return prefix
    return None


def _validate_aws_credentials_and_region(env: Mapping[str, Any]) -> str:
    if not _is_true(env.get("AWS_USE_WORKLOAD_IDENTITY")):
        _fail(
            "ENTERPRISE_LLM_PROVIDER=bedrock requires AWS_USE_WORKLOAD_IDENTITY=true: "
            "locked enterprise installs authenticate to Bedrock exclusively via workload identity."
        )
    static_present = [name for name in STATIC_AWS_CREDENTIAL_ENV_NAMES if _trimmed(env, name)]
    if static_present:
        _fail(
            "ENTERPRISE_LLM_PROVIDER=bedrock refuses static AWS credentials "
            f"({', '.join(static_present)}): unset them and use AWS_USE_WORKLOAD_IDENTITY=true."
        )
    aws_region = _trimmed(env, "AWS_REGION")
    if not aws_region:
        _fail(
            "ENTERPRISE_LLM_PROVIDER=bedrock requires AWS_REGION to be explicitly set in the "
            "environment (config.py's default is not used under an active install lock)."
        )
    return aws_region


def _validate_chat_models(env: Mapping[str, Any], aws_region: str) -> Tuple[str, ...]:
    allowed = parse_allowed_models(env.get("ENTERPRISE_ALLOWED_MODELS"))
    if not allowed:
        _fail(
            "ENTERPRISE_LLM_PROVIDER=bedrock requires ENTERPRISE_ALLOWED_MODELS to name at "
            "least one Bedrock chat model or geographic inference profile."
        )
    for model_id in allowed:
        if is_bedrock_embedding_model(model_id):
            _fail(
                f"ENTERPRISE_ALLOWED_MODELS must list chat models only, not embedding model "
                f"'{model_id}': set ENTERPRISE_EMBEDDING_MODEL instead."
            )
        _validate_profile_region(model_id, aws_region)
    validate_default_and_system(env, allowed)
    return allowed


def validate_default_and_system(env: Mapping[str, Any], allowed: Tuple[str, ...]) -> None:
    """PRD-284's default-model and system-model rules, the same for every locked provider: the default is
    required when more than one model is allowed, and each of the two must be an allowed model."""
    default_model = _trimmed(env, "ENTERPRISE_DEFAULT_MODEL")
    if len(allowed) > 1 and not default_model:
        _fail(
            "ENTERPRISE_DEFAULT_MODEL is required when ENTERPRISE_ALLOWED_MODELS lists more "
            "than one model so list order never silently chooses the default."
        )
    if default_model and default_model not in allowed:
        _fail(f"ENTERPRISE_DEFAULT_MODEL ('{default_model}') must be listed in ENTERPRISE_ALLOWED_MODELS.")

    system_model = _trimmed(env, "ENTERPRISE_SYSTEM_MODEL")
    if system_model and system_model not in allowed:
        _fail(f"ENTERPRISE_SYSTEM_MODEL ('{system_model}') must be listed in ENTERPRISE_ALLOWED_MODELS.")


def _validate_embedding_settings(env: Mapping[str, Any]) -> None:
    embedding_model = _trimmed(env, "ENTERPRISE_EMBEDDING_MODEL")
    if not embedding_model:
        _fail(
            "ENTERPRISE_LLM_PROVIDER=bedrock requires ENTERPRISE_EMBEDDING_MODEL to be set "
            "so embeddings are never left unlocked on an outside provider."
        )
    expected_dim = BEDROCK_EMBEDDING_MODEL_DIMENSIONS.get(embedding_model)
    if expected_dim is None:
        supported = ", ".join(
            f"{mid} ({dim} dimensions)" for mid, dim in BEDROCK_EMBEDDING_MODEL_DIMENSIONS.items()
        )
        _fail(
            f"ENTERPRISE_EMBEDDING_MODEL '{embedding_model}' is not a supported Bedrock embedding "
            f"model. Supported: {supported}."
        )

    emb_provider = _trimmed(env, "EMBEDDING_PROVIDER")
    if emb_provider and canonical_provider(emb_provider) != "bedrock":
        _fail(
            f"EMBEDDING_PROVIDER ('{emb_provider}') disagrees with ENTERPRISE_LLM_PROVIDER=bedrock."
        )
    emb_model = _trimmed(env, "EMBEDDING_MODEL")
    if emb_model and emb_model != embedding_model:
        _fail(
            f"EMBEDDING_MODEL ('{emb_model}') disagrees with ENTERPRISE_EMBEDDING_MODEL "
            f"('{embedding_model}')."
        )
    for dim_name in DIMENSION_ENV_NAMES:
        raw_dim = _trimmed(env, dim_name) or DEFAULT_CONFIG_DIMENSION
        try:
            parsed = int(raw_dim)
        except ValueError:
            parsed = -1
        if parsed != expected_dim:
            _fail(
                f"{dim_name} ({raw_dim}) disagrees with ENTERPRISE_EMBEDDING_MODEL "
                f"'{embedding_model}' ({expected_dim} dimensions). Update the dimension setting "
                f"and re-embed existing indexes per {REEMBED_RUNBOOK_PATH}."
            )


def validate_install_model_settings(capabilities: Any, env: Mapping[str, Any]) -> None:
    """Validate PRD-284 install-wide model lock settings at start-up.

    Raises ``EditionNotReady`` on any invalid or incomplete configuration.
    Pass the edition's ``EditionCapabilities`` and a mapping of raw environment
    values (notably raw ``AWS_REGION`` and raw dimension env vars, without
    ``config.py`` defaults).
    """
    from core import editions

    present = [name for name in INSTALL_MODEL_SETTING_NAMES if _trimmed(env, name)]
    if not present:
        return
    if capabilities.sign_in != editions.SIGN_IN_OIDC:
        _fail(
            f"Install model lock settings ({', '.join(present)}) are supported only in "
            "enterprise edition."
        )

    raw_provider = _trimmed(env, "ENTERPRISE_LLM_PROVIDER")
    if not raw_provider:
        others = [name for name in present if name != "ENTERPRISE_LLM_PROVIDER"]
        _fail(
            f"{', '.join(others)} cannot be set without ENTERPRISE_LLM_PROVIDER "
            "(all-or-none install lock)."
        )

    provider = canonical_provider(raw_provider)
    if provider not in LOCKED_PROVIDERS:
        _fail(
            f"ENTERPRISE_LLM_PROVIDER must be one of {', '.join(sorted(LOCKED_PROVIDERS))} "
            "(got an unsupported provider)."
        )

    if provider == OWN_SERVER:
        from core.llm.own_server_lock import validate_own_server_lock

        validate_own_server_lock(env)
        return
    _validate_bedrock_lock(env)


def _validate_bedrock_lock(env: Mapping[str, Any]) -> None:
    """PRD-284's rules for a Bedrock lock: the AWS checks, the chat models and the embedding settings."""
    aws_region = _validate_aws_credentials_and_region(env)
    _validate_chat_models(env, aws_region)
    _validate_embedding_settings(env)


__all__ = [
    "BEDROCK",
    "BEDROCK_EMBEDDING_MODEL_DIMENSIONS",
    "BEDROCK_PROFILE_PREFIXES",
    "BYOK_OVERRIDE_REFUSED",
    "DIMENSION_ENV_NAMES",
    "DisallowedModelError",
    "INSTALL_MODEL_SETTING_NAMES",
    "InstallModelPolicy",
    "LOCKED_PROVIDERS",
    "OWN_SERVER",
    "REEMBED_RUNBOOK_PATH",
    "STATIC_AWS_CREDENTIAL_ENV_NAMES",
    "byok_override_refusal",
    "byok_overrides_refusal",
    "canonical_provider",
    "check_install_chat_model",
    "check_install_embedding_model",
    "check_install_provider",
    "check_system_setting_write",
    "current_install_policy",
    "enforce_install_chat_model",
    "enforce_install_embedding_model",
    "enforce_system_setting_write",
    "is_bedrock_embedding_model",
    "parse_allowed_models",
    "policy_from_values",
    "profile_prefix_for_region",
    "unlocked_policy_dict",
    "validate_default_and_system",
    "validate_install_model_settings",
]
