"""PRD-284 US-104: AWS Bedrock model metadata, pricing, and locked catalog seeding.

Provides metadata (``context_window``, ``max_output_tokens``, ``supports_functions``,
``supports_vision``) and per-1K-token pricing for Bedrock Nova, Ergo, Titan, and
Claude 4.x/5.x models — both direct foundation model IDs and geographic
inference profile IDs (``eu.``, ``us.``, ``apac.``, ``au.``, ``jp.``, ``global.``) —
plus safe documented defaults for future unlisted Bedrock model IDs.

When the enterprise install lock is active, :func:`sync_locked_bedrock_catalog`
upserts every allowed model into ``llm_models`` (``serving_provider="bedrock"``,
``status="active"``), installs them into ``workspace_models`` for the default
workspace when present, and deactivates all non-allowed rows so Settings pickers,
agent saves, and ``turn_cost_ceiling_usd`` work out of the box.

On an install with no lock, the same list is one of the catalogue refresh's lists (PRD-287 US-203,
``core.services.bedrock_list_sync``): :func:`builtin_chat_model_ids` names its chat models for the
install's region and :func:`builtin_route_values` their rows. That refresh only adds rows.

Stays free of heavy LLM-stack imports at module load time so seeders and
``fingerprint.py`` stay fast.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from core.llm.model_policy_install import (
    BEDROCK_PROFILE_PREFIXES,
    InstallModelPolicy,
    profile_prefix_for_region,
)

logger = logging.getLogger(__name__)

SERVING_PROVIDER = "bedrock"
VENDOR_PROVIDER_LABEL = "aws_bedrock"
ACTIVE_STATUS = "active"
INACTIVE_STATUS = "inactive"
# The built-in list's category for an embeddings model: no chat model, so never in the chat list.
EMBEDDINGS_CATEGORY = "embeddings"

# Safe documented defaults for future unlisted Bedrock chat model IDs.
DEFAULT_BEDROCK_CONTEXT_WINDOW = 128_000
DEFAULT_BEDROCK_MAX_OUTPUT_TOKENS = 8_192
DEFAULT_BEDROCK_INPUT_COST_PER_1K = 0.003
DEFAULT_BEDROCK_OUTPUT_COST_PER_1K = 0.015

_REGION_LABELS: Dict[str, str] = {
    "us": "US",
    "eu": "EU",
    "apac": "APAC",
    "au": "AU",
    "jp": "JP",
    "global": "Global",
}


@dataclass(frozen=True)
class BedrockModelMetadata:
    """Catalog metadata and per-1K-token pricing for one AWS Bedrock model."""

    display_name: str
    model_family: str
    context_window: int
    max_output_tokens: int
    input_cost_per_1k_tokens: float
    output_cost_per_1k_tokens: float
    supports_functions: bool = True
    supports_vision: bool = False
    supports_streaming: bool = True
    supports_reasoning: bool = False
    category: str = "general"
    recommended_for: Tuple[str, ...] = ("general_purpose",)
    description: str = ""


# Exact and prefix-matched Bedrock model registry (USD per 1K tokens).
# Prefix matching runs longest-key-first so dated IDs (e.g.
# anthropic.claude-haiku-4-5-20251001-v1:0) resolve accurately.
_CATALOG_ENTRIES: Dict[str, BedrockModelMetadata] = {
    # Amazon Nova family
    "amazon.nova-micro-v1:0": BedrockModelMetadata(
        display_name="Amazon Nova Micro (Bedrock)",
        model_family="nova",
        context_window=128_000,
        max_output_tokens=5_120,
        input_cost_per_1k_tokens=0.000035,
        output_cost_per_1k_tokens=0.00014,
        supports_functions=True,
        supports_vision=False,
        category="fast",
        recommended_for=("high_volume", "simple_tasks", "cost_sensitive"),
        description="Text-only Amazon Nova Micro model on AWS Bedrock for low-latency, high-volume tasks.",
    ),
    "amazon.nova-lite-v1:0": BedrockModelMetadata(
        display_name="Amazon Nova Lite (Bedrock)",
        model_family="nova",
        context_window=300_000,
        max_output_tokens=5_120,
        input_cost_per_1k_tokens=0.00006,
        output_cost_per_1k_tokens=0.00024,
        supports_functions=True,
        supports_vision=True,
        category="fast",
        recommended_for=("general_purpose", "fast_processing", "cost_efficient"),
        description="Fast multimodal Amazon Nova Lite model on AWS Bedrock with 300K context window.",
    ),
    "amazon.nova-2-lite-v1:0": BedrockModelMetadata(
        display_name="Amazon Nova 2 Lite (Bedrock)",
        model_family="nova-2",
        context_window=1_000_000,
        max_output_tokens=65_535,
        input_cost_per_1k_tokens=0.00030,
        output_cost_per_1k_tokens=0.00250,
        supports_functions=True,
        supports_vision=True,
        category="fast",
        recommended_for=("general_purpose", "fast_processing", "cost_efficient"),
        description="Second-generation Amazon Nova 2 Lite model on AWS Bedrock with 1M context, tool use, and vision.",
    ),
    "amazon.nova-pro-v1:0": BedrockModelMetadata(
        display_name="Amazon Nova Pro (Bedrock)",
        model_family="nova",
        context_window=300_000,
        max_output_tokens=5_120,
        input_cost_per_1k_tokens=0.0008,
        output_cost_per_1k_tokens=0.0032,
        supports_functions=True,
        supports_vision=True,
        category="general",
        recommended_for=("complex_reasoning", "agent_coordination", "balanced_tasks"),
        description="Capable multimodal Amazon Nova Pro model on AWS Bedrock for reasoning and tool calling.",
    ),
    "amazon.nova-premier-v1:0": BedrockModelMetadata(
        display_name="Amazon Nova Premier (Bedrock)",
        model_family="nova",
        context_window=1_000_000,
        max_output_tokens=16_384,
        input_cost_per_1k_tokens=0.0025,
        output_cost_per_1k_tokens=0.0125,
        supports_functions=True,
        supports_vision=True,
        category="premium",
        recommended_for=("complex_reasoning", "long_context", "research"),
        description="Flagship Amazon Nova Premier model on AWS Bedrock with 1M context window.",
    ),
    # Amazon Ergo family
    "amazon.ergo-1.0": BedrockModelMetadata(
        display_name="Amazon Ergo 1.0 (Bedrock)",
        model_family="ergo",
        context_window=1_000_000,
        max_output_tokens=131_072,
        input_cost_per_1k_tokens=0.001,
        output_cost_per_1k_tokens=0.003,
        supports_functions=True,
        supports_vision=False,
        supports_reasoning=True,
        category="premium",
        recommended_for=("coding", "complex_reasoning", "agent_coordination"),
        description=(
            "Amazon Ergo 1.0 frontier reasoning model on AWS Bedrock with 1M context, "
            "131K output, and tool use."
        ),
    ),
    # Amazon Titan family
    "amazon.titan-text-express-v1": BedrockModelMetadata(
        display_name="Amazon Titan Text Express (Bedrock)",
        model_family="titan",
        context_window=8_192,
        max_output_tokens=8_192,
        input_cost_per_1k_tokens=0.0002,
        output_cost_per_1k_tokens=0.0006,
        supports_functions=False,
        supports_vision=False,
        category="fast",
        recommended_for=("simple_tasks", "general_purpose"),
        description="Amazon Titan Text Express model on AWS Bedrock.",
    ),
    "amazon.titan-text-lite-v1": BedrockModelMetadata(
        display_name="Amazon Titan Text Lite (Bedrock)",
        model_family="titan",
        context_window=4_096,
        max_output_tokens=4_096,
        input_cost_per_1k_tokens=0.00015,
        output_cost_per_1k_tokens=0.0002,
        supports_functions=False,
        supports_vision=False,
        category="fast",
        recommended_for=("simple_tasks", "cost_sensitive"),
        description="Lightweight Amazon Titan Text Lite model on AWS Bedrock.",
    ),
    "amazon.titan-text-premier-v1:0": BedrockModelMetadata(
        display_name="Amazon Titan Text Premier (Bedrock)",
        model_family="titan",
        context_window=32_000,
        max_output_tokens=3_072,
        input_cost_per_1k_tokens=0.0005,
        output_cost_per_1k_tokens=0.0015,
        supports_functions=False,
        supports_vision=False,
        category="general",
        recommended_for=("general_purpose", "summarisation"),
        description="Amazon Titan Text Premier model on AWS Bedrock.",
    ),
    "amazon.titan-embed-text-v2:0": BedrockModelMetadata(
        display_name="Amazon Titan Text Embeddings V2 (Bedrock)",
        model_family="titan-embed",
        context_window=8_192,
        max_output_tokens=0,
        input_cost_per_1k_tokens=0.00002,
        output_cost_per_1k_tokens=0.0,
        supports_functions=False,
        supports_vision=False,
        supports_streaming=False,
        category="embeddings",
        recommended_for=("embeddings",),
        description="Amazon Titan Text Embeddings V2 on AWS Bedrock (1024 dimensions).",
    ),
    # Anthropic Claude 4.x on Bedrock (direct & geographic inference profiles)
    "anthropic.claude-haiku-4-5": BedrockModelMetadata(
        display_name="Claude Haiku 4.5 (Bedrock)",
        model_family="claude-4.5",
        context_window=200_000,
        max_output_tokens=64_000,
        input_cost_per_1k_tokens=0.001,
        output_cost_per_1k_tokens=0.005,
        supports_functions=True,
        supports_vision=True,
        category="fast",
        recommended_for=("fast_processing", "agent_coordination", "general_purpose"),
        description="Anthropic Claude Haiku 4.5 on AWS Bedrock with tool use and vision.",
    ),
    "anthropic.claude-sonnet-4-5": BedrockModelMetadata(
        display_name="Claude Sonnet 4.5 (Bedrock)",
        model_family="claude-4.5",
        context_window=200_000,
        max_output_tokens=64_000,
        input_cost_per_1k_tokens=0.003,
        output_cost_per_1k_tokens=0.015,
        supports_functions=True,
        supports_vision=True,
        category="general",
        recommended_for=("coding", "complex_reasoning", "agent_coordination"),
        description="Anthropic Claude Sonnet 4.5 on AWS Bedrock for reasoning, coding, and tool use.",
    ),
    "anthropic.claude-sonnet-4-6": BedrockModelMetadata(
        display_name="Claude Sonnet 4.6 (Bedrock)",
        model_family="claude-4.6",
        context_window=200_000,
        max_output_tokens=64_000,
        input_cost_per_1k_tokens=0.003,
        output_cost_per_1k_tokens=0.015,
        supports_functions=True,
        supports_vision=True,
        category="general",
        recommended_for=("coding", "complex_reasoning", "agent_coordination"),
        description="Anthropic Claude Sonnet 4.6 on AWS Bedrock for reasoning, coding, and tool use.",
    ),
    "anthropic.claude-sonnet-4": BedrockModelMetadata(
        display_name="Claude Sonnet 4 (Bedrock)",
        model_family="claude-4",
        context_window=200_000,
        max_output_tokens=64_000,
        input_cost_per_1k_tokens=0.003,
        output_cost_per_1k_tokens=0.015,
        supports_functions=True,
        supports_vision=True,
        category="general",
        recommended_for=("coding", "complex_reasoning", "agent_coordination"),
        description="Anthropic Claude Sonnet 4 on AWS Bedrock.",
    ),
    "anthropic.claude-opus-4-6": BedrockModelMetadata(
        display_name="Claude Opus 4.6 (Bedrock)",
        model_family="claude-4.6",
        context_window=200_000,
        max_output_tokens=64_000,
        input_cost_per_1k_tokens=0.005,
        output_cost_per_1k_tokens=0.025,
        supports_functions=True,
        supports_vision=True,
        category="premium",
        recommended_for=("complex_reasoning", "architecture", "research"),
        description="Anthropic Claude Opus 4.6 on AWS Bedrock for demanding reasoning and synthesis.",
    ),
    "anthropic.claude-opus-4-5": BedrockModelMetadata(
        display_name="Claude Opus 4.5 (Bedrock)",
        model_family="claude-4.5",
        context_window=200_000,
        max_output_tokens=64_000,
        input_cost_per_1k_tokens=0.005,
        output_cost_per_1k_tokens=0.025,
        supports_functions=True,
        supports_vision=True,
        category="premium",
        recommended_for=("complex_reasoning", "architecture", "research"),
        description="Anthropic Claude Opus 4.5 on AWS Bedrock.",
    ),
    "anthropic.claude-opus-4-1": BedrockModelMetadata(
        display_name="Claude Opus 4.1 (Bedrock)",
        model_family="claude-4",
        context_window=200_000,
        max_output_tokens=32_000,
        input_cost_per_1k_tokens=0.015,
        output_cost_per_1k_tokens=0.075,
        supports_functions=True,
        supports_vision=True,
        category="premium",
        recommended_for=("complex_reasoning", "architecture", "research"),
        description="Anthropic Claude Opus 4.1 on AWS Bedrock.",
    ),
    "anthropic.claude-opus-4": BedrockModelMetadata(
        display_name="Claude Opus 4 (Bedrock)",
        model_family="claude-4",
        context_window=200_000,
        max_output_tokens=32_000,
        input_cost_per_1k_tokens=0.015,
        output_cost_per_1k_tokens=0.075,
        supports_functions=True,
        supports_vision=True,
        category="premium",
        recommended_for=("complex_reasoning", "architecture", "research"),
        description="Anthropic Claude Opus 4 on AWS Bedrock.",
    ),
    # Anthropic Claude 5.x on Bedrock
    "anthropic.claude-haiku-5-5": BedrockModelMetadata(
        display_name="Claude Haiku 5.5 (Bedrock)",
        model_family="claude-5.5",
        context_window=200_000,
        max_output_tokens=64_000,
        input_cost_per_1k_tokens=0.0001,
        output_cost_per_1k_tokens=0.0005,
        supports_functions=True,
        supports_vision=True,
        category="fast",
        recommended_for=("fast_processing", "agent_coordination", "general_purpose"),
        description="Anthropic Claude Haiku 5.5 on AWS Bedrock.",
    ),
    "anthropic.claude-sonnet-5-5": BedrockModelMetadata(
        display_name="Claude Sonnet 5.5 (Bedrock)",
        model_family="claude-5.5",
        context_window=200_000,
        max_output_tokens=64_000,
        input_cost_per_1k_tokens=0.002,
        output_cost_per_1k_tokens=0.010,
        supports_functions=True,
        supports_vision=True,
        category="general",
        recommended_for=("coding", "complex_reasoning", "agent_coordination"),
        description="Anthropic Claude Sonnet 5.5 on AWS Bedrock.",
    ),
    "anthropic.claude-sonnet-5": BedrockModelMetadata(
        display_name="Claude Sonnet 5 (Bedrock)",
        model_family="claude-5",
        context_window=200_000,
        max_output_tokens=64_000,
        input_cost_per_1k_tokens=0.002,
        output_cost_per_1k_tokens=0.010,
        supports_functions=True,
        supports_vision=True,
        category="general",
        recommended_for=("coding", "complex_reasoning", "agent_coordination"),
        description="Anthropic Claude Sonnet 5 on AWS Bedrock.",
    ),
    "anthropic.claude-opus-5-5": BedrockModelMetadata(
        display_name="Claude Opus 5.5 (Bedrock)",
        model_family="claude-5.5",
        context_window=200_000,
        max_output_tokens=64_000,
        input_cost_per_1k_tokens=0.004,
        output_cost_per_1k_tokens=0.020,
        supports_functions=True,
        supports_vision=True,
        category="premium",
        recommended_for=("complex_reasoning", "architecture", "research"),
        description="Anthropic Claude Opus 5.5 on AWS Bedrock.",
    ),
    "anthropic.claude-opus-5": BedrockModelMetadata(
        display_name="Claude Opus 5 (Bedrock)",
        model_family="claude-5",
        context_window=200_000,
        max_output_tokens=64_000,
        input_cost_per_1k_tokens=0.005,
        output_cost_per_1k_tokens=0.025,
        supports_functions=True,
        supports_vision=True,
        category="premium",
        recommended_for=("complex_reasoning", "architecture", "research"),
        description="Anthropic Claude Opus 5 on AWS Bedrock.",
    ),
}

# Longest key first so e.g. anthropic.claude-opus-4-5 beats anthropic.claude-opus-4.
BEDROCK_CATALOG: Dict[str, BedrockModelMetadata] = dict(
    sorted(_CATALOG_ENTRIES.items(), key=lambda kv: -len(kv[0]))
)


def strip_profile_prefix(model_id: str) -> Tuple[Optional[str], str]:
    """Split a Bedrock geographic inference profile prefix from ``model_id``.

    Returns ``(geo_code, base_model_id)`` where ``geo_code`` is None for direct
    foundation models.
    """
    cleaned = (model_id or "").strip()
    lower = cleaned.lower()
    for prefix in BEDROCK_PROFILE_PREFIXES:
        if lower.startswith(prefix):
            return prefix.rstrip("."), cleaned[len(prefix):]
    return None, cleaned


def _fallback_metadata(base_id: str) -> BedrockModelMetadata:
    vendor = base_id.split(".", 1)[0] if "." in base_id else "bedrock"
    pretty = base_id.split(".", 1)[-1].replace("-", " ").title()
    return BedrockModelMetadata(
        display_name=f"{pretty} (Bedrock)",
        model_family=vendor.lower(),
        context_window=DEFAULT_BEDROCK_CONTEXT_WINDOW,
        max_output_tokens=DEFAULT_BEDROCK_MAX_OUTPUT_TOKENS,
        input_cost_per_1k_tokens=DEFAULT_BEDROCK_INPUT_COST_PER_1K,
        output_cost_per_1k_tokens=DEFAULT_BEDROCK_OUTPUT_COST_PER_1K,
        supports_functions=True,
        supports_vision=False,
        supports_streaming=True,
        category="general",
        recommended_for=("general_purpose",),
        description=f"AWS Bedrock model {base_id} (default metadata).",
    )


def resolve_bedrock_model_metadata(model_id: str) -> BedrockModelMetadata:
    """Resolve metadata and pricing for a direct Bedrock ID or inference profile."""
    geo, base_id = strip_profile_prefix(model_id)
    base_lower = base_id.lower()
    matched = BEDROCK_CATALOG.get(base_lower)
    if matched is None:
        for prefix, meta in BEDROCK_CATALOG.items():
            if base_lower.startswith(prefix):
                matched = meta
                break
    if matched is None:
        matched = _fallback_metadata(base_id)
    if geo:
        region_tag = _REGION_LABELS.get(geo, geo.upper())
        name = matched.display_name.replace("(Bedrock)", f"(Bedrock {region_tag})")
        return replace(matched, display_name=name)
    return matched


def bedrock_model_rates(model_id: Optional[str]) -> Optional[Tuple[float, float]]:
    """Return ``(input_per_1k, output_per_1k)`` if ``model_id`` matches a known Bedrock entry."""
    if not model_id:
        return None
    _geo, base_id = strip_profile_prefix(model_id)
    base_lower = base_id.lower()
    matched = BEDROCK_CATALOG.get(base_lower)
    if matched is None:
        for prefix, meta in BEDROCK_CATALOG.items():
            if base_lower.startswith(prefix):
                matched = meta
                break
    if matched is None:
        return None
    return matched.input_cost_per_1k_tokens, matched.output_cost_per_1k_tokens


def builtin_chat_model_ids(aws_region: Optional[str]) -> List[str]:
    """PRD-287 US-203: the built-in list for an install with no lock, for its region. Every chat entry of
    the list (embeddings are left out), in the list's order, as the region's geographic inference profile
    (``eu.`` in an ``eu-*`` region, ``profile_prefix_for_region``); as written in a region no geography
    names."""
    prefix = profile_prefix_for_region(aws_region) or ""
    return [f"{prefix}{base_id}" for base_id, meta in _CATALOG_ENTRIES.items()
            if meta.category != EMBEDDINGS_CATEGORY]


def builtin_route_values(model_id: str, now: datetime) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """(what every refresh writes, what only a new row gets) for one built-in model (PRD-287 US-203).

    The list's facts (name, size, price, tools, vision, streaming) refresh a row; its state is only a new
    row's, so the list adds rows and never retires, deactivates or brings back one the catalogue holds.
    The list states reasoning only where it is true, so only that is written; the other facts the list
    does not hold stay empty. No ratings and no "recommended for" (PRD-287 D7)."""
    meta = resolve_bedrock_model_metadata(model_id)
    values: Dict[str, Any] = {
        "provider": VENDOR_PROVIDER_LABEL,
        "display_name": meta.display_name,
        "context_window": meta.context_window,
        "max_output_tokens": meta.max_output_tokens,
        "input_cost_per_1k_tokens": meta.input_cost_per_1k_tokens,
        "output_cost_per_1k_tokens": meta.output_cost_per_1k_tokens,
        "supports_functions": meta.supports_functions,
        "supports_vision": meta.supports_vision,
        "supports_streaming": meta.supports_streaming,
        "sourcing": "direct",
        "external_id": model_id,
        "pricing_updated_at": now,
        **({"supports_reasoning": True} if meta.supports_reasoning else {}),
    }
    insert_only = {
        "status": ACTIVE_STATUS,
        "model_family": meta.model_family,
        "category": meta.category,
        "description": meta.description,
        "tags": [SERVING_PROVIDER],
        "capabilities": {},
        "recommended_for": [],
    }
    return values, insert_only


def _upsert_llm_model(db: Any, model_id: str, is_default: bool, now: datetime) -> Any:
    from core.models.core import LLMModel

    meta = resolve_bedrock_model_metadata(model_id)
    row = (
        db.query(LLMModel)
        .filter(LLMModel.serving_provider == SERVING_PROVIDER, LLMModel.model_id == model_id)
        .first()
    )
    fields = {
        "provider": VENDOR_PROVIDER_LABEL,
        "serving_provider": SERVING_PROVIDER,
        "model_id": model_id,
        "display_name": meta.display_name,
        "model_family": meta.model_family,
        "capabilities": {
            "reasoning": "excellent" if meta.category == "premium" else "good",
            "tool_use": "supported" if meta.supports_functions else "none",
        },
        "context_window": meta.context_window,
        "max_output_tokens": meta.max_output_tokens,
        "input_cost_per_1k_tokens": meta.input_cost_per_1k_tokens,
        "output_cost_per_1k_tokens": meta.output_cost_per_1k_tokens,
        "supports_functions": meta.supports_functions,
        "supports_vision": meta.supports_vision,
        "supports_streaming": meta.supports_streaming,
        "recommended_for": list(meta.recommended_for),
        "status": ACTIVE_STATUS,
        "sourcing": "direct",
        "category": meta.category,
        "description": meta.description,
        "is_default": is_default,
        "external_id": model_id,
        "pricing_updated_at": now,
    }
    if row is None:
        row = LLMModel(**fields)
        db.add(row)
        db.flush()
    else:
        for attr, val in fields.items():
            setattr(row, attr, val)
        db.flush()
    from core.llm.suggested_models import keep_in_step_with_lock

    keep_in_step_with_lock(db, row, is_default)  # PRD-287 R12: the lock's default is Bedrock's suggested model
    return row


def _active_workspace_ids(db: Any, default_workspace_id: Optional[str]) -> List[UUID]:
    from core.models.workspaces import Workspace

    seen: Dict[UUID, None] = {}
    for row in db.query(Workspace.id).filter(Workspace.is_active.is_(True)).all():
        seen.setdefault(row[0], None)
    if default_workspace_id:
        try:
            ws_uuid = UUID(str(default_workspace_id).strip())
        except ValueError:
            ws_uuid = None
        if ws_uuid is not None and ws_uuid not in seen:
            if db.query(Workspace.id).filter(Workspace.id == ws_uuid).first() is not None:
                seen.setdefault(ws_uuid, None)
    return list(seen.keys())


def _sync_default_workspace_models(
    db: Any,
    workspace_id_raw: Optional[str],
    allowed_rows: List[Any],
) -> Tuple[int, int]:
    from core.models.core import WorkspaceModel

    allowed_ids = {row.id for row in allowed_rows}
    deactivated_ws = 0
    for ws_row in db.query(WorkspaceModel).filter(WorkspaceModel.is_active.is_(True)).all():
        if ws_row.model_id not in allowed_ids:
            ws_row.is_active = False
            deactivated_ws += 1

    installed = 0
    for ws_uuid in _active_workspace_ids(db, workspace_id_raw):
        for llm_row in allowed_rows:
            existing = (
                db.query(WorkspaceModel)
                .filter(WorkspaceModel.workspace_id == ws_uuid, WorkspaceModel.model_id == llm_row.id)
                .first()
            )
            if existing is None:
                db.add(WorkspaceModel(
                    workspace_id=ws_uuid,
                    model_id=llm_row.id,
                    is_active=True,
                    source="admin",
                    approval_status="approved",
                ))
                installed += 1
            elif not existing.is_active:
                existing.is_active = True
                installed += 1
    return installed, deactivated_ws


def sync_locked_bedrock_catalog(
    db: Any,
    policy: Optional[InstallModelPolicy],
    *,
    default_workspace_id: Optional[str] = None,
) -> Dict[str, int]:
    """Upsert allowed Bedrock models into ``llm_models`` and deactivate disallowed rows.

    No-op when ``policy`` is None or not locked to Bedrock.
    """
    if policy is None or policy.provider != SERVING_PROVIDER:
        return {"upserted": 0, "deactivated_models": 0, "workspace_installed": 0, "workspace_deactivated": 0}

    from core.models.core import LLMModel

    now = datetime.utcnow()
    allowed_rows: List[Any] = []
    for model_id in policy.allowed_models:
        row = _upsert_llm_model(db, model_id, model_id == policy.default_model, now)
        allowed_rows.append(row)

    allowed_db_ids = {row.id for row in allowed_rows}
    deactivated_models = 0
    for model_row in db.query(LLMModel).filter(LLMModel.status == ACTIVE_STATUS).all():
        if model_row.id not in allowed_db_ids:
            model_row.status = INACTIVE_STATUS
            model_row.is_default = False
            model_row.is_suggested = False  # PRD-287 R12: an inactive row is no provider's suggested model
            deactivated_models += 1

    ws_installed, ws_deactivated = _sync_default_workspace_models(db, default_workspace_id, allowed_rows)
    db.commit()
    logger.info(
        "Bedrock catalog synced under install lock: %d upserted, %d deactivated, "
        "%d workspace installs, %d workspace rows deactivated",
        len(allowed_rows), deactivated_models, ws_installed, ws_deactivated,
    )
    return {
        "upserted": len(allowed_rows),
        "deactivated_models": deactivated_models,
        "workspace_installed": ws_installed,
        "workspace_deactivated": ws_deactivated,
    }


__all__ = [
    "ACTIVE_STATUS",
    "BEDROCK_CATALOG",
    "BedrockModelMetadata",
    "DEFAULT_BEDROCK_CONTEXT_WINDOW",
    "DEFAULT_BEDROCK_INPUT_COST_PER_1K",
    "DEFAULT_BEDROCK_MAX_OUTPUT_TOKENS",
    "DEFAULT_BEDROCK_OUTPUT_COST_PER_1K",
    "EMBEDDINGS_CATEGORY",
    "INACTIVE_STATUS",
    "SERVING_PROVIDER",
    "VENDOR_PROVIDER_LABEL",
    "bedrock_model_rates",
    "builtin_chat_model_ids",
    "builtin_route_values",
    "resolve_bedrock_model_metadata",
    "strip_profile_prefix",
    "sync_locked_bedrock_catalog",
]
