"""
LLM Marketplace API (PRD-54, PRD-236 W1, PRD-287)
=================================================

The model catalogue a workspace chooses from (``GET /catalog``, PRD-287 §4.3) and its refresh. A route
is one row of ``llm_models`` keyed by ``(serving_provider, model_id)``: the same vendor id
("moonshotai/kimi-k3") is a different route on OpenRouter (paid) and on NVIDIA (free, trial terms),
each with its own price. A model is chosen by naming its route; nothing is added to a workspace first
(PRD-287 US-306 deleted the install, compare and list routes).

Catalogue rows are written by ``core.services.provider_catalog_sync``
(OpenRouter via its cache, NVIDIA from its public list, Anthropic from its
Models API with the workspace's own key, #829); the other direct providers keep
their seeded rows.
"""

import logging
from dataclasses import asdict
from typing import Annotated, List, Literal, Optional, Dict, Any, Tuple
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from sqlalchemy import or_, func

from core.auth.dependencies import RequestContext
from core.auth.super_admin import require_system_admin
from core.auth.workspace_permission import require_workspace_permission
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.core import LLMModel, WorkspaceModel
from core.models.openrouter_cache import OpenRouterModelCache
from core.llm import own_server_models as own_server
from core.llm import providers as registry
from core.llm.list_prices import list_rates
from core.services.model_facts import facts_out
from services import model_catalog_read as catalog_read
from services.model_choice import PURPOSE_LIST, PURPOSES, ModelChoice

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/marketplace/llm", tags=["LLM Marketplace"])

# Pricing tier thresholds, $ per 1K input tokens — the same bands the
# OpenRouter cache uses per token (free / ≤$0.50 per M / ≤$3 per M / above).
_PRICE_TIER_BUDGET_PER_1K = 0.0005
_PRICE_TIER_MID_PER_1K = 0.003


# ── Pydantic schemas ─────────────────────────────────────────────────

class ReasonOut(BaseModel):
    """A stable code and the plain sentence a screen shows (PRD-287 US-301)."""
    code: str
    message: str


class LLMModelOut(BaseModel):
    id: int
    provider: str                      # the VENDOR ('openai', 'moonshotai', …)
    vendor: str                        # alias of provider, explicit for the UI
    serving_provider: str              # the ROUTE ('openrouter', 'nvidia', 'openai', …)
    serving_provider_label: str
    route_label: str                   # "Kimi K3 · NVIDIA"
    model_id: str
    display_name: str
    model_family: Optional[str]
    description: Optional[str]
    context_window: int
    max_output_tokens: int
    input_cost_per_1k: float
    output_cost_per_1k: float
    is_free: bool = False
    price_known: bool = True           # False: the catalogue has no price for this route (not free)
    price_tier: str = "premium"        # free | budget | mid | premium (from price) | unknown
    capabilities: Dict[str, Any] = Field(default_factory=dict)
    recommended_for: List[str] = Field(default_factory=list)
    supports_functions: bool
    supports_vision: bool
    supports_streaming: bool
    status: str
    sourcing: Optional[str]            # direct | aggregator | hosted_open (PRD-223 Q1)
    category: Optional[str]
    tags: List[str] = Field(default_factory=list)
    is_featured: bool = False
    is_default: bool = False
    is_suggested: bool = False         # its serving provider's suggested model (PRD-287 R12)
    requires_plan: Optional[str]
    install_count: int = 0
    is_installed: bool = False         # THIS route, in this workspace
    key_available: bool = True         # callable for this workspace now (services.provider_access, PRD-287 R1)
    terms_note: Optional[str] = None
    rate_limit_note: Optional[str] = None
    # PRD-287 US-104: what the model takes in, and whether it answers in JSON or reasons; None: not known
    input_modalities: Optional[List[str]] = None
    supports_json_mode: Optional[bool] = None
    supports_reasoning: Optional[bool] = None
    # PRD-287 US-301: can this workspace call it now, and who pays (None while it cannot). On the
    # catalogue only: can it be chosen for the purpose asked, why not, and a note that does not bar it (D6).
    callable: bool = False
    who_pays: Optional[str] = None
    choosable: Optional[bool] = None
    not_choosable_reason: Optional[ReasonOut] = None
    note: Optional[ReasonOut] = None

    class Config:
        from_attributes = True


class ProviderGroupOut(BaseModel):
    """One chat provider as this workspace can call it (PRD-287 US-301): a closed group is drawn from this."""
    provider: str
    label: str
    callable: bool
    who_pays: Optional[str] = None
    reason: Optional[ReasonOut] = None
    key_state: Optional[str] = None    # the workspace's own key: works | refused | not_checked; None: no key
    model_count: int
    models_a_key_would_add: int


class CatalogOut(BaseModel):
    models: List[LLMModelOut]
    total: int
    providers: Dict[str, int]          # serving provider → count (unfiltered)
    provider_labels: Dict[str, str]
    vendors: Dict[str, int]            # vendor → count (within the provider filter)
    last_synced: Dict[str, Optional[str]]
    syncable: List[str]
    provider_groups: Optional[List[ProviderGroupOut]] = None  # PRD-287 US-301; None under the install lock


# ── Helpers ───────────────────────────────────────────────────────────

PRICE_TIER_UNKNOWN = "unknown"


def price_tier_for(input_cost_per_1k: float) -> str:
    cost = float(input_cost_per_1k or 0)
    if cost <= 0:
        return "free"
    if cost <= _PRICE_TIER_BUDGET_PER_1K:
        return "budget"
    if cost <= _PRICE_TIER_MID_PER_1K:
        return "mid"
    return "premium"


def route_price(m: LLMModel) -> Tuple[float, float, bool]:
    """(input, output) per 1K and whether the route is free. A row with no input and
    no output price (a model the Anthropic sync listed without one) shows the model's
    list price where ``list_prices`` holds it (P256-FIX-T2), and is never "free":
    only an explicit 0 is (#829's rule for the usage tracker)."""
    if m.input_cost_per_1k_tokens is None and m.output_cost_per_1k_tokens is None:
        in_cost, out_cost = list_rates(m.model_id) or (0.0, 0.0)
        return in_cost, out_cost, False
    in_cost = float(m.input_cost_per_1k_tokens or 0)
    out_cost = float(m.output_cost_per_1k_tokens or 0)
    return in_cost, out_cost, in_cost <= 0 and out_cost <= 0


def route_key(serving_provider: str, model_id: str) -> str:
    return f"{serving_provider}:{model_id}"


def route_capabilities(m: LLMModel) -> Dict[str, Any]:
    """The route's capability ratings ({"reasoning": "excellent", …}), or {} when the row holds none.

    ``capabilities`` is untyped JSON. A row written outside the seeds and syncs once held a list
    of names (``["chat"]``); passed straight to the schema it failed validation and took the
    whole catalogue down with a 500 (23 Oct 2026). A list carries no ratings, so it reads as {}.
    """
    if isinstance(m.capabilities, dict):
        return m.capabilities
    if m.capabilities:
        logger.warning("llm_models row %s (%s) has non-dict capabilities; showing none",
                       m.id, route_key(m.serving_provider, m.model_id))
    return {}


def _access_out(serving_provider: str, available_providers: Optional[set],
                choice: Optional[ModelChoice]) -> Dict[str, Any]:
    """``key_available`` and the PRD-287 US-301 fields: from the catalogue's judgement, else callable only,
    the same answer as ``key_available``."""
    callable_now = (available_providers is None) or (serving_provider in available_providers)
    if choice is None:
        return {"key_available": callable_now, "callable": callable_now}
    return {
        "key_available": callable_now,
        "callable": choice.is_callable, "who_pays": choice.who_pays, "choosable": choice.choosable,
        "not_choosable_reason": asdict(choice.not_choosable_reason) if choice.not_choosable_reason else None,
        "note": asdict(choice.note) if choice.note else None,
    }


def _model_to_out(
    m: LLMModel,
    installed_row_ids: set = None,
    available_providers: set = None,
    choice: Optional[ModelChoice] = None,
) -> LLMModelOut:
    spec = registry.get_spec(m.serving_provider)
    label = spec.label if spec else (m.serving_provider or "").title()
    in_cost, out_cost, is_free = route_price(m)
    # A row with no catalogue price shows its list price when core/llm/list_prices holds the model
    # (P256-FIX-T2); with neither, the route is "price unknown", never free (21463f8fd). Only an
    # explicit 0, or a provider that bills nothing, is free.
    price_known = (m.input_cost_per_1k_tokens is not None or m.output_cost_per_1k_tokens is not None
                   or list_rates(m.model_id) is not None)
    is_free = bool(spec and spec.free) or (price_known and is_free)
    return LLMModelOut(
        id=m.id,
        provider=m.provider,
        vendor=m.provider,
        serving_provider=m.serving_provider,
        serving_provider_label=label,
        route_label=f"{m.display_name} · {label}",
        model_id=m.model_id,
        display_name=m.display_name,
        model_family=m.model_family,
        description=m.description,
        context_window=m.context_window or 0,
        max_output_tokens=m.max_output_tokens or 0,
        input_cost_per_1k=in_cost,
        output_cost_per_1k=out_cost,
        is_free=is_free,
        price_known=price_known,
        price_tier=price_tier_for(in_cost) if price_known else PRICE_TIER_UNKNOWN,
        capabilities=route_capabilities(m),
        recommended_for=m.recommended_for or [],
        supports_functions=m.supports_functions or False,
        supports_vision=m.supports_vision or False,
        supports_streaming=m.supports_streaming if m.supports_streaming is not None else True,
        status=m.status or "active",
        sourcing=m.sourcing,
        category=m.category,
        tags=m.tags or [],
        is_featured=m.is_featured or False,
        is_default=m.is_default or False,
        is_suggested=m.is_suggested or False,  # PRD-287 R12
        requires_plan=m.requires_plan,
        install_count=m.install_count or 0,
        is_installed=m.id in (installed_row_ids or set()),
        terms_note=spec.terms_note if spec else None,
        rate_limit_note=spec.rate_limit_note if spec else None,
        **facts_out(m),
        **_access_out(m.serving_provider, available_providers, choice),
    )


def _find_route(db: Session, model_id: str, provider: Optional[str] = None,
                workspace_id: Any = None) -> Optional[LLMModel]:
    """The catalogue row for a model id — the caller's route, else OpenRouter's, else any.

    PRD-285 §5.4, §5.12: on ``own_server`` only the row for the server that serves ``workspace_id``
    (the install's with no workspace), never another workspace's; a name alone never selects an
    ``own_server`` row. PRD-287 US-204, US-307: on Azure the deployment ``workspace_id`` named itself,
    else the one named on the install's own Azure (``own_server_models.named_row``), never another
    workspace's; a name alone never selects a row a workspace named. Whether the workspace may choose
    that row is the saves' rule (``services.model_choice.deployment_lane_reason``)."""
    from core.llm.model_policy_install import current_install_policy
    from core.llm.model_size import not_own_server_clause

    route = registry.normalize_slug(provider) if provider else None
    if registry.model_is_deployment_name(route):
        return own_server.named_row(db, model_id, workspace_id, route)
    q = db.query(LLMModel).filter(LLMModel.model_id == model_id)
    if current_install_policy() is not None:
        q = q.filter(LLMModel.status == "active")
    if route:
        return q.filter(LLMModel.serving_provider == route).first()
    q = q.filter(not_own_server_clause())
    return q.filter(LLMModel.serving_provider == "openrouter").first() or q.first()


def route_for_workspace(db: Session, model_id: str, provider: Optional[str], workspace_id: Any) -> Optional[LLMModel]:
    """The route row a workspace may give an agent. On a provider whose model names are the customer's
    own, only that workspace's row (your own model server's for the server that serves it, PRD-285
    §5.4; an Azure deployment it named, PRD-287 US-204), else None; any other provider as
    ``_get_or_create_from_cache`` finds it."""
    if registry.model_is_deployment_name(provider):
        return _find_route(db, model_id, provider, workspace_id)
    return _get_or_create_from_cache(db, model_id, provider)


def _enforce_marketplace_model_policy(provider: Optional[str], model_id: str) -> None:
    """Enforce PRD-284 install model lock on marketplace install writes (HTTP 422)."""
    from core.llm.model_policy_install import check_install_chat_model

    allowed, reason = check_install_chat_model(provider, model_id)
    if not allowed:
        raise HTTPException(status_code=422, detail=reason)


def _get_or_create_from_cache(db: Session, model_id: str, provider: Optional[str] = None) -> Optional[LLMModel]:
    """Find the route row; for OpenRouter, auto-create it from the cache.

    Kept for the write paths that validate a model id (orchestrator settings,
    agent config, the chat tools). The catalogue sync normally populates
    OpenRouter rows ahead of time; this covers a cache row that was never
    projected. Other providers are only served from synced rows.
    """
    m = _find_route(db, model_id, provider)
    if m:
        return m
    route = registry.normalize_slug(provider) if provider else None
    if route not in (None, "openrouter"):
        return None
    from core.llm.model_policy_install import check_install_chat_model

    if not check_install_chat_model("openrouter", model_id)[0]:
        return None

    # F141: a model OpenRouter stopped listing (the sync made it inactive) never
    # comes back as an active route through a write path.
    cached = db.query(OpenRouterModelCache).filter(
        OpenRouterModelCache.model_id == model_id,
        OpenRouterModelCache.status == "active",
    ).first()
    if not cached:
        return None

    m = LLMModel(
        provider=cached.provider,
        serving_provider="openrouter",
        model_id=cached.model_id,
        display_name=cached.display_name,
        description=cached.description,
        model_family=cached.provider,
        context_window=cached.context_length or 0,
        max_output_tokens=cached.max_completion_tokens or 0,
        input_cost_per_1k_tokens=(cached.prompt_cost or 0) * 1000,
        output_cost_per_1k_tokens=(cached.completion_cost or 0) * 1000,
        supports_functions=cached.supports_tools or False,
        supports_vision=cached.supports_vision or False,
        supports_streaming=cached.supports_streaming if cached.supports_streaming is not None else True,
        status="active",
        sourcing="aggregator",
        category=cached.category,
        tags=cached.tags or [],
        capabilities={},
        recommended_for=[],
        external_id=cached.model_id,
    )
    db.add(m)
    db.flush()
    logger.info(f"Auto-created OpenRouter route from cache: {model_id}")
    return m


def _get_installed_ids(db: Session, workspace_id) -> set:
    if not workspace_id:
        return set()
    rows = (
        db.query(WorkspaceModel.model_id)
        .filter(WorkspaceModel.workspace_id == workspace_id, WorkspaceModel.is_active == True)
        .all()
    )
    return {r[0] for r in rows}


def _apply_filters(query, *, provider, vendor, category, price_tier, min_context,
                   max_cost, capability, supports_tools, supports_vision, search):
    if provider:
        query = query.filter(LLMModel.serving_provider == registry.normalize_slug(provider))
    if vendor:
        query = query.filter(LLMModel.provider == vendor)
    if category:
        query = query.filter(LLMModel.category == category)
    if price_tier == "free":
        query = query.filter(LLMModel.input_cost_per_1k_tokens <= 0)
    elif price_tier == "budget":
        query = query.filter(LLMModel.input_cost_per_1k_tokens > 0,
                             LLMModel.input_cost_per_1k_tokens <= _PRICE_TIER_BUDGET_PER_1K)
    elif price_tier == "mid":
        query = query.filter(LLMModel.input_cost_per_1k_tokens > _PRICE_TIER_BUDGET_PER_1K,
                             LLMModel.input_cost_per_1k_tokens <= _PRICE_TIER_MID_PER_1K)
    elif price_tier == "premium":
        query = query.filter(LLMModel.input_cost_per_1k_tokens > _PRICE_TIER_MID_PER_1K)
    if min_context:
        query = query.filter(LLMModel.context_window >= min_context)
    if max_cost is not None:
        query = query.filter(LLMModel.input_cost_per_1k_tokens <= max_cost)
    if capability:
        query = query.filter(LLMModel.capabilities[capability].isnot(None))
    if supports_tools:
        query = query.filter(LLMModel.supports_functions == True)
    if supports_vision:
        query = query.filter(LLMModel.supports_vision == True)
    if search:
        pattern = f"%{search}%"
        query = query.filter(
            or_(
                LLMModel.display_name.ilike(pattern),
                LLMModel.model_id.ilike(pattern),
                LLMModel.description.ilike(pattern),
            )
        )
    return query


def _apply_sort(query, sort_by: Optional[str]):
    if sort_by == "cost":
        return query.order_by(LLMModel.input_cost_per_1k_tokens.asc(), LLMModel.display_name.asc())
    if sort_by == "context":
        return query.order_by(LLMModel.context_window.desc())
    if sort_by == "name":
        return query.order_by(LLMModel.display_name.asc())
    if sort_by == "newest":
        return query.order_by(LLMModel.created_at.desc().nullslast())
    return query.order_by(LLMModel.install_count.desc(), LLMModel.is_featured.desc(), LLMModel.display_name.asc())


# ── Endpoints ─────────────────────────────────────────────────────────

def _browse_catalog_counts(db, provider, listed):
    """Active-model counts per serving provider and per vendor (vendor counts honour the provider filter),
    over the rows ``listed`` lets the workspace see (PRD-285)."""
    provider_counts = dict(
        db.query(LLMModel.serving_provider, func.count(LLMModel.id))
        .filter(LLMModel.status == "active", listed)
        .group_by(LLMModel.serving_provider)
        .all()
    )
    vendor_query = db.query(LLMModel.provider, func.count(LLMModel.id)).filter(LLMModel.status == "active", listed)
    if provider:
        vendor_query = vendor_query.filter(LLMModel.serving_provider == registry.normalize_slug(provider))
    vendor_counts = dict(vendor_query.group_by(LLMModel.provider).all())
    return provider_counts, vendor_counts


# PRD-287 US-301: the catalogue's new parameters, each a closed set (an unknown value is a 422).
Purpose = Literal[PURPOSES]
Accepts = Literal[catalog_read.ACCEPTS]
Ability = Literal[catalog_read.ABILITIES]
WhoPays = Literal[catalog_read.WHO_PAYS]


def _provider_labels(provider_counts: Dict[str, int]) -> Dict[str, str]:
    return {slug: (registry.get_spec(slug).label if registry.get_spec(slug) else slug.title())
            for slug in provider_counts}


def _provider_groups_out(groups: Optional[List[catalog_read.ProviderGroup]]) -> Optional[List[ProviderGroupOut]]:
    if groups is None:
        return None
    return [ProviderGroupOut(callable=group.is_callable,
                             **{key: value for key, value in asdict(group).items() if key != "is_callable"})
            for group in groups]


@router.get("/catalog", response_model=CatalogOut)
def browse_catalog(
    provider: Optional[str] = Query(None, description="Serving provider slug (openrouter, nvidia, openai…)"),
    vendor: Optional[str] = Query(None, description="Vendor (moonshotai, deepseek, openai…)"),
    category: Optional[str] = Query(None),
    price_tier: Optional[str] = Query(None, description="free | budget | mid | premium"),
    min_context: Optional[int] = Query(None),
    max_cost: Optional[float] = Query(None, description="Max input cost per 1K tokens"),
    capability: Optional[str] = Query(None),
    supports_tools: Optional[bool] = Query(None),
    supports_vision: Optional[bool] = Query(None),
    search: Optional[str] = Query(None),
    sort_by: Optional[str] = Query("popularity", description="cost|context|popularity|name|newest"),
    limit: int = Query(200, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
    purpose: Annotated[Purpose, Query(description="auto | agent | list: what the model is chosen for")] = PURPOSE_LIST,
    callable_only: Annotated[bool, Query(description="Only models this workspace can call now")] = False,
    accepts: Annotated[Optional[Accepts], Query(description="An input the model accepts")] = None,
    can: Annotated[Optional[Ability], Query(description="tools | vision | json | reasoning")] = None,
    who_pays: Annotated[Optional[WhoPays], Query(description="own_key | credits | install_key | free | own_server")] = None,
    include_no_tools: Annotated[bool, Query(description="For auto and agent: show models without tool calling")] = False,
):
    """The per-route catalogue: one card per (serving provider, model). PRD-287 US-301: each model says whether
    this workspace can call it, who pays, and why it cannot be chosen for ``purpose``; ``provider_groups``
    lists every chat provider as this workspace can call it (``services.model_catalog_read``)."""
    from core.services.provider_catalog_sync import ProviderCatalogSync, SYNCABLE_PROVIDERS

    choice = catalog_read.CatalogChoice(purpose=purpose, callable_only=callable_only, accepts=accepts, can=can,
                                        who_pays=who_pays, include_no_tools=include_no_tools)
    read = catalog_read.prepare(db, ctx.workspace_id, choice)  # PRD-285: never another workspace's own row
    query = catalog_read.narrowed(_apply_filters(
        db.query(LLMModel).filter(LLMModel.status == "active", read.listed),
        provider=provider, vendor=vendor, category=category, price_tier=price_tier,
        min_context=min_context, max_cost=max_cost, capability=capability,
        supports_tools=supports_tools, supports_vision=supports_vision, search=search,
    ), read)
    total = query.count()
    models = _apply_sort(query, sort_by).offset(offset).limit(limit).all()
    provider_counts, vendor_counts = _browse_catalog_counts(db, provider, read.listed)
    choices, installed = catalog_read.judged(db, ctx.workspace_id, read, models)
    return CatalogOut(
        models=[_model_to_out(m, installed, read.callable_slugs, choices[m.id]) for m in models],
        total=total,
        providers=provider_counts,
        provider_labels=_provider_labels(provider_counts),
        vendors=vendor_counts,
        last_synced=ProviderCatalogSync(db).last_synced(),
        syncable=list(SYNCABLE_PROVIDERS),
        provider_groups=_provider_groups_out(
            catalog_read.provider_groups(db, ctx.workspace_id, read, provider_counts)),
    )


@router.get("/sync/status")
def sync_status(db: Session = Depends(get_db)):
    """When each syncable provider's catalogue was last refreshed."""
    from core.services.provider_catalog_sync import ProviderCatalogSync, SYNCABLE_PROVIDERS
    return {"last_synced": ProviderCatalogSync(db).last_synced(), "syncable": list(SYNCABLE_PROVIDERS)}


@router.post("/sync/{provider}", dependencies=[Depends(require_workspace_permission("workspace:manage")),
                                               Depends(require_system_admin)])  # PRD-287: install-wide
def sync_provider(
    provider: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Refresh one provider's catalogue (admin). OpenRouter: cache sync + projection;
    NVIDIA: the public model list, metadata borrowed from OpenRouter's rows;
    Anthropic: its Models API, read with the key this workspace's calls use."""
    from core.services.provider_catalog_sync import ProviderCatalogSync, SYNCABLE_PROVIDERS

    slug = registry.normalize_slug(provider)
    if slug not in SYNCABLE_PROVIDERS:
        raise HTTPException(400, f"'{provider}' has no catalogue sync. Syncable: {', '.join(SYNCABLE_PROVIDERS)}")
    logger.info(f"Catalogue sync for {slug} requested by workspace {ctx.workspace_id}")
    try:
        result = ProviderCatalogSync(db).sync(slug, workspace_id=ctx.workspace_id)
    except Exception as exc:
        raise HTTPException(502, f"{slug} catalogue sync failed: {str(exc)[:300]}")
    logger.info(f"Catalogue sync for {slug} completed: {result}")
    return result
