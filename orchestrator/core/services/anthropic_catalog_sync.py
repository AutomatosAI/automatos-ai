"""
Anthropic catalogue sync (#829)
===============================

Issue #829: ``POST /api/marketplace/llm/sync/anthropic`` answered "'anthropic' has
no catalogue sync. Syncable: openrouter, nvidia". A workspace with its own
Anthropic key could not refresh the direct Anthropic models, and one local install
still offered claude-sonnet-4-5-20250929 as its newest: the row seeded in February.

Anthropic is now syncable. The sync reads Anthropic's Models API
(``GET https://api.anthropic.com/v1/models``), every page: while ``has_more``,
the next request carries ``after_id`` = the previous page's ``last_id``. It uses
the key that pays for the workspace's Anthropic calls
(``core.llm.key_resolver.resolve_provider_key``, the agent factory's resolver:
the workspace's BYOK key, then the platform's), and upserts one route per listed
id, served by Anthropic:

- the name, the context window (``max_input_tokens``), the output cap
  (``max_tokens``) and vision support (``capabilities.image_input``) come from
  the API and refresh existing rows; a field the API leaves null keeps the row's
  value;
- the API publishes no prices. An existing row keeps its price, description,
  tags and flags. A new row borrows price, description and tool support from the
  OpenRouter cache row for the same model (``anthropic/claude-opus-4.8`` for
  ``claude-opus-4-8``, ``core.llm.anthropic_ids``), as the NVIDIA sync borrows its metadata; with no such row
  it takes the list price the platform's price map names for that exact model
  (``core.llm.manager.MODEL_COST_MAP``), else it starts unpriced. An existing row with
  no price at all gets that list price on the next sync;
- ids Anthropic no longer lists are marked ``deprecated`` (installs keep their
  row), as the OpenRouter and NVIDIA syncs do. An empty answer retires nothing,
  and neither does a sync read with a workspace's own key (PRD-287 R9: what one
  workspace's key can see is not the install's list); only the install's key retires.
  The mirror rule: a sync read with a workspace's own key inserts the routes that are missing and never
  changes the ``status`` of a route that exists, so it cannot bring back a model the platform retired;
  only the install's key sets an existing route active again.
  An alias Anthropic still answers but does not list is kept: the API lists
  ``claude-sonnet-4-5-20250929``, not ``claude-sonnet-4-5`` or
  ``claude-3-5-sonnet-latest`` (``is_alias_of_listed``), and a deprecated route
  stops routing every agent on it (``model_refusals._route_is_retired``).
- PRD-287 R8: where the edition bills, a model with no price to store (no OpenRouter twin and no list
  price) is not added until its price is known (``core.services.priced_routes``). An existing row of it
  keeps its state and gets its facts; its id still keeps a route (and an alias of it) from retirement.

The key is sent in the ``x-api-key`` header only; it is never logged or put in a
message. Failures raise ``AnthropicCatalogError`` with a message for the owner,
which the sync endpoint returns as it does for the other syncs.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import httpx
from sqlalchemy.orm import Session

from core.llm.anthropic_ids import DATE_SUFFIX, openrouter_twin_ids
from core.llm.anthropic_workspace import workspace_for_key, workspace_headers
from core.models.core import LLMModel
from core.models.openrouter_cache import OpenRouterModelCache, OpenRouterSyncJob
from core.services import priced_routes
from core.services.model_facts import facts_from_cache

logger = logging.getLogger(__name__)

PROVIDER = "anthropic"
JOB_TYPE = "anthropic_sync"
ANTHROPIC_MODELS_URL = "https://api.anthropic.com/v1/models"
# The version header the credential tester sends to the same API.
ANTHROPIC_VERSION = "2023-06-01"
ANTHROPIC_PAGE_LIMIT = 1000  # the API's maximum page size
ANTHROPIC_MAX_PAGES = 50  # a cursor that never ends is an error, not a hang
ANTHROPIC_FETCH_TIMEOUT_S = 30
SOURCING_DIRECT = "direct"
MODEL_FAMILY = "claude"
ANTHROPIC_TAG = "anthropic"

NO_KEY_MESSAGE = (
    "No Anthropic API key is available to this workspace. Add your Anthropic key "
    "in Settings > Model keys and switch it on, then sync again."
)
REJECTED_KEY_MESSAGE = "Anthropic refused the API key (HTTP {status}). Check the Anthropic key in Settings > Model keys."
HTTP_ERROR_MESSAGE = "Anthropic's Models API answered HTTP {status}."
UNREACHABLE_MESSAGE = "Could not reach Anthropic's Models API ({error})."
ENDLESS_PAGES_MESSAGE = "Anthropic's Models API kept paging past {pages} pages; nothing was synced."
NEW_ROW_DESCRIPTION = "{name}, served directly by Anthropic with your Anthropic key."

_LATEST_SUFFIX = "-latest"
_REJECTED_STATUSES = (401, 403)


class AnthropicCatalogError(RuntimeError):
    """An Anthropic sync failure, worded for the owner (no key, refused key, no answer)."""


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def run_anthropic_sync(catalog: Any, workspace_id: Any = None) -> Dict[str, Any]:
    """Sync Anthropic's model list into ``llm_models`` and record the job.

    ``catalog`` is the ``ProviderCatalogSync`` whose session and route upsert
    are used. Raises ``AnthropicCatalogError`` (recorded as a failed job).
    """
    from core.llm.model_policy_install import check_install_provider

    allowed, reason = check_install_provider(PROVIDER)
    if not allowed:
        logger.info("[CatalogSync] Anthropic sync skipped under active install model policy: %s", reason)
        return {
            "provider": PROVIDER, "status": "skipped", "models_synced": 0,
            "listed": 0, "deprecated": 0, "reason": reason,
        }
    db: Session = catalog.db
    started = datetime.utcnow()
    job = OpenRouterSyncJob(job_type=JOB_TYPE, status="running", started_at=started)
    db.add(job)
    db.commit()
    try:
        resolved = workspace_key(db, workspace_id)
        result = _sync_listed(catalog, resolved.api_key, install_key=not resolved.is_byok)
    except Exception as exc:
        db.rollback()
        record_failure(db, job, exc)
        logger.exception("[CatalogSync] Anthropic sync failed")
        raise
    record_success(db, job, started, result)
    logger.info(
        "[CatalogSync] Anthropic: %d routes from %d listed (%d left out for want of a price, %d deprecated)",
        result["models_synced"], result["listed"], result["left_out_unpriced"], result["deprecated"],
    )
    return result


def workspace_key(db: Session, workspace_id: Any) -> Any:
    """The key that pays for this workspace's Anthropic calls (``ResolvedKey``: ``is_byok`` says whether
    it is the workspace's own), or ``AnthropicCatalogError``."""
    from core.llm.key_resolver import resolve_provider_key

    resolved = resolve_provider_key(db, PROVIDER, workspace_id=workspace_id, agent_name="anthropic catalogue sync")
    if resolved is None or not resolved.api_key:
        raise AnthropicCatalogError(NO_KEY_MESSAGE)
    return resolved


def _sync_listed(catalog: Any, api_key: str, install_key: bool = True) -> Dict[str, Any]:
    """Upsert every listed model; with ``install_key`` (the install's key, not a workspace's) set a listed
    route active and retire the unlisted ones, else leave every existing route's state as it is (R9).

    The rule decides on the price the row will hold (``decided_route``): a new row's is ``row_price``; an
    existing row with no price is given ``row_price`` first (``price_unpriced_row``), and then holds what is
    stored. Where the edition bills, a model whose row would hold no usable price is not added, and an
    existing row of it gets its facts and keeps its state (``priced_routes``); it is not counted as stored,
    so a list with nothing stored retires nothing, and its id still protects a route (and an alias of it)
    from retirement."""
    models = fetch_anthropic_models(api_key)
    bills = priced_routes.edition_bills()
    kept: List[str] = []
    for model in models:
        model_id = model["id"]
        values, insert_only = decided_route(catalog.db, model, install_key)
        if priced_routes.store_listed_route(catalog, PROVIDER, model_id, values, insert_only, bills):
            kept.append(model_id)
    listed_ids = [model["id"] for model in models]
    deprecated = _deprecate_unlisted(catalog.db, listed_ids) if install_key and kept else 0
    return {
        "provider": PROVIDER, "status": "completed", "models_synced": len(kept), "listed": len(models),
        "left_out_unpriced": len(models) - len(kept), "deprecated": deprecated,
    }


def _deprecate_unlisted(db: Session, kept: List[str]) -> int:
    """Active Anthropic routes of the install the API no longer lists stop being offered,
    unless the route is an alias of a listed id (Anthropic still answers it). A route
    that belongs to a workspace is never touched (PRD-287)."""
    if not kept:
        return 0
    unlisted = (
        db.query(LLMModel.model_id)
        .filter(
            LLMModel.serving_provider == PROVIDER,
            LLMModel.workspace_id.is_(None),
            LLMModel.status == "active",
            ~LLMModel.model_id.in_(kept),
        )
        .all()
    )
    retired = [model_id for (model_id,) in unlisted if not is_alias_of_listed(model_id, kept)]
    if not retired:
        return 0
    deprecated = (
        db.query(LLMModel)
        .filter(LLMModel.serving_provider == PROVIDER, LLMModel.workspace_id.is_(None),
                LLMModel.status == "active", LLMModel.model_id.in_(retired))
        .update({"status": "deprecated"}, synchronize_session=False)
    )
    return int(deprecated or 0)


def is_alias_of_listed(model_id: str, listed: List[str]) -> bool:
    """True when ``model_id`` is an undated alias of an id the Models API listed.

    ``claude-sonnet-4-5`` is an alias of ``claude-sonnet-4-5-20250929`` (the id
    plus ``-`` and 8 digits); ``claude-3-5-sonnet-latest`` is an alias of any
    listed ``claude-3-5-sonnet-…``.
    """
    if model_id.endswith(_LATEST_SUFFIX):
        stem = model_id[: -len(_LATEST_SUFFIX)] + "-"
        return any(listed_id.startswith(stem) for listed_id in listed)
    return any(
        listed_id.startswith(model_id + "-") and DATE_SUFFIX.fullmatch(listed_id[len(model_id):])
        for listed_id in listed
    )


def record_success(db: Session, job: OpenRouterSyncJob, started: datetime, result: Dict[str, Any]) -> None:
    """A completed catalogue sync on its job row (``models_synced``, ``listed``, ``deprecated``), committed."""
    finished = datetime.utcnow()
    job.status = "completed"
    job.models_synced = result["models_synced"]
    job.models_updated = result["models_synced"]
    job.completed_at = finished
    job.duration_ms = int((finished - started).total_seconds() * 1000)
    job.job_metadata = {"listed": result["listed"], "deprecated": result["deprecated"]}
    db.commit()


def record_failure(db: Session, job: OpenRouterSyncJob, exc: Exception) -> None:
    """A failed catalogue sync on its job row, with the failure's own (owner-worded) message, committed."""
    job.status = "failed"
    job.errors_count = 1
    job.error_details = {"error": str(exc)[:500]}
    job.completed_at = datetime.utcnow()
    db.add(job)
    db.commit()


# --------------------------------------------------------------------------- #
# Models API
# --------------------------------------------------------------------------- #


def fetch_anthropic_models(api_key: str) -> List[Dict[str, Any]]:
    """Every model the key can see, across all pages, in the API's order."""
    headers = {"x-api-key": api_key, "anthropic-version": ANTHROPIC_VERSION,
               **workspace_headers(workspace_for_key(api_key))}
    models: List[Dict[str, Any]] = []
    after_id: Optional[str] = None
    with httpx.Client(timeout=ANTHROPIC_FETCH_TIMEOUT_S) as client:
        for _ in range(ANTHROPIC_MAX_PAGES):
            page = _fetch_page(client, headers, after_id)
            models.extend(m for m in page.get("data") or [] if isinstance(m, dict) and m.get("id"))
            after_id = page.get("last_id")
            if not page.get("has_more") or not after_id:
                return models
    raise AnthropicCatalogError(ENDLESS_PAGES_MESSAGE.format(pages=ANTHROPIC_MAX_PAGES))


def _fetch_page(client: httpx.Client, headers: Dict[str, str], after_id: Optional[str]) -> Dict[str, Any]:
    params: Dict[str, Any] = {"limit": ANTHROPIC_PAGE_LIMIT}
    if after_id:
        params["after_id"] = after_id
    try:
        resp = client.get(ANTHROPIC_MODELS_URL, headers=headers, params=params)
    except httpx.HTTPError as exc:
        raise AnthropicCatalogError(UNREACHABLE_MESSAGE.format(error=type(exc).__name__)) from exc
    if resp.status_code in _REJECTED_STATUSES:
        raise AnthropicCatalogError(REJECTED_KEY_MESSAGE.format(status=resp.status_code))
    if resp.status_code >= 400:
        raise AnthropicCatalogError(HTTP_ERROR_MESSAGE.format(status=resp.status_code))
    body = resp.json()
    return body if isinstance(body, dict) else {}


# --------------------------------------------------------------------------- #
# Row values
# --------------------------------------------------------------------------- #


def synced_values(model: Dict[str, Any]) -> Dict[str, Any]:
    """What the API says about a model: written on insert AND on every re-sync.

    A null ``max_input_tokens`` / ``max_tokens`` / ``capabilities`` leaves the
    existing row's value alone (the key is simply absent from the update).
    """
    values: Dict[str, Any] = dict(
        provider=PROVIDER,
        display_name=model.get("display_name") or model["id"],
        status="active",
        sourcing=SOURCING_DIRECT,
        external_id=model["id"],
    )
    context = _positive_int(model.get("max_input_tokens"))
    if context:
        values["context_window"] = context
    output = _positive_int(model.get("max_tokens"))
    if output:
        values["max_output_tokens"] = output
    vision = _supported(model.get("capabilities"), "image_input")
    if vision is not None:
        values["supports_vision"] = vision
    return values


def route_values(model: Dict[str, Any], twin: Optional[OpenRouterModelCache],
                 install_key: bool) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """(what every sync writes, what only a new row gets) for one listed model. PRD-287 US-104: the twin's
    facts refresh every row, new or not. With a workspace's own key (not ``install_key``), ``status`` is
    only a new row's: an existing row keeps the state the platform gave it."""
    values = {**synced_values(model), **facts_from_cache(twin)}
    return keep_existing_state(values, new_row_defaults(model, twin), install_key)


def decided_route(db: Session, model: Dict[str, Any], install_key: bool) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """``route_values`` with the price the price rule decides on set to the price the row will hold. An
    existing install row with no price is given ``row_price`` first; an existing row then holds its stored
    price (what only a new row gets never reaches it), so a row left with none counts as unpriced."""
    model_id = model["id"]
    twin = openrouter_twin(db, model_id)
    values, insert_only = route_values(model, twin, install_key)
    price_unpriced_row(db, model_id, twin)
    stored = install_row_price(db, model_id)
    if stored is None:
        return values, insert_only
    return values, {**insert_only, priced_routes.INPUT_PRICE: stored[0], priced_routes.OUTPUT_PRICE: stored[1]}


def install_row_price(db: Session, model_id: str) -> Optional[Tuple[Any, Any]]:
    """(input, output) as stored on the install's row of this route (no workspace); None when it has none."""
    row = (db.query(LLMModel.input_cost_per_1k_tokens, LLMModel.output_cost_per_1k_tokens)
           .filter(LLMModel.serving_provider == PROVIDER, LLMModel.model_id == model_id,
                   LLMModel.workspace_id.is_(None))
           .first())
    return None if row is None else (row[0], row[1])


def keep_existing_state(values: Dict[str, Any], insert_only: Dict[str, Any],
                        install_key: bool) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """PRD-287 R9 for any list: read with the install's key (``install_key``), ``status`` is written on every
    sync; read with a workspace's own key, it is only a new row's, so an existing route keeps the state the
    platform gave it (never retired, never brought back by one workspace's key)."""
    if install_key or "status" not in values:
        return values, insert_only
    return ({name: value for name, value in values.items() if name != "status"},
            {**insert_only, "status": values["status"]})


def new_row_defaults(model: Dict[str, Any], twin: Optional[OpenRouterModelCache]) -> Dict[str, Any]:
    """Fields only a NEW row gets; an existing row keeps its own (price, description, tags…)."""
    name = model.get("display_name") or model["id"]
    defaults: Dict[str, Any] = dict(
        description=NEW_ROW_DESCRIPTION.format(name=name),
        model_family=MODEL_FAMILY,
        context_window=0,
        max_output_tokens=0,
        input_cost_per_1k_tokens=None,
        output_cost_per_1k_tokens=None,
        # Every model the Messages API serves takes tools; the Models API has no flag for it.
        supports_functions=True,
        supports_vision=False,
        supports_streaming=True,
        category=None,
        tags=[ANTHROPIC_TAG],
        capabilities={},
        recommended_for=[],
    )
    price = row_price(model["id"], twin)
    priced = {} if price is None else _price_values(price)
    if twin is None:
        return dict(defaults, **priced)
    return dict(
        defaults,
        description=twin.description or defaults["description"],
        context_window=int(twin.context_length or 0),
        max_output_tokens=int(twin.max_completion_tokens or 0),
        supports_functions=bool(twin.supports_tools),
        supports_vision=bool(twin.supports_vision),
        category=twin.category,
        tags=sorted(set(list(twin.tags or []) + [ANTHROPIC_TAG])),
        **priced,
    )


def list_price(model_id: str) -> Optional[Tuple[float, float]]:
    """(input, output) per 1k tokens for a model OpenRouter has no twin for, when the
    platform's price map names this exact model (``claude-opus-5-5``); never a near match."""
    from core.llm.manager import MODEL_COST_MAP

    return MODEL_COST_MAP.get(DATE_SUFFIX.sub("", model_id))


def twin_price(twin: Optional[OpenRouterModelCache]) -> Optional[Tuple[float, float]]:
    """(input, output) per 1k tokens from the OpenRouter twin's per-token price, when it is a usable price
    (``priced_routes.usable_price``); None otherwise."""
    if twin is None or not priced_routes.usable_price(twin.prompt_cost, twin.completion_cost):
        return None
    return float(twin.prompt_cost) * 1000, float(twin.completion_cost) * 1000


def row_price(model_id: str, twin: Optional[OpenRouterModelCache]) -> Optional[Tuple[float, float]]:
    """The price a row of this model is given: the twin's, else the list price, each only when it is a
    usable price; None when neither is."""
    borrowed = twin_price(twin)
    if borrowed is not None:
        return borrowed
    listed = list_price(model_id)
    return listed if listed is not None and priced_routes.usable_price(*listed) else None


def _price_values(price: Tuple[float, float]) -> Dict[str, Any]:
    return dict(input_cost_per_1k_tokens=price[0], output_cost_per_1k_tokens=price[1],
                pricing_updated_at=datetime.utcnow())


def price_unpriced_row(db: Session, model_id: str, twin: Optional[OpenRouterModelCache] = None) -> int:
    """An existing route with NO price gets ``row_price``: the twin's, else the model's list price (9 Oct:
    the 5.5 models were added unpriced and showed as free). A row with any price, an explicit 0 included,
    keeps it."""
    listed = row_price(model_id, twin)
    if listed is None:
        return 0
    return (db.query(LLMModel)
            .filter(LLMModel.serving_provider == PROVIDER, LLMModel.model_id == model_id,
                    LLMModel.workspace_id.is_(None),  # the install's row: never a row a workspace owns
                    LLMModel.input_cost_per_1k_tokens.is_(None), LLMModel.output_cost_per_1k_tokens.is_(None))
            .update(_price_values(listed), synchronize_session=False))


def openrouter_twin(db: Session, model_id: str,
                    candidates: Optional[List[str]] = None) -> Optional[OpenRouterModelCache]:
    """The OpenRouter cache row for the same model, if the cache has one: the first of ``candidates`` (the
    OpenRouter ids to try, best first; by default ``openrouter_twin_ids`` of a direct Anthropic id) that the
    cache holds exactly. Never a near match (PRD-287 US-201 borrows through here too)."""
    q = db.query(OpenRouterModelCache)
    for candidate in openrouter_twin_ids(model_id) if candidates is None else candidates:
        row = q.filter(OpenRouterModelCache.model_id == candidate).first()
        if row is not None:
            return row
    return None


def _positive_int(value: Any) -> Optional[int]:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _supported(capabilities: Any, name: str) -> Optional[bool]:
    if not isinstance(capabilities, dict):
        return None
    entry = capabilities.get(name)
    if not isinstance(entry, dict) or "supported" not in entry:
        return None
    return bool(entry["supported"])


__all__ = [
    "AnthropicCatalogError", "decided_route", "fetch_anthropic_models", "install_row_price", "is_alias_of_listed",
    "keep_existing_state", "list_price", "new_row_defaults", "openrouter_twin", "price_unpriced_row",
    "record_failure", "record_success", "route_values", "row_price", "run_anthropic_sync", "synced_values",
    "twin_price", "workspace_key",
]
