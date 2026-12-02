"""OpenAI, Google, DeepSeek and Grok / xAI refresh from their own lists (PRD-287 R8, R9, US-201, US-202).

Each list is read with the key that pays for the workspace's calls to that provider
(``core.llm.key_resolver.resolve_provider_key``: the workspace's own key when its switch is on, else the
install's), as the Anthropic sync reads Anthropic's (``core.services.anthropic_catalog_sync``). The read
itself, bounded and with the key in a header only, is ``core.services.keyed_model_lists``.

Every chat model listed becomes a route served by that provider:

- **Facts are borrowed** from OpenRouter's cache row for the same model, through the Anthropic sync's own
  lookup (``openrouter_twin``): the id with the provider's OpenRouter prefix (``openai/<id>``), then each
  alias the list gives it, matched exactly. A twin brings the size, the price, tools, vision, streaming and
  the facts (``facts_from_cache``), refreshed on every sync.
- **With no twin** a size the provider's list states is kept as stated (Google's limits); otherwise the
  size stays empty (0, "not published"). The price comes only from OpenRouter, so a new route with no twin
  has none (NULL, "not published"), and so do its tools and vision flags (not known). An existing route
  keeps what it holds for any fact the sync does not have.
- **R9.** A list read with a workspace's own key adds missing routes and updates facts, and never changes
  the state of a route the catalogue holds (``keep_existing_state``). Only a list read with the install's
  own key sets a listed route active and retires the routes the provider no longer lists, keeping any id
  the list names as an alias of a listed one. A failed read changes nothing; an empty one retires nothing.
- **Where the edition bills,** a model with no price to store (no twin) is not added until its price is
  known (``core.services.priced_routes``); it still protects a route of its id from retirement.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

from core.llm import providers as registry
from core.models.openrouter_cache import OpenRouterModelCache, OpenRouterSyncJob
from core.services.anthropic_catalog_sync import (
    keep_existing_state,
    openrouter_twin,
    record_failure,
    record_success,
)
from core.services import priced_routes
from core.services.keyed_model_lists import KEYED_LIST_PROVIDERS, ListedModel, chat_models, fetch_listed, label_for
from core.services.model_facts import facts_from_cache

logger = logging.getLogger(__name__)

KEYED_JOB_TYPES: Dict[str, str] = {slug: f"{slug}_sync" for slug in KEYED_LIST_PROVIDERS}
SOURCING_DIRECT = "direct"
ACTIVE = "active"
NO_KEY_MESSAGE = (
    "No {label} API key is available to this workspace. Add your {label} key in Settings > Model keys "
    "and switch it on, then sync again."
)
NEW_ROW_DESCRIPTION = "{name}, served directly by {label}."
# OpenRouter names a model "Vendor: Name"; a direct route shows the name alone.
OPENROUTER_NAME_SEPARATOR = ": "
TOKENS_PER_1K = 1000


class KeyedListError(RuntimeError):
    """A keyed list sync could not start (no key), worded for the owner."""


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def run_keyed_sync(catalog: Any, slug: str, workspace_id: Any = None) -> Dict[str, Any]:
    """Sync ``slug``'s own model list into ``llm_models`` and record the job.

    ``catalog`` is the ``ProviderCatalogSync`` whose session, route upsert and retirement are used.
    Skipped under an install lock that does not allow ``slug``. Raises ``ModelListError`` or
    ``KeyedListError`` (recorded as a failed job); nothing in the catalogue changes then.
    """
    from core.llm.model_policy_install import check_install_provider

    allowed, reason = check_install_provider(slug)
    if not allowed:
        logger.info("[CatalogSync] %s sync skipped under active install model policy: %s", slug, reason)
        return {"provider": slug, "status": "skipped", "models_synced": 0, "listed": 0, "deprecated": 0,
                "reason": reason}
    db: Session = catalog.db
    started = datetime.utcnow()
    job = OpenRouterSyncJob(job_type=KEYED_JOB_TYPES[slug], status="running", started_at=started)
    db.add(job)
    db.commit()
    try:
        resolved = _list_key(db, slug, workspace_id)
        result = sync_listed(catalog, slug, resolved.api_key, install_key=not resolved.is_byok)
    except Exception as exc:
        db.rollback()
        record_failure(db, job, exc)
        logger.exception("[CatalogSync] %s sync failed", slug)
        raise
    record_success(db, job, started, result)
    logger.info("[CatalogSync] %s: %d routes from %d listed (%d left out as not chat, %d left out for want of "
                "a price, %d deprecated)", slug, result["models_synced"], result["listed"], result["skipped_non_chat"],
                result["left_out_unpriced"], result["deprecated"])
    return result


def _list_key(db: Session, slug: str, workspace_id: Any) -> Any:
    """The key that pays for this workspace's calls to ``slug`` (``ResolvedKey``), or ``KeyedListError``."""
    from core.llm.key_resolver import resolve_provider_key

    resolved = resolve_provider_key(db, slug, workspace_id=workspace_id, agent_name=f"{slug} catalogue sync")
    if resolved is None or not resolved.api_key:
        raise KeyedListError(NO_KEY_MESSAGE.format(label=label_for(slug)))
    return resolved


def sync_listed(catalog: Any, slug: str, api_key: str, install_key: bool = True) -> Dict[str, Any]:
    """Upsert every chat model ``slug``'s list names; with ``install_key`` (the install's key, not a
    workspace's) set a listed route active and retire the unlisted ones, else leave every existing route's
    state as it is (R9). Nothing is written until the whole list has been read.

    Where the edition bills, a model with no price to store is not added (``priced_routes``). It is not
    counted as stored, so a list whose every chat model was left out retires nothing; it was listed, so
    its id (and its aliases) still protect a route from retirement."""
    listed = fetch_listed(slug, api_key)
    chat = chat_models(slug, listed)
    bills = priced_routes.edition_bills()
    kept: List[str] = []
    for model in chat:
        twin = openrouter_twin(catalog.db, model.model_id, twin_candidates(slug, model))
        values, insert_only = keyed_route_values(slug, model, twin, install_key)
        if priced_routes.store_listed_route(catalog, slug, model.model_id, values, insert_only, bills):
            kept.append(model.model_id)
    still_answered = [model.model_id for model in chat] + [alias for model in chat for alias in model.aliases]
    deprecated = catalog._deprecate_unlisted(slug, still_answered) if install_key and kept else 0
    return {
        "provider": slug, "status": "completed", "models_synced": len(kept), "listed": len(listed),
        "skipped_non_chat": len(listed) - len(chat), "left_out_unpriced": len(chat) - len(kept),
        "deprecated": int(deprecated or 0),
    }


# --------------------------------------------------------------------------- #
# Row values
# --------------------------------------------------------------------------- #


def twin_candidates(slug: str, model: ListedModel) -> List[str]:
    """The OpenRouter ids to try for a listed model, best first: its id with the provider's OpenRouter
    prefix (``core.llm.providers.openrouter_model_id``), then each of its aliases the same way."""
    names = (model.model_id,) + model.aliases
    return list(dict.fromkeys(registry.openrouter_model_id(slug, name) for name in names))


def keyed_route_values(slug: str, model: ListedModel, twin: Optional[OpenRouterModelCache],
                       install_key: bool) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """(what every sync writes, what only a new row gets) for one listed chat model (R9 by ``install_key``)."""
    values = {
        **listed_values(slug, model, twin),
        **_size(model, twin),
        **borrowed_values(twin),
        **facts_from_cache(twin),
    }
    return keep_existing_state(values, new_row_defaults(slug, model, twin), install_key)


def listed_values(slug: str, model: ListedModel, twin: Optional[OpenRouterModelCache]) -> Dict[str, Any]:
    """Who serves it, what it is called and its state."""
    return dict(provider=slug, display_name=display_name(model, twin), status=ACTIVE,
                sourcing=SOURCING_DIRECT, external_id=model.model_id)


def display_name(model: ListedModel, twin: Optional[OpenRouterModelCache]) -> str:
    """The provider's own name for it, else OpenRouter's without its "Vendor: " part, else the id."""
    if model.display_name:
        return model.display_name
    borrowed = (getattr(twin, "display_name", None) or "").strip()
    if borrowed:
        return borrowed.split(OPENROUTER_NAME_SEPARATOR, 1)[-1].strip() or model.model_id
    return model.model_id


def _size(model: ListedModel, twin: Optional[OpenRouterModelCache]) -> Dict[str, Any]:
    """OpenRouter's context window and output cap where it has them, else the provider's stated ones;
    a size neither states is left out, so an existing row keeps its own."""
    size: Dict[str, Any] = {}
    context = _positive(getattr(twin, "context_length", None)) or model.context_window
    output = _positive(getattr(twin, "max_completion_tokens", None)) or model.max_output_tokens
    if context:
        size["context_window"] = context
    if output:
        size["max_output_tokens"] = output
    return size


def borrowed_values(twin: Optional[OpenRouterModelCache]) -> Dict[str, Any]:
    """The price and abilities OpenRouter's row states; nothing at all without a row."""
    if twin is None:
        return {}
    return dict(
        input_cost_per_1k_tokens=float(twin.prompt_cost or 0) * TOKENS_PER_1K,
        output_cost_per_1k_tokens=float(twin.completion_cost or 0) * TOKENS_PER_1K,
        supports_functions=bool(twin.supports_tools),
        supports_vision=bool(twin.supports_vision),
        supports_streaming=True if twin.supports_streaming is None else bool(twin.supports_streaming),
        pricing_updated_at=datetime.utcnow(),
    )


def new_row_defaults(slug: str, model: ListedModel, twin: Optional[OpenRouterModelCache]) -> Dict[str, Any]:
    """Fields only a NEW row gets; an existing row keeps its own. Size 0 and no price read as "not
    published"; tools and vision with no twin are not known (NULL), never guessed."""
    label = label_for(slug)
    defaults: Dict[str, Any] = dict(
        description=NEW_ROW_DESCRIPTION.format(name=display_name(model, twin), label=label),
        model_family=slug,
        context_window=0,
        max_output_tokens=0,
        input_cost_per_1k_tokens=None,
        output_cost_per_1k_tokens=None,
        supports_functions=None,
        supports_vision=None,
        supports_streaming=True,
        category=None,
        tags=[slug],
        capabilities={},
        recommended_for=[],
    )
    if twin is None:
        return defaults
    return dict(defaults, description=twin.description or defaults["description"], category=twin.category,
                tags=sorted(set(list(twin.tags or []) + [slug])))


def _positive(value: Any) -> Optional[int]:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


__all__ = [
    "KEYED_JOB_TYPES", "KeyedListError", "borrowed_values", "display_name", "keyed_route_values",
    "listed_values", "new_row_defaults", "run_keyed_sync", "sync_listed", "twin_candidates",
]
