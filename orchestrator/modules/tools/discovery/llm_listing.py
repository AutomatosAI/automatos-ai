"""``platform_list_llms`` (PRD-287 US-501): the models this workspace can use, read the way the model popup
reads them.

The read is the popup's own (``services.model_catalog_read`` over ``GET /api/marketplace/llm/catalog``'s
filters, order and model shape): only models the workspace can call now, each judged for what it is chosen
for, with who pays and the facts the catalogue holds. Under the owner's limit (US-401) it lists the models
on the workspace's list; under the install lock, the lock's models. It never reads OpenRouter's cache.

The answer is bounded: at most ``LISTED_MAX`` models, ``LISTED_DEFAULT`` when no limit is asked, and it
says how many more there are. Asked what a key would add, or when nothing is callable, it also lists the
providers a key would open and how many models each would add (none under the lock, which leaves no key to
add). Asked for the limit (``show_limit``), it also gives the owner's limit as it stands (``model_limit``):
whether it is on, every model on the list, callable or not, and the workspace's default with whether the list
holds it.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

LISTED_DEFAULT = 20
LISTED_MAX = 50
PURPOSES_ASKED: Tuple[str, ...] = ("agent", "auto")
PRICE_TIERS: Tuple[str, ...] = ("free", "budget", "mid", "premium")
SORTS: Tuple[str, ...] = ("suggested", "cost", "context", "name")
# The old parameter's word for structured output, still read so an old call is not refused.
_OLD_ABILITY_WORDS = {"json_mode": "json"}
# Who pays (the access answer's stable words), as the popup words them.
WHO_PAYS_WORDS: Dict[str, str] = {
    "own_key": "Your key",
    "credits": "Paid with credits",
    "install_key": "Install's key",
    "free": "Free",
    "own_server": "Your server",
}


def _int_or_none(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def bounded_limit(value: Any) -> int:
    """The number of models to list: ``LISTED_DEFAULT`` when none (or no number) is asked, at most
    ``LISTED_MAX``, at least one."""
    asked = _int_or_none(value)
    if asked is None:
        return LISTED_DEFAULT
    return max(1, min(asked, LISTED_MAX))


def _closed_set_error(name: str, value: Any, allowed: Tuple[str, ...]) -> Optional[str]:
    if value in (None, "") or value in allowed:
        return None
    return f"{name} must be one of: {', '.join(allowed)}."


def asked_filters(params: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[str]]:
    """The filters asked, each checked against its closed set; ``(filters, None)`` or ``({}, error)``."""
    from services.model_catalog_read import ABILITIES, WHO_PAYS

    can = params.get("capability")
    can = _OLD_ABILITY_WORDS.get(can, can)
    filters = {
        "purpose": params.get("purpose") or PURPOSES_ASKED[0], "can": can or None,
        "tier": params.get("tier") or None, "who_pays": params.get("who_pays") or None,
        "sort_by": params.get("sort_by") or SORTS[0], "provider": params.get("provider") or None,
        "search": (str(params.get("search") or "").strip() or None),
    }
    for name, allowed in (("purpose", PURPOSES_ASKED), ("can", ABILITIES), ("tier", PRICE_TIERS),
                          ("who_pays", WHO_PAYS), ("sort_by", SORTS)):
        error = _closed_set_error("capability" if name == "can" else name, filters[name], allowed)
        if error:
            return {}, error
    return filters, None


def _abilities(out: Any) -> List[str]:
    flags = (("tools", out.supports_functions), ("vision", out.supports_vision),
             ("json", out.supports_json_mode), ("reasoning", out.supports_reasoning))
    return [name for name, flag in flags if flag]


def model_line(out: Any) -> Dict[str, Any]:
    """One model as Auto reads it, from the popup's own model shape (``LLMModelOut``)."""
    return {
        "model_id": out.model_id,
        "name": out.display_name,
        "provider": out.serving_provider,
        "provider_label": out.serving_provider_label,
        "who_pays": out.who_pays,
        "paid_by": WHO_PAYS_WORDS.get(out.who_pays or ""),
        "price_per_1k_tokens": ({"input": out.input_cost_per_1k, "output": out.output_cost_per_1k}
                                if out.price_known else None),
        "price_tier": out.price_tier,
        "is_free": out.is_free,
        "context_window": out.context_window,
        "can": _abilities(out),
        "accepts": out.input_modalities,
        "suggested": out.is_suggested,
        "choosable": out.choosable,
        "not_choosable_because": getattr(out.not_choosable_reason, "message", None),
        "note": getattr(out.note, "message", None),
        "served_by": out.served_by,
    }


def _query(db: Session, read: Any, filters: Dict[str, Any]) -> Any:
    from api.llm_marketplace import _apply_filters, _apply_sort
    from core.models.core import LLMModel
    from services import model_catalog_read as catalog_read

    query = catalog_read.narrowed(_apply_filters(
        db.query(LLMModel).filter(LLMModel.status == "active", read.listed),
        provider=filters["provider"], vendor=None, category=None, price_tier=filters["tier"], min_context=None,
        max_cost=None, supports_tools=None, supports_vision=None, search=filters["search"],
    ), read)
    ordered = query.order_by(LLMModel.is_suggested.desc()) if filters["sort_by"] == "suggested" else query
    return query, _apply_sort(ordered, None if filters["sort_by"] == "suggested" else filters["sort_by"], read)


def closed_providers(db: Session, workspace_id: Any, read: Any) -> Optional[List[Dict[str, Any]]]:
    """The providers this workspace cannot call now that have models a key would add, with how many, why
    each is closed and whether the key card would open it (``key_card``: the person could add a key there,
    ``platform_show_key_card``); None under the install lock, which leaves no key to add."""
    from api.llm_marketplace import _browse_catalog_counts
    from modules.tools.discovery.agent_model_checks import key_card_offer
    from services import model_catalog_read as catalog_read

    counts, _vendors = _browse_catalog_counts(db, None, read.listed)
    groups = catalog_read.provider_groups(db, workspace_id, read, counts)
    if groups is None:
        return None
    return [
        {"provider": group.provider, "label": group.label, "models_a_key_would_add": group.models_a_key_would_add,
         "why_closed": group.reason.message if group.reason else None,
         "key_card": key_card_offer(group.provider, read.access.get(group.provider)) is not None}
        for group in groups if not group.is_callable and group.models_a_key_would_add
    ]


def _more_words(total: int, listed: int) -> Optional[str]:
    if total <= listed:
        return None
    return (f"{total - listed} more models match. Narrow with search, provider, capability or tier, or ask for "
            f"up to {LISTED_MAX}.")


def _answer(read: Any, lines: List[Dict[str, Any]], total: int, limit: int) -> Dict[str, Any]:
    return {
        "success": True, "models": lines, "count": len(lines), "total": total, "limit": limit,
        "more": total > len(lines), "more_words": _more_words(total, len(lines)),
        "chosen_for": read.choice.purpose, "limited": read.limited, "locked": read.lock is not None,
        "where": "Settings → Models, or the model picker on an agent",
    }


def _narrowed(filters: Dict[str, Any]) -> bool:
    """Whether the caller narrowed the listing (a capability, tier, payer, provider or search): an empty
    answer to that is about the narrowing, and says nothing of what a key would open."""
    return any(filters[name] for name in ("can", "tier", "who_pays", "provider", "search"))


def list_llms(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """The answer ``platform_list_llms`` gives: callable models, bounded and filtered, from the popup's read."""
    from api.llm_marketplace import _model_to_out
    from services import model_catalog_read as catalog_read

    filters, error = asked_filters(params)
    if error:
        return {"success": False, "error": error}
    limit = bounded_limit(params.get("limit"))
    choice = catalog_read.CatalogChoice(purpose=filters["purpose"], callable_only=True, can=filters["can"],
                                        who_pays=filters["who_pays"])
    read = catalog_read.prepare(db, workspace_id, choice)
    query, ordered = _query(db, read, filters)
    total = query.count()
    models = ordered.limit(limit).all()
    choices = catalog_read.judged(db, workspace_id, read, models)
    lines = [model_line(_model_to_out(m, read.callable_slugs, choices[m.id])) for m in models]
    answer = _answer(read, lines, total, limit)
    if params.get("what_a_key_would_add") or (total == 0 and not _narrowed(filters)):
        closed = closed_providers(db, workspace_id, read)
        if closed is not None:
            answer["providers_a_key_would_open"] = closed
    return with_the_limit(db, workspace_id, answer) if params.get("show_limit") is True else answer


def with_the_limit(db: Session, workspace_id: Any, answer: Dict[str, Any]) -> Dict[str, Any]:
    """``answer`` with the owner's limit as it stands (``services.model_limit_view``: the switch, the list as
    stored, callable or not, and the workspace's default), as ``GET /api/models/limit/models`` gives it less
    whether the caller may change it. A new dict."""
    from services.model_limit_view import limit_view

    return {**answer, "model_limit": limit_view(db, workspace_id)}


__all__ = ["LISTED_DEFAULT", "LISTED_MAX", "WHO_PAYS_WORDS", "asked_filters", "bounded_limit",
           "closed_providers", "list_llms", "model_line", "with_the_limit"]
