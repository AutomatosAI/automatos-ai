"""PRD-299 wave 4 (analytics): the model-spend reads the LLM analytics routes give, as platform actions.

Each handler calls the function its route calls (``services.llm_usage``), so the action and the route give the
same numbers for the same rows: the workspace's per-call rows of ``llm_usage``, never the activity sync's copies.

- ``get_llm_summary``: GET /api/analytics/llm/summary;
- ``get_model_comparison``: GET /api/analytics/llm/comparison;
- ``get_cost_projections``: GET /api/analytics/llm/projections;
- ``get_cost_recommendations``: GET /api/analytics/llm/recommendations (agents named by id only).

``llm_usage`` carries no team and no person, and no answer names an agent, a person or stored text, so every
caller, a server key holding ``analytics:read`` included, reads the same answer. A period outside the action's
list, or a comparison list outside its bounds, is refused, never defaulted. A read that fails answers
``USAGE_UNREAD``; the detail goes to the log. Each handler only reads.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from services.llm_usage.reads import PERIOD_MAP, ROUTE_KEY_SEPARATOR, period_start, usage_summary
from services.llm_usage.spend import cost_projections, cost_recommendations, model_comparison

logger = logging.getLogger(__name__)

USAGE_UNREAD = "The workspace's model usage could not be read just now. Try again later."
SUMMARY_PERIODS: Tuple[str, ...] = ("1h", "24h", "7d", "30d", "90d")
SPEND_PERIODS: Tuple[str, ...] = ("7d", "30d", "90d")
SUMMARY_DEFAULT_PERIOD, SPEND_DEFAULT_PERIOD = "7d", "30d"
RECOMMENDATION_PERIOD = "30d"  # the suggestions' window is fixed, as on the route
MAX_COMPARED_MODELS, MAX_MODEL_ID_CHARS = 4, 255
COMPARISON_REFUSAL = (f"model_ids must list 1 to {MAX_COMPARED_MODELS} model ids, each a model id or "
                      f"model{ROUTE_KEY_SEPARATOR}provider of at most {MAX_MODEL_ID_CHARS} characters. Nothing was read.")


def _period(params: Dict[str, Any], allowed: Tuple[str, ...], default: str) -> Tuple[str, Optional[Dict[str, Any]]]:
    """The period ``params`` asks for (``default`` when it names none), and the refusal when it is not one of
    ``allowed``."""
    period = params.get("period") or default
    if period in allowed:
        return period, None
    return period, {"success": False, "error": f"period must be one of: {', '.join(allowed)}. Nothing was read."}


def _read(label: str, read: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    """``read``'s answer marked a success, or ``USAGE_UNREAD`` when it fails (logged with its detail)."""
    try:
        return {"success": True, **read()}
    except Exception:
        logger.exception("[llm_spend] %s could not be read", label)
        return {"success": False, "error": USAGE_UNREAD}


async def get_llm_summary(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The workspace's model-usage summary for ``period`` (GET /api/analytics/llm/summary's answer)."""
    period, refused = _period(params, SUMMARY_PERIODS, SUMMARY_DEFAULT_PERIOD)
    if refused:
        return refused
    return _read("summary", lambda: {
        "period": period, **usage_summary(db, workspace_id, period_start(period)).model_dump()})


def compared_ids(raw: Any) -> Optional[List[str]]:
    """The model ids a comparison asks for, stripped; None when they are not 1 to 4 strings, each of at most
    255 characters with at most one ``@``."""
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return None
    ids = [item.strip() for item in raw if isinstance(item, str) and item.strip()]
    if len(ids) != len(raw) or not 1 <= len(ids) <= MAX_COMPARED_MODELS:
        return None
    fits = all(len(item) <= MAX_MODEL_ID_CHARS and item.count(ROUTE_KEY_SEPARATOR) <= 1 for item in ids)
    return ids if fits else None


async def get_model_comparison(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Up to four models side by side over ``period`` (GET /api/analytics/llm/comparison's answer)."""
    period, refused = _period(params, SPEND_PERIODS, SPEND_DEFAULT_PERIOD)
    if refused:
        return refused
    ids = compared_ids(params.get("model_ids"))
    if ids is None:
        return {"success": False, "error": COMPARISON_REFUSAL}
    return _read("comparison", lambda: {"period": period, "models": [
        item.model_dump() for item in model_comparison(db, workspace_id, period_start(period), ids)]})


async def get_cost_projections(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The month projected from ``period``'s spend (GET /api/analytics/llm/projections' answer)."""
    period, refused = _period(params, SPEND_PERIODS, SPEND_DEFAULT_PERIOD)
    if refused:
        return refused
    return _read("projections", lambda: {
        "period": period, **cost_projections(db, workspace_id, PERIOD_MAP[period]).model_dump()})


async def get_cost_recommendations(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Cost-saving suggestions from the last 30 days (GET /api/analytics/llm/recommendations' answer)."""
    return _read("recommendations", lambda: {"period": RECOMMENDATION_PERIOD, "recommendations": [
        item.model_dump() for item in cost_recommendations(db, workspace_id)]})


__all__ = ["COMPARISON_REFUSAL", "SPEND_PERIODS", "SUMMARY_PERIODS", "USAGE_UNREAD", "compared_ids",
           "get_cost_projections", "get_cost_recommendations", "get_llm_summary", "get_model_comparison"]
