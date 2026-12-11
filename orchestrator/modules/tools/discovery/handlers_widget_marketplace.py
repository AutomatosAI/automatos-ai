"""Handlers of the widget Marketplace's reads (PRD-299 wave 4): ``platform_browse_widget_marketplace``,
``platform_get_marketplace_widget`` and ``platform_list_workspace_widgets``.

Each reads through ``services/widget_marketplace_reads.py``, the functions the REST routes call, so an action and
its route answer the same rows. On every turn the Marketplace actions read published widgets only (an unpublished
widget answers as not found, whoever asks: a developer's own draft stays on the developer page) and a review is
given without its writer's account id. The service builds each row for no reader (an action's call names none), so
a widget's developer is named by display name only and its account id is given to no one, as REST gives it to
anyone but the developer. Each parameter is checked against its bounds before anything is read
(``read_bounds``). On a server key's turn each answer is the one ``widget_marketplace_key_view`` gives; every other
turn reads the handler's answer as built.
"""
from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, Optional
from uuid import UUID

from fastapi.encoders import jsonable_encoder
from sqlalchemy.orm import Session

from modules.tools.discovery import read_bounds as bounds
from modules.tools.discovery.widget_marketplace_key_view import (REVIEW_NEVER, WIDGETS_UNREAD, browse_as_a_key_reads,
                                                                 installed_as_a_key_reads, widget_as_a_key_reads,
                                                                 without)
from services import widget_marketplace_reads as reads

logger = logging.getLogger(__name__)

NOT_A_WIDGET_ID = "widget_id must be a widget's id (a UUID); it was {said!r}."
WIDGET_NOT_FOUND = "No published widget of the widget Marketplace has that id."
MAX_SEARCH_CHARS, MAX_CATEGORY_CHARS = 200, 100
MAX_PAGE, MAX_PAGE_SIZE, DEFAULT_PAGE_SIZE = 500, 50, 20
MAX_REVIEWS_PAGE = 100
MAX_INSTALLED, DEFAULT_INSTALLED = 200, 100


def _on_a_keys_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def _refused(sentence: str) -> Dict[str, Any]:
    return {"success": False, "error": sentence}


def _browse_values(params: Dict[str, Any], strict: bool) -> Dict[str, Any]:
    return {
        "search": bounds.words(params, "search", max_chars=MAX_SEARCH_CHARS),
        "category": bounds.words(params, "category", max_chars=MAX_CATEGORY_CHARS),
        "pricing": bounds.one_of(params, "pricing", reads.PRICING_TYPES),
        "sort": bounds.one_of(params, "sort", reads.SORTS, default="popular"),
        "page": bounds.whole(params, "page", default=1, low=1, high=MAX_PAGE, strict=strict),
        "page_size": bounds.whole(params, "page_size", default=DEFAULT_PAGE_SIZE, low=1, high=MAX_PAGE_SIZE,
                                  strict=strict),
    }


async def browse_widget_marketplace(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """One page of the published widgets, searched, filtered and sorted as the call says, with the total."""
    on_a_keys_turn = _on_a_keys_turn()
    try:
        values = _browse_values(params, on_a_keys_turn)
    except bounds.OutOfBounds as refused:
        return _refused(str(refused))
    try:
        rows, total = reads.browse_widgets(db, **values)
    except Exception:
        logger.exception("[widget-marketplace] browsing the published widgets failed")
        return _refused(WIDGETS_UNREAD)
    answer = {"success": True, "widgets": jsonable_encoder(rows), "total": total, "page": values["page"],
              "page_size": values["page_size"]}
    return browse_as_a_key_reads(answer) if on_a_keys_turn else answer


def _widget_id(params: Dict[str, Any]) -> UUID:
    said = params.get("widget_id")
    if said is None:
        raise bounds.OutOfBounds(bounds.REQUIRED.format(name="widget_id"))
    parsed = _parsed_uuid(said)
    if parsed is None:
        raise bounds.OutOfBounds(NOT_A_WIDGET_ID.format(said=said))
    return parsed


def _parsed_uuid(said: Any) -> Optional[UUID]:
    """``said`` read as a UUID, before it reaches any query; None when it is not text that reads as one."""
    if not isinstance(said, str):
        return None
    try:
        return uuid.UUID(said.strip())
    except ValueError:
        return None


def _published_only(_widget: Any) -> bool:
    """No caller of an action reads an unpublished widget."""
    return False


def _review_paging(params: Dict[str, Any], strict: bool) -> Optional[Dict[str, int]]:
    """The reviews' page and its size when the call asks for reviews; None when it does not."""
    if not bounds.yes_or_no(params, "include_reviews"):
        return None
    return {"page": bounds.whole(params, "reviews_page", default=1, low=1, high=MAX_REVIEWS_PAGE, strict=strict),
            "page_size": bounds.whole(params, "reviews_page_size", default=DEFAULT_PAGE_SIZE, low=1,
                                      high=MAX_PAGE_SIZE, strict=strict)}


def _reviews(db: Session, widget_id: UUID, paging: Dict[str, int]) -> Dict[str, Any]:
    rows, total = reads.list_reviews(db, widget_id, **paging)
    return {"reviews": [without(row, REVIEW_NEVER) for row in jsonable_encoder(rows)], "reviews_total": total,
            "reviews_page": paging["page"], "reviews_page_size": paging["page_size"]}


async def get_marketplace_widget(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """One published widget whole, with a page of its published reviews when the call asks for them."""
    on_a_keys_turn = _on_a_keys_turn()
    try:
        widget_id, paging = _widget_id(params), _review_paging(params, on_a_keys_turn)
    except bounds.OutOfBounds as refused:
        return _refused(str(refused))
    try:
        widget = reads.visible_widget(db, widget_id, _published_only)
        if widget is None:
            return _refused(WIDGET_NOT_FOUND)
        answer = {"success": True, "widget": jsonable_encoder(reads.widget_detail(widget))}
        if paging is not None:
            answer = {**answer, **_reviews(db, widget_id, paging)}
    except Exception:
        logger.exception("[widget-marketplace] reading widget %s failed", widget_id)
        return _refused(WIDGETS_UNREAD)
    return widget_as_a_key_reads(answer) if on_a_keys_turn else answer


async def list_workspace_widgets(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The workspace's live widget installations, newest first, each with its widget's summary."""
    on_a_keys_turn = _on_a_keys_turn()
    try:
        limit = bounds.whole(params, "limit", default=DEFAULT_INSTALLED, low=1, high=MAX_INSTALLED,
                             strict=on_a_keys_turn)
    except bounds.OutOfBounds as refused:
        return _refused(str(refused))
    try:
        rows = jsonable_encoder(reads.installed_widgets(db, workspace_id, limit))
    except Exception:
        logger.exception("[widget-marketplace] listing workspace %s's widgets failed", workspace_id)
        return _refused(WIDGETS_UNREAD)
    answer = {"success": True, "widgets": rows, "count": len(rows)}
    return installed_as_a_key_reads(answer) if on_a_keys_turn else answer


__all__ = ["NOT_A_WIDGET_ID", "WIDGET_NOT_FOUND", "browse_widget_marketplace", "get_marketplace_widget",
           "list_workspace_widgets"]
