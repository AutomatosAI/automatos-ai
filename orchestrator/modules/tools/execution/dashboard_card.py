"""The dashboard card (PRD-300, the owner's decision of 13 Dec 2026): what ``platform_show_dashboard_tile`` leaves
on its reply.

A successful ``platform_show_dashboard_tile`` makes the reply carry one ``dashboard_card@1`` part, the last one the
turn showed: ``{type, title, described_as, document}``. ``document`` is a one-tile dashboard document, checked as a
draft is by the tool, holding the layout and the feed's definition and never a figure. The web chat draws the card
from it and reads its figures through ``POST /api/dashboards/draft``, which checks the document again each time; the
person can add the tile to a dashboard from the card, as an unsaved change they then save.

The part is checked again where it is built (``card_part``), so a reply never saves more than a card: the type, the
title (1 to ``TITLE_MAX`` characters), the sentence (None or at most ``DESCRIBED_AS_MAX``), a document that is an
A2UI ``createSurface`` message of at most ``COMPONENTS_MAX`` components and ``FEEDS_MAX_ON_A_CARD`` feed, with no
data model anywhere, that is plain JSON holding no NUL, and the whole part at most ``CARD_MAX_BYTES`` of compact
JSON. Anything else gives no part.

Stdlib only: the chat's seams import it. The names it shares with the catalogue and the dashboards service are
written here and pinned to theirs by ``tests/test_prd300_tile_card_part.py``.
"""
from __future__ import annotations

import json
from typing import Any, Dict, Mapping, Optional

SHOW_TILE = "platform_show_dashboard_tile"
DASHBOARD_CARD_PART = "dashboard_card@1"
CARD_KEY = "dashboard_card"          # the tool's answer: frontend_data.dashboard_card
CARD_MAX_BYTES = 16 * 1024
TITLE_MAX = 120                      # core.models.dashboards.DASHBOARD_TITLE_MAX
DESCRIBED_AS_MAX = 2000              # services.dashboards.records.DESCRIBED_AS_MAX
COMPONENTS_MAX = 2                   # the root Stack and the one tile
FEEDS_MAX_ON_A_CARD = 1
SURFACE_KEY, COMPONENTS_KEY, METADATA_KEY, EXTENSIONS_KEY = "createSurface", "components", "metadata", "extensions"
FEEDS_EXTENSION = "app_automatos_feeds"   # services.a2ui_pages.catalogue.FEEDS_EXTENSION
DATA_MODEL_KEYS = frozenset({"dataModel", "updateDataModel"})
ESCAPED_NUL = "\\u0000"


def _holds_data_model(value: Any) -> bool:
    """Whether a data model key stands anywhere in ``value``."""
    if isinstance(value, Mapping):
        return any(key in DATA_MODEL_KEYS or _holds_data_model(item) for key, item in value.items())
    if isinstance(value, list):
        return any(_holds_data_model(item) for item in value)
    return False


def _compact(value: Any) -> Optional[str]:
    """``value`` as compact JSON, or None when it is not plain JSON (a NaN, a key that is not text, an object)."""
    try:
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False, sort_keys=False)
    except (TypeError, ValueError):
        return None


def _utf8_size(text: Optional[str]) -> Optional[int]:
    """The bytes of ``text`` in UTF-8, or None when it has none (no text, or a lone surrogate no row can hold)."""
    if text is None:
        return None
    try:
        return len(text.encode("utf-8"))
    except UnicodeEncodeError:
        return None


def _title_of(value: Any) -> Optional[str]:
    title = value.strip() if isinstance(value, str) else ""
    return title if title and len(title) <= TITLE_MAX else None


def _said_of(value: Any) -> Any:
    """The sentence (stripped, None when empty), or ``False`` when it is not one."""
    if value is None:
        return None
    if not isinstance(value, str) or len(value) > DESCRIBED_AS_MAX:
        return False
    return value.strip() or None


def _one_tile_document(document: Any) -> bool:
    """Whether ``document`` is a ``createSurface`` message of at most two components and one feed, with no data
    model anywhere."""
    surface = document.get(SURFACE_KEY) if isinstance(document, Mapping) else None
    if not isinstance(surface, Mapping) or _holds_data_model(document):
        return False
    components = surface.get(COMPONENTS_KEY)
    metadata = surface.get(METADATA_KEY) if isinstance(surface.get(METADATA_KEY), Mapping) else {}
    extensions = metadata.get(EXTENSIONS_KEY) if isinstance(metadata.get(EXTENSIONS_KEY), Mapping) else {}
    feeds = extensions.get(FEEDS_EXTENSION, {})
    return (isinstance(components, list) and 0 < len(components) <= COMPONENTS_MAX and isinstance(feeds, Mapping)
            and len(feeds) <= FEEDS_MAX_ON_A_CARD)


def card_part(card: Any) -> Optional[Dict[str, Any]]:
    """The ``dashboard_card@1`` part of the card an answer carries, or None when it is not one (module docstring).
    The part is a new value: its document is read back from its own JSON, so nothing of the answer is shared."""
    if not isinstance(card, Mapping):
        return None
    title, said, document = _title_of(card.get("title")), _said_of(card.get("described_as")), card.get("document")
    if title is None or said is False or not _one_tile_document(document):
        return None
    part = {"type": DASHBOARD_CARD_PART, "title": title, "described_as": said, "document": document}
    text = _compact(part)
    size = _utf8_size(text)
    if text is None or size is None or ESCAPED_NUL in text or size > CARD_MAX_BYTES:
        return None
    return json.loads(text)


__all__ = ["CARD_KEY", "CARD_MAX_BYTES", "COMPONENTS_MAX", "DASHBOARD_CARD_PART", "DESCRIBED_AS_MAX",
           "FEEDS_EXTENSION", "FEEDS_MAX_ON_A_CARD", "SHOW_TILE", "TITLE_MAX", "card_part"]
