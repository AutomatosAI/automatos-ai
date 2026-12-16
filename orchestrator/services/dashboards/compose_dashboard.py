"""PRD-311 Wave 4 (D5): deterministic server-side multi-tile A2UI dashboard composer. Pure.

Generalizes ``services.dashboards.one_tile`` so Auto (or a server key / unattended maker) supplies a flat
list of tile specs ``[{label, feed, kind?, width?, section?, target?, currency?, ring?}]`` plus ``title``
and optional ``described_as`` / ``dashboard_id``, and the server synthesizes a guaranteed-valid A2UI 1.0
``createSurface`` dashboard document:

* Collision-free underscore-only component IDs and feed keys (``^[a-z][a-z0-9_]{0,31}$``, never ``root``).
* Valid ``width`` layout (``quarter``, ``third``, ``half``, ``two-thirds``, ``full``) and optional flat
  top-level ``Section`` containers (never nested ``Section``).
* Preserves ``thresholds`` AND ``alert`` rules on datasource feeds.
* Supports multi-series telemetry ``Chart`` expansion up to ``SERIES_MAX`` (5) after trial runs, with
  ``Series 1..N`` neutral labels enforced by the caller whenever ``allow_agent_read=False`` or on maker turns.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from services.a2ui_pages.catalogue import (
    A2UI_VERSION,
    CATALOG_ID,
    COMPONENT_ID_MAX,
    FEEDS_EXTENSION,
    FEEDS_MAX,
    PART_WIDTHS,
    ROOT_ID,
    SECTION,
    SECTION_TITLE_MAX,
)
from services.a2ui_pages.kinds import is_plain_text
from services.dashboards.one_tile import TileAsked, feed_definition, one_tile, tile_key, tile_of
from services.dashboards.records import checked_described_as, checked_title
from services.described_pages.labels import label_problem
from services.module_host.module_pages import UNFIT, PageProblem

TILES_KEY = "tiles"
WIDTH_KEY = "width"
SECTION_KEY = "section"
SECTION_PREFIX = "sec_"

BAD_TILES = f"tiles must be a list of 1 to {FEEDS_MAX} tile objects, each with label and feed."
BAD_TILE_ITEM = "Each item in tiles must be an object with label and feed."
BAD_WIDTH = "width must be one of " + ", ".join(PART_WIDTHS) + "."
BAD_SECTION = f"section must be plain text of 1 to {SECTION_TITLE_MAX} characters."


@dataclass(frozen=True)
class ComposedTile:
    """One validated tile inside a composed dashboard."""

    asked: TileAsked = field(repr=False)
    width: Optional[str] = None
    section: Optional[str] = None


@dataclass(frozen=True)
class ComposedDashboard:
    """Validated inputs ready to synthesize a full multi-tile A2UI dashboard document."""

    title: str
    described_as: Optional[str]
    tiles: Tuple[ComposedTile, ...]


def _refused(sentence: str) -> PageProblem:
    return PageProblem(UNFIT, sentence)


def _unique_id(base: str, used: set[str]) -> str:
    candidate = base[:COMPONENT_ID_MAX].rstrip("_") or "tile"
    if candidate == ROOT_ID:
        candidate = "tile"
    if candidate not in used:
        used.add(candidate)
        return candidate
    num = 2
    while True:
        suffix = f"_{num}"
        trimmed = candidate[: max(1, COMPONENT_ID_MAX - len(suffix))].rstrip("_") or "t"
        numbered = f"{trimmed}{suffix}"
        if numbered != ROOT_ID and numbered not in used:
            used.add(numbered)
            return numbered
        num += 1


def _width_of(value: Any) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise _refused(BAD_WIDTH)
    cleaned = value.strip().lower()
    if cleaned not in PART_WIDTHS:
        raise _refused(BAD_WIDTH)
    return cleaned


def _section_of(value: Any) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise _refused(BAD_SECTION)
    cleaned = " ".join(value.split())
    if not cleaned or len(cleaned) > SECTION_TITLE_MAX or not is_plain_text(cleaned) or label_problem(cleaned) is not None:
        raise _refused(BAD_SECTION)
    return cleaned


def _parse_tile(raw: Any, used_ids: set[str]) -> ComposedTile:
    if not isinstance(raw, Mapping):
        raise _refused(BAD_TILE_ITEM)
    width = _width_of(raw.get(WIDTH_KEY))
    section = _section_of(raw.get(SECTION_KEY))
    asked = tile_of(raw, allow_alert=True)
    unique_key = _unique_id(asked.key, used_ids)
    if unique_key != asked.key:
        asked = replace(asked, key=unique_key, feed=replace(asked.feed, key=unique_key))
    return ComposedTile(asked=asked, width=width, section=section)


def compose_of(params: Mapping[str, Any]) -> ComposedDashboard:
    """Validate ``platform_compose_dashboard`` parameters into a ``ComposedDashboard``."""
    if not isinstance(params, Mapping):
        raise _refused(BAD_TILES)
    title = checked_title(params.get("title"))
    described_as = checked_described_as(params.get("described_as"))
    raw_tiles = params.get(TILES_KEY)
    if not isinstance(raw_tiles, list) or not raw_tiles or len(raw_tiles) > FEEDS_MAX:
        raise _refused(BAD_TILES)
    used_ids: set[str] = {ROOT_ID}
    tiles = tuple(_parse_tile(item, used_ids) for item in raw_tiles)
    return ComposedDashboard(title=title, described_as=described_as, tiles=tiles)


def _tile_component(item: ComposedTile, series_labels: Optional[Sequence[str]]) -> Dict[str, Any]:
    comp = one_tile(item.asked, series_labels=series_labels)
    if item.width is not None:
        comp[WIDTH_KEY] = item.width
    return comp


def composed_document(
    composed: ComposedDashboard,
    *,
    series_labels_by_key: Optional[Mapping[str, Sequence[str]]] = None,
) -> Dict[str, Any]:
    """Synthesize a valid A2UI 1.0 dashboard ``createSurface`` document from ``composed``."""
    labels_map = series_labels_by_key or {}
    used_ids: set[str] = {ROOT_ID, *(item.asked.key for item in composed.tiles)}
    root_children: List[str] = []
    sections_by_title: Dict[str, Dict[str, Any]] = {}
    components: List[Dict[str, Any]] = []
    feeds: Dict[str, Any] = {}

    for item in composed.tiles:
        comp = _tile_component(item, labels_map.get(item.asked.key))
        feeds[item.asked.key] = feed_definition(item.asked.feed, include_alert=True)
        if item.section is None:
            root_children.append(item.asked.key)
            components.append(comp)
            continue
        sec = sections_by_title.get(item.section)
        if sec is None:
            sec_id = _unique_id(f"{SECTION_PREFIX}{tile_key(item.section)}", used_ids)
            sec = {"id": sec_id, "component": SECTION, "title": item.section, "children": []}
            sections_by_title[item.section] = sec
            root_children.append(sec_id)
            components.append(sec)
        sec["children"].append(item.asked.key)
        components.append(comp)

    return {
        "version": A2UI_VERSION,
        "createSurface": {
            "catalogId": CATALOG_ID,
            "components": [{"id": ROOT_ID, "component": "Stack", "children": root_children}, *components],
            "metadata": {"extensions": {FEEDS_EXTENSION: feeds}},
        },
    }


__all__ = [
    "BAD_SECTION",
    "BAD_TILES",
    "BAD_TILE_ITEM",
    "BAD_WIDTH",
    "ComposedDashboard",
    "ComposedTile",
    "compose_of",
    "composed_document",
]
