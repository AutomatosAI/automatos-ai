"""PRD-311 Wave 4 (D5): ``platform_compose_dashboard`` orchestration helper (mirrors ``dashboard_tile.py``).

* Normalizes flattened tile feed envelopes (via ``normalize_dashboard_feed_params``) before pure synthesis.
* Validates manager standing + full A2UI document + per-agent telemetry datasource grants via ``check_draft``.
* Upgrades telemetry ``SERIES`` tiles with 2..``SERIES_MAX`` series via trial runs, enforcing D7 neutral
  ``Series 1..N`` labels whenever ``allow_agent_read=False`` or on maker turns, and re-running ``check_draft``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.dashboard_tile import SHOWN_STATUSES, telemetry_series_labels
from modules.tools.execution.params_text import json_container, params_object
from modules.tools.execution.schema_reads import normalize_dashboard_feed_params
from services.dashboards.access import as_uuid, check_manager
from services.dashboards.compose_dashboard import (
    ComposedDashboard,
    ComposedTile,
    compose_of,
    composed_document,
)
from services.dashboards.draft import check_draft
from services.dashboards.feeds.definition import KIND_DATASOURCE
from services.dashboards.makers import maker_of
from services.dashboards.one_tile import feed_definition
from services.dashboards.shapes.check import SERIES as SERIES_SHAPE
from services.dashboards.telemetry.agent_datasources import datasource_allows_agent_read
from services.dashboards.telemetry.shaped import SERIES
from services.module_host.module_pages import PageCaller


@dataclass(frozen=True)
class BuiltCompose:
    """Validated multi-tile dashboard ready for optional multi-series expansion and handover."""

    composed: ComposedDashboard = field(repr=False)
    document: Mapping[str, Any] = field(repr=False)
    dashboard_id: Optional[str]


def _normalize_compose_params(params: Any) -> Dict[str, Any]:
    if not isinstance(params, Mapping):
        return {}
    raw_tiles = params.get("tiles")
    if isinstance(raw_tiles, str):
        decoded = json_container(raw_tiles)
        if isinstance(decoded, list):
            raw_tiles = decoded
    if not isinstance(raw_tiles, list):
        return dict(params)
    norm_tiles: List[Any] = []
    for item in raw_tiles:
        if isinstance(item, str):
            item = params_object(item)
        if isinstance(item, Mapping):
            norm_tiles.append(normalize_dashboard_feed_params("platform_show_dashboard_tile", dict(item)))
        else:
            norm_tiles.append(item)
    return {**params, "tiles": norm_tiles}


def build_composed_draft(
    db: Session,
    caller: PageCaller,
    params: Mapping[str, Any],
    dashboard_id: Any,
) -> BuiltCompose:
    """Validate manager access, synthesize the multi-tile A2UI document, and run ``check_draft``."""
    check_manager(caller)
    composed = compose_of(_normalize_compose_params(params))
    checked = check_draft(db, caller, composed_document(composed), dashboard_id)
    dash_str = str(as_uuid(dashboard_id)) if dashboard_id is not None else None
    return BuiltCompose(composed=composed, document=checked.document, dashboard_id=dash_str)


def telemetry_series_tiles(built: BuiltCompose) -> List[ComposedTile]:
    """Tiles in ``built`` backed by a telemetry datasource ``series`` shape (candidates for multi-series wiring)."""
    return [
        tile for tile in built.composed.tiles
        if tile.asked.feed.kind == KIND_DATASOURCE and tile.asked.feed.shape.get("kind") == SERIES_SHAPE
    ]


def trial_feed_for_tile(tile: ComposedTile) -> Dict[str, Any]:
    """Feed dict for a trial run of ``tile`` (excluding ``alert``, which is evaluated only on saved dashboards)."""
    return feed_definition(tile.asked.feed, include_alert=False)


def multi_series_from_trial(trial: Mapping[str, Any]) -> Optional[List[Any]]:
    """Return raw series list when a telemetry series trial succeeded with >1 series; else None."""
    if trial.get("status") not in SHOWN_STATUSES:
        return None
    data = trial.get("data")
    series = data.get(SERIES) if isinstance(data, Mapping) else None
    return series if isinstance(series, list) and len(series) > 1 else None


def rebuild_composed_multi_series(
    db: Session,
    caller: PageCaller,
    built: BuiltCompose,
    series_by_key: Mapping[str, Sequence[Any]],
) -> BuiltCompose:
    """Rebuild multi-series telemetry tiles with D7-safe legend labels and re-run ``check_draft``."""
    if not series_by_key:
        return built
    is_human = maker_of(caller) is None
    labels_by_key: Dict[str, Sequence[str]] = {}
    for tile in built.composed.tiles:
        raw_series = series_by_key.get(tile.asked.key)
        if not raw_series:
            continue
        conn_id = tile.asked.feed.source.get("connection_id")
        allow_real = is_human and datasource_allows_agent_read(db, caller.workspace_id, conn_id)
        labels_by_key[tile.asked.key] = telemetry_series_labels(
            raw_series, allow_real_labels=allow_real, fallback_label=tile.asked.label,
        )
    if not labels_by_key:
        return built
    dash_uuid: Optional[UUID] = as_uuid(built.dashboard_id) if built.dashboard_id is not None else None
    checked = check_draft(
        db, caller, composed_document(built.composed, series_labels_by_key=labels_by_key), dash_uuid
    )
    return BuiltCompose(composed=built.composed, document=checked.document, dashboard_id=built.dashboard_id)


__all__ = [
    "BuiltCompose",
    "build_composed_draft",
    "multi_series_from_trial",
    "rebuild_composed_multi_series",
    "telemetry_series_tiles",
    "trial_feed_for_tile",
]
