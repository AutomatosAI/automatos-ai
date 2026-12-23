"""PRD-300 (the owner's decision of 13 Dec 2026): ``platform_show_dashboard_tile``, one dashboard tile in the chat.

Auto answers a question such as "show me a chart of how many emails we got this week" with ONE dashboard tile drawn
under its reply with real figures; the person can add it to a dashboard (as an unsaved change they then save). Auto
writes only the feed, the one object it already writes for a trial, and flat values; the server lays the tile out
(``services.dashboards.one_tile``), so a small model never writes a document.

``built_tile`` (synchronous, run off the event loop by the handler) for a call made for a person:

1. a workspace owner or admin only (``check_manager``: the draft's own rule), before anything else is read;
2. the label, the feed and the flat values read and checked (``tile_of``), the one-tile document laid out
   (``one_tile_document``);
3. the draft's checks (``check_draft``, the draft's surface): the catalogue, the feed, and whether the workspace may
   have it now; then the title and the sentence, checked as a new dashboard's are;
4. the card checked as the reply's part will be (``dashboard_card.card_part``, the one check, at most 16 KiB among
   its rules): a card the part would drop is refused here, before the trial is spent and before the model is told a
   tile is drawn (a feed whose parameters or ``where`` are long can make it too large). What is handed over is the
   part's own copy, so the saved card is the card the model was told about.

The handler then tries the feed once (``trial.try_feed``, one trial counted against the workspace's hour, as a trial
before a draft is), and ``handed_over`` answers: a feed that failed, is not connected or is unavailable is refused
with core's sentence and nothing is handed over; one that worked (or came back cut off, ``partial``) hands the card
over on ``frontend_data.dashboard_card`` ``{title, described_as, document}``, which becomes the reply's
``dashboard_card@1`` part (``consumers/chatbot/turn_parts.py``). Auto reads what the tile is, the outline of its
shaped data and a sentence; never the document and never a figure (``formatting/dashboard_draft.py`` takes the
frontend data off what the model reads). Nothing is stored but the trial's audit row.

A telemetry feed (PRD-308, 15 Dec 2026; PRD-311 W2 multi-series) is laid out from its shape's kind alone
(``one_tile``), and its outline shows core's own keys of its data, never a label's value or a metric's name
(``telemetry.shaped.feed_data_keys``). Its series chart draws up to ``SERIES_MAX`` (5) series: when the trial
answers 2+ series, ``rebuild_multi_series_tile`` rebuilds the Chart with neutral ``Series 1..N`` labels under D7
(``allow_agent_read=False``) or unattended makers, or sanitized truncated/deduplicated labels when
``allow_agent_read=True`` on interactive human turns, and re-runs both ``check_draft`` and ``_fitting_card`` (16 KiB).
When it answers no series, the card is still handed over, but the model is told the tile is empty (``NO_SERIES``).
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from sqlalchemy.orm import Session

from modules.tools.execution.dashboard_card import CARD_KEY, card_part
from services.a2ui_pages.catalogue import LABEL_MAX, SERIES_MAX
from services.a2ui_pages.kinds import is_plain_text
from services.dashboards.access import check_manager
from services.dashboards.draft import check_draft
from services.dashboards.feed_run import STATUS_OK, STATUS_PARTIAL
from services.dashboards.feeds.definition import KIND_DATASOURCE
from services.dashboards.makers import maker_of
from services.dashboards.one_tile import TileAsked, feed_definition, one_tile_document, tile_of
from services.dashboards.records import checked_described_as, checked_title
from services.dashboards.shapes.check import SERIES as SERIES_SHAPE
from services.dashboards.shapes.outline import outline_of
from services.dashboards.telemetry.agent_datasources import datasource_allows_agent_read
from services.dashboards.telemetry.shaped import SERIES, feed_data_keys
from services.described_pages.labels import label_problem
from services.module_host.module_pages import UNFIT, PageCaller, PageProblem

SHOWN_STATUSES = (STATUS_OK, STATUS_PARTIAL)
FEED_DID_NOT_READ = ("The tile was not shown: {said} Try the feed with platform_try_dashboard_feed to see the outline "
                     "of what came back, correct it, and call platform_show_dashboard_tile again.")
NO_SENTENCE = "the feed did not read."
DRAWN = ("The tile is drawn under your reply with its real figures, which you do not see: do not state a figure. Say "
         "in a sentence what it shows; the person can add it to a dashboard from the card.")
TOO_LARGE_FOR_THE_CHAT = ("The tile is too large to show in the chat, so nothing was tried or shown: narrow the feed "
                          "(fewer parameters, where tests or columns) and call platform_show_dashboard_tile again, or "
                          "draft a dashboard with platform_draft_dashboard instead.")
CUT_OFF = (" The app's answer looked cut off, so the figure may be short of the whole: say so in your reply.")
PARTIAL_SAID = " The figure may not be the whole: {said} Say so in your reply."
NO_SERIES = ("The tile is under your reply, but the query answered no series, so the tile is empty: tell the person "
             "so, and that if they expected figures, to check the metric name and the labels in the query. Do not "
             "state a figure; the person can still add it to a dashboard from the card.")
MORE_THAN_ONE_SERIES = ("The tile was not shown: the query answered {count} series, and one tile in the chat draws one "
                        "series. Make the query answer one (an aggregate such as sum(...), or one label value the "
                        "person named) and call platform_show_dashboard_tile again, or draft a dashboard with "
                        "platform_draft_dashboard, whose Chart binds each series.")
TOP_SERIES_NOTE = " Showing the first {shown} of {total} series."


@dataclass(frozen=True)
class BuiltTile:
    """The tile laid out and checked: its label, the person's sentence, the checked one-tile document, the feed's
    definition to try, the component it is drawn as, its shape and its source's kind."""

    label: str
    described_as: Optional[str]
    document: Mapping[str, Any] = field(repr=False)
    feed: Mapping[str, Any] = field(repr=False)
    shown_as: str = ""
    shape: Mapping[str, Any] = field(default_factory=dict, repr=False)
    source_kind: str = ""
    asked: Optional[TileAsked] = field(default=None, repr=False)


def _drawn_as(document: Mapping[str, Any], key: str) -> str:
    """The component the tile ``key`` of ``document`` is drawn as."""
    components = document.get("createSurface", {}).get("components", [])
    return next((part.get("component", "") for part in components if part.get("id") == key), "")


def _fitting_card(title: str, described_as: Optional[str], document: Mapping[str, Any]) -> Dict[str, Any]:
    """Step 4 of the module docstring: the card as the reply's part will hold it, or ``PageProblem`` (422) with
    ``TOO_LARGE_FOR_THE_CHAT`` when the part's check would drop it."""
    part = card_part({"title": title, "described_as": described_as, "document": document})
    if part is None:
        raise PageProblem(UNFIT, TOO_LARGE_FOR_THE_CHAT)
    return part


def built_tile(db: Session, caller: PageCaller, params: Mapping[str, Any]) -> BuiltTile:
    """Steps 1 to 4 of the module docstring. 403 or 422 as ``PageProblem``; writes nothing."""
    check_manager(caller)
    asked = tile_of(params)
    checked = check_draft(db, caller, one_tile_document(asked), None)
    card = _fitting_card(checked_title(asked.label), checked_described_as(asked.described_as), checked.document)
    return BuiltTile(label=card["title"], described_as=card["described_as"], document=card["document"],
                     feed=feed_definition(asked.feed), shown_as=_drawn_as(card["document"], asked.key),
                     shape=dict(asked.feed.shape), source_kind=asked.feed.kind, asked=asked)


def _clean_series_label(raw: Any, index: int) -> str:
    fallback = f"Series {index + 1}"
    if not isinstance(raw, str):
        return fallback
    safe = raw.encode("utf-8", "ignore").decode("utf-8")
    no_ctrl = "".join(" " if unicodedata.category(ch) == "Cc" else ch for ch in safe)
    cleaned = " ".join(no_ctrl.split())[:LABEL_MAX].rstrip()
    if not cleaned or not is_plain_text(cleaned) or label_problem(cleaned) is not None:
        return fallback
    return cleaned


def _deduplicate_label(candidate: str, seen: set[str]) -> str:
    if candidate not in seen:
        seen.add(candidate)
        return candidate
    suffix_num = 2
    while True:
        suffix = f" ({suffix_num})"
        head = candidate[: max(1, LABEL_MAX - len(suffix))].rstrip()
        numbered = f"{head}{suffix}"
        if numbered not in seen:
            seen.add(numbered)
            return numbered
        suffix_num += 1


def telemetry_series_labels(
    raw_series: Sequence[Any],
    *,
    allow_real_labels: bool,
    fallback_label: str,
) -> Tuple[str, ...]:
    """Up to ``SERIES_MAX`` chart series labels: neutral ``Series 1..N`` under D7/maker, clean truncated labels when
    ``allow_real_labels`` is True (PRD-311 Wave 2)."""
    capped = list(raw_series[:SERIES_MAX])
    if len(capped) <= 1:
        return (fallback_label,)
    if not allow_real_labels:
        return tuple(f"Series {idx + 1}" for idx in range(len(capped)))
    seen: set[str] = set()
    labels: List[str] = []
    for idx, item in enumerate(capped):
        raw_label = item.get("label") if isinstance(item, Mapping) else None
        labels.append(_deduplicate_label(_clean_series_label(raw_label, idx), seen))
    return tuple(labels)


def rebuild_multi_series_tile(
    db: Session,
    caller: PageCaller,
    built: BuiltTile,
    raw_series: Sequence[Any],
) -> BuiltTile:
    """Rebuild a telemetry series tile for 2..``SERIES_MAX`` series and re-run ``check_draft`` + ``_fitting_card``."""
    if built.asked is None or len(raw_series) <= 1:
        return built
    source = built.feed.get("source") if isinstance(built.feed, Mapping) else None
    connection_id = source.get("connection_id") if isinstance(source, Mapping) else None
    allow_real = maker_of(caller) is None and datasource_allows_agent_read(db, caller.workspace_id, connection_id)
    labels = telemetry_series_labels(raw_series, allow_real_labels=allow_real, fallback_label=built.label)
    checked = check_draft(db, caller, one_tile_document(built.asked, series_labels=labels), None)
    card = _fitting_card(built.label, built.described_as, checked.document)
    return BuiltTile(
        label=card["title"],
        described_as=card["described_as"],
        document=card["document"],
        feed=built.feed,
        shown_as=_drawn_as(card["document"], built.asked.key),
        shape=built.shape,
        source_kind=built.source_kind,
        asked=built.asked,
    )


def _refused(trial: Mapping[str, Any]) -> Dict[str, Any]:
    said = trial.get("error") if isinstance(trial.get("error"), str) and trial.get("error") else NO_SENTENCE
    return {"success": False, "error": FEED_DID_NOT_READ.format(said=said)}


def _series_count(built: BuiltTile, data: Any) -> Optional[int]:
    """How many series a telemetry series feed's trial answered (0 when it answered none); None for any other
    feed."""
    if built.source_kind != KIND_DATASOURCE or built.shape.get("kind") != SERIES_SHAPE:
        return None
    series = data.get(SERIES) if isinstance(data, Mapping) else None
    return len(series) if isinstance(series, list) else 0


def _partial_said(trial: Mapping[str, Any]) -> str:
    """What the model is told of a partial trial: the feed's own sentence when it gave one (rows not counted, rows
    dated in the future, a first page, a capped count), else that the answer looked cut off."""
    said = trial.get("error")
    return PARTIAL_SAID.format(said=said) if isinstance(said, str) and said else CUT_OFF


def handed_over(built: BuiltTile, trial: Mapping[str, Any]) -> Dict[str, Any]:
    """The tool's answer after the trial (module docstring): refused when the feed did not read; else the card on
    the frontend data, with what the model may read beside it (the outline of the shaped data, never a value)."""
    status = trial.get("status")
    if status not in SHOWN_STATUSES:
        return _refused(trial)
    data = trial.get("data")
    count = _series_count(built, data)
    outline = outline_of(data, feed_data_keys(built.source_kind, built.shape)) if data is not None else None
    message = (NO_SERIES if count == 0 else DRAWN) + (_partial_said(trial) if status == STATUS_PARTIAL else "")
    if count is not None and count > SERIES_MAX:
        message += TOP_SERIES_NOTE.format(shown=SERIES_MAX, total=count)
    card = {"title": built.label, "described_as": built.described_as, "document": built.document}
    return {"success": True, "status": status, "shown_as": built.shown_as, "label": built.label,
            "data_outline": outline, "message": message, "frontend_data": {CARD_KEY: card}}


__all__ = [
    "BuiltTile", "CUT_OFF", "PARTIAL_SAID", "DRAWN", "FEED_DID_NOT_READ", "MORE_THAN_ONE_SERIES", "NO_SERIES", "TOO_LARGE_FOR_THE_CHAT",
    "TOP_SERIES_NOTE", "built_tile", "handed_over", "rebuild_multi_series_tile", "telemetry_series_labels",
]
