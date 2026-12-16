"""PRD-300 (the owner's decision of 13 Dec 2026): ``platform_show_dashboard_tile``, one tile in Auto's chat. No database.

Auto answers with ONE dashboard tile drawn under its reply with real figures; the person can add it to a dashboard.
Auto writes the feed and flat values; the server lays the tile out (``services.dashboards.one_tile``), runs the
draft's checks, tries the feed once and hands the card over. Pinned here:

* each kind of shape is laid out as its tile, bound to the feed's shaped data, and the result passes the real page
  check and the real feeds check; the label is the tile's id and the feed's key;
* every refusal of the flat values is one sentence, before anything is checked or tried; a feed sent as JSON text
  is read as the feed;
* with the draft's checks kept to the database-free part and the trial replaced: a manager's call hands over the
  card ``{title, described_as, document}`` on ``frontend_data.dashboard_card`` after one trial of the feed; a partial
  trial is handed over with its sentence; a failed, not connected or unavailable one hands nothing over; a viewer,
  an editor and a call made for nobody are refused before anything is checked or tried; a failure is logged and a
  plain sentence; switched off, it is refused; a card the reply's part would drop (too large for the chat) is
  refused before the trial with a sentence the model can act on, and a card that fits is handed over exactly as the
  part will save it;
* the model reads what the tile is and the outline of its data, never the document, the card or a figure; the
  ``tool-data`` frame does not carry the card (it is a part of the reply);
* the tool is registered with flat parameters but the feed, and wired into the lists the other dashboard tools are
  (handler, driver-aware, refused in a room, never offered to a server key), but neither refused on a question (it
  is an answer) nor on the Dashboards page's manifest (that page cannot draw a reply's card);
* the guide, the sources tool and the trial tool name it, and the guide's rules still reach the model whole;
* a telemetry feed (15 Dec 2026): a trial that answers more than one series is refused after it with the count and
  never a label, and nothing is handed over; one series is handed over, and its outline shows core's own keys of the
  data, never a series' label, a metric's name or a log line, even ones that look like keys; one that answers no
  series is handed over saying the tile is empty, never that it is drawn with its real figures; an alert is refused
  before anything is checked or tried.
"""
from __future__ import annotations

import asyncio
import copy
import json
import logging
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from config import config
from modules.tools.discovery import actions_dashboards, dashboard_guide, dashboard_tile
from modules.tools.discovery import handlers_dashboards as handlers
from modules.tools.discovery.dashboard_guide_parts import GUIDE_INDEX, part_lines
from modules.tools.formatting.result_formatter import ToolResultFormatter
from services.a2ui_pages.catalogue import CHART_KINDS, DASHBOARD
from services.a2ui_pages.document import checked_page, components_of
from services.dashboards import one_tile
from services.dashboards.access import NOT_A_MANAGER
from services.dashboards.checks import CheckedVersion
from services.dashboards.draft import DRAFT_SURFACE_ID
from services.dashboards.feeds.definition import checked_feeds
from services.module_host.module_pages import PageProblem

TOOL = "platform_show_dashboard_tile"
WORKSPACE = uuid.UUID(int=14)
LABEL, SAID = "Orders this week", "Show me a chart of how many orders we got this week."
KEY = "orders_this_week"
SOURCE = {"kind": "tool", "app": "SHOP", "action": "SHOP_LIST_ORDERS",
          "params": {"created_at_min": {"time": "start_of_week"}}}
COUNT = {"kind": "count", "rows": "/orders"}
COMPARED = {**COUNT, "compare": {"field": "/created_at", "bucket": "week"}}
SERIES = {"kind": "series", "rows": "/orders", "x": {"field": "/created_at", "bucket": "day"}, "y": {"agg": "count"}}
TOP = {"kind": "top", "rows": "/orders", "by": "/customer/full_name", "y": {"agg": "sum", "field": "/total"},
       "limit": 5}
QUEUE = {"kind": "table", "rows": "/orders", "limit": 10,
         "columns": [{"key": "title", "field": "/number"}, {"key": "status", "field": "/status"},
                     {"key": "time", "field": "/updated_at"}]}
TABLE = {"kind": "table", "rows": "/orders", "limit": 10,
         "columns": [{"key": "number", "field": "/number"}, {"key": "placed_at", "field": "/created_at"}]}
OK = {"status": "ok", "data": {"points": [{"x": "2026-12-07", "y": 41}]}, "outline": {"orders": {"list": 41}},
      "error": None, "took_ms": 9, "keys_hidden": False}


def _feed(shape):
    return {"source": copy.deepcopy(SOURCE), "shape": copy.deepcopy(shape)}


def _params(shape=SERIES, **extra):
    return {"label": LABEL, "feed": _feed(shape), "described_as": SAID, "_driving_user_id": 3, **extra}


def _run(coro):
    return asyncio.run(coro)


def _laid_out(shape, **extra):
    """The one-tile document for ``shape``, through the real page check and feeds check: its tile and feeds."""
    document = one_tile.one_tile_document(one_tile.tile_of(_params(shape, **extra)))
    page = checked_page(document, kind=DASHBOARD, surface_id=DRAFT_SURFACE_ID)
    feeds = checked_feeds(page.feeds)
    tiles = [part for part in components_of(page.document) if part["id"] != "root"]
    assert len(tiles) == 1 and [feed.key for feed in feeds] == [KEY]
    return tiles[0], document


def _bound(name):
    return {"@path": f"/feeds/{KEY}/data/{name}"}


@pytest.fixture
def switched_on(monkeypatch):
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)


@pytest.fixture
def owner(monkeypatch):
    monkeypatch.setattr(handlers, "role_of_user", lambda db, ws, user_id, super_admin: "owner")


@pytest.fixture
def checks(monkeypatch):
    """The draft's checks kept to what needs no database (the page and the feeds' structure); each kept."""
    seen = []

    def check_draft(db, caller, document, dashboard_id=None):
        seen.append((copy.deepcopy(document), dashboard_id, caller.role))
        page = checked_page(document, kind=DASHBOARD, surface_id=DRAFT_SURFACE_ID)
        return CheckedVersion(document=page.document, feeds=checked_feeds(page.feeds))

    monkeypatch.setattr(dashboard_tile, "check_draft", check_draft)
    return seen


@pytest.fixture
def trial(monkeypatch):
    """The trial replaced: it answers ``trial.answer`` and keeps what it was asked to try."""
    state = SimpleNamespace(answer=OK, tried=[])

    async def try_feed(caller, definition, *, db_work, ctx=None, executor=None, now=None):
        state.tried.append((caller.role, copy.deepcopy(definition), ctx))
        return state.answer

    monkeypatch.setattr(handlers, "try_feed", try_feed)
    return state


def _show(**params):
    return _run(handlers.show_dashboard_tile_tool(MagicMock(), WORKSPACE, _params(**params)))


# ── the tile each shape is drawn as ───────────────────────────────────────────

def test_a_count_is_a_figure():
    tile, _ = _laid_out(COUNT)
    assert tile == {"id": KEY, "component": "Stat", "label": LABEL, "value": _bound("value"),
                    "format": {"style": "number", "digits": 0}, "feed": KEY}


def test_a_compared_figure_shows_its_change_and_money_its_currency():
    tile, _ = _laid_out(COMPARED, currency="EUR")
    assert tile["change"] == _bound("change")
    assert tile["format"] == {"style": "currency", "currency": "EUR", "digits": 2}


def test_a_figure_with_a_target_is_a_progress():
    tile, _ = _laid_out(COUNT, target=100)
    assert (tile["component"], tile["value"], tile["of"]) == ("Progress", _bound("value"), 100)


@pytest.mark.parametrize("kind, drawn", [(None, "bar"), ("line", "line"), ("parts", "parts")])
def test_a_series_is_a_chart_of_its_kind(kind, drawn):
    tile, _ = _laid_out(SERIES, **({"kind": kind} if kind else {}))
    assert (tile["component"], tile["kind"]) == ("Chart", drawn)
    assert tile["series"] == [{"label": LABEL, "points": _bound("points")}] and "width" not in tile


def test_a_top_is_a_table_of_the_by_and_the_agg():
    tile, _ = _laid_out(TOP)
    assert tile["component"] == "Table" and tile["rows"] == _bound("rows") and tile["limit"] == 5
    assert tile["columns"] == [{"key": "key", "label": "Full name"}, {"key": "value", "label": "Total"}]


def test_a_table_keyed_as_a_lists_items_is_a_list():
    tile, _ = _laid_out(QUEUE)
    assert tile == {"id": KEY, "component": "List", "label": LABEL, "items": _bound("rows"), "limit": 10,
                    "feed": KEY}


def test_any_other_table_is_a_table_with_its_times_as_datetimes():
    tile, _ = _laid_out(TABLE)
    assert tile["columns"] == [{"key": "number", "label": "Number"},
                               {"key": "placed_at", "label": "Placed at", "format": {"style": "datetime"}}]


def test_the_document_is_one_tile_and_one_feed_with_no_data_model():
    _, document = _laid_out(SERIES)
    create = document["createSurface"]
    assert [part["id"] for part in create["components"]] == ["root", KEY]
    assert create["components"][0] == {"id": "root", "component": "Stack", "children": [KEY]}
    assert create["metadata"]["extensions"]["app_automatos_feeds"] == {
        KEY: {"source": SOURCE, "shape": SERIES, "every": 3600}}
    assert "dataModel" not in json.dumps(document)


@pytest.mark.parametrize("label, key", [
    ("Emails received this week", "emails_received_this_week"), ("7 day orders", "t_7_day_orders"),
    ("Café orders", "cafe_orders"), ("!!!", "tile"), ("Root", "tile"),
    ("A very long label for a tile that goes on and on", "a_very_long_label_for_a_tile_tha")])
def test_the_label_is_the_tiles_key(label, key):
    assert one_tile.tile_key(label) == key


# ── refusals ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("change, sentence", [
    ({"label": None}, one_tile.BAD_LABEL), ({"label": "   "}, one_tile.BAD_LABEL),
    ({"label": "x" * 61}, one_tile.BAD_LABEL),
    ({"kind": "spiral"}, one_tile.BAD_KIND),
    ({"feed": _feed(COUNT), "kind": "line"}, one_tile.KIND_NOT_A_SERIES),
    ({"target": 10}, one_tile.TARGET_NOT_A_FIGURE),
    ({"feed": _feed(COUNT), "target": 0}, one_tile.BAD_TARGET),
    ({"feed": _feed(COUNT), "target": True}, one_tile.BAD_TARGET),
    ({"feed": _feed(COUNT), "target": "10"}, one_tile.BAD_TARGET),
    ({"currency": "eur"}, one_tile.BAD_CURRENCY),
    ({"feed": _feed(TABLE), "currency": "EUR"}, one_tile.CURRENCY_NOT_TAKEN)])
def test_each_refusal_is_one_sentence(change, sentence):
    with pytest.raises(PageProblem) as refused:
        one_tile.tile_of({**_params(), **change})
    assert (refused.value.status, refused.value.message) == (422, sentence)


@pytest.mark.parametrize("feed", [None, "a feed", [1, 2], {"source": SOURCE}])
def test_a_feed_that_is_not_one_is_refused_with_the_feeds_own_sentence(feed):
    with pytest.raises(PageProblem) as refused:
        one_tile.tile_of({**_params(), "feed": feed})
    assert refused.value.status == 422 and f"'{KEY}'" in refused.value.message


def test_a_feed_sent_as_json_text_is_read_as_the_feed():
    from modules.tools.execution.params_text import decodes_nested_params

    seen = {}

    async def execute(self, name, params, *args, **kwargs):
        seen.update(name=name, params=params)
        return {"success": True}

    _run(decodes_nested_params(execute)(None, TOOL, {"label": LABEL, "feed": json.dumps(_feed(SERIES))}))
    assert seen["params"] == {"label": LABEL, "feed": _feed(SERIES)}


# ── the handler ───────────────────────────────────────────────────────────────

def test_a_managers_call_hands_the_card_over_after_one_trial(switched_on, owner, checks, trial):
    answer = _show()

    assert answer["success"] is True, answer
    card = answer["frontend_data"]["dashboard_card"]
    assert (card["title"], card["described_as"]) == (LABEL, SAID)
    assert card["document"]["createSurface"]["surfaceId"] == DRAFT_SURFACE_ID
    assert [part["component"] for part in card["document"]["createSurface"]["components"]] == ["Stack", "Chart"]
    assert [(dashboard_id, role) for _doc, dashboard_id, role in checks] == [(None, "owner")]
    assert trial.tried == [("owner", {"source": SOURCE, "shape": SERIES, "every": 3600}, None)]
    assert (answer["status"], answer["shown_as"], answer["label"]) == ("ok", "Chart", LABEL)
    assert answer["message"] == dashboard_tile.DRAWN


def test_the_model_reads_the_outline_never_the_document_the_card_or_a_figure(switched_on, owner, checks, trial):
    answer = _show()

    for tool in (TOOL, "platform_execute"):
        text = ToolResultFormatter.format_for_llm(answer, tool)
        assert "do not state a figure" in text and "points" in text
        for hidden in ("createSurface", "frontend_data", "dashboard_card", "41", "2026-12-07"):
            assert hidden not in text, (tool, hidden)


def test_the_tool_data_frame_does_not_carry_the_card(switched_on, owner, checks, trial):
    data = ToolResultFormatter.format_for_frontend(_show(), TOOL)
    assert not (isinstance(data, dict) and ({"dashboard_card", "dashboard_draft"} & set(data)))


def test_a_partial_trial_is_handed_over_with_its_sentence(switched_on, owner, checks, trial):
    trial.answer = {**OK, "status": "partial"}
    answer = _show()
    assert answer["success"] is True and answer["message"].endswith(dashboard_tile.CUT_OFF)


@pytest.mark.parametrize("status", ["failed", "not_connected", "unavailable"])
def test_a_feed_that_did_not_read_hands_nothing_over(switched_on, owner, checks, trial, status):
    trial.answer = {**OK, "status": status, "data": None, "error": "The shop app is not connected."}
    answer = _show()
    assert answer == {"success": False, "error": dashboard_tile.FEED_DID_NOT_READ.format(
        said="The shop app is not connected.")}


def test_a_refused_trial_is_its_sentence(switched_on, owner, checks, monkeypatch):
    async def try_feed(*args, **kwargs):
        raise PageProblem(429, "This workspace has tried 60 feeds in the last hour.")

    monkeypatch.setattr(handlers, "try_feed", try_feed)
    assert _show() == {"success": False, "error": "This workspace has tried 60 feeds in the last hour."}


def test_a_refused_value_is_its_sentence_and_nothing_is_checked_or_tried(switched_on, owner, checks, trial):
    assert _show(kind="spiral") == {"success": False, "error": one_tile.BAD_KIND}
    assert checks == [] and trial.tried == []


def test_a_card_too_large_for_the_chat_is_refused_before_the_trial(switched_on, owner, checks, trial):
    params = _params()
    params["feed"]["source"]["params"] = {"query": "x" * (17 * 1024)}   # a long parameter: the card passes 16 KiB

    answer = _run(handlers.show_dashboard_tile_tool(MagicMock(), WORKSPACE, params))

    assert answer == {"success": False, "error": dashboard_tile.TOO_LARGE_FOR_THE_CHAT}
    assert len(checks) == 1 and trial.tried == []                       # checked as a draft, never tried
    assert "platform_draft_dashboard" in dashboard_tile.TOO_LARGE_FOR_THE_CHAT


def test_a_card_that_fits_is_handed_over_exactly_as_the_part_saves_it(switched_on, owner, checks, trial):
    from consumers.chatbot.turn_parts import dashboard_card_part
    from modules.tools.execution.dashboard_card import card_part

    answer = _show()
    card = answer["frontend_data"]["dashboard_card"]

    assert card_part(card) == {"type": "dashboard_card@1", **card}
    assert dashboard_card_part(TOOL, answer) == {"type": "dashboard_card@1", **card}
    assert len(trial.tried) == 1


@pytest.mark.parametrize("role", ["viewer", "editor", None])
def test_anyone_but_a_manager_is_refused_before_anything_is_checked_or_tried(switched_on, checks, trial,
                                                                               monkeypatch, role):
    monkeypatch.setattr(handlers, "role_of_user", lambda db, ws, user_id, super_admin: role)
    params = _params()
    if role is None:
        params.pop("_driving_user_id")
    assert _run(handlers.show_dashboard_tile_tool(MagicMock(), WORKSPACE, params)) == {
        "success": False, "error": NOT_A_MANAGER}
    assert checks == [] and trial.tried == []


def test_a_failure_is_logged_and_a_plain_sentence(switched_on, owner, trial, monkeypatch, caplog):
    monkeypatch.setattr(dashboard_tile, "check_draft", lambda *a: 1 / 0)
    with caplog.at_level(logging.ERROR):
        answer = _show()
    assert answer == {"success": False, "error": handlers.NOT_SHOWN}
    assert "dashboard tile failed" in caplog.text and trial.tried == []


def test_while_dashboards_are_off_it_is_refused(monkeypatch):
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", False)
    assert _show() == {"success": False, "error": handlers.SWITCHED_OFF}


# ── a telemetry feed (15 Dec 2026) ───────────────────────────────────────────

LIVE_SOURCE = {"kind": "datasource", "connection_id": "11111111-1111-1111-1111-111111111111",
               "engine": "loki", "query": "sum by (app) (count_over_time({app=\"shop\"}[5m]))"}
LOOKS_LIKE_KEYS = ("checkout_service", "payment_errors_total", "customer_email")


def _live_params(shape, **feed_extra):
    return {"label": LABEL, "feed": {"source": copy.deepcopy(LIVE_SOURCE), "shape": shape, **feed_extra},
            "_driving_user_id": 3}


def _show_live(shape, **feed_extra):
    return _run(handlers.show_dashboard_tile_tool(MagicMock(), WORKSPACE, _live_params(shape, **feed_extra)))


def _series(count):
    return {"series": [{"label": f"{LOOKS_LIKE_KEYS[n % 3]}_{n}", "points": [{"x": "2026-12-15T10:00:00+00:00",
                                                                             "y": 4321}]}
                       for n in range(count)]}


def test_a_trial_that_answers_multiple_series_draws_multi_series_with_d7_neutral_labels(switched_on, owner, checks, trial):
    trial.answer = {**OK, "data": _series(3)}

    answer = _show_live({"kind": "series"})

    assert answer["success"] is True and answer["shown_as"] == "Chart"
    tile = answer["frontend_data"]["dashboard_card"]["document"]["createSurface"]["components"][1]
    assert len(tile["series"]) == 3
    assert [s["points"] for s in tile["series"]] == [_bound(f"series/{i}/points") for i in range(3)]
    assert [s["label"] for s in tile["series"]] == ["Series 1", "Series 2", "Series 3"]
    assert all(word not in json.dumps(answer["data_outline"]) for word in LOOKS_LIKE_KEYS)
    assert all(word not in answer["message"] for word in LOOKS_LIKE_KEYS)

    # More than SERIES_MAX (5) series caps at 5 and notes the cap without leaking label names
    trial.answer = {**OK, "data": _series(7)}
    capped = _show_live({"kind": "series"})
    assert capped["success"] is True
    capped_tile = capped["frontend_data"]["dashboard_card"]["document"]["createSurface"]["components"][1]
    assert len(capped_tile["series"]) == 5
    assert dashboard_tile.TOP_SERIES_NOTE.format(shown=5, total=7) in capped["message"]
    assert all(word not in capped["message"] for word in LOOKS_LIKE_KEYS)


def test_a_trial_that_answers_no_series_is_handed_over_saying_the_tile_is_empty(switched_on, owner, checks, trial):
    trial.answer = {**OK, "data": _series(0)}

    answer = _show_live({"kind": "series"})

    assert answer["success"] is True and answer["message"] == dashboard_tile.NO_SERIES
    assert "frontend_data" in answer and "real figures" not in answer["message"]
    assert "no series" in answer["message"] and "metric name" in answer["message"]
    trial.answer = {**OK, "status": "partial", "data": _series(0)}
    assert _show_live({"kind": "series"})["message"] == dashboard_tile.NO_SERIES + dashboard_tile.CUT_OFF


def test_one_series_is_handed_over_as_a_line_of_its_first_series(switched_on, owner, checks, trial):
    trial.answer = {**OK, "data": _series(1)}

    answer = _show_live({"kind": "series"})

    assert answer["success"] is True and answer["shown_as"] == "Chart"
    tile = answer["frontend_data"]["dashboard_card"]["document"]["createSurface"]["components"][1]
    assert tile["kind"] == "line" and tile["series"][0]["points"] == _bound("series/0/points")
    assert answer["message"] == dashboard_tile.DRAWN
    assert answer["data_outline"] == {"series": {"list": 1, "first": {
        "label": "text", "points": {"list": 1, "first": {"x": "text", "y": "number"}}}}}


@pytest.mark.parametrize("data", [
    {"rows": [{"timestamp": "2026-12-15T10:00:00+00:00", "level": "error", "app": "checkout_service",
               "message": "payment_errors_total"}], "total": 1},
    {"rows": [{"metric": "payment_errors_total", "label": "customer_email=checkout_service", "value": 2}],
     "total": 1}], ids=["log", "metric"])
def test_a_telemetry_outline_shows_cores_keys_never_a_label_a_metric_or_a_message(switched_on, owner, checks, trial,
                                                                                   data):
    trial.answer = {**OK, "data": data}

    answer = _show_live({"kind": "table"})
    text = json.dumps(answer["data_outline"])

    assert answer["success"] is True and set(answer["data_outline"]) == {"rows", "total"}
    assert set(answer["data_outline"]["rows"]["first"]) == set(data["rows"][0])
    assert all(word not in text for word in LOOKS_LIKE_KEYS)


def test_the_trials_outline_of_a_telemetry_feed_names_its_keys_and_no_value():
    told = handlers.outlined({"status": "ok", "data": _series(2), "outline": None, "error": None, "took_ms": 3},
                             {"kind": "series"}, "datasource")

    assert told["data_outline"] == {"series": {"list": 2, "first": {
        "label": "text", "points": {"list": 1, "first": {"x": "text", "y": "number"}}}}}
    assert all(word not in json.dumps(told) for word in (*LOOKS_LIKE_KEYS, "4321"))
    assert handlers.outlined({"status": "ok", "data": _series(1), "outline": None, "error": None, "took_ms": 3},
                             {"kind": "series"})["data_outline"] == {"map": 1, "each": {"list": 1, "first": {
                                 "label": "text", "points": {"list": 1, "first": {"x": "text", "y": "number"}}}}}


def test_an_alert_on_a_chat_tile_is_refused_before_anything_is_checked_or_tried(switched_on, owner, checks, trial):
    from services.dashboards.one_tile_telemetry import ALERT_NOT_IN_THE_CHAT

    answer = _show_live({"kind": "series"}, alert={"op": "gt", "value": 80, "for_seconds": 60})

    assert answer == {"success": False, "error": ALERT_NOT_IN_THE_CHAT} and checks == [] and trial.tried == []


def test_a_telemetry_feed_is_tried_with_its_thresholds(switched_on, owner, checks, trial):
    trial.answer = {**OK, "data": _series(1)}

    _show_live({"kind": "series"}, thresholds={"warn": 5, "critical": 9})

    assert trial.tried[0][1]["thresholds"] == {"warn": 5.0, "critical": 9.0}


# ── registered and listed ─────────────────────────────────────────────────────

def _definition(name=TOOL):
    from modules.tools.discovery import get_action_registry

    return get_action_registry().get(name)


def test_the_tool_is_registered_with_flat_parameters_but_the_feed():
    definition = _definition()
    properties = definition.parameters["properties"]

    assert definition.parameters["required"] == ["label", "feed"]
    assert set(properties) == {"label", "feed", "kind", "target", "ring", "currency", "described_as"}
    assert [name for name, prop in properties.items() if prop["type"] in ("object", "array")] == ["feed"]
    assert properties["kind"]["enum"] == list(CHART_KINDS)
    assert (definition.permission_level, definition.admin_only, definition.requires_confirmation) == (
        "write", False, False)
    assert definition.category == "dashboards" and definition.promoted is False


def test_it_is_offered_only_while_dashboards_are_on(monkeypatch):
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", False)
    assert not _definition().is_available()
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    assert _definition().is_available()


def test_it_is_wired_into_the_lists_the_draft_is_but_two():
    from core.page_manifest import get_page
    from core.security.server_key_excluded import A_PERSON_ONLY, EXCLUDED
    from modules.tools.discovery.platform_executor import PLATFORM_HANDLERS, _DRIVER_AWARE_ACTIONS
    from modules.tools.discovery.question_turns import REFUSED_ON_A_QUESTION
    from modules.tools.discovery.room_reads import KEPT_FOR_LATER_RUNS, ROOM_CLASSES

    assert PLATFORM_HANDLERS[TOOL] is handlers.show_dashboard_tile_tool
    assert TOOL in _DRIVER_AWARE_ACTIONS and TOOL in KEPT_FOR_LATER_RUNS
    assert [label for label, members in ROOM_CLASSES.items() if TOOL in members] == [
        label for label, members in ROOM_CLASSES.items() if "platform_draft_dashboard" in members]
    assert EXCLUDED[TOOL] == A_PERSON_ONLY
    # Deliberately not: a question such as "how many orders this week?" is answered with the tile, and the
    # Dashboards page cannot draw a reply's card (Auto drafts there).
    assert TOOL not in REFUSED_ON_A_QUESTION
    assert TOOL not in get_page("dashboards").actions


def test_its_description_says_one_tile_no_document_no_figure_and_where_not():
    said = _definition().description
    for phrase in ("ONE dashboard tile", "never write a document", "never state one", "Not on a call",
                   "platform_draft_dashboard", "platform_try_dashboard_feed"):
        assert phrase in said, phrase
    for product in ("gmail", "google", "shopify", "slack", "stripe"):
        assert product not in " ".join([said, *_definition().examples]).lower()


# ── the guide and the other tools name it ─────────────────────────────────────

def test_the_guide_the_sources_and_the_trial_name_it():
    assert dashboard_guide.TILE_RULE in part_lines("rules") and TOOL in dashboard_guide.TILE_RULE
    assert TOOL in GUIDE_INDEX[0]
    for name in ("platform_list_dashboard_sources", "platform_try_dashboard_feed"):
        assert actions_dashboards.OR_ONE_TILE in _definition(name).description, name


def test_the_rules_part_still_reaches_the_model_whole(switched_on):
    from tests.test_prd300_auto_reads_the_whole_guide import _reaches_whole

    answer = _run(handlers.read_dashboard_tool(MagicMock(), WORKSPACE, {"part": "rules"}))

    assert answer["success"] is True and dashboard_guide.TILE_RULE in answer["lines"]
    assert "page" not in answer and _reaches_whole(answer)
