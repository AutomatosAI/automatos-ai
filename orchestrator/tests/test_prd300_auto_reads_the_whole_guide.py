"""PRD-300 (12 Dec 2026): Auto reads the whole dashboard guide, and an app's read actions, as the model reads them.

On a real model the owner asked Auto for three dashboards and got no draft: each feed was refused on its form
(``"app"`` beside ``source``, ``every: "1h"``, a field path without ``/``), and Auto said the rules it could read were
cut off before the chart section. ``platform_read_dashboard`` answered the list with the whole guide (the A2UI catalog
document, the catalogue in words, 30 rules and the worked example), about 19,000 tokens, and a chat turn keeps 2,000
of one tool's answer: the model read the list and the start of the catalog document. An app's listing was cut the
same way (5,597 tokens to 2,000).

Here, as in F442's test, what the model reads is the real formatter's text cut to the chat's real budget
(``CHAT_TOOL_TOKENS``, read from ``ToolLoopExecutor``; ``TOOL_RESULT_TOKEN_BUDGET``, the chat service's), through the
dispatcher ``platform_execute`` and by the tool's own name:

* each part of the real guide (page, rules, components, example) is one answer, and it is whole; together they hold
  every rule, every word of every component a dashboard can place, and the example, which passes the page check and
  the feeds check; the list carries the index of the parts and no catalog document;
* a long list of dashboards, and a dashboard whose document does not fit beside its record, are read whole page by
  page by following ``next_offset``, and the pieces put together are the document; a piece too long to show alone
  is named and left out, and the next offset moves on;
* an app listing shaped like a real one (40 read actions, each with its parameters and fields) is read whole, page
  by page, without them, and naming one action whole gives them;
* the sources with no app (core's reads, 60 connected apps, three modules of four record types) are read whole page
  by page, every read, app and record type once, and a short listing is unchanged;
* a source's key written beside ``source`` is refused with a sentence that says it belongs inside ``source`` and
  shows the form; a shape's key, a key of a part of a shape and a shape's kind (each from the shape checker's own
  lists) are told they belong inside ``shape``; the trial's ``feed`` description spells the three forms, ``every`` in whole seconds from the
  setting and the constants, and that a field path starts with ``/``; the read, draft and save descriptions name the
  parts.
* telemetry (15 Dec 2026): every part is measured with live telemetry on and off; the rules part names the telemetry
  source, and says a tool or datasource feed has every, only while it is on; a telemetry datasource's outline (200 metric names) is read whole page by page, how to
  write and bind its feed first.

No database, model or network.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import uuid
from unittest.mock import MagicMock

import pytest

from config import config
from consumers.chatbot.tool_cut import TOOL_RESULT_TOKEN_BUDGET
from core.context_guard import count_tokens, truncate_to_token_budget
from modules.tools.discovery import actions_dashboards, dashboard_guide, dashboard_reads
from modules.tools.discovery import dashboard_guide_telemetry as guide_telemetry
from modules.tools.discovery import handlers_dashboard_sources as sources
from modules.tools.discovery import handlers_dashboards as handlers
from modules.tools.discovery.dashboard_guide_parts import GUIDE_INDEX, PARTS, part_lines
from modules.tools.discovery.fitted_answers import BAD_OFFSET, fits
from modules.tools.execution.tool_loop import ToolLoopExecutor
from modules.tools.formatting.board_page import PAGE_TOKENS
from modules.tools.formatting.result_formatter import ToolResultFormatter
from services.a2ui_pages.catalogue import (
    DASHBOARD, FEED_COMPONENTS, LAYOUT_COMPONENTS, RECORD_COMPONENTS, RULES, catalog_document, describe_catalogue,
)
from services.a2ui_pages.document import checked_page, dashboard_surface_id
from services.dashboards.feeds.action_fields import input_listing, output_listing
from services.dashboards.feeds.definition import (
    EVERY_DEFAULT_SECONDS, EVERY_MAX_SECONDS, KIND_AUTOMATOS, KIND_DATASOURCE, KIND_MODULE, KIND_TOOL, MISPLACED_KEY,
    MISPLACED_PART_KEY, MISPLACED_SHAPE_KEY, MISPLACED_SHAPE_KIND, PARTS_WITH, SHAPE_TOP_KEYS, SOURCE_FORMS,
    SOURCE_ONLY_KEYS, checked_feed, checked_feeds,
)
from services.dashboards.feeds.errors import FeedRefused
from services.dashboards.feeds.reads import NAMED_READS, read_listing
from services.dashboards.shapes.check import SHAPE_KINDS

CHAT_TOOL_TOKENS = inspect.signature(ToolLoopExecutor.__init__).parameters["content_truncate_tokens"].default
CHAT_KEEPS = min(CHAT_TOOL_TOKENS, TOOL_RESULT_TOKEN_BUDGET)
DISPATCHER = "platform_execute"
READ, DRAFT, SAVE, TRY = ("platform_read_dashboard", "platform_draft_dashboard", "platform_save_dashboard",
                          "platform_try_dashboard_feed")
WORKSPACE = uuid.UUID(int=12)
DASHBOARD_ID = "6f1c0d2a-b4e8-4c57-a0d3-9b2f5e7a1c44"
MOST_CALLS = 12
LISTED = 40
EXTRA_TEXTS = 30
WORDS = "A paragraph of the workspace's own words. "
APP, LABEL = "MAIL", "Mail"
ACTIONS = 40
SHAPE = {"kind": "count", "rows": "/orders"}


@pytest.fixture
def switched_on(monkeypatch):
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)


def _run(coro):
    return asyncio.run(coro)


def _read(**params):
    return _run(handlers.read_dashboard_tool(MagicMock(), WORKSPACE, params))


def _formatted(answer, tool=DISPATCHER):
    return ToolResultFormatter.format_for_llm(answer, tool)


def _reaches_whole(answer, tool=DISPATCHER):
    """Whether the model reads ``answer`` whole: the formatter's text is what the chat's cut keeps."""
    text = _formatted(answer, tool)
    return (truncate_to_token_budget(text, CHAT_KEEPS) == text and count_tokens(text) <= PAGE_TOKENS
            and "(truncated)" not in text)


def _packed_page_is_kept(answer):
    """Whether the chat keeps all of a page packed with short items. ``fitted_page`` fills the answer's JSON to
    ``PAGE_TOKENS``, and the formatter's two heading lines go in the room between that and the chat's cut, so the
    text can pass ``PAGE_TOKENS`` by those lines and still be whole."""
    text = _formatted(answer)
    return fits(answer) and truncate_to_token_budget(text, CHAT_KEEPS) == text and "(truncated)" not in text


def _follow(call, key):
    """Every item ``key`` of the answers ``call(offset)`` gives, following next_offset; each answer must be whole."""
    seen, offset, calls = [], 0, 0
    while offset is not None and calls < MOST_CALLS:
        answer = call(offset)
        assert answer["success"] is True and _reaches_whole(answer), (offset, count_tokens(_formatted(answer)))
        seen += answer[key] if key != "app" else answer["app"]["actions"]
        calls += 1
        offset = answer["page"]["next_offset"] if "page" in answer else None
    return seen, calls


# ── the guide, part by part ───────────────────────────────────────────────────

@pytest.mark.parametrize("telemetry", [False, True], ids=["telemetry_off", "telemetry_on"])
@pytest.mark.parametrize("tool", [DISPATCHER, READ])
@pytest.mark.parametrize("part", PARTS)
def test_each_part_of_the_real_guide_is_one_answer_the_model_reads_whole(switched_on, monkeypatch, part, tool,
                                                                         telemetry):
    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", telemetry)
    answer = _read(part=part)

    assert answer["success"] is True and answer["part"] == part
    assert "page" not in answer and "read_on" not in answer          # one answer: nothing left to read
    assert answer["lines"] == part_lines(part)
    assert _reaches_whole(answer, tool)


def test_the_parts_hold_every_rule_and_the_example():
    assert part_lines("page") == list(RULES)
    assert part_lines("rules") == dashboard_guide.feed_rules()
    said, example = part_lines("example")
    assert isinstance(said, str) and example == dashboard_guide.worked_example()


def test_the_rules_part_names_the_telemetry_source_only_while_it_is_on(monkeypatch):
    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", False)
    off = part_lines("rules")
    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", True)
    on = part_lines("rules")

    said = guide_telemetry.source_rule()
    timer_off = next(line for line in off if dashboard_guide.EVERY_TOOL_ONLY in line)
    timer_on = timer_off.replace(dashboard_guide.EVERY_TOOL_ONLY, dashboard_guide.EVERY_TOOL_OR_DATASOURCE)
    assert [line for line in on if line not in off] == [said, timer_on] and len(on) == len(off) + 1
    assert timer_off.endswith("Only a tool feed has every.") and timer_on.endswith(
        "Only a tool or datasource feed has every.")
    assert SOURCE_FORMS[KIND_DATASOURCE] not in " ".join(off) and "datasource feed has every" not in " ".join(off)
    assert SOURCE_FORMS[KIND_DATASOURCE] in said and '{"kind": value | series | table} alone' in said
    assert "; it has every;" in said and "its bindings: the charts part" in said


def test_the_components_part_holds_every_word_of_every_component_a_dashboard_can_place():
    text = " ".join(part_lines("components"))
    dashboard = set(LAYOUT_COMPONENTS + FEED_COMPONENTS)

    for entry in describe_catalogue()["components"]:
        if entry["name"] not in dashboard:
            assert f"{entry['name']}: " not in text, entry["name"]
            continue
        assert f"{entry['name']}: {entry['draws']}" in text
        for prop in entry["properties"]:
            assert f"{prop['name']} (" in text and prop["what"] in text, (entry["name"], prop["name"])
    assert set(RECORD_COMPONENTS).isdisjoint(dashboard)


def test_the_example_part_passes_the_page_check_and_the_feeds_check():
    example = part_lines("example")[1]

    page = checked_page(example, kind=DASHBOARD, surface_id=dashboard_surface_id(DASHBOARD_ID))
    assert {feed.kind for feed in checked_feeds(page.feeds)} == {KIND_TOOL, KIND_AUTOMATOS}


def test_the_list_carries_the_index_of_the_parts_and_no_catalog_document(switched_on, monkeypatch):
    monkeypatch.setattr(handlers, "list_dashboards", lambda db, caller: {"dashboards": [_listed(0)]})

    answer = _read()

    assert answer["guide"] == list(GUIDE_INDEX) and _reaches_whole(answer)
    for part in PARTS:
        assert f"\"{part}\"" in GUIDE_INDEX[0] and any(line.startswith(f"{part}: ") for line in GUIDE_INDEX)
    assert "catalogue" not in answer and catalog_document()["$schema"] not in _formatted(answer)


def test_an_unknown_part_and_a_bad_offset_are_refused_with_a_sentence(switched_on):
    assert _read(part="chart") == {"success": False, "error": dashboard_reads.UNKNOWN_PART}
    assert _read(part="rules", offset=-1) == {"success": False, "error": BAD_OFFSET}
    assert _read(offset="first") == {"success": False, "error": BAD_OFFSET}
    assert _read(offset="\u00b2") == {"success": False, "error": BAD_OFFSET}   # a digit to isdigit, never a number


def test_a_window_that_fits_only_whole_is_shown_whole(monkeypatch):
    """Shown whole an answer carries no paging; one item fewer carries it. When only the whole one fits, every item
    is shown, never the first as a stand-in."""
    from modules.tools.discovery import fitted_answers

    window = fitted_answers.Window(["a", "b"], 0, 2)
    monkeypatch.setattr(fitted_answers, "fits", lambda answer: fitted_answers.PAGE_KEY not in answer)
    answer = fitted_answers.fitted_page(lambda items, paging: {"items": items, **paging}, window, "{next_offset}",
                                        lambda item: "too long")
    assert answer == {"items": ["a", "b"]}


# ── the list and one dashboard, page by page ──────────────────────────────────

def _listed(number):
    return {"id": f"6f1c0d2a-b4e8-4c57-a0d3-9b2f5e7a{number:04d}", "title": f"Dashboard {number}",
            "described_as": "The orders of the week and the board's tasks, for the Monday meeting. " * 2,
            "audience": "managers", "made_by_auto": True, "created_at": "2026-12-12T10:00:00+00:00",
            "updated_at": "2026-12-12T10:00:00+00:00", "created_by_name": "Owner", "updated_by_name": "Owner",
            "shown": True, "waiting": False, "can_approve": False}


def test_a_long_list_is_read_whole_page_by_page(switched_on, monkeypatch):
    listed = [_listed(number) for number in range(LISTED)]
    monkeypatch.setattr(handlers, "list_dashboards", lambda db, caller: {"dashboards": listed})

    seen, calls = _follow(lambda offset: _read(offset=offset), "dashboards")

    assert seen == listed and calls > 1


def _long_document():
    document = dashboard_guide.worked_example()
    surface = document["createSurface"]
    texts = [{"id": f"text_{n}", "component": "Text", "text": WORDS * 20, "width": "half"} for n in range(EXTRA_TEXTS)]
    surface["components"][0]["children"] += [text["id"] for text in texts]
    surface["components"] += texts
    return document


def _reading(monkeypatch, document):
    def read_dashboard(db, caller, dashboard_id):
        return {"dashboard": _listed(1), "document": document, "can_change": True, "needs_approval": False,
                "waiting": None}

    monkeypatch.setattr(handlers, "read_dashboard", read_dashboard)


def _put_together(pieces):
    """The document from its pieces, as the sentence beside them says to put it together."""
    (frame,), components = [p["frame"] for p in pieces if "frame" in p], [p["component"] for p in pieces
                                                                           if "component" in p]
    feeds = {p["feed"]: p["definition"] for p in pieces if "feed" in p}
    document = json.loads(json.dumps(frame))
    document["createSurface"]["components"] = components
    document["createSurface"]["metadata"]["extensions"]["app_automatos_feeds"] = feeds
    return document


def test_a_document_that_fits_comes_whole_as_document_data(switched_on, monkeypatch):
    _reading(monkeypatch, dashboard_guide.worked_example())

    answer = _read(dashboard_id=DASHBOARD_ID)

    assert answer["document_data"] == dashboard_guide.worked_example() and _reaches_whole(answer)
    assert "document_pieces" not in answer and answer["guide"] == list(GUIDE_INDEX)


def test_a_long_document_is_read_whole_in_pieces_that_put_together_are_the_document(switched_on, monkeypatch):
    document = _long_document()
    _reading(monkeypatch, document)

    first = _read(dashboard_id=DASHBOARD_ID)
    pieces, calls = _follow(lambda offset: _read(dashboard_id=DASHBOARD_ID, offset=offset), "document_pieces")

    assert "document_data" not in first and first["about_document_pieces"] == dashboard_reads.IN_PIECES
    assert calls > 1 and _put_together(pieces) == document


def test_a_piece_too_long_to_show_alone_is_named_left_out_and_read_past(switched_on, monkeypatch):
    document = dashboard_guide.worked_example()
    document["createSurface"]["components"][1]["text"] = WORDS * 1000
    _reading(monkeypatch, document)

    pieces, _ = _follow(lambda offset: _read(dashboard_id=DASHBOARD_ID, offset=offset), "document_pieces")

    left_out = [piece for piece in pieces if "too_long" in piece]
    assert left_out == [{"component": {"id": "intro", "component": "Text"},
                         "too_long": dashboard_reads.PIECE_TOO_LONG}]
    assert len(pieces) == len(dashboard_reads.document_pieces(document))


# ── an app's read actions ─────────────────────────────────────────────────────

def _schema(fields, about):
    return {"type": "object", "properties": {f"field_{n}": {"type": "string", "description": about}
                                             for n in range(fields)}, "required": ["field_0"]}


def _action(number):
    """One read action shaped like a real one: a long description, its parameters and the fields it answers."""
    return {"action": f"{APP}_LIST_THINGS_{number:02d}", "label": f"List things {number}",
            "what": "Lists the things in the mailbox that match a query, newest first, with paging. " * 2,
            "input": input_listing(_schema(8, "A filter on the things to list, as the provider writes it.")),
            "output": output_listing(_schema(10, "One field of each thing the provider answers."))}


@pytest.fixture
def mail_app(switched_on, monkeypatch):
    """A connected app of ``ACTIONS`` read actions, the action cache replaced; the caller a workspace owner."""
    every = {entry["action"]: entry for entry in (_action(number) for number in range(ACTIONS))}
    monkeypatch.setattr(handlers, "role_of_user", lambda db, ws, user_id, super_admin: "owner")
    monkeypatch.setattr(sources, "connected_apps", lambda db, ws: (APP,))
    monkeypatch.setattr(sources, "described_read_actions", lambda db, app: [
        (name, entry["label"], entry["what"]) for name, entry in every.items()])
    monkeypatch.setattr(sources, "app_labels", lambda db, apps: {APP: LABEL})
    monkeypatch.setattr(sources, "app_actions", lambda db, app, connected, labels: {
        "app": app, "label": LABEL, "actions": [dict(every[name]) for name in connected[app]]})
    return every


def _sources(**params):
    return _run(sources.list_dashboard_sources_tool(MagicMock(), WORKSPACE, {"_driving_user_id": 1, **params}))


def test_an_app_listing_shaped_like_a_real_one_is_read_whole_without_its_schemas(mail_app):
    first = _sources(app=APP)
    entries, calls = _follow(lambda offset: _sources(app=APP, offset=offset), "app")

    assert [entry["action"] for entry in entries] == list(mail_app) and calls > 1
    assert all(set(entry) == set(sources.BRIEF_KEYS) for entry in entries)
    example = first["app"]["actions"][0]["action"]
    assert first["app"]["cut"] == [sources.SCHEMAS_LEFT_OUT.format(example=example)]
    assert first["read_on"] == sources.READ_ACTIONS_ON.format(next_offset=first["page"]["next_offset"])


def test_naming_one_action_whole_gives_what_it_takes_and_answers(mail_app):
    name = f"{APP}_LIST_THINGS_07"

    answer = _sources(app=APP, search=name)

    assert answer["app"]["actions"] == [mail_app[name]] and _reaches_whole(answer)


# ── the sources with no app ───────────────────────────────────────────────────

MANY_APPS, MODULES, TYPES_EACH, FIELDS_EACH = 60, 3, 4, 12


def _overview():
    """A listing as the service gives it: core's real reads, many apps and modules of several record types."""
    fields = [{"name": f"field_{n}", "label": f"Field {n}", "type": "text"} for n in range(FIELDS_EACH)]
    return {"automatos": [read_listing(read) for read in NAMED_READS.values()],
            "modules": [{"module": f"acme.module{m}", "label": f"Module {m}",
                         "types": [{"type": f"type{t}", "label": f"Type {t}", "fields": fields}
                                   for t in range(TYPES_EACH)]} for m in range(MODULES)],
            "apps": [{"app": f"APP_{n:02d}", "label": f"App {n}", "read_actions": n} for n in range(MANY_APPS)],
            "tools": {"available": True, "reason": None}, "app": None}


def _sourcing(monkeypatch, listing):
    monkeypatch.setattr(handlers, "role_of_user", lambda db, ws, user_id, super_admin: "owner")
    monkeypatch.setattr(sources, "dashboard_sources", lambda db, caller, app: listing)


def _everything(answers):
    reads = [read["read"] for answer in answers for read in answer["automatos"]]
    types = [(module["module"], record_type["type"]) for answer in answers for module in answer["modules"]
             for record_type in module["types"]]
    apps = [app["app"] for answer in answers for app in answer["apps"]]
    return reads, types, apps


def test_the_sources_with_many_apps_and_record_types_are_read_whole_page_by_page(switched_on, monkeypatch):
    listing = _overview()
    _sourcing(monkeypatch, listing)
    answers, offset = [], 0
    while offset is not None and len(answers) < MOST_CALLS:
        answer = _sources(offset=offset)
        assert answer["success"] is True and _reaches_whole(answer), (offset, count_tokens(_formatted(answer)))
        assert answer["tools"] == listing["tools"]
        answers.append(answer)
        offset = answer["page"]["next_offset"] if "page" in answer else None

    assert _everything(answers) == _everything([listing]) and len(answers) > 1
    assert not _reaches_whole({"success": True, **listing})          # as it was, the cut took the rest


def test_a_short_listing_of_sources_is_unchanged(switched_on, monkeypatch):
    listing = {**_overview(), "modules": [], "apps": _overview()["apps"][:3]}
    _sourcing(monkeypatch, listing)

    assert _sources() == {"success": True, **listing}


# ── a telemetry datasource's outline ──────────────────────────────────────────

CONNECTION = "11111111-1111-1111-1111-111111111111"
METRICS, LABEL_KEYS = 200, 100


def _metadata(names):
    """A datasource's outline as ``datasource_metadata_sync`` gives it: names and keys only, never a value."""
    return {"connection_id": CONNECTION, "name": "Metrics", "engine": "prometheus", "metric_names": names,
            "label_keys": [f"label_key_{n:03d}" for n in range(LABEL_KEYS)],
            "supported_shapes": ["value", "series", "table"], "values_hidden": True}


def test_a_datasources_outline_is_read_whole_page_by_page_how_to_bind_it_first(switched_on, monkeypatch):
    from services.dashboards.telemetry import datasources

    names = [f"http_server_request_duration_seconds_bucket_{n:03d}" for n in range(METRICS)]
    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", True)
    monkeypatch.setattr(handlers, "role_of_user", lambda db, ws, user_id, super_admin: "owner")
    monkeypatch.setattr(datasources, "datasource_metadata_sync", lambda db, ws, datasource: _metadata(names))
    admitted = []  # each page reads the datasource now, so each is admitted as a trial (since 23 Dec 2026)
    monkeypatch.setattr(sources, "outline_read_admitted", lambda db, caller, datasource: admitted.append(datasource))
    answers, offset = [], 0
    while offset is not None and len(answers) < MOST_CALLS:
        answer = _sources(datasource=CONNECTION, offset=offset)
        assert answer["success"] is True and _packed_page_is_kept(answer), (offset, count_tokens(_formatted(answer)))
        answers.append(answer)
        offset = answer["page"]["next_offset"] if "page" in answer else None

    assert admitted == [CONNECTION] * len(answers)
    assert [name for answer in answers for name in answer["datasource"]["metric_names"]] == names
    assert len(answers) > 1 and not _packed_page_is_kept({"success": True, "datasource": _metadata(names)})
    for answer in answers:
        said = answer["datasource"]
        assert list(said)[:2] == ["feed_form", "binding"] and list(said)[-1] == "metric_names"
        assert said["binding"] == guide_telemetry.TELEMETRY_BINDING
        assert f'"connection_id": "{CONNECTION}"' in said["feed_form"] and '"engine": "prometheus"' in said["feed_form"]
        assert set(said) == {"feed_form", "binding", *_metadata(names)}


# ── the trial's refusal and the tools' words ──────────────────────────────────

@pytest.mark.parametrize("name, value, kind", [
    ("app", "SHOP", KIND_TOOL), ("action", "SHOP_LIST_ORDERS", KIND_TOOL), ("read", "board.stats", KIND_AUTOMATOS),
    ("module", "acme.crm", KIND_MODULE), ("type", "deal", KIND_MODULE), ("where", {}, KIND_MODULE),
    ("kind", "tool", KIND_TOOL)])
def test_a_source_key_beside_source_is_said_to_belong_inside_source_with_its_form(name, value, kind):
    feed = {"source": {"kind": KIND_TOOL, "app": "SHOP", "action": "SHOP_LIST_ORDERS"}, "shape": SHAPE, name: value}
    if kind != KIND_TOOL:
        feed["source"] = {"action": "SHOP_LIST_ORDERS"}

    with pytest.raises(FeedRefused) as refused:
        checked_feed("orders", feed)

    assert refused.value.message == MISPLACED_KEY.format(key="orders", name=f"\"{name}\"", forms=SOURCE_FORMS[kind])
    assert "belongs inside source" in refused.value.message


def test_params_beside_source_with_no_kind_shows_both_forms_that_take_params():
    with pytest.raises(FeedRefused) as refused:
        checked_feed("orders", {"source": {}, "shape": SHAPE, "params": {}})

    said = refused.value.message
    assert SOURCE_FORMS[KIND_TOOL] in said and SOURCE_FORMS[KIND_AUTOMATOS] in said
    assert SOURCE_FORMS[KIND_MODULE] not in said


def _refusal(name, value):
    feed = {"source": {"kind": KIND_TOOL, "app": "SHOP", "action": "SHOP_LIST_ORDERS"}, "shape": SHAPE, name: value}
    with pytest.raises(FeedRefused) as refused:
        checked_feed("orders", feed)
    return refused.value.message


def test_the_shape_keys_come_from_the_shape_checkers_lists():
    assert {"rows", "columns", "x", "y", "field", "by", "sort", "limit", "where", "compare"} <= SHAPE_TOP_KEYS
    assert PARTS_WITH["agg"] == ("y",) and PARTS_WITH["order"] == ("sort",) and "value" in SHAPE_KINDS


@pytest.mark.parametrize("name", sorted(SHAPE_TOP_KEYS - SOURCE_ONLY_KEYS))
def test_a_shapes_key_beside_shape_is_said_to_belong_inside_shape(name):
    assert _refusal(name, "/orders") == MISPLACED_SHAPE_KEY.format(key="orders", name=f"\"{name}\"")


@pytest.mark.parametrize("name, value", [("kind", "count"), ("where", [])])
def test_a_key_both_take_is_the_shapes_when_its_value_is_a_shapes(name, value):
    assert _refusal(name, value) == MISPLACED_SHAPE_KEY.format(key="orders", name=f"\"{name}\"")


@pytest.mark.parametrize("name", sorted(PARTS_WITH))
def test_a_key_of_a_part_of_a_shape_names_the_part_it_belongs_in(name):
    parts = " or ".join(f"\"{part}\"" for part in PARTS_WITH[name])
    assert _refusal(name, "sum") == MISPLACED_PART_KEY.format(key="orders", name=f"\"{name}\"", parts=parts)


@pytest.mark.parametrize("name", [kind for kind in SHAPE_KINDS if kind not in PARTS_WITH])
def test_a_shapes_kind_written_as_a_key_is_said_to_be_the_shapes_kind(name):
    assert _refusal(name, {"field": "/total"}) == MISPLACED_SHAPE_KIND.format(key="orders", name=f"\"{name}\"")


def test_a_key_that_is_no_sources_is_still_refused_as_a_feeds_unknown_key():
    with pytest.raises(FeedRefused) as refused:
        checked_feed("orders", {"source": {"kind": KIND_AUTOMATOS, "read": "board.stats"}, "shape": SHAPE,
                                "title": "Orders"})
    assert "which a feed does not have: use source, shape, every, thresholds and alert" in refused.value.message


def test_the_trials_feed_description_spells_the_forms_every_and_field_paths(monkeypatch):
    monkeypatch.setattr(config, "DASHBOARD_FEED_MIN_SECONDS", 900)

    said = actions_dashboards.try_parameters()["properties"]["feed"]["description"]

    for form in SOURCE_FORMS.values():
        assert form in said
    assert f"whole number of seconds from 900 to {EVERY_MAX_SECONDS} ({EVERY_DEFAULT_SECONDS} when left out)" in said
    assert "go inside source, never beside it" in said and "start with /" in said
    assert "{\"key\", \"field\"}" in said


def _definition(name):
    from modules.tools.discovery import get_action_registry

    return get_action_registry().get(name)


@pytest.mark.parametrize("name", [READ, DRAFT, SAVE])
def test_the_read_draft_and_save_descriptions_say_to_read_every_part_first(name):
    said = _definition(name).description

    assert all(part in said for part in PARTS)
    if name != READ:   # the read tool's own description names its parts; the others send Auto to it first
        assert "platform_read_dashboard" in said and actions_dashboards.READ_THE_GUIDE in said


def test_the_read_tool_takes_a_part_and_an_offset():
    properties = _definition(READ).parameters["properties"]

    assert properties["part"]["enum"] == list(PARTS)
    assert properties["offset"]["type"] == "integer" and properties["offset"]["description"]
    assert "go inside source, never beside it" in _definition(TRY).parameters["properties"]["feed"]["description"]
