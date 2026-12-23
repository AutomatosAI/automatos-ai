"""PRD-300 D7: a server key's or an agent's trial outline is the one its source declares, whatever came back.

* An action's outline is read from its stored output schema, inside Composio's envelope: declared fields, lists with
  their items, values by type, and no count. A full answer, an empty list and a field left out or null all give
  the same outline to a key or an agent, where a person's outline (read off the answer) differs.
* An action with no stored output schema is outlined as what its answer is at the top, with nothing inside, so an
  empty answer and a full one read the same.
* A module's records are outlined from the type's fields; one of core's own reads from its declared outline.
"""
from __future__ import annotations

import time
import uuid

from services.dashboards import feed_run
from services.dashboards.feeds.definition import checked_feed
from services.dashboards.feeds.schema_outline import declared_outline
from services.dashboards.makers import MAKER_AGENT, Maker, maker_caller
from services.dashboards.shapes.outline import CUT
from services.dashboards.trial import answer_of
from services.dashboards.view_reads import not_run_outcome, records_schema
from services.module_host.module_pages import PageCaller
from tests.test_prd300_app_fields_for_makers import NOW, REPORT, REPORT_OUTPUT

WS = uuid.uuid4()
AGENT = maker_caller(WS, Maker(MAKER_AGENT, "17", "Reporter"))
PERSON = PageCaller(workspace_id=WS, user_id=3, role="owner")
SHAPE = {"kind": "count", "rows": "/rows"}
EMPTY = {"rowCount": 0, "note": "", "rows": []}
SPARSE = {"rowCount": None, "rows": []}


def _ran(answer, schema=REPORT_OUTPUT):
    feed = checked_feed("visits", {"source": {"kind": "tool", "app": "ACME", "action": "ACME_RUN_REPORT"},
                                   "shape": SHAPE})
    return feed_run.shaped_outcome(feed, answer, {}, NOW, time.monotonic(), feed_run.known_keys(schema), schema)


def test_the_declared_outline_reads_the_schema_inside_the_envelope_with_no_count():
    outline = declared_outline(REPORT_OUTPUT)

    assert set(outline) == {"rowCount", "kind", "note", "rows"}
    assert (outline["rowCount"], outline["kind"]) == ("number", "text")
    assert outline["rows"]["list"] == CUT
    assert set(outline["rows"]["first"]) == {"metricValues", "dimensionValues"}
    assert outline["rows"]["first"]["metricValues"]["list"] == CUT
    assert declared_outline(None) is None and declared_outline({}) is None


def test_a_full_an_empty_and_a_sparse_answer_give_a_key_or_an_agent_one_outline():
    ran = [_ran(answer) for answer in (REPORT, EMPTY, SPARSE)]

    told = [answer_of(AGENT, outcome)["outline"] for outcome in ran]
    assert told[0] == told[1] == told[2] == declared_outline(REPORT_OUTPUT)

    persons = [answer_of(PERSON, outcome)["outline"] for outcome in ran]
    assert persons[0] != persons[1] != persons[2]


def test_with_no_stored_schema_an_answer_is_outlined_at_its_top_alone():
    full, empty = _ran(REPORT, schema={}), _ran(EMPTY, schema={})

    assert answer_of(AGENT, full)["outline"] == answer_of(AGENT, empty)["outline"] == {"map": CUT}
    assert answer_of(AGENT, full)["keys_hidden"] is True


def test_a_modules_records_and_a_core_read_have_their_declared_outlines():
    records = declared_outline(records_schema(["stage", "amount"]))
    assert records["records"]["list"] == CUT and set(records["records"]["first"]["data"]) == {"stage", "amount"}
    assert records["total"] == "number"

    board = checked_feed("board", {"source": {"kind": "automatos", "read": "board.stats"},
                                   "shape": {"kind": "value", "field": "/total_tasks"}})
    outcome = not_run_outcome(board, 0, with_outline=True)
    assert outcome.declared_outline == outcome.outline and answer_of(AGENT, outcome)["outline"] == outcome.outline
