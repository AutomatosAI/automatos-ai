"""PRD-290 Wave 2 (US-203, §5.6) — a described page's Button may open a room or a ticket, by a field of its record.

* ``"open": {"room": {"field": f}}`` and ``"open": {"ticket": {"field": f}}`` pass the page check when the page shows
  a record (a Record or a RecordForm) whose type has ``f``: a text field for a room, a text or number field for a
  ticket. A page's id in ``open`` still passes as before.
* Refused at the page check: a field the shown type does not have (code 'name'); a field of the wrong kind; a target
  on a page that shows no record; both targets, or none, in one ``open`` (code 'shape'); a key the target does not
  take, an address in place of a field, a number in place of the object (code 'shape').
* The catalogue in words says what ``open`` takes.

Pure checks, no database.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, Optional

import pytest

from services.described_pages.catalogue import describe_catalogue
from services.described_pages.document import PageRefused, checked_document
from services.module_host.records.declared import Declared
from tests import helpers_prd288_w3_pages as h

REVIEW = h.record_type("review", "title", (
    h.field("title", "text", required=True),
    h.field("room", "text"),
    h.field("ticket", "number"),
    h.field("ticket_ref", "text"),
    h.field("opened_on", "date"),
))
DECLARED = Declared(types=(REVIEW,), actions=())
PAGE_IDS = frozenset({"reviews", "review"})


def _page(target: Any, *, record: Optional[str] = "Record") -> Dict[str, Any]:
    children = (["one"] if record else []) + ["go"]
    components = [{"id": "root", "component": "Stack", "children": children}]
    if record:
        components.append({"id": "one", "component": record, "type": "review", "fields": ["title"]})
    components.append({"id": "go", "component": "Button", "label": "Open it", "open": copy.deepcopy(target)})
    return {"format": "automatos-page/v1", "components": components}


def _refused(document) -> PageRefused:
    with pytest.raises(PageRefused) as refused:
        checked_document(document, DECLARED, PAGE_IDS, where=h.WHERE)
    return refused.value


@pytest.mark.parametrize("target, record", [
    ({"room": {"field": "room"}}, "Record"),
    ({"ticket": {"field": "ticket"}}, "Record"),
    ({"ticket": {"field": "ticket_ref"}}, "RecordForm"),
    ("reviews", None),
])
def test_a_button_may_open_a_room_or_ticket_by_a_field_or_a_page_by_its_id(target, record):
    document = _page(target, record=record)

    checked = checked_document(document, DECLARED, PAGE_IDS, where=h.WHERE)

    assert checked == document


def test_a_button_naming_a_field_the_record_type_does_not_have_is_refused():
    refused = _refused(_page({"room": {"field": "war_room"}}))

    assert refused.code == "name"
    assert "open.room.field" in refused.message and '"war_room"' in refused.message


@pytest.mark.parametrize("target", [{"room": {"field": "ticket"}}, {"ticket": {"field": "opened_on"}}])
def test_a_field_of_a_kind_that_holds_no_such_id_is_refused(target):
    assert _refused(_page(target)).code == "name"


def test_a_target_on_a_page_that_shows_no_record_is_refused():
    refused = _refused(_page({"room": {"field": "room"}}, record=None))

    assert refused.code == "name" and "shows none" in refused.message


@pytest.mark.parametrize("target, words", [
    ({"room": {"field": "room"}, "ticket": {"field": "ticket"}}, "names 2 targets"),
    ({}, "names 0 targets"),
    ({"room": {"field": "room", "url": "https://example.invalid"}}, "the page format"),
    ({"room": {"href": "/rooms?room=1"}}, "the page format"),
    ({"chat": {"field": "room"}}, "the page format"),
    (42, "wrong type"),
])
def test_a_target_off_its_shape_is_refused(target, words):
    refused = _refused(_page(target))

    assert refused.code == "shape"
    assert words in refused.message, refused.message


def test_the_catalogue_in_words_says_what_open_takes():
    (button,) = [entry for entry in describe_catalogue()["components"] if entry["name"] == "Button"]
    (open_prop,) = [prop for prop in button["properties"] if prop["name"] == "open"]

    assert '{"room": {"field": <name>}}' in open_prop["what"]
    assert '{"ticket": {"field": <name>}}' in open_prop["what"]
