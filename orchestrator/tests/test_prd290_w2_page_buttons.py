"""PRD-290 Wave 2 (US-203, §5.6) — a module's page's Button may open a room or a ticket, by a field of its record.

Since PRD-300 Wave 2 (US-220) a module's page is an A2UI message and a Button's ``action`` is A2UI's event:
``{"event": {"name": "open_room" | "open_ticket", "context": {"field": f}}}`` for a target, ``open_page`` with
``{"page": id}`` for a page (PRD-288's ``"open": {"room": {"field": f}}`` and ``"open": "<page>"`` as the converter
writes them).

* ``open_room`` and ``open_ticket`` pass the page check when the page shows a record (a Record or a RecordForm)
  whose type has ``f``: a text field for a room, a text or number field for a ticket. ``open_page`` with a page's
  id still passes as before.
* Refused at the page check: a field the shown type does not have (code 'name', on ``action``); a field of the
  wrong kind; a target on a page that shows no record; a context with a second key, or with no field, a key the
  context does not take (an address), an event a Button does not send, a number in place of the event (code
  'shape').
* The catalogue in words says what ``action`` takes.

Pure checks, no database.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import pytest

from services.a2ui_pages.catalogue import describe_catalogue
from services.a2ui_pages.document import PageRefused
from services.module_host.records.declared import Declared
from tests import helpers_prd288_w3_pages as h
from tests import helpers_prd300_w2_module_pages as w2

REVIEW = h.record_type("review", "title", (
    h.field("title", "text", required=True),
    h.field("room", "text"),
    h.field("ticket", "number"),
    h.field("ticket_ref", "text"),
    h.field("opened_on", "date"),
))
DECLARED = Declared(types=(REVIEW,), actions=())
PAGE_IDS = frozenset({"reviews", "review"})


def _page(action: Any, *, record: Optional[str] = "Record") -> Dict[str, Any]:
    children = (["one"] if record else []) + ["go"]
    components = [{"id": "root", "component": "Stack", "children": children}]
    if record:
        components.append({"id": "one", "component": record, "type": "review", "fields": ["title"]})
    components.append({"id": "go", "component": "Button", "label": "Open it", "action": action})
    return w2.page_of(components)


def _refused(document) -> PageRefused:
    return w2.refused(document, DECLARED, PAGE_IDS)


@pytest.mark.parametrize("action, record", [
    (w2.event("open_room", field="room"), "Record"),
    (w2.event("open_ticket", field="ticket"), "Record"),
    (w2.event("open_ticket", field="ticket_ref"), "RecordForm"),
    (w2.event("open_page", page="reviews"), None),
])
def test_a_button_may_open_a_room_or_ticket_by_a_field_or_a_page_by_its_id(action, record):
    document = _page(action, record=record)

    checked = w2.checked(document, DECLARED, PAGE_IDS)

    assert checked.document == document


def test_a_button_naming_a_field_the_record_type_does_not_have_is_refused():
    refused = _refused(_page(w2.event("open_room", field="war_room")))

    assert refused.code == "name"
    assert 'action of the component "go"' in refused.message and '"war_room"' in refused.message


@pytest.mark.parametrize("action", [w2.event("open_room", field="ticket"), w2.event("open_ticket", field="opened_on")])
def test_a_field_of_a_kind_that_holds_no_such_id_is_refused(action):
    assert _refused(_page(action)).code == "name"


def test_a_target_on_a_page_that_shows_no_record_is_refused():
    refused = _refused(_page(w2.event("open_room", field="room"), record=None))

    assert refused.code == "name" and "shows none" in refused.message


@pytest.mark.parametrize("action, words", [
    (w2.event("open_room", field="room", page="review"), '"page", which it does not take'),
    (w2.event("open_room"), "action.event.context.field of the component \"go\" is missing"),
    (w2.event("open_room", field="room", url="https://example.invalid"), '"url", which it does not take'),
    (w2.event("open_room", href="/rooms?room=1"), '"href", which it does not take'),
    (w2.event("open_chat", field="room"), "which a Button does not send"),
    (42, "is not an action event"),
])
def test_a_target_off_its_shape_is_refused(action, words):
    refused = _refused(_page(action))

    assert refused.code == "shape"
    assert words in refused.message, refused.message


def test_the_catalogue_in_words_says_what_action_takes():
    (button,) = [entry for entry in describe_catalogue()["components"] if entry["name"] == "Button"]
    (action_prop,) = [prop for prop in button["properties"] if prop["name"] == "action"]

    assert "open_room or open_ticket" in action_prop["what"]
    assert '{"field": <a field of the record the page shows>}' in action_prop["what"]
