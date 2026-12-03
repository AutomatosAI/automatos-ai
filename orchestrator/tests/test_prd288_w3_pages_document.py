"""PRD-288 W3 (§11.4, §11.6, D33, D41) — a page document: the catalogue, its shape, its meaning, its digest, its lock.

Pure checks, no database. Pinned:

* the catalogue in words (``describe_catalogue``) lists the ten components of §11.4 in its order, each with exactly
  the properties its spec takes;
* every component is accepted with every property it takes (``every_component``), and §11.4's example passes whole
  against §11.1's example types; the answer is a new plain dict and the argument is left as it was;
* the shape (code 'shape'): each wrong key, cap and type is refused naming the component's id, at any depth, and
  nothing scripted gets through: a ``script`` key, an ``@call`` object in place of a text, ``onClick``, ``href``;
  HTML in a text is kept as the same characters, never read; a Button's and a tile's label show something and hold
  no control character, as a manifest page's label does;
* the meaning (code 'name'): every type, field, action and page named is the module's, each field of a kind its
  property takes, each where value fitting its field, and no filter, where, sort, of or timeline ``at`` on a
  sensitive field, while a sensitive field may be shown;
* the digest is the sha256 of the canonical JSON, the same whatever the key order; the lock rule's three cases.
"""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Callable, Dict, Tuple

import pytest

from services.described_pages.catalogue import (
    CATALOGUE, CATALOGUE_ID, COMPONENT_NAMES, PAGE_FORMAT, describe_catalogue,
)
from services.described_pages.document import (
    PageRefused, checked_document, digest_of, evidence_types_named, locked_by,
)
from services.described_pages.errors import PAGE_REFUSAL_CODES
from services.module_host.records.declared import Declared
from tests import helpers_prd288_w3_pages as h

Edit = Callable[[Dict[str, Any]], None]
TEN = ("Stack", "Columns", "Heading", "Text", "Tiles", "RecordList", "Record", "RecordForm", "Timeline", "Button")


def _refused(document: Any, declared=h.WIDE) -> PageRefused:
    with pytest.raises(PageRefused) as refused:
        checked_document(document, declared, h.PAGE_IDS, where=h.WHERE)
    return refused.value


def _set(component_id: str, key: str, value: Any) -> Edit:
    def edit(document: Dict[str, Any]) -> None:
        h.component(document, component_id)[key] = copy.deepcopy(value)
    return edit


def _drop(component_id: str, key: str) -> Edit:
    def edit(document: Dict[str, Any]) -> None:
        del h.component(document, component_id)[key]
    return edit


def _top(key: str, value: Any) -> Edit:
    def edit(document: Dict[str, Any]) -> None:
        document[key] = copy.deepcopy(value)
    return edit


# --------------------------------------------------------------------------- the catalogue


def test_the_catalogue_in_words_lists_the_ten_components_with_their_specs_properties():
    described = describe_catalogue()
    assert described["id"] == CATALOGUE_ID == "automatos-catalogue/v1"
    assert described["format"] == PAGE_FORMAT == "automatos-page/v1"
    assert COMPONENT_NAMES == TEN
    assert [entry["name"] for entry in described["components"]] == list(TEN)
    for entry in described["components"]:
        assert [prop["name"] for prop in entry["properties"]] == list(CATALOGUE[entry["name"]].keys[2:])
        assert entry["draws"].endswith(".")
        assert all(prop["what"].endswith(".") and isinstance(prop["required"], bool) for prop in entry["properties"])
    assert all(rule.endswith(".") for rule in described["rules"])

    (record_list,) = [entry for entry in described["components"] if entry["name"] == "RecordList"]
    required = {prop["name"]: prop["required"] for prop in record_list["properties"]}
    assert required == {"type": True, "columns": True, "filters": False, "where": False, "of": False, "sort": False,
                        "open": False, "create": False}

    described["components"].clear()
    assert len(describe_catalogue()["components"]) == len(TEN)


# --------------------------------------------------------------------------- accepted


def test_every_component_with_every_property_is_accepted_and_returned_as_a_new_dict():
    document = h.every_component()
    before = h.copied(document)

    checked = checked_document(document, h.WIDE, h.PAGE_IDS, where=h.WHERE)

    assert checked == before and document == before
    assert checked is not document and checked["components"] is not document["components"]
    assert checked["components"][0] is not document["components"][0]
    assert {item["component"] for item in checked["components"]} == set(TEN)


def test_the_example_of_section_11_4_passes_against_the_types_of_section_11_1():
    document = h.example_page()
    assert checked_document(document, h.DECLARED, h.PAGE_IDS, where="pages/incidents.json") == h.example_page()


def test_html_in_a_text_is_kept_as_the_same_characters():
    html = '<script>alert(1)</script><b onclick="x()">bold</b> &amp; <a href="https://example.com">a</a>'
    document = h.every_component()
    h.component(document, "intro")["text"] = html
    h.component(document, "head")["text"] = "<h1>Title</h1>"

    checked = checked_document(document, h.WIDE, h.PAGE_IDS, where=h.WHERE)

    assert h.component(checked, "intro")["text"] == html
    assert h.component(checked, "head")["text"] == "<h1>Title</h1>"


def test_sort_by_created_at_and_a_sensitive_field_shown_are_accepted():
    document = h.every_component()
    h.component(document, "list")["sort"] = {"by": "created_at", "order": "desc"}
    h.component(document, "list")["columns"] = ["name", "secret", "hidden_flag", "hidden_due"]
    h.component(document, "one")["fields"] = ["summary", "reporter"]
    h.component(document, "form")["fields"] = ["reporter"]
    h.component(document, "times")["title"] = "secret"

    checked = checked_document(document, h.WIDE, h.PAGE_IDS, where=h.WHERE)

    assert h.component(checked, "list")["columns"] == ["name", "secret", "hidden_flag", "hidden_due"]
    assert h.component(checked, "one")["fields"] == ["summary", "reporter"]


def test_page_ids_may_be_any_set():
    assert checked_document(h.example_page(), h.DECLARED, {"incident", "new-incident"}, where=h.WHERE)


# --------------------------------------------------------------------------- the shape

LIST = 'of the component "list"'
SHAPE_REFUSALS: Dict[str, Tuple[Edit, Tuple[str, ...]]] = {
    # nothing scripted
    "a script key on a Text": (_set("intro", "script", "alert(1)"), ('"intro"', '"script"', "a Text does not take")),
    "onClick on a Button": (_set("act", "onClick", "run()"), ('"act"', '"onClick"', "a Button does not take")),
    "an href on a RecordList": (_set("list", "href", "https://example.com"), ('"list"', '"href"')),
    "an @call object in place of a text": (_set("intro", "text", {"@call": "fetch"}),
                                           ('text of the component "intro"', "wrong type")),
    "a script key on the document": (_top("script", "alert(1)"), ('"script"', "the document has the key")),
    "a component not in the catalogue": (_set("head", "component", "Html"),
                                         ('"head"', '"Html"', "not in the catalogue", "Stack, Columns")),
    "a text with a NUL": (_set("intro", "text", "a\x00b"), ('text of the component "intro"', "not in the form")),
    # a key of another component, at any depth
    "children on a Heading": (_set("head", "children", ["intro"]), ('"head"', '"children"', "a Heading")),
    "tiles on a Text": (_set("intro", "tiles", []), ('"intro"', '"tiles"', "a Text")),
    "a key inside a tile": (_set("counts", "tiles", [{"label": "n", "type": "incident", "count": 3}]),
                            ('tiles[0] of the component "counts"', "has a key the page format does not allow")),
    "a key inside a sort": (_set("list", "sort", {"by": "due", "order": "asc", "then": "name"}),
                            (f"sort {LIST}", "has a key")),
    "a component with no name": (_drop("head", "component"), ('component of the component "head"', "is missing")),
    "a RecordList with no type": (_drop("list", "type"), (f"type {LIST}", "is missing")),
    "a Timeline with no at": (_drop("times", "at"), ('at of the component "times"', "is missing")),
    # caps
    "21 children in a Stack": (_set("root", "children", [f"c{n}" for n in range(21)]),
                               ('children of the component "root"', "more than 20")),
    "no child in a Stack": (_set("root", "children", []), ('children of the component "root"', "at least 1")),
    "one child in Columns": (_set("cols", "children", ["intro"]), ('children of the component "cols"', "at least 2")),
    "four children in Columns": (_set("cols", "children", ["intro", "side", "head", "counts"]),
                                 ('children of the component "cols"', "more than 3")),
    "a heading of 121 characters": (_set("head", "text", "H" * 121), ('text of the component "head"', "longer than 120")),
    "an empty heading": (_set("head", "text", ""), ('text of the component "head"', "is empty")),
    "a text of 2,001 characters": (_set("intro", "text", "t" * 2001), ('text of the component "intro"', "longer than 2000")),
    "no tile": (_set("counts", "tiles", []), ('tiles of the component "counts"', "at least 1")),
    "nine tiles": (_set("counts", "tiles", [{"label": "n", "type": "incident"}] * 9),
                   ('tiles of the component "counts"', "more than 8")),
    "a tile label of 61 characters": (_set("counts", "tiles", [{"label": "L" * 61, "type": "incident"}]),
                                      ('tiles[0].label of the component "counts"', "longer than 60")),
    "no column": (_set("list", "columns", []), (f"columns {LIST}", "at least 1")),
    "nine columns": (_set("list", "columns", ["name"] * 9), (f"columns {LIST}", "more than 8")),
    "seven filters": (_set("list", "filters", ["done"] * 7), (f"filters {LIST}", "more than 6")),
    "no field on a Record": (_set("one", "fields", []), ('fields of the component "one"', "at least 1")),
    "41 fields on a RecordForm": (_set("form", "fields", ["summary"] * 41), ('fields of the component "form"', "more than 40")),
    "a button label of 61 characters": (_set("act", "label", "B" * 61), ('label of the component "act"', "longer than 60")),
    # a label a person reads shows something and holds no control character (the manifest label's rule)
    "a button label of spaces": (_set("act", "label", "   "),
                                 ('the label of the component "act"', "is empty or shows nothing")),
    "a button label of zero-width characters": (_set("act", "label", "\u200b\u200d"),
                                                ('the label of the component "act"', "shows nothing")),
    "a button label with a control character": (_set("act", "label", "Close\x07"),
                                                ('the label of the component "act"', "holds a control character")),
    "a tile label of spaces": (_set("counts", "tiles", [{"label": "Open", "type": "incident"},
                                                        {"label": "   ", "type": "incident"}]),
                               ('the label of tile 2 of the component "counts"', "is empty or shows nothing")),
    "a tile label of zero-width characters": (_set("counts", "tiles", [{"label": "\u200b", "type": "incident"}]),
                                              ('the label of tile 1 of the component "counts"', "shows nothing")),
    "a tile label with a control character": (_set("counts", "tiles", [{"label": "Open\n", "type": "incident"}]),
                                              ('the label of tile 1 of the component "counts"',
                                               "holds a control character")),
    "no component": (_top("components", []), ("components needs at least 1",)),
    "41 components": (_top("components", [{"id": f"t{n}", "component": "Text", "text": "x"} for n in range(41)]),
                      ("components has more than 40",)),
    # types and forms
    "a document that is a list": (lambda document: None, ()),
    "locked that is not true or false": (_top("locked", "yes"), ("locked has the wrong type",)),
    "another format": (_top("format", "automatos-page/v2"), ("format is not one of the values the page format",)),
    "no format": (lambda document: document.pop("format"), ("format is missing",)),
    "children that are not a list": (_set("root", "children", "head"), ('children of the component "root"', "wrong type")),
    "a sort order that is not asc or desc": (_set("list", "sort", {"by": "due", "order": "up"}),
                                             (f"sort.order {LIST}", "not one of the values")),
    "a sort with no by": (_set("list", "sort", {"order": "asc"}), (f"sort.by {LIST}", "is missing")),
    "a where value that is a list": (_set("list", "where", {"level": ["low", "high"]}), (f"where.* {LIST}", "wrong type")),
    "a where key off the grammar": (_set("list", "where", {"Level": "low"}), (f"where {LIST}", "has a name")),
    "an id upper-case": (_set("head", "id", "Head"), ('id of the component "Head"', "not in the form")),
    "an id with an underscore": (_set("head", "id", "the_head"), ('id of the component "the_head"', "not in the form")),
    "a type upper-case": (_set("one", "type", "Incident"), ('type of the component "one"', "not in the form")),
    "a page id with an underscore": (_set("list", "open", "new_incident"), (f"open {LIST}", "not in the form")),
    "an id twice": (_set("side", "id", "intro"), ('the id "intro" is on two components',)),
    "a Button with both action and open": (_set("act", "open", "incidents"), ('"act"', "both action and open")),
    "a Button with neither action nor open": (_drop("go", "open"), ('"go"', "neither action nor open")),
}


@pytest.mark.parametrize("case", sorted(SHAPE_REFUSALS))
def test_each_shape_rule_refuses_naming_the_component(case):
    edit, named = SHAPE_REFUSALS[case]
    document: Any = h.every_component()
    edit(document)
    if case == "a document that is a list":
        document = [document]
    before = copy.deepcopy(document)

    refused = _refused(document)

    assert refused.code == "shape" and refused.code in PAGE_REFUSAL_CODES, refused.message
    assert refused.message.startswith(f"{h.WHERE}: ") and refused.message.endswith("."), refused.message
    assert "bundle" not in refused.message, refused.message
    assert str(refused) == refused.message
    for text in named:
        assert text in refused.message, refused.message
    assert document == before


# --------------------------------------------------------------------------- the meaning


def _tiles(*tiles: Dict[str, Any]) -> Edit:
    return _set("counts", "tiles", list(tiles))


MEANING_REFUSALS: Dict[str, Tuple[Edit, Tuple[str, ...]]] = {
    # types
    "a list of a type the module lacks": (_set("list", "type", "ticket"), (f"type {LIST}", '"ticket"', "does not declare")),
    "a tile of a type the module lacks": (_tiles({"label": "n", "type": "incident"}, {"label": "t", "type": "ticket"}),
                                          ('tiles[1].type of the component "counts"', '"ticket"')),
    "a record of a type the module lacks": (_set("one", "type", "ticket"), ('type of the component "one"', '"ticket"')),
    # fields
    "a column the type lacks": (_set("list", "columns", ["name", "nope"]),
                                (f"columns {LIST}", '"nope"', 'the type "check" does not have')),
    "a record field the type lacks": (_set("one", "fields", ["summary", "nope"]), ('fields of the component "one"', '"nope"')),
    "a form field the type lacks": (_set("form", "fields", ["nope"]), ('fields of the component "form"', '"nope"')),
    "a filter on a text field": (_set("list", "filters", ["name"]),
                                 (f"filters {LIST}", '"name"', "a text field", "a choice or boolean field")),
    "a filter on a number field": (_set("list", "filters", ["score"]), (f"filters {LIST}", '"score"', "a number field")),
    "a filter the type lacks": (_set("list", "filters", ["nope"]), (f"filters {LIST}", '"nope"')),
    "a sort on a boolean field": (_set("list", "sort", {"by": "done", "order": "asc"}),
                                  (f"sort.by {LIST}", '"done"', "a boolean field")),
    "a sort on a long_text field": (_set("list", "sort", {"by": "notes", "order": "asc"}),
                                    (f"sort.by {LIST}", '"notes"', "a long_text field")),
    "a sort on a field the type lacks": (_set("list", "sort", {"by": "nope", "order": "asc"}), (f"sort.by {LIST}", '"nope"')),
    "an of on a text field": (_set("list", "of", "name"), (f"of {LIST}", '"name"', "a record field")),
    "a timeline at on a text field": (_set("times", "at", "name"), ('at of the component "times"', '"name"', "a date or datetime")),
    "a timeline title on a long_text field": (_set("times", "title", "notes"), ('title of the component "times"', '"notes"')),
    "a timeline body on a number field": (_set("times", "body", "score"), ('body of the component "times"', '"score"')),
    "a timeline of on a date field": (_set("times", "of", "due"), ('of of the component "times"', '"due"')),
    # a where
    "a where on a number field": (_set("list", "where", {"score": 3}),
                                  (f"where {LIST}", '"score"', "a choice, boolean, record or text field")),
    "a where on a date field": (_set("list", "where", {"due": "2026-12-03"}), (f"where {LIST}", '"due"')),
    "a where on a field the type lacks": (_set("list", "where", {"nope": "x"}), (f"where {LIST}", '"nope"')),
    "a where choice not among the choices": (_set("list", "where", {"level": "medium"}),
                                             (f"where {LIST}", '"level"', "one of the field's choices")),
    "a where boolean given as text": (_set("list", "where", {"done": "true"}), (f"where {LIST}", '"done"', "true or false")),
    "a where text of 501 characters": (_set("list", "where", {"name": "n" * 501}), (f"where {LIST}", "up to 500")),
    "a where text given as a number": (_set("list", "where", {"name": 7}), (f"where {LIST}", '"name"')),
    "a where record that is no id": (_set("list", "where", {"incident": "not-an-id"}),
                                     (f"where {LIST}", '"incident"', "the id of a record")),
    "a where value that is null": (_set("list", "where", {"level": None}), (f"where {LIST}", '"level"')),
    "a tile where off its field": (_tiles({"label": "n", "type": "incident", "where": {"status": "gone"}}),
                                   ('tiles[0].where of the component "counts"', '"status"')),
    # pages and actions
    "a list opening a page the module lacks": (_set("list", "open", "elsewhere"),
                                               (f"open {LIST}", '"elsewhere"', "the module does not have")),
    "a list creating on a page the module lacks": (_set("list", "create", "elsewhere"), (f"create {LIST}", '"elsewhere"')),
    "a form then on a page the module lacks": (_set("form", "then", "elsewhere"), ('then of the component "form"',)),
    "a button opening a page the module lacks": (_set("go", "open", "elsewhere"), ('open of the component "go"',)),
    "a button running an action the module lacks": (_set("act", "action", "reopen"),
                                                    ('"act"', '"reopen"', "does not declare")),
}

SENSITIVE_REFUSALS: Dict[str, Tuple[Edit, Tuple[str, ...]]] = {
    "a filter on a sensitive field": (_set("list", "filters", ["done", "hidden_flag"]), (f"filters {LIST}", '"hidden_flag"')),
    "a list where on a sensitive field": (_set("list", "where", {"secret": "x"}), (f"where {LIST}", '"secret"')),
    "a tile where on a sensitive field": (_tiles({"label": "n", "type": "check", "where": {"hidden_flag": True}}),
                                          ('tiles[0].where of the component "counts"', '"hidden_flag"')),
    "a sort on a sensitive field": (_set("list", "sort", {"by": "hidden_due", "order": "desc"}),
                                    (f"sort.by {LIST}", '"hidden_due"')),
    "a list of on a sensitive field": (_set("list", "of", "hidden_incident"), (f"of {LIST}", '"hidden_incident"')),
    "a timeline of on a sensitive field": (_set("times", "of", "hidden_incident"),
                                           ('of of the component "times"', '"hidden_incident"')),
    "a timeline at on a sensitive field": (_set("times", "at", "hidden_due"), ('at of the component "times"', '"hidden_due"')),
}


@pytest.mark.parametrize("case", sorted(MEANING_REFUSALS))
def test_each_meaning_rule_refuses_naming_the_component_and_the_name(case):
    edit, named = MEANING_REFUSALS[case]
    document = h.every_component()
    edit(document)

    refused = _refused(document)

    assert refused.code == "name", refused.message
    assert refused.message.startswith(f"{h.WHERE}: ") and refused.message.endswith("."), refused.message
    for text in named:
        assert text in refused.message, refused.message


@pytest.mark.parametrize("case", sorted(SENSITIVE_REFUSALS))
def test_a_page_never_filters_or_sorts_on_a_sensitive_field(case):
    edit, named = SENSITIVE_REFUSALS[case]
    document = h.every_component()
    edit(document)

    refused = _refused(document)

    assert refused.code == "name" and "which is sensitive" in refused.message, refused.message
    for text in named:
        assert text in refused.message, refused.message


def test_the_example_against_a_module_without_its_pages_or_types_is_refused():
    assert _refused(h.example_page(), declared=Declared(types=(), actions=())).code == "name"
    with pytest.raises(PageRefused) as refused:
        checked_document(h.example_page(), h.DECLARED, frozenset({"incident"}), where="pages/incidents.json")
    assert refused.value.code == "name"
    assert refused.value.message.startswith("pages/incidents.json: create of the component \"open\"")


# --------------------------------------------------------------------------- the digest and the lock


def _reversed(value: Any) -> Any:
    """``value`` with every object's keys in the reverse order."""
    if isinstance(value, dict):
        return {key: _reversed(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reversed(item) for item in value]
    return value


def test_the_digest_is_the_sha256_of_the_canonical_json_whatever_the_key_order():
    document = h.every_component()
    canonical = json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    digest = digest_of(document)

    assert digest == hashlib.sha256(canonical).hexdigest() and len(digest) == 64
    assert list(_reversed(document)) != list(document)
    assert digest_of(_reversed(document)) == digest
    changed = h.every_component()
    h.component(changed, "head")["text"] = "Open incidents"
    assert digest_of(changed) != digest


def _tile_only() -> Dict[str, Any]:
    return {"format": "automatos-page/v1", "components": [
        {"id": "root", "component": "Stack", "children": ["counts"]},
        {"id": "counts", "component": "Tiles", "tiles": [{"label": "All", "type": "incident"}]}]}


def test_the_lock_rule():
    example = h.example_page()
    # says nothing: locked exactly when it shows an evidence type, through a component or a tile
    assert locked_by(example, h.DECLARED) is False
    assert locked_by(example, h.EVIDENCE) is True
    assert locked_by(_tile_only(), h.EVIDENCE) is True
    assert locked_by(_tile_only(), h.DECLARED) is False
    # says true: locked whatever it shows
    assert locked_by({**example, "locked": True}, h.DECLARED) is True
    # says false: unlocked even showing an evidence type
    assert locked_by({**example, "locked": False}, h.EVIDENCE) is False
    # the evidence types a document shows, each once
    assert evidence_types_named(example, h.EVIDENCE) == ("incident",)
    assert evidence_types_named(example, h.DECLARED) == ()
