"""PRD-300 W1 (US-101, §5.2): core's catalogue is an A2UI 1.0 catalog, built from one table.

Pure, no database. Pinned:

* the catalog document loads in a2ui-core as a 1.0 catalog (``Catalog.from_json``, through ``library.py``), with
  every component of the table and no function;
* it is laid out as a 1.0 catalog: the top-level keys, ``catalogId`` and ``$id`` core's, ``protocolVersion`` 1.0,
  ``anyComponent`` the union of every component, ``anyFunction`` the union of none, each component closed with
  its ``component`` a constant, and references only to itself and to ``common_types.json``;
* its caps are the table's (§5.2 and D14);
* (D23, editing in place) nine components take an optional ``width``, a closed list that never binds; a module's
  record components and a ``Stack`` take none;
* ``catalog_document()`` and ``describe_catalogue()`` give a new dict on every call, and name the same components
  and properties in the same order; the words say which properties bind and which components are a module's.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

from services.a2ui_pages.catalogue import (
    A2UI_VERSION, CATALOG_ID, COMPONENT_NAMES, FEED_COMPONENTS, LAYOUT_COMPONENTS, RECORD_COMPONENTS, RULES,
    catalog_document, describe_catalogue,
)
from services.a2ui_pages.library import library_catalog

SIXTEEN = ("Stack", "Columns", "Heading", "Text", "Section", "Stat", "Chart", "Table", "List", "Progress", "Tiles",
           "RecordList", "Record", "RecordForm", "Timeline", "Button")
TOP_LEVEL_KEYS = ["$schema", "$id", "protocolVersion", "title", "description", "catalogId", "instructions",
                  "components", "functions", "$defs"]
COMMON_REFS = {"common_types.json#/$defs/ComponentId", "common_types.json#/$defs/DataBinding"}
BINDING = {"$ref": "common_types.json#/$defs/DataBinding"}


def _refs(node: Any) -> List[str]:
    if isinstance(node, dict):
        found = [node["$ref"]] if isinstance(node.get("$ref"), str) else []
        return found + [ref for value in node.values() for ref in _refs(value)]
    if isinstance(node, list):
        return [ref for item in node for ref in _refs(item)]
    return []


def _prop(name: str, prop: str) -> Dict[str, Any]:
    return catalog_document()["components"][name]["properties"][prop]


def test_the_catalog_document_loads_in_the_library_as_a_1_0_catalog_with_every_component_and_no_function():
    catalog = library_catalog()

    assert catalog.catalog_id == CATALOG_ID
    assert catalog.declared_protocol_version == A2UI_VERSION == "1.0"
    assert sorted(catalog.components) == sorted(SIXTEEN)
    assert dict(catalog.functions) == {}
    assert sorted(catalog.validation_schema["components"]) == sorted(SIXTEEN)


def test_the_catalog_document_is_laid_out_as_a_1_0_catalog():
    document = catalog_document()

    assert list(document) == TOP_LEVEL_KEYS
    assert document["catalogId"] == document["$id"] == CATALOG_ID
    assert document["protocolVersion"] == "1.0"
    assert document["functions"] == {}
    assert document["instructions"] == "\n".join(RULES)
    assert document["$defs"] == {
        "anyComponent": {"oneOf": [{"$ref": f"#/components/{name}"} for name in SIXTEEN],
                         "discriminator": {"propertyName": "component"}},
        "anyFunction": {"not": {}},
    }
    assert list(document["components"]) == list(SIXTEEN)
    for name, schema in document["components"].items():
        assert schema["type"] == "object" and schema["additionalProperties"] is False, name
        assert schema["properties"]["component"] == {"const": name}
        assert schema["properties"]["id"] == {"$ref": "common_types.json#/$defs/ComponentId"}
        assert schema["required"][:2] == ["id", "component"]
        assert schema["description"].endswith(".")
    for ref in _refs(document):
        assert ref.startswith("#/components/") or ref in COMMON_REFS, ref


def test_the_catalogue_has_the_sixteen_components_in_its_three_groups():
    assert COMPONENT_NAMES == SIXTEEN
    assert LAYOUT_COMPONENTS + FEED_COMPONENTS + RECORD_COMPONENTS == SIXTEEN
    assert LAYOUT_COMPONENTS == ("Stack", "Columns", "Heading", "Text", "Section")
    assert FEED_COMPONENTS == ("Stat", "Chart", "Table", "List", "Progress")


def test_the_caps_of_the_table_are_in_the_catalog_document():
    stack, columns = _prop("Stack", "children"), _prop("Columns", "children")
    assert (stack["minItems"], stack["maxItems"]) == (1, 20)
    assert (columns["minItems"], columns["maxItems"]) == (2, 4)
    assert columns["items"] == {"$ref": "common_types.json#/$defs/ComponentId"} and columns["type"] == "array"
    assert _prop("Heading", "text")["oneOf"] == [{"type": "string", "minLength": 1, "maxLength": 120}, BINDING]
    assert _prop("Text", "text")["oneOf"][0]["maxLength"] == 2000
    assert _prop("Stat", "value")["oneOf"][1] == BINDING
    assert _prop("Stat", "good")["enum"] == ["up", "down", "none"]
    assert _prop("Chart", "kind")["enum"][:4] == ["bar", "line", "area", "parts"]   # the first four kept first
    assert len(_prop("Chart", "kind")["enum"]) == 15
    series = _prop("Chart", "series")
    assert (series["minItems"], series["maxItems"]) == (1, 5)
    assert series["items"]["properties"]["points"]["oneOf"][1] == BINDING
    table_columns = _prop("Table", "columns")
    assert (table_columns["minItems"], table_columns["maxItems"]) == (1, 8)
    assert _prop("Table", "rows")["oneOf"][0]["maxItems"] == 50
    limit = _prop("Table", "limit")
    assert (limit["type"], limit["minimum"], limit["maximum"]) == ("integer", 1, 50)
    style = _prop("Stat", "format")["properties"]["style"]
    assert style["enum"] == ["number", "currency", "percent", "duration", "date", "datetime"]
    assert _prop("Stat", "format")["properties"]["digits"]["maximum"] == 6
    assert _prop("Stat", "feed")["pattern"] == r"^[a-z][a-z0-9_]{0,31}$"
    section_title, section_children = _prop("Section", "title"), _prop("Section", "children")
    assert section_title == {"type": "string", "minLength": 1, "maxLength": 60,
                             "description": section_title["description"]}
    assert (section_children["minItems"], section_children["maxItems"]) == (1, 20)
    items = _prop("List", "items")
    assert items["oneOf"][1] == BINDING and (items["oneOf"][0]["minItems"], items["oneOf"][0]["maxItems"]) == (0, 50)
    item = items["oneOf"][0]["items"]
    assert list(item["properties"]) == ["title", "second", "status", "time"] and item["required"] == ["title"]
    assert item["properties"]["title"]["maxLength"] == 500 and item["additionalProperties"] is False
    list_limit = _prop("List", "limit")
    assert (list_limit["type"], list_limit["minimum"], list_limit["maximum"]) == ("integer", 1, 50)
    assert _prop("Progress", "value")["oneOf"][1] == BINDING and _prop("Progress", "of")["oneOf"][1] == BINDING
    assert _prop("Progress", "of")["oneOf"][0]["type"] == "number"
    assert (_prop("Progress", "unit")["minLength"], _prop("Progress", "unit")["maxLength"]) == (1, 16)
    events = [variant["properties"]["event"]["properties"]["name"]["const"]
              for variant in _prop("Button", "action")["oneOf"]]
    assert events == ["record_action", "open_page", "open_room", "open_ticket"]


WIDTHS = ["quarter", "third", "half", "two-thirds", "full"]
TAKE_A_WIDTH = ("Columns", "Heading", "Text", "Section", "Stat", "Chart", "Table", "List", "Progress")


def test_nine_components_take_an_optional_width_that_never_binds():
    document, described = catalog_document(), describe_catalogue()

    for name in SIXTEEN:
        schema = document["components"][name]
        assert ("width" in schema["properties"]) is (name in TAKE_A_WIDTH), name
    for name in TAKE_A_WIDTH:
        width = _prop(name, "width")
        assert (width["type"], width["enum"]) == ("string", WIDTHS) and "width" not in document["components"][name][
            "required"]
    entries = [prop for entry in described["components"] for prop in entry["properties"] if prop["name"] == "width"]
    assert len(entries) == len(TAKE_A_WIDTH) and not any(prop["binds"] or prop["required"] for prop in entries)
    assert "ignored on a child of a Columns" in entries[0]["what"] and "full when left out" in entries[0]["what"]


def test_the_rules_say_a_dashboard_is_laid_out_by_width_and_columns_lays_out_a_module_page():
    (rule,) = [rule for rule in RULES if rule.startswith("A dashboard is laid out by width")]
    assert "quarter, third, half, two-thirds or full" in rule and "12-column grid" in rule
    assert "Columns lays out a module's page" in rule


def test_nothing_in_the_catalog_document_is_a_function_or_a_template():
    text = json.dumps(catalog_document())
    assert "@call" not in text and "FunctionCall" not in text and "ChildList" not in text
    assert "functionCall" not in text and "DynamicString" not in text


def test_each_call_gives_a_new_dict():
    first = catalog_document()
    assert first is not catalog_document() and first == catalog_document()
    first["components"].clear()
    first["$defs"]["anyComponent"]["oneOf"].clear()
    assert len(catalog_document()["components"]) == len(SIXTEEN)
    assert len(catalog_document()["$defs"]["anyComponent"]["oneOf"]) == len(SIXTEEN)

    described = describe_catalogue()
    described["components"].clear()
    described["rules"].clear()
    assert len(describe_catalogue()["components"]) == len(SIXTEEN) and describe_catalogue()["rules"]


def test_the_words_and_the_document_name_the_same_components_and_properties():
    described, document = describe_catalogue(), catalog_document()

    assert described["id"] == CATALOG_ID and described["version"] == "1.0"
    assert [entry["name"] for entry in described["components"]] == list(document["components"])
    for entry in described["components"]:
        schema = document["components"][entry["name"]]
        assert [prop["name"] for prop in entry["properties"]] == list(schema["properties"])[2:]
        required = [prop["name"] for prop in entry["properties"] if prop["required"]]
        assert schema["required"] == ["id", "component", *required]
        assert entry["draws"] == schema["description"]
        assert entry["on"] == ("module" if entry["name"] in RECORD_COMPONENTS else "any")
        for prop in entry["properties"]:
            assert prop["what"].endswith(".") and prop["what"] == schema["properties"][prop["name"]]["description"]
    binds = {(entry["name"], prop["name"]) for entry in described["components"] for prop in entry["properties"]
             if prop["binds"]}
    assert binds == {("Heading", "text"), ("Text", "text"), ("Stat", "value"), ("Stat", "change"), ("Stat", "trend"),
                     ("Chart", "series"), ("Table", "rows"), ("List", "items"), ("Progress", "value"),
                     ("Progress", "of")}
    assert all(rule.endswith(".") for rule in described["rules"])


def test_the_words_hold_no_em_dash():
    assert "—" not in json.dumps(describe_catalogue(), ensure_ascii=False)
    assert "—" not in json.dumps(catalog_document(), ensure_ascii=False)
