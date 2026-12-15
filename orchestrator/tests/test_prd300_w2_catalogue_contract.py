"""PRD-300 Wave 2: ``orchestrator/contracts/a2ui-pages-catalogue.json`` is core's catalogue, as the browser reads it.

The file is built from ``describe_catalogue()``: ``{catalog_id, components: [{name, on, properties: [{name,
required, binds}]}]}``, the components in the catalogue's own order and the properties in each component's,
written with a two-space indent and a newline at the end. The frontend's test reads the same file and holds the
TypeScript catalogue to it, so a change to the catalogue that leaves this file behind fails here first.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from services.a2ui_pages.catalogue import CATALOG_ID, COMPONENT_NAMES, describe_catalogue

CONTRACT = Path(__file__).resolve().parents[1] / "contracts" / "a2ui-pages-catalogue.json"
PROPERTY_KEYS = ("name", "required", "binds")


def built() -> Dict[str, Any]:
    """The contract as ``describe_catalogue()`` gives it."""
    described = describe_catalogue()
    return {
        "catalog_id": described["id"],
        "components": [{
            "name": component["name"],
            "on": component["on"],
            "properties": [{key: prop[key] for key in PROPERTY_KEYS} for prop in component["properties"]],
        } for component in described["components"]],
    }


def test_the_file_is_the_catalogue_as_described():
    assert json.loads(CONTRACT.read_text(encoding="utf-8")) == built()


def test_the_file_is_written_with_a_two_space_indent_and_a_newline_at_the_end():
    assert CONTRACT.read_text(encoding="utf-8") == json.dumps(built(), indent=2) + "\n"


def test_the_file_names_cores_catalogue_and_every_component_in_order():
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    assert contract["catalog_id"] == CATALOG_ID
    assert tuple(component["name"] for component in contract["components"]) == COMPONENT_NAMES


def test_the_dashboard_components_bind_where_the_catalogue_says():
    contract = {component["name"]: component for component in built()["components"]}
    binds = {name: [prop["name"] for prop in contract[name]["properties"] if prop["binds"]]
             for name in ("Stat", "Chart", "Table", "List", "Progress", "Heading", "Text", "Section")}
    assert binds == {"Stat": ["value", "change", "trend"], "Chart": ["series"], "Table": ["rows"], "List": ["items"],
                     "Progress": ["value", "of"], "Heading": ["text"], "Text": ["text"], "Section": []}
