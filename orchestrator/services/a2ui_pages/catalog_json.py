"""PRD-300 §5.2 (US-101): the catalogue's table written as an A2UI 1.0 catalog document.

Laid out as A2UI's basic 1.0 catalog is (``a2ui_protocol.md``, "Catalog Schema Rules and Conventions"): the
top-level keys ``$schema``, ``$id``, ``protocolVersion``, ``title``, ``description``, ``catalogId``,
``instructions``, ``components``, ``functions`` and ``$defs``; each component a flat object schema under
``components`` whose ``component`` is a constant of its name; ``$defs.anyComponent`` the union of every component
by ``#/components/<name>``, discriminated by ``component``; and, since the catalogue has no function,
``functions`` empty and ``$defs.anyFunction`` the union of none, ``{"not": {}}`` (what a2ui-core itself writes for
a catalog without functions).

Each component's schema names its ``id`` (A2UI's ``ComponentId``), its ``component`` and its own properties, and
closes with ``additionalProperties: false``: a component takes only its own properties, so A2UI's envelope keys
(``@catalogId``, ``@accessibility``, ``@metadata``, ``@checks``) are refused on core's catalogue too. A 1.0 catalog
references only itself and ``common_types.json``: this one references ``ComponentId`` and ``DataBinding`` there.
"""
from __future__ import annotations

from typing import Any, Dict, Sequence

from services.a2ui_pages.kinds import COMPONENT_ID_REF

JSON_SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
ID_KEY, COMPONENT_KEY = "id", "component"
# The union of no entries, as a2ui-core writes it (catalog.py, _EMPTY_UNION).
EMPTY_UNION: Dict[str, Any] = {"not": {}}


def document_of(components: Sequence[Any], *, catalog_id: str, version: str, title: str, description: str,
                instructions: str) -> Dict[str, Any]:
    """The catalog document of ``components`` (the catalogue's ``Component`` entries): a new dict."""
    return {
        "$schema": JSON_SCHEMA_DIALECT,
        "$id": catalog_id,
        "protocolVersion": version,
        "title": title,
        "description": description,
        "catalogId": catalog_id,
        "instructions": instructions,
        "components": {component.name: component_schema(component) for component in components},
        "functions": {},
        "$defs": {
            "anyComponent": {
                "oneOf": [{"$ref": f"#/components/{component.name}"} for component in components],
                "discriminator": {"propertyName": COMPONENT_KEY},
            },
            "anyFunction": dict(EMPTY_UNION),
        },
    }


def component_schema(component: Any) -> Dict[str, Any]:
    """One component's schema: its id, its name as a constant, its own properties (each with its words), closed."""
    properties: Dict[str, Any] = {
        ID_KEY: {"$ref": COMPONENT_ID_REF},
        COMPONENT_KEY: {"const": component.name},
    }
    for prop in component.props:
        properties[prop.name] = {**prop.kind.schema(), "description": prop.what}
    return {
        "type": "object",
        "description": component.draws,
        "properties": properties,
        "required": [ID_KEY, COMPONENT_KEY, *(prop.name for prop in component.props if prop.required)],
        "additionalProperties": False,
    }


__all__ = ["EMPTY_UNION", "JSON_SCHEMA_DIALECT", "component_schema", "document_of"]
