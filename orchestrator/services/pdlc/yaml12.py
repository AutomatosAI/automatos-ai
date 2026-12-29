"""Shared strict YAML 1.2 Core Schema loader (PRD-323 / PRD-325).

Rejects anchors, aliases, duplicate mapping keys, and YAML 1.1 implicit
``yes``/``no``/``on``/``off`` booleans without mutating global ``yaml.safe_load()``.
"""

from __future__ import annotations

import re
from collections.abc import Hashable
from typing import Any, Dict, List, Tuple, Type

import yaml

_YAML12_PLAIN = (
    ("tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), "tTfF"),
    ("tag:yaml.org,2002:int", re.compile(r"^-?[0-9]+$"), "-0123456789"),
    ("tag:yaml.org,2002:float", re.compile(r"^-?(?:0|[1-9][0-9]*)\.[0-9]+$"), "-0123456789"),
    ("tag:yaml.org,2002:null", re.compile(r"^(?:~|null|Null|NULL|)$"), ["~", "n", "N", ""]),
)


class _Yaml12BaseError(ValueError):
    """Internal marker so callers receive their configured error class."""


class Yaml12SafeLoader(yaml.SafeLoader):
    """YAML 1.2 Core Schema safe loader: strict booleans, decimal ints, no aliases/anchors."""

    # Fresh table so global yaml.safe_load() is never mutated.
    yaml_implicit_resolvers: Dict[str, List[Tuple[str, Any]]] = {}

    def compose_node(self, parent: Any, index: Any) -> Any:
        event = self.peek_event()
        if isinstance(event, yaml.AliasEvent) or getattr(event, "anchor", None):
            raise _Yaml12BaseError("YAML must not use anchors or aliases.")
        return super().compose_node(parent, index)

    def construct_yaml_int(self, node: Any) -> int:
        return int(str(self.construct_scalar(node)).replace("_", ""), 10)

    def construct_mapping(self, node: Any, deep: bool = False) -> Dict[Any, Any]:
        mapping: Dict[Any, Any] = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, Hashable):
                raise _Yaml12BaseError("Unhashable YAML mapping key.")
            if key in mapping:
                raise _Yaml12BaseError(f"Duplicate key '{key}' in YAML.")
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


Yaml12SafeLoader.add_constructor("tag:yaml.org,2002:int", Yaml12SafeLoader.construct_yaml_int)
for _tag, _pattern, _first in _YAML12_PLAIN:
    Yaml12SafeLoader.add_implicit_resolver(_tag, _pattern, list(_first))


def load_yaml12(
    raw_yaml: str,
    *,
    error_cls: Type[ValueError] = ValueError,
    label: str = "YAML",
) -> Any:
    """Parse a single YAML document under strict YAML 1.2 Core Schema rules."""
    loader = Yaml12SafeLoader(raw_yaml)
    try:
        return loader.get_single_data()
    except _Yaml12BaseError as exc:
        raise error_cls(f"{label}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise error_cls(f"Invalid {label} syntax: {exc}") from exc
    finally:
        loader.dispose()


__all__ = ["Yaml12SafeLoader", "load_yaml12"]
