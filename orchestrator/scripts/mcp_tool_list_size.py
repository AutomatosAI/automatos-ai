"""PRD-299 US-502: how large the ``tools/list`` answer of ``POST /api/v1/mcp`` is for a client's model.

Run:  cd orchestrator && python -m scripts.mcp_tool_list_size [scope ...]

With no scope it measures each of the key screen's two choices ("read everything" and "read and write",
``services.key_scope_choices``); with scopes, a key holding exactly those. For each key it measures the
default list and the ``?tools=all`` list, in a workspace shown every category:

- ``tools``: how many tools the list holds;
- ``list_bytes``: the tools as ``tools/list`` sends them (name, description, inputSchema and annotations),
  as compact JSON;
- ``schema_bytes``: each tool as the function schema a model is given (name, description and parameters),
  as compact JSON;
- ``schema_tokens``: ``schema_bytes`` divided by four.

No tokenizer is run. Bytes divided by four is an estimate that compares one list with another, the way
PRD-295 compares a short tool list with a wide one; a model's own count differs.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

BYTES_PER_TOKEN = 4
DEFAULT_LIST = "default"
FULL_LIST = "all"  # ?tools=all
COLUMNS = ("key", "list", "tools", "list_bytes", "schema_bytes", "schema_tokens")


@dataclass(frozen=True)
class ListSize:
    """One ``tools/list`` answer, measured."""

    tools: int
    list_bytes: int
    schema_bytes: int
    schema_tokens: int


def compact_bytes(value: Any) -> int:
    """The UTF-8 length of ``value`` as JSON with no spaces between its parts."""
    return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def function_schemas(tools: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Each MCP tool as the function schema a model is given: its name, description and parameters."""
    return [{"name": tool["name"], "description": tool.get("description", ""),
             "parameters": tool.get("inputSchema", {})} for tool in tools]


def measure(tools: Sequence[Mapping[str, Any]]) -> ListSize:
    """The size of one list of MCP tools."""
    schema_bytes = compact_bytes(function_schemas(tools))
    return ListSize(tools=len(tools), list_bytes=compact_bytes(list(tools)), schema_bytes=schema_bytes,
                    schema_tokens=round(schema_bytes / BYTES_PER_TOKEN))


def sizes_for(scopes: Sequence[str]) -> Dict[str, ListSize]:
    """The default list and the full list of a key with these scopes, in a workspace shown every category."""
    from services.mcp_server.catalogue import tools_for

    return {DEFAULT_LIST: measure(tools_for(scopes)), FULL_LIST: measure(tools_for(scopes, list_all=True))}


def preset_sizes() -> Dict[str, Dict[str, ListSize]]:
    """Both lists for each of the key screen's two choices, by the choice's id."""
    from services.key_scope_choices import key_scope_choices

    return {preset.id: sizes_for(preset.scopes) for preset in key_scope_choices().presets}


def render(measured: Mapping[str, Mapping[str, ListSize]]) -> str:
    """The measurements as a Markdown table, one row for each key and list."""
    rows = [f"| {key} | {which} | {size.tools} | {size.list_bytes:,} | {size.schema_bytes:,} | {size.schema_tokens:,} |"
            for key, lists in measured.items() for which, size in lists.items()]
    head = "| " + " | ".join(COLUMNS) + " |"
    rule = "|" + "---|" * len(COLUMNS)
    return "\n".join([head, rule, *rows])


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Print the table: for the scopes given, or for the key screen's two choices when none is."""
    scopes = list(sys.argv[1:] if argv is None else argv)
    measured = {" ".join(scopes): sizes_for(scopes)} if scopes else preset_sizes()
    sys.stdout.write(render(measured) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
