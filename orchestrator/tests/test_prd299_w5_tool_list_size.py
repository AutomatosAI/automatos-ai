"""PRD-299 US-501 and US-502: the size of the tools/list answer is measured, and the setting-up page says how.

``scripts/mcp_tool_list_size.py`` measures a list as the function schemas a model is given, in compact JSON,
and estimates tokens as bytes divided by four. These tests hold the arithmetic, that both of the key screen's
choices are measured from the live registry, and that the page names the route, its setting and the script.
"""
from __future__ import annotations

import json
from pathlib import Path

from scripts import mcp_tool_list_size as size

REPO = Path(__file__).resolve().parents[2]
PAGE = REPO / "docs" / "runbooks" / "connect-an-ai-client-over-mcp.md"
TOOL = {"name": "platform_list_tasks", "description": "List the board's tasks.",
        "inputSchema": {"type": "object", "properties": {"status": {"type": "string"}}},
        "annotations": {"readOnlyHint": True, "destructiveHint": False}}
SCHEMA = ('[{"name":"platform_list_tasks","description":"List the board\'s tasks.",'
          '"parameters":{"type":"object","properties":{"status":{"type":"string"}}}}]')


def test_a_tool_is_measured_as_its_function_schema_in_compact_json():
    measured = size.measure([TOOL])

    assert measured.tools == 1
    assert measured.schema_bytes == len(SCHEMA.encode("utf-8"))
    assert measured.schema_tokens == round(len(SCHEMA.encode("utf-8")) / size.BYTES_PER_TOKEN)
    assert measured.list_bytes == len(json.dumps([TOOL], separators=(",", ":")).encode("utf-8"))
    assert measured.list_bytes > measured.schema_bytes  # the annotations are sent, and are no part of the schema


def test_bytes_are_counted_and_not_characters():
    assert size.compact_bytes({"a": "é"}) == len('{"a":"é"}'.encode("utf-8")) == 10


def test_each_choice_of_the_key_screen_is_measured_and_its_default_list_is_the_smaller():
    measured = size.preset_sizes()

    assert set(measured) == {"read_everything", "read_and_write"}
    for lists in measured.values():
        default, full = lists[size.DEFAULT_LIST], lists[size.FULL_LIST]
        assert 0 < default.tools <= full.tools and default.schema_bytes <= full.schema_bytes
    assert measured["read_everything"][size.FULL_LIST].tools < measured["read_and_write"][size.FULL_LIST].tools


def test_a_key_whose_scopes_open_nothing_is_measured_as_an_empty_list():
    assert size.sizes_for(["mcp:connect"])[size.DEFAULT_LIST] == size.ListSize(
        tools=0, list_bytes=len("[]"), schema_bytes=len("[]"), schema_tokens=0)


def test_the_script_prints_a_row_for_each_list_of_the_scopes_given(capsys):
    assert size.main(["tasks:read"]) == 0

    lines = capsys.readouterr().out.strip().split("\n")
    assert lines[0] == "| key | list | tools | list_bytes | schema_bytes | schema_tokens |"
    assert [line.split(" | ")[:2] for line in lines[2:]] == [["| tasks:read", "default"], ["| tasks:read", "all"]]


def test_the_setting_up_page_names_the_route_its_setting_and_the_measurement():
    page = PAGE.read_text(encoding="utf-8")

    for needed in ("/api/v1/mcp", "MCP_SERVER_ENABLED", "mcp:connect", "?tools=all", "Authorization: Bearer",
                   "find_action", "run_action", "python -m scripts.mcp_tool_list_size"):
        assert needed in page, needed
