"""Strict MCP-Out annotation precedence & ActionDefinition policy adapter (PRD-295 D10).

Rules (never blindly trust remote MCP server hints):
1. ``destructiveHint is True`` ALWAYS wins — even if ``readOnlyHint is True`` ->
   ``permission_level="destructive"``, ``requires_confirmation=True``.
2. A tool a workspace admin listed in the server's ``read_only_tools`` ("Only reads") ->
   ``permission_level="read"``, ``requires_confirmation=False``, whatever ``readOnlyHint`` says.
   Many servers mark no tool at all; the admin's word stands in for the missing hint. Rule 1 still
   wins over it.
3. ``readOnlyHint is not True`` (False, None, or omitted) ->
   ``permission_level="external_write"``, ``requires_confirmation=True``.
4. ``readOnlyHint is True`` (and ``destructiveHint is not True``) ->
   ``permission_level="read"``, skipping approval (``requires_confirmation=False``) ONLY when
   the server is marked ``trust_read_only_hints=True`` by a workspace admin OR the tool name
   is explicitly approved in ``admin_reviewed_allow_tools``; otherwise ``requires_confirmation=True``.
"""

from __future__ import annotations

from typing import Any, Dict, FrozenSet, Iterable, Mapping, Tuple

from modules.tools.discovery.action_registry import ActionDefinition


def _names(raw: Iterable[str]) -> FrozenSet[str]:
    """The non-empty, stripped tool names in ``raw``."""
    return frozenset(str(t).strip() for t in raw if str(t).strip())


def classify_mcp_tool(
    tool_meta: Mapping[str, Any],
    *,
    trust_read_only_hints: bool = False,
    admin_reviewed_allow_tools: Iterable[str] = (),
    admin_read_only_tools: Iterable[str] = (),
) -> Tuple[str, bool]:
    """Return ``(permission_level, requires_confirmation)`` for one remote MCP tool, by the rules above."""
    annotations = tool_meta.get("annotations")
    if not isinstance(annotations, Mapping):
        annotations = {}

    raw_dest = annotations.get("destructiveHint")
    destructive = raw_dest is True or (
        isinstance(raw_dest, str) and raw_dest.strip().lower() not in ("", "false", "0")
    )
    read_only = annotations.get("readOnlyHint") is True
    tool_name = str(tool_meta.get("name") or "").strip()
    reviewed_set = _names(admin_reviewed_allow_tools)

    # Rule 1: destructiveHint=True ALWAYS wins, even over readOnlyHint=True.
    if destructive:
        return "destructive", True

    # Rule 2: a tool the admin marked "Only reads" is a read, with or without the server's hint.
    if tool_name and tool_name in _names(admin_read_only_tools):
        return "read", False

    # Rule 3: missing/false readOnlyHint fails closed as external_write + approval.
    if not read_only:
        return "external_write", True

    # Rule 4: readOnlyHint=True skips approval ONLY on admin-trusted server or admin-pinned allow_tools.
    skip_approval = bool(trust_read_only_hints) or (tool_name in reviewed_set)
    return "read", (not skip_approval)


def mcp_action_definition(
    server_name: str,
    full_name: str,
    tool_meta: Mapping[str, Any],
    *,
    trust_read_only_hints: bool = False,
    admin_reviewed_allow_tools: Iterable[str] = (),
    admin_read_only_tools: Iterable[str] = (),
) -> ActionDefinition:
    """Materialize a unified ``ActionDefinition`` for one remote MCP-Out tool."""
    permission_level, requires_confirmation = classify_mcp_tool(
        tool_meta,
        trust_read_only_hints=trust_read_only_hints,
        admin_reviewed_allow_tools=admin_reviewed_allow_tools,
        admin_read_only_tools=admin_read_only_tools,
    )
    input_schema = tool_meta.get("inputSchema")
    params: Dict[str, Any] = (
        dict(input_schema)
        if isinstance(input_schema, Mapping)
        else {"type": "object", "properties": {}}
    )
    return ActionDefinition(
        name=full_name,
        description=str(tool_meta.get("description") or f"MCP tool {tool_meta.get('name', '')}")[:1000],
        category=f"mcp:{server_name}",
        parameters=params,
        permission_level=permission_level,
        requires_confirmation=requires_confirmation,
        workspace_scoped=True,
    )
