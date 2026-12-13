"""PRD-289 §5.11: in a room's later run every tool is refused unless it is known to only read.

A room's later run reads and reports, and does nothing else (``core.security.room_turn``). The platform executor
holds a platform action to that (``room_reads.writes_in_a_later_run``: only what ``READ_IN_A_LATER_RUN`` lists), but
many tools never reach it: app actions, partner-pack tools, the document makers, the database and file tools, the
shell, HTTP and SSH tools. Every one of them passes ``UnifiedToolExecutor.execute_tool``, so in a later run that
one seam (``reads_only_in_a_later_run``) refuses a tool by its name, before anything routes it, unless it is:

* **a platform action** (``platform_*``, and the ``platform_execute`` dispatcher, whose action the platform
  executor judges by its own name; a ``workspace_*`` action it dispatches reaches ``WorkspaceClient``, which
  refuses every call in a room's turn); or
* **on ``READS_NARROWED_TO_THE_ROOM``**: a tool that only reads, and whose reads are already narrowed to what a
  room may read. ``semantic_search`` reads the documents through ``modules.rag.retrieval_filters`` (shared only
  in a room's turn); the four multimodal searches read knowledge items through
  ``MultimodalKnowledgeTools._scope`` (``ROOM_ITEMS_CLAUSE`` in a room's turn). ``search_knowledge`` is not on
  it: its ``past_work`` scope reads the board's done cards, which no room rule narrows.

Any tool added later is refused in a later run until it is listed here. The refusal is
``room_reads.LATER_READS_ONLY``. A turn a product's end user asked for (PRD-303 D4) is held the same way, with
``room_reads.READS_ONLY_FOR_AN_END_USER``. A person's live turn in a room and every turn outside a room run as
before.

The memory tool never reaches this seam (the agent factory runs it itself); it refuses every command in any
room's turn (``modules.memory.memory_tool``).
"""
from __future__ import annotations

import functools
import inspect
import logging
from typing import Any, Awaitable, Callable, Dict

from core.security.room_turn import nobodys_authority

logger = logging.getLogger(__name__)

PLATFORM_PREFIX = "platform_"
READS_NARROWED_TO_THE_ROOM = frozenset({
    "semantic_search",
    "search_multimodal",
    "search_tables",
    "search_images",
    "search_formulas",
})

ExecuteTool = Callable[..., Awaitable[Dict[str, Any]]]


def _resolved(tool_name: Any) -> Any:
    """The tool ``execute_tool`` runs for ``tool_name`` (its F088 alias resolved), by name."""
    from modules.tools.execution.unified_executor import TOOL_ALIASES

    return TOOL_ALIASES.get(tool_name, tool_name) if isinstance(tool_name, str) else tool_name


def known_to_only_read(tool_name: Any) -> bool:
    """Whether a later run may call ``tool_name``: a platform action or built-in module tool (whose registry and
    ``room_reads.writes_in_a_later_run`` then judge it by permission level), or a tool on
    ``READS_NARROWED_TO_THE_ROOM``. Decided by the name alone."""
    from services.module_host.built_in.tools import is_built_in_tool

    name = _resolved(tool_name)
    return isinstance(name, str) and (
        name.startswith(PLATFORM_PREFIX)
        or is_built_in_tool(name)
        or name in READS_NARROWED_TO_THE_ROOM
    )


def reads_only_in_a_later_run(execute_tool: ExecuteTool) -> ExecuteTool:
    """Wrap ``UnifiedToolExecutor.execute_tool``: in a room's later run, and in a turn an end user asked for, a tool
    not ``known_to_only_read`` is refused before anything routes it; anywhere else the call runs as before."""
    signature = inspect.signature(execute_tool)

    @functools.wraps(execute_tool)
    async def wrapped(self: Any, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        if nobodys_authority():  # a later run, or a turn an end user asked for (PRD-303 D4)
            tool_name = signature.bind(self, *args, **kwargs).arguments.get("tool_name")
            if not known_to_only_read(tool_name):
                from modules.tools.discovery.room_reads import reads_only_said

                logger.info("[rooms] tool %s refused on a room turn that reads only: not known to only read",
                            tool_name)
                return {"success": False, "error": reads_only_said(), "tool": tool_name}
        return await execute_tool(self, *args, **kwargs)
    return wrapped


__all__ = ["PLATFORM_PREFIX", "READS_NARROWED_TO_THE_ROOM", "known_to_only_read", "reads_only_in_a_later_run"]
