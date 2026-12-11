"""PRD-299 Wave 4 (the code graph and the Knowledge Graph): what the approval card of a waiting knowledge write names.

A card names what the call acts on (F091), from the ids it carries (``subject_targets.resolve_targets``). These
calls carry no id that table reaches, so their card is given its names here, on every turn:

- ``platform_codegraph_delete_project``: the code project by its name, and that it is deleted with everything indexed
  from it; a project the workspace does not have is missing, and nobody is asked (``codegraph_delete_key_writes``);
- ``platform_build_knowledge_graph``, ``platform_delete_knowledge_graph`` and ``platform_import_knowledge_graph``:
  the workspace's Knowledge Graph and what happens to it, an import's with the number of nodes and links sent and
  whether they replace the graph or are merged in (``graph_key_writes``).

A lookup that fails names nothing and refuses: no card asks about what it cannot name. Every other action's card is
as it was.
"""
from __future__ import annotations

import logging
from typing import Any, List, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

Targets = Tuple[List[Any], List[Any]]

COULD_NOT_NAME = "What this call acts on could not be read, so nothing was asked or done. Try again."


def _named(db: Any, workspace_id: Any, params: Mapping[str, Any], action: str) -> Targets:
    from modules.tools.discovery import codegraph_delete_key_writes as code_project
    from modules.tools.discovery import graph_key_writes as graph

    if action == code_project.DELETE:
        return code_project.card_targets(db, workspace_id, params)
    if action in graph.RUN_FAILED:
        return graph.card_targets(action, params), []
    return [], []


def knowledge_card_targets(db: Any, workspace_id: Any, params: Any, action: Optional[str]) -> Targets:
    """``(found, missing)`` for the card of ``action``'s call (see the module); ``([], [])`` for any other action."""
    from modules.tools.execution.subject_targets import Target

    if not action or not isinstance(params, Mapping):
        return [], []
    try:
        return _named(db, workspace_id, params, action)
    except Exception:
        logger.exception("[knowledge-cards] could not name what %s acts on; nothing asked", action)
        return [], [Target("", None, "item", why=COULD_NOT_NAME)]


__all__ = ["COULD_NOT_NAME", "knowledge_card_targets"]
