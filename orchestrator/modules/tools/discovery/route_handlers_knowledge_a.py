"""PRD-299 Wave 4, part knowledge-a: the handler of each new action, as it runs, for the platform executor's table.

Each handler carries its own wrapping (a server key's rule held again on the run after a person's yes), so the
executor maps the name to it as it is.
"""
from __future__ import annotations

from typing import Callable, Dict

from modules.tools.discovery.handlers_codegraph_delete import codegraph_delete_project
from modules.tools.discovery.handlers_graph_search import handle_graph_search_nodes
from modules.tools.discovery.handlers_graph_writes import (
    handle_build_knowledge_graph,
    handle_delete_knowledge_graph,
    handle_import_knowledge_graph,
    handle_label_graph_community,
)

HANDLERS: Dict[str, Callable] = {
    "platform_codegraph_delete_project": codegraph_delete_project,
    "platform_graph_search_nodes": handle_graph_search_nodes,
    "platform_label_graph_community": handle_label_graph_community,
    "platform_build_knowledge_graph": handle_build_knowledge_graph,
    "platform_delete_knowledge_graph": handle_delete_knowledge_graph,
    "platform_import_knowledge_graph": handle_import_knowledge_graph,
}

__all__ = ["HANDLERS"]
