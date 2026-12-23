"""PRD-299 Wave 4: the Knowledge Graph's writes as platform actions: a community's label, a rebuild, the delete and
an import (``PATCH /api/knowledge/graph/community/{id}/label``, ``POST /api/knowledge/graph/build``,
``DELETE /api/knowledge/graph`` and ``POST /api/knowledge/graph/import``).

Their handlers are ``handlers_graph_writes``; what each call may do, and what a server key reads back, is
``graph_key_writes``.
"""

from .action_registry import ActionDefinition, ActionRegistry



def _no_parameters() -> dict:
    """A schema that takes no parameters, new for each action."""
    return {"type": "object", "properties": {}, "required": []}


def _register_label(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_label_graph_community",
        description=(
            "Rename a Knowledge Graph community and, optionally, rewrite its summary. A label set here is kept "
            "through later rebuilds. Get the community id from platform_graph_search_nodes."
        ),
        category="graph",
        parameters={
            "type": "object",
            "properties": {
                "community_id": {"type": "integer", "minimum": 0, "description": "The community's id."},
                "title": {"type": "string", "minLength": 1, "maxLength": 80,
                          "description": "The community's new title, at most 80 characters."},
                "summary": {"type": "string", "maxLength": 240,
                            "description": "Optional new summary, at most 240 characters."},
            },
            "required": ["community_id", "title"],
        },
        permission_level="write",
        tags=["graph", "community", "label", "rename", "summary"],
        examples=["rename graph community 3 to 'Wholesale customers'"],
    ))


def _register_build(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_build_knowledge_graph",
        description=(
            "Rebuild the workspace's Knowledge Graph from its documents now. This reads every source with a model "
            "and can take many minutes. It starts the build and answers at once; check platform_graph_stats' "
            "last_built for when it finishes."
        ),
        category="graph",
        parameters=_no_parameters(),
        permission_level="write",
        tags=["graph", "build", "rebuild", "refresh", "knowledge"],
        examples=["rebuild the knowledge graph", "refresh the knowledge graph from our documents"],
    ))


def _register_delete(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_delete_knowledge_graph",
        description=(
            "Delete the workspace's whole Knowledge Graph (the graph, its communities, its summary and its "
            "picture). The documents stay; only a rebuild draws the graph again. Use only when the user explicitly "
            "asks to remove the graph."
        ),
        category="graph",
        parameters=_no_parameters(),
        permission_level="destructive",
        requires_confirmation=True,
        tags=["graph", "delete", "remove", "knowledge"],
        examples=["delete the knowledge graph"],
    ))


def _register_import(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_import_knowledge_graph",
        description=(
            "Import a graphify graph (NetworkX node_link_data: an object with 'nodes' and 'links') into the "
            "workspace's Knowledge Graph, replacing it, or with merge true adding the new nodes and links to it. "
            "Clustering is run again."
        ),
        category="graph",
        parameters={
            "type": "object",
            "properties": {
                "graph": {"type": "object", "required": ["nodes"],
                          "description": "node_link_data: 'nodes' (each with an 'id') and 'links' (each with a "
                                         "'source' and a 'target')."},
                "merge": {"type": "boolean",
                          "description": "True to merge into the existing graph; false (default) replaces it."},
            },
            "required": ["graph"],
        },
        permission_level="write",
        requires_confirmation=True,
        tags=["graph", "import", "graphify", "merge", "knowledge"],
        examples=["import this graphify graph into the knowledge graph"],
    ))


def register_graph_writes_actions(registry: ActionRegistry) -> None:
    """Register the Knowledge Graph's writes."""
    _register_label(registry)
    _register_build(registry)
    _register_delete(registry)
    _register_import(registry)
