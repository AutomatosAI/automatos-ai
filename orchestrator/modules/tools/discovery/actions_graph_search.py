"""PRD-299 Wave 4: the Knowledge Graph's label search as a platform action (``GET /api/knowledge/graph/search``).

Its handler is ``handlers_graph_search.handle_graph_search_nodes``; a server key searches the shared view of the
graph, as every graph read gives it (``graph_key_view``).
"""

from .action_registry import ActionDefinition, ActionRegistry


def register_graph_search_actions(registry: ActionRegistry) -> None:
    """Register the Knowledge Graph's label search."""
    registry.register(ActionDefinition(
        name="platform_graph_search_nodes",
        description=(
            "Find Knowledge Graph concepts whose label matches some text: exact matches first, then those that "
            "start with it, then those that contain it, with better-connected concepts first. Returns each "
            "concept's id, label, kind and community id. Use it to find the exact concept before "
            "platform_graph_neighbors, platform_graph_path or platform_graph_impact."
        ),
        category="graph",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1, "maxLength": 200,
                          "description": "Text to match against concept labels, e.g. 'pricing'."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100,
                          "description": "Most matches to return, 1 to 100 (default 25)."},
            },
            "required": ["query"],
        },
        permission_level="read",
        tags=["graph", "search", "concept", "find", "label"],
        examples=[
            "find the concepts about pricing in the knowledge graph",
            "which graph nodes mention Harbour Blend?",
        ],
    ))
