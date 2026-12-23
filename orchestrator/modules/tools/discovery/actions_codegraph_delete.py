"""PRD-299 Wave 4: the code graph's delete as a platform action (``DELETE /api/code-graph/projects/{project_id}``).

Its handler is ``handlers_codegraph_delete.codegraph_delete_project``; what a server key may delete and reads back
is ``codegraph_delete_key_writes``.
"""

from .action_registry import ActionDefinition, ActionRegistry


def register_codegraph_delete_actions(registry: ActionRegistry) -> None:
    """Register the code project delete."""
    registry.register(ActionDefinition(
        name="platform_codegraph_delete_project",
        description=(
            "Delete an indexed code project and everything indexed from it (symbols, relationships, call graph, "
            "file list). Name the project by its name from platform_codegraph_list_projects. This is permanent: "
            "the repository can only be indexed again from scratch. Use only when the user explicitly asks to "
            "remove a code project."
        ),
        category="codegraph",
        parameters={
            "type": "object",
            "properties": {
                "project": {"type": "string", "maxLength": 255, "description": "The indexed project's name."},
            },
            "required": ["project"],
        },
        permission_level="destructive",
        requires_confirmation=True,
        tags=["codegraph", "code", "delete", "remove", "project"],
        examples=[
            "delete the old storefront code project",
            "remove the shop repo from the code graph",
        ],
    ))
