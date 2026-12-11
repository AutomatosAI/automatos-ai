"""``platform_delete_template`` (PRD-299 wave 4): a document template deleted, as
``DELETE /api/documents/templates/{id}`` deletes it. A person confirms first, for every caller. Handler and a server
key's rule: ``template_key_deletes``."""

from .action_registry import ActionDefinition, ActionRegistry


def register_template_delete_actions(registry: ActionRegistry) -> None:
    """Register platform_delete_template."""
    registry.register(ActionDefinition(
        name="platform_delete_template",
        description=(
            "Delete a document template of the workspace, named by its template_id from "
            "platform_list_templates. Documents already made from it stay. Use only when the user "
            "explicitly asks. A person confirms first."
        ),
        category="documents",
        parameters={
            "type": "object",
            "properties": {
                "template_id": {
                    "type": "string",
                    "format": "uuid",
                    "description": "UUID of the template (from platform_list_templates).",
                },
            },
            "required": ["template_id"],
        },
        permission_level="destructive",
        requires_confirmation=True,
        tags=["documents", "templates", "delete", "destructive"],
        examples=["delete the old invoice template", "remove that template"],
    ))


__all__ = ["register_template_delete_actions"]
