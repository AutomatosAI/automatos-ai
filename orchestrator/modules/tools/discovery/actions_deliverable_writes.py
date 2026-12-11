"""A Deliverable's writes as platform actions (PRD-299 wave 4): delete it, add it to the knowledge base, take it out.

Each covers a REST route (``DELETE /api/deliverables/{id}``, ``POST`` and ``DELETE /api/deliverables/{id}/knowledge``)
and asks a person for every caller: a delete leaves only the database to bring the Deliverable back, the owner picks
what becomes the owner's own document (F305, F354), and a removal deletes a knowledge document. Handlers:
``handlers_deliverable_writes``; a server key's rule: ``deliverable_key_writes``.
"""

from .action_registry import ActionDefinition, ActionRegistry


def _one_deliverable() -> dict:
    """The parameters of a call naming one Deliverable (a new dict for each action)."""
    return {
        "type": "object",
        "properties": {
            "deliverable_id": {
                "type": "string",
                "format": "uuid",
                "description": "ID of the Deliverable (from platform_list_deliverables).",
            },
        },
        "required": ["deliverable_id"],
    }


def register_deliverable_write_actions(registry: ActionRegistry) -> None:
    """Register platform_delete_deliverable, platform_add_deliverable_to_knowledge and
    platform_remove_deliverable_from_knowledge."""
    _register_delete(registry)
    _register_add_to_knowledge(registry)
    _register_remove_from_knowledge(registry)


def _register_delete(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_delete_deliverable",
        description=(
            "Delete one Deliverable (it leaves the Deliverables page and every list). Name it by its "
            "deliverable_id from platform_list_deliverables. Use only when the user explicitly asks to "
            "remove it. A person confirms first."
        ),
        category="deliverables",
        parameters=_one_deliverable(),
        permission_level="destructive",
        requires_confirmation=True,
        tags=["deliverables", "delete", "destructive"],
        examples=["delete that Deliverable", "remove the old draft from the Deliverables page"],
    ))


def _register_add_to_knowledge(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_add_deliverable_to_knowledge",
        description=(
            "Ask to add one Deliverable's document (a PDF, Word, Excel, CSV, Markdown or text file) to the "
            "knowledge base as the owner's document, so searches find it. A person confirms. Adding it again "
            "answers with the copy already added."
        ),
        category="documents",
        parameters=_one_deliverable(),
        permission_level="write",
        requires_confirmation=True,
        tags=["documents", "deliverables", "knowledge", "add"],
        examples=["add that invoice to knowledge", "put the signed letter in the knowledge base"],
    ))


def _register_remove_from_knowledge(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_remove_deliverable_from_knowledge",
        description=(
            "Remove from the knowledge base the document a Deliverable was added as. The Deliverable itself "
            "stays. Use only when the user asks to take it back out. A person confirms first."
        ),
        category="documents",
        parameters=_one_deliverable(),
        permission_level="destructive",
        requires_confirmation=True,
        tags=["documents", "deliverables", "knowledge", "remove", "destructive"],
        examples=["take that invoice out of knowledge", "remove the letter from the knowledge base"],
    ))


__all__ = ["register_deliverable_write_actions"]
