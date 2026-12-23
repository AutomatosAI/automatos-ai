"""PRD-316: ``platform_propose_change``, the agent's way to ask for a change to a customer's system.

It files a request on a ticket and nothing more. The customer's Executor writes the exact change, and a person signs
it on the ticket. No tool signs, approves or reads a signature. Offered only where an Executor is connected
(``change_categories``).
"""
from __future__ import annotations

from .action_registry import ActionDefinition, ActionRegistry
from .change_categories import CHANGES_ACTION_CATEGORY

_PARAMETERS = {
    "type": "object",
    "properties": {
        "task_id": {"type": "string", "description": "The ticket the change is for, by its number (#0042)."},
        "template": {"type": "string", "description": (
            "The kind of change, by its template's name. Leave it out to read which templates there are, with the "
            "values, limits, resources and paths each takes. Nothing is filed then.")},
        "values": {"type": "object", "description": "The template's values by name, every one it takes and no other."},
        "resource": {"type": "string", "description": "What is changed, exactly as the template lists it."},
        "paths": {"type": "array", "items": {"type": "string"}, "description": (
            "The files the change may touch, each matching one of the template's path patterns.")},
        "pass_if": {"type": "string", "description": (
            "What the check afterwards must read for the change to stay, as an operator the template allows and a "
            "number, such as \"< 0.01\". A change that fails it is undone.")},
        "window_seconds": {"type": "integer", "description": "How long to watch the check, in seconds."},
        "blast_radius": {"type": "string", "description": (
            "In one sentence, what this could affect if it goes wrong. The person approving reads it.")},
        "executor_id": {"type": "string", "description": "Only when the workspace has more than one Executor."},
    },
    "required": [],
}


def register_change_actions(registry: ActionRegistry) -> None:
    """Register ``platform_propose_change`` (PRD-316)."""
    registry.register(ActionDefinition(
        name="platform_propose_change",
        description=(
            "Ask for a change to a live system, on a ticket: you choose a template and its values, the Executor on "
            "the customer's side writes the exact change, and a person approves it by signing it on the ticket. "
            "Nothing is changed until they sign, and you cannot approve it. Call it with no template first to read "
            "what can be asked for. Never tell the person a change is made: say it is waiting on the ticket."
        ),
        category=CHANGES_ACTION_CATEGORY,
        parameters=_PARAMETERS,
        permission_level="write",
        tags=["change", "fix", "remediation", "rollback", "deploy", "scale", "executor", "approval", "incident"],
        examples=[
            "propose scaling payments-api to 6 replicas on ticket #0042",
            "ask for the fix we agreed on this incident's ticket",
            "what changes can you ask the Executor for?",
        ],
    ))


__all__ = ["register_change_actions"]
