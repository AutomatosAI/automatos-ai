"""PRD-299 wave 4: the Marketplace's Playbooks browsed, installed and submitted (``handlers_playbook_marketplace``)."""
from __future__ import annotations

from .action_registry import ActionDefinition, ActionRegistry

BROWSE_PARAMETERS = {
    "type": "object",
    "properties": {
        "search": {"type": "string", "maxLength": 200, "description": "Words in the name or description."},
        "category": {"type": "string", "maxLength": 100, "description": "A Marketplace category."},
        "featured": {"type": "boolean", "description": "Only featured listings."},
        "include_installed": {"type": "boolean",
                              "description": "Also list those already installed. Defaults to false."},
        "limit": {"type": "integer", "minimum": 1, "maximum": 50, "description": "Defaults to 12."},
    },
    "required": [],
}

INSTALL_PARAMETERS = {
    "type": "object",
    "properties": {
        "playbook_id": {"type": "integer", "minimum": 1,
                        "description": "The Marketplace listing's id, from platform_browse_marketplace_playbooks."},
    },
    "required": ["playbook_id"],
}

SUBMIT_PARAMETERS = {
    "type": "object",
    "properties": {
        "playbook_id": {"type": "integer", "minimum": 1, "description": "The workspace Playbook's id."},
        "category": {"type": "string", "maxLength": 100,
                     "description": "The Marketplace category. Defaults to the Playbook's first tag."},
        "icon": {"type": "string", "maxLength": 500, "description": "An https address of the listing's icon."},
    },
    "required": ["playbook_id"],
}


def register_playbook_marketplace_actions(registry: ActionRegistry) -> None:
    """Register platform_browse_marketplace_playbooks, platform_install_marketplace_playbook and
    platform_submit_marketplace_playbook."""
    registry.register(ActionDefinition(
        name="platform_browse_marketplace_playbooks",
        description=(
            "Browse the Marketplace's approved Playbooks to install. By default only those this workspace has not "
            "installed yet, featured first, then by installs. Each gives its id (for "
            "platform_install_marketplace_playbook), name, description, category, install count and whether it is "
            "from Automatos Cloud. For Playbooks already in the workspace use platform_list_playbooks."
        ),
        category="marketplace", parameters=BROWSE_PARAMETERS, permission_level="read",
        tags=["marketplace", "playbooks", "browse", "install"],
        examples=["is there a playbook for weekly reporting?", "show me marketplace playbooks"],
    ))
    registry.register(ActionDefinition(
        name="platform_install_marketplace_playbook",
        description=(
            "Install one approved Marketplace Playbook into this workspace as the workspace's own, editable copy, "
            "with the Marketplace agents its steps use. Browse first with platform_browse_marketplace_playbooks "
            "and pass the listing's id. A name the workspace already uses gets ' (Copy)'. The copy starts with no "
            "timer or trigger of its own."
        ),
        category="marketplace", parameters=INSTALL_PARAMETERS, permission_level="write",
        tags=["marketplace", "playbooks", "install"],
        examples=["install the weekly report playbook from the marketplace"],
    ))
    registry.register(ActionDefinition(
        name="platform_submit_marketplace_playbook",
        description=(
            "Submit one of this workspace's Playbooks to the Marketplace. A copy of its steps, inputs and settings "
            "(never its timer or trigger) goes to the Marketplace's review, and once approved any workspace can "
            "install it. Only when the owner asks to share a Playbook. Asks the owner first."
        ),
        category="marketplace", parameters=SUBMIT_PARAMETERS, permission_level="write",
        requires_confirmation=True,
        tags=["marketplace", "playbooks", "share", "submit"],
        examples=["share our onboarding playbook on the marketplace"],
    ))


__all__ = ["BROWSE_PARAMETERS", "INSTALL_PARAMETERS", "SUBMIT_PARAMETERS", "register_playbook_marketplace_actions"]
