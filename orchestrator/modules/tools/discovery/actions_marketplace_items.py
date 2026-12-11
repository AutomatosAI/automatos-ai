"""PRD-299 wave 4 (marketplace): the Marketplace's listings of agents and Playbooks, and an agent's submission.

Handlers in ``handlers_marketplace_items.py``; what a server key reads in ``marketplace_items_key_view.py``; the
rule a submission meets in ``marketplace_submit_key_rule.py``.
"""
from __future__ import annotations

from .action_registry import ActionDefinition, ActionRegistry
from .read_bounds import MAX_ROW_ID

BROWSE_PARAMETERS = {
    "type": "object",
    "properties": {
        "type": {"type": "string", "enum": ["agent", "playbook"],
                 "description": "Only agents or only Playbooks. Leave it out for both."},
        "category": {"type": "string", "maxLength": 100, "description": "A Marketplace category, matched exactly."},
        "search": {"type": "string", "maxLength": 200, "description": "Words to find in a name or description."},
        "featured": {"type": "boolean", "description": "Only the featured listings (true) or only the others."},
        "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 50,
                  "description": "How many listings to return. Defaults to 50."},
        "offset": {"type": "integer", "minimum": 0, "maximum": 10000, "default": 0,
                   "description": "How many listings to skip, for the next page."},
    },
    "required": [],
}

GET_PARAMETERS = {
    "type": "object",
    "properties": {
        "item_id": {"type": "integer", "minimum": 1, "maximum": MAX_ROW_ID,
                    "description": "The listing's id, as platform_browse_marketplace_items gives it."},
        "type": {"type": "string", "enum": ["agent", "playbook"],
                 "description": "The listing's type: an agent and a Playbook may share an id."},
    },
    "required": ["item_id", "type"],
}

SUBMIT_PARAMETERS = {
    "type": "object",
    "properties": {
        "agent_id": {"type": "integer", "minimum": 1, "maximum": MAX_ROW_ID,
                     "description": "The workspace agent to submit, as platform_list_agents gives its id."},
        "category": {"type": "string", "maxLength": 100,
                     "description": "The Marketplace category to list it under. Defaults to the agent's type."},
        "icon": {"type": "string", "maxLength": 16, "description": "An icon (an emoji) for the listing."},
    },
    "required": ["agent_id"],
}


def _register_browse(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_browse_marketplace_items",
        description=(
            "Browse the Marketplace's approved listings of agents and Playbooks, as the Marketplace page shows "
            "them. Filter by type (agent or playbook), exact category, a search over name and description, and "
            "featured; page with limit and offset. Ordered by installs, then newest; total counts every match. "
            "For one listing whole, use platform_get_marketplace_item. To install an agent, use "
            "platform_install_marketplace_agent."
        ),
        category="marketplace",
        parameters=BROWSE_PARAMETERS,
        permission_level="read",
        tags=["marketplace", "agents", "playbooks", "browse", "featured"],
        examples=["what's featured in the marketplace?", "browse marketplace playbooks",
                  "list marketplace listings for sales"],
    ))


def _register_get(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_get_marketplace_item",
        description=(
            "Read one approved Marketplace listing whole, an agent or a Playbook, by its item_id and type as "
            "platform_browse_marketplace_items gives them. An agent comes with its skills (name, description, "
            "category), the apps it uses and what it depends on; a Playbook with its required tools and "
            "recommended agents."
        ),
        category="marketplace",
        parameters=GET_PARAMETERS,
        permission_level="read",
        tags=["marketplace", "agents", "playbooks", "detail"],
        examples=["show me that marketplace agent in full", "what does this marketplace playbook need?"],
    ))


def _register_submit(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_submit_marketplace_agent",
        description=(
            "Send a copy of one of this workspace's agents to the Marketplace's review queue. The copy (without "
            "the workspace's module grants) is approved by a platform admin before anyone else sees it; a trusted "
            "person's submission is published at once. Give the agent's agent_id and, optionally, a Marketplace "
            "category and an icon. A session agent is not submitted. A person confirms first."
        ),
        category="marketplace",
        parameters=SUBMIT_PARAMETERS,
        permission_level="write",
        requires_confirmation=True,
        tags=["marketplace", "agents", "submit", "share", "publish"],
        examples=["submit our support agent to the marketplace", "share this agent on the marketplace"],
    ))


def register_marketplace_items_actions(registry: ActionRegistry) -> None:
    """Register the Marketplace listings' browse and read, and an agent's submission."""
    _register_browse(registry)
    _register_get(registry)
    _register_submit(registry)


__all__ = ["register_marketplace_items_actions"]
