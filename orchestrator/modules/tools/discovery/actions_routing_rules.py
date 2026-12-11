"""PRD-299 wave 4: the workspace's routing rules as a platform action (``GET /api/routing/rules``), a read under
``routing:read``. Making a rule stays ``platform_create_routing_rule``'s (an admin's)."""
from .action_registry import ActionDefinition, ActionRegistry


def register_routing_rule_reads(registry: ActionRegistry) -> None:
    """Register ``platform_list_routing_rules``."""
    registry.register(ActionDefinition(
        name="platform_list_routing_rules",
        description=(
            "List the workspace's active routing rules, highest priority first: each rule's source pattern, its "
            "intent keywords, the agent or Playbook it sends matching messages to, and its priority. total counts "
            "every active rule and more says the list was cut at limit. Use when asked how incoming messages are "
            "routed."
        ),
        category="routing",
        parameters={
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 200,
                          "description": "At most this many (default 100)."},
            },
            "required": [],
        },
        permission_level="read",
        requires_confirmation=False,
        tags=["routing", "rules", "channels", "inbound"],
        examples=["how are incoming messages routed?", "list the routing rules"],
    ))
