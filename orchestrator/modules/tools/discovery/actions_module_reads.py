"""The Modules screen's reads, as platform actions (PRD-299 wave 4).

``platform_list_modules`` lists every module this install knows with its state in the workspace (``GET
/api/modules``) and ``platform_get_module`` reads one (``GET /api/modules/{module_id}``), each row as
``services/module_host/rows.module_row`` builds it for the Modules screen. Neither switches anything: that is a
workspace admin's, in Studio. Handlers: ``handlers_module_reads.py``.
"""
from .action_registry import ActionDefinition, ActionRegistry


def register_module_read_actions(registry: ActionRegistry) -> None:
    """Register the two module reads."""
    _register_list(registry)
    _register_get(registry)


def _register_list(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_list_modules",
        description=(
            "List every module this install knows, with its state in this workspace (present, allowed, on, each "
            "with its reason), its card, what it needs, its parts and pages, the permissions and scopes it asks "
            "for, and what switching it on would add. Switching a module on or off is a workspace admin's, in "
            "Studio. For one module, use platform_get_module."
        ),
        category="modules",
        parameters={"type": "object", "properties": {}, "required": []},
        permission_level="read",
        tags=["modules", "list", "state", "installed"],
        examples=["which modules does this install have?", "why is that module off?", "list the modules"],
    ))


def _register_get(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_get_module",
        description=(
            "Read one module's row by its id (<namespace>.<slug>): its state in this workspace with the reasons, "
            "card, needs, parts and pages, permissions, scopes and what switching it on would add."
        ),
        category="modules",
        parameters={
            "type": "object",
            "properties": {
                "module_id": {"type": "string", "maxLength": 200,
                              "description": "The module's id, <namespace>.<slug>, from platform_list_modules."},
            },
            "required": ["module_id"],
        },
        permission_level="read",
        tags=["modules", "details", "state"],
        examples=["is the war room module on?", "what does that module bring?", "tell me about module acme.crm"],
    ))


__all__ = ["register_module_read_actions"]
