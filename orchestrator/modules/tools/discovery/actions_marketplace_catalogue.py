"""PRD-299 wave 4 (marketplace): the Marketplace's packages, a plugin whole, its categories and the workspace's
Automatos Cloud updates, as reads.

Handlers in ``handlers_marketplace_catalogue.py`` and ``handlers_marketplace_packages_list.py``; what a server key
reads in ``marketplace_catalogue_key_view.py`` and ``packages_key_view.py``.
"""
from __future__ import annotations

from .action_registry import ActionDefinition, ActionRegistry

PACKAGES_PARAMETERS = {
    "type": "object",
    "properties": {
        "slug": {"type": "string", "maxLength": 100, "pattern": "^[a-z0-9][a-z0-9-]*$",
                 "description": "One package's slug, to read that package whole."},
        "showcase": {"type": "boolean", "description": "Only the showcased packages."},
    },
    "required": [],
}

PLUGIN_PARAMETERS = {
    "type": "object",
    "properties": {
        "plugin_id": {"type": "string", "format": "uuid",
                      "description": "The plugin's id, as platform_browse_marketplace_plugins gives it."},
        "plugin_slug": {"type": "string", "maxLength": 100,
                        "description": "The plugin's slug (instead of plugin_id)."},
        "include_content": {"type": "boolean", "default": False,
                            "description": "Also return the text of the plugin's files (skills, commands)."},
    },
    "required": [],
}

CATEGORIES_PARAMETERS = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["plugins", "widgets"],
                 "description": "The plugin categories, or the widget categories."},
    },
    "required": ["kind"],
}

NO_PARAMETERS = {"type": "object", "properties": {}, "required": []}


def _register_packages(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_list_marketplace_packages",
        description=(
            "List the Marketplace's curated packages (starter teams) as the Packages tab shows them, showcased "
            "first then by name, each with its members and setup guide; or read one package whole by its slug. "
            "To rank packages against a business, use platform_search_packages."
        ),
        category="marketplace",
        parameters=PACKAGES_PARAMETERS,
        permission_level="read",
        tags=["marketplace", "packages", "starter teams", "list"],
        examples=["list the marketplace packages", "show me the ecommerce package"],
    ))


def _register_plugin(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_get_marketplace_plugin",
        description=(
            "Read one approved, active Marketplace plugin whole: its long description, counts, recommended models, "
            "licence, its manifest and the skills, commands and agents it holds, and whether this workspace "
            "switched it on. Provide plugin_id or plugin_slug, not both. With include_content it also returns the "
            "text of the plugin's files (at most 50 files and 100,000 characters). For a summary list use "
            "platform_browse_marketplace_plugins."
        ),
        category="marketplace",
        parameters=PLUGIN_PARAMETERS,
        permission_level="read",
        tags=["marketplace", "plugins", "detail", "content"],
        examples=["show me the code review plugin in full", "what skills does that plugin hold?"],
    ))


def _register_categories(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_list_marketplace_categories",
        description=(
            "List the Marketplace's categories. kind 'plugins' gives the plugin categories with their slugs (pass "
            "a slug to platform_browse_marketplace_plugins); kind 'widgets' gives the widget categories with how "
            "many published widgets each holds."
        ),
        category="marketplace",
        parameters=CATEGORIES_PARAMETERS,
        permission_level="read",
        tags=["marketplace", "categories", "plugins", "widgets"],
        examples=["what plugin categories are there?", "list the widget categories"],
    ))


def _register_updates(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_list_marketplace_updates",
        description=(
            "List this workspace's Automatos Cloud items that have moved on: its copies of Cloud agents and "
            "Playbooks that have a newer Cloud version, and the Cloud plugins it enabled that changed since. Each "
            "comes with the installed copies and the version available. On the hosted edition there are none."
        ),
        category="marketplace",
        parameters=NO_PARAMETERS,
        permission_level="read",
        tags=["marketplace", "automatos cloud", "updates", "versions"],
        examples=["are there updates for our cloud agents?", "which marketplace items have a newer version?"],
    ))


def register_marketplace_catalogue_actions(registry: ActionRegistry) -> None:
    """Register the Marketplace's packages list, a plugin whole, its categories and the Cloud updates."""
    _register_packages(registry)
    _register_plugin(registry)
    _register_categories(registry)
    _register_updates(registry)


__all__ = ["register_marketplace_catalogue_actions"]
