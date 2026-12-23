"""The widget Marketplace's reads, as platform actions (PRD-299 wave 4).

``platform_browse_widget_marketplace`` and ``platform_get_marketplace_widget`` read the published widgets and their
reviews (``GET /api/widget-marketplace/widgets``, ``/featured``, ``/widgets/{id}`` and ``/widgets/{id}/reviews``);
``platform_list_workspace_widgets`` lists the widgets installed in the workspace (``GET
/api/widget-marketplace/installed``). Handlers: ``handlers_widget_marketplace.py``.
"""
from .action_registry import ActionDefinition, ActionRegistry


def register_widget_marketplace_actions(registry: ActionRegistry) -> None:
    """Register the widget Marketplace's three reads."""
    _register_browse(registry)
    _register_widget(registry)
    _register_installed(registry)


def _register_browse(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_browse_widget_marketplace",
        description=(
            "Browse and search the published widgets of the widget Marketplace. Filter by a search over name and "
            "description, a category name (from platform_list_marketplace_categories with kind 'widgets') and "
            "pricing; sort by popular, newest or rating; page with page and page_size. The featured widgets are "
            "the first page of 'popular' with page_size 8. For one widget whole, use "
            "platform_get_marketplace_widget."
        ),
        category="marketplace",
        parameters={
            "type": "object",
            "properties": {
                "search": {"type": "string", "maxLength": 200,
                           "description": "Words to find in a widget's name, display name or description."},
                "category": {"type": "string", "maxLength": 100, "description": "One category name."},
                "pricing": {"type": "string", "enum": ["free", "one_time", "subscription"],
                            "description": "Only widgets with this pricing."},
                "sort": {"type": "string", "enum": ["popular", "newest", "rating"], "default": "popular",
                         "description": "popular (by installs, the default), newest or rating."},
                "page": {"type": "integer", "minimum": 1, "maximum": 500, "default": 1,
                         "description": "Page number, from 1 (default 1)."},
                "page_size": {"type": "integer", "minimum": 1, "maximum": 50, "default": 20,
                              "description": "Widgets a page, 1 to 50 (default 20)."},
            },
            "required": [],
        },
        permission_level="read",
        tags=["marketplace", "widgets", "browse", "search", "featured"],
        examples=["what widgets are in the marketplace?", "show the featured widgets",
                  "find a free chat widget", "which widgets are rated best?"],
    ))


def _register_widget(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_get_marketplace_widget",
        description=(
            "Read one published widget of the widget Marketplace whole: long description, readme, changelog, "
            "screenshots, bundle address and size, the permissions it asks for and the plan it needs. With "
            "include_reviews, also a page of its published reviews, newest first (rating, title, text, verified "
            "purchase, dates)."
        ),
        category="marketplace",
        parameters={
            "type": "object",
            "properties": {
                "widget_id": {"type": "string", "format": "uuid",
                              "description": "The widget's id, from platform_browse_widget_marketplace."},
                "include_reviews": {"type": "boolean", "default": False,
                                    "description": "Also give a page of its reviews (default false)."},
                "reviews_page": {"type": "integer", "minimum": 1, "maximum": 100, "default": 1,
                                 "description": "Reviews page number, from 1 (default 1)."},
                "reviews_page_size": {"type": "integer", "minimum": 1, "maximum": 50, "default": 20,
                                      "description": "Reviews a page, 1 to 50 (default 20)."},
            },
            "required": ["widget_id"],
        },
        permission_level="read",
        tags=["marketplace", "widgets", "details", "reviews"],
        examples=["tell me about this widget", "what do reviewers say about that widget?",
                  "what permissions does the widget ask for?"],
    ))


def _register_installed(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_list_workspace_widgets",
        description=(
            "List the widgets installed in this workspace from the widget Marketplace, newest first, each with "
            "when it was installed, when it was last used, its use count and the widget's summary. For widgets to "
            "add, use platform_browse_widget_marketplace."
        ),
        category="workspace",
        parameters={
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 100,
                          "description": "Installations to give, 1 to 200 (default 100)."},
            },
            "required": [],
        },
        permission_level="read",
        tags=["workspace", "widgets", "installed", "inventory"],
        examples=["which widgets have we installed?", "list our widgets", "what widgets does this workspace use?"],
    ))


__all__ = ["register_widget_marketplace_actions"]
