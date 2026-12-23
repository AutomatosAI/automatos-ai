"""PRD-299 Wave 4 (widgets): the workspace's Sites as platform actions (``/api/sites``).

A Site is a storefront the chat widget runs on. ``platform_list_sites`` and ``platform_get_site`` read them;
``platform_create_site`` adds one with empty settings and ``platform_update_site`` renames one or sets its
status. A Site's widget settings are set with ``platform_update_widget_config``. Handlers: ``handlers_sites``.
"""

from .action_registry import ActionDefinition, ActionRegistry

SITE_TYPES = ["shopify", "wix", "woocommerce", "custom"]
SITE_STATUSES = ["active", "paused", "disconnected"]
NAME_MAX_CHARS = 255
TAGS = ["widgets", "sites", "storefront", "site", "setup"]

LIST_DESCRIPTION = (
    "List the workspace's Sites (the storefronts the chat widget is installed on: Shopify, Wix, WooCommerce or "
    "custom), newest first, each with its id, type, store id, name, status, capabilities and widget settings. The "
    "oldest Site is the one the widget is served from (is_default)."
)
GET_DESCRIPTION = (
    "Read one of the workspace's Sites by its id: type, store id, name, status, capabilities, widget settings, "
    "and whether it is the one the widget is served from."
)
CREATE_DESCRIPTION = (
    "Add a Site (a storefront the chat widget runs on) to the workspace: its type (shopify, wix, woocommerce or "
    "custom), its name and optionally its store id. It starts with empty settings, so the widget keeps being "
    "served as it was. Set the widget's visitor settings with platform_update_widget_config."
)
UPDATE_DESCRIPTION = (
    "Rename one of the workspace's Sites (display_name) or set its status (active, paused or disconnected); send "
    "display_name or status, or both. Renaming the Site the widget is served from changes the name visitors see."
)


def _site_id_parameter() -> dict:
    return {"type": "string", "format": "uuid", "description": "The Site's id, from platform_list_sites."}


def _create_parameters() -> dict:
    """platform_create_site: the Site's type, name and store id (a fresh dict per call)."""
    return {
        "type": "object",
        "properties": {
            "type": {"type": "string", "enum": list(SITE_TYPES)},
            "display_name": {"type": "string", "minLength": 1, "maxLength": NAME_MAX_CHARS},
            "external_id": {"type": "string", "maxLength": NAME_MAX_CHARS,
                            "description": "The store's own id, e.g. shop.myshopify.com."},
        },
        "required": ["type", "display_name"],
    }


def _update_parameters() -> dict:
    """platform_update_site: the Site, and its new name or status (a fresh dict per call)."""
    return {
        "type": "object",
        "properties": {
            "site_id": _site_id_parameter(),
            "display_name": {"type": "string", "minLength": 1, "maxLength": NAME_MAX_CHARS},
            "status": {"type": "string", "enum": list(SITE_STATUSES)},
        },
        "required": ["site_id"],
    }


def _register_site_reads(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_list_sites", description=LIST_DESCRIPTION, category="widgets",
        parameters={"type": "object", "properties": {}, "required": []},
        permission_level="read", requires_confirmation=False, tags=list(TAGS),
        examples=["which sites is the widget on?", "list the workspace's storefronts"],
    ))
    registry.register(ActionDefinition(
        name="platform_get_site", description=GET_DESCRIPTION, category="widgets",
        parameters={"type": "object", "properties": {"site_id": _site_id_parameter()}, "required": ["site_id"]},
        permission_level="read", requires_confirmation=False, tags=list(TAGS),
        examples=["show the Shopify site's settings", "is this site the widget's default?"],
    ))


def _register_site_writes(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_create_site", description=CREATE_DESCRIPTION, category="widgets",
        parameters=_create_parameters(),
        permission_level="write", requires_confirmation=False, tags=list(TAGS),
        examples=["add our WooCommerce store as a site", "register the custom site the widget runs on"],
    ))
    registry.register(ActionDefinition(
        name="platform_update_site", description=UPDATE_DESCRIPTION, category="widgets",
        parameters=_update_parameters(),
        permission_level="write", requires_confirmation=False, tags=list(TAGS),
        examples=["rename the store site", "pause the second site"],
    ))


def register_sites_actions(registry: ActionRegistry) -> None:
    """Register the Site reads and writes."""
    _register_site_reads(registry)
    _register_site_writes(registry)
