"""PRD-299 Wave 4 (settings): the workspace's theme settings as a platform action (``GET /api/themes/settings``).

``platform_get_theme_settings`` reads them; changing them stays a platform admin's, in Studio. Handler:
``handlers_theme_settings.get_theme_settings``.
"""

from .action_registry import ActionDefinition, ActionRegistry

THEME_SETTINGS_DESCRIPTION = (
    "Read the workspace's theme settings: whether private theme uploads are allowed (the setting, its default, "
    "the platform switch and what applies), whether members may choose their own theme, who may install themes, "
    "whether the Marketplace offers themes, the workspace's default theme install, and each install's pinned "
    "version."
)


def register_theme_settings_actions(registry: ActionRegistry) -> None:
    """Register the theme settings read."""
    registry.register(ActionDefinition(
        name="platform_get_theme_settings",
        description=THEME_SETTINGS_DESCRIPTION,
        category="settings",
        parameters={"type": "object", "properties": {}, "required": []},
        permission_level="read",
        requires_confirmation=False,
        tags=["settings", "themes", "appearance", "workspace"],
        examples=[
            "can members pick their own theme?",
            "who may install themes here?",
            "which theme is the workspace default?",
        ],
    ))
