"""PRD-286 Wave 4 (US-401, §4.6): platform_connect_app and platform_disconnect_app.

Both are ``admin_only`` (F151: their REST routes need ``workspace:manage``, an owner or admin).
Disconnect is destructive: it asks for confirmation, and a person's chat turn waits for their
click on its card (``owner_only.OWNER_ONLY_ACTIONS``). The handlers are in ``handlers_connections``.
"""

from .action_registry import ActionDefinition, ActionRegistry

APP_NAME_PARAMETERS = {
    "type": "object",
    "properties": {
        "app_name": {
            "type": "string",
            "description": "The app's name in the catalogue (e.g. 'GMAIL', 'SLACK', 'GITHUB'); any case.",
        },
    },
    "required": ["app_name"],
}


def register_connection_actions(registry: ActionRegistry) -> None:
    """Register platform_connect_app (write) and platform_disconnect_app (destructive)."""
    registry.register(ActionDefinition(
        name="platform_connect_app",
        description=(
            "Connect an app (Gmail, Slack, GitHub, …) for the whole workspace, as the Connect button on "
            "Tools & Integrations does. status 'connected': it is connected now (it needs no sign-in, or "
            "was connected already). status 'sign_in_needed': give the person connect_url, the app's "
            "sign-in link; it works for expires_in_minutes minutes, and the app is connected only once "
            "they finish signing in: check with platform_list_connected_apps before saying it is. Use it "
            "when an agent needs an app that is not connected, in the same reply."
        ),
        category="integrations",
        parameters=APP_NAME_PARAMETERS,
        permission_level="write",
        admin_only=True,  # F151: REST POST /api/composio/connect/{app} is workspace:manage
        tags=["integrations", "apps", "composio", "connect", "connections"],
        examples=[
            "connect gmail",
            "connect my slack account",
            "hook up github for the workspace",
            "give me the link to connect google calendar",
        ],
    ))
    registry.register(ActionDefinition(
        name="platform_disconnect_app",
        description=(
            "Disconnect an app from the whole workspace, as Disconnect on Tools & Integrations does: its "
            "accounts are removed at Composio and its triggers switched off. The person approves it first. "
            "Agents that have the app assigned keep it (the answer names them) and cannot use it until it "
            "is connected again. Cannot be undone without signing in again."
        ),
        category="integrations",
        parameters=APP_NAME_PARAMETERS,
        permission_level="destructive",
        requires_confirmation=True,
        admin_only=True,  # F151: REST DELETE /api/composio/connections/{app} is workspace:manage
        tags=["integrations", "apps", "composio", "disconnect", "connections", "destructive"],
        examples=[
            "disconnect gmail",
            "remove the slack connection",
            "unlink github from the workspace",
        ],
    ))
