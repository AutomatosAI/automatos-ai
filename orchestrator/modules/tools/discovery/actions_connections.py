"""PRD-286 Wave 4 (US-401, §4.6): platform_connect_app and platform_disconnect_app.

Both are ``admin_only`` (F151: their REST routes need ``workspace:manage``, an owner or admin).
Disconnect is destructive: it asks for confirmation, and a person's chat turn waits for their
click on its card (``owner_only.OWNER_ONLY_ACTIONS``). The handlers are in ``handlers_connections``.
"""

from .action_registry import ActionDefinition, ActionRegistry

CONNECT_APP_PARAMETERS = {
    "type": "object",
    "properties": {
        "app_name": {
            "type": "string",
            "description": "The app's name in the catalogue (e.g. 'GMAIL', 'SLACK', 'GITHUB'); any case.",
        },
        "alias": {
            "type": "string",
            "description": "Optional account alias (e.g. 'read_only', 'write_approved', 'ops-gmail') when connecting multiple accounts for the same app.",
        },
        "scope_tier": {
            "type": "string",
            "enum": ["standard", "read_only", "write_approved"],
            "description": "Optional scope separation tier: 'read_only' (safe default read account), 'write_approved' (non-inheritable write account behind approvals), or 'standard'.",
        },
    },
    "required": ["app_name"],
}

DISCONNECT_APP_PARAMETERS = {
    "type": "object",
    "properties": {
        "app_name": {
            "type": "string",
            "description": "The app's name in the catalogue (e.g. 'GMAIL', 'SLACK', 'GITHUB'); any case.",
        },
        "alias": {
            "type": "string",
            "description": "Optional specific account alias to disconnect (preserves sibling aliases when given).",
        },
    },
    "required": ["app_name"],
}

APP_NAME_PARAMETERS = CONNECT_APP_PARAMETERS


def register_connection_actions(registry: ActionRegistry) -> None:
    """Register platform_connect_app (write) and platform_disconnect_app (destructive)."""
    registry.register(ActionDefinition(
        name="platform_connect_app",
        description=(
            "Connect an app (Gmail, Slack, GitHub, …) for the whole workspace, optionally specifying an "
            "alias and scope_tier ('read_only' or 'write_approved') for dual-scope accounts. "
            "status 'connected': it is connected now. status 'sign_in_needed': give the person connect_url, "
            "the app's sign-in link; it works for expires_in_minutes minutes, and the app is connected only once "
            "they finish signing in: check with platform_list_connected_apps before saying it is."
        ),
        category="integrations",
        parameters=CONNECT_APP_PARAMETERS,
        permission_level="write",
        admin_only=True,  # F151: REST POST /api/composio/connect/{app} is workspace:manage
        tags=["integrations", "apps", "composio", "connect", "connections"],
        examples=[
            "connect gmail",
            "connect gmail read-only and write-approved accounts",
            "connect my slack account",
            "hook up github for the workspace",
            "give me the link to connect google calendar",
        ],
    ))
    registry.register(ActionDefinition(
        name="platform_disconnect_app",
        description=(
            "Disconnect an app (or one named account alias) from the workspace, as Disconnect on Tools & "
            "Integrations does. The person approves it first. Agents that have the app assigned keep it "
            "(the answer names them) and cannot use it until it is connected again."
        ),
        category="integrations",
        parameters=DISCONNECT_APP_PARAMETERS,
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
