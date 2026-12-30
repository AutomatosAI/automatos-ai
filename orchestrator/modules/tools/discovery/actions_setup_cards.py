"""Track B (IDEA-068): ``platform_show_setup_card`` ActionDefinition.

Auto offers a guided inline setup card (``setup_connection@1``) for server-pinned non-OAuth
integrations (Docker Sandboxes, Cloudflare Sandbox Worker, GitHub App, Jira API Token).
No secret ever passes through chat or tool parameters; the browser posts directly to
``POST /api/credentials/guided-setup``.
"""
from __future__ import annotations

from services.deploy_targets.registry import list_hosting_provider_ids

from .action_registry import ActionDefinition, ActionRegistry


def register_setup_card_actions(registry: ActionRegistry) -> None:
    """Register platform_show_setup_card."""
    hosting_csv = ", ".join(list_hosting_provider_ids()) or "google_firebase_hosting"
    registry.register(ActionDefinition(
        name="platform_show_setup_card",
        description=(
            "Show a guided inline setup card in your reply for connecting a non-OAuth integration, "
            "hosting deploy target, or BYO sandbox credential (docker_sandboxes, cloudflare_sandbox, "
            f"github_app, jira_api_token, {hosting_csv}). "
            "The card shows server-pinned setup steps, a link to the provider's token page, and masked "
            "fields that save directly to the workspace's encrypted vault (or Enterprise external vault "
            "reference) without any secret ever touching chat. Never ask the user to paste a token, "
            "private key, or password into chat. Only a workspace owner or admin can save credentials."
        ),
        category="settings",
        parameters={
            "type": "object",
            "properties": {
                "credential_type": {
                    "type": "string",
                    "description": (
                        "The integration to connect: one of docker_sandboxes, cloudflare_sandbox, "
                        f"github_app, jira_api_token, or a registered hosting provider ({hosting_csv})."
                    ),
                },
                "slot_name": {
                    "type": "string",
                    "description": "Optional short workspace credential name/slot (letters, digits, '.', '_', '-').",
                },
                "reason": {
                    "type": "string",
                    "description": "Optional short plain-English reason shown on the card (never a URL or secret).",
                },
            },
            "required": ["credential_type"],
        },
        permission_level="read",
        admin_only=True,
        tags=["credentials", "setup", "sandbox", "settings", "guided-setup"],
        examples=[
            "set up Docker remote sandboxes for PDLC",
            "connect my Cloudflare sandbox worker",
            "help me configure a GitHub App credential",
            "connect Jira API token for tickets",
        ],
    ))
