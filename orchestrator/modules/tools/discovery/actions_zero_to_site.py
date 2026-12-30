"""PRD-322 Wave 3 (US-304): Auto tools for Zero-to-Site setup & PDLC bootstrap."""
from __future__ import annotations

from services.deploy_targets.registry import list_hosting_provider_ids

from .action_registry import ActionDefinition, ActionRegistry


def _register_check_site_setup(registry: ActionRegistry) -> None:
    hosting_csv = ", ".join(list_hosting_provider_ids()) or "google_firebase_hosting"
    registry.register(ActionDefinition(
        name="platform_check_site_setup",
        description=(
            "Check what is already connected and what is still missing for publishing a draft website "
            "end-to-end (AI model key, GitHub connection, registered cloud hosting deploy target "
            f"[{hosting_csv}], site repository / PDLC app, and draft-site-to-deploy workflow). "
            "Read-only and reload-safe: returns the exact next missing inline setup card "
            "(model_key@1, connect_app@1, or setup_connection@1) without ever asking for secrets in chat."
        ),
        category="pdlc",
        parameters={
            "type": "object",
            "properties": {
                "goal": {
                    "type": "string",
                    "enum": ["publish_site", "add_feature", "connect_automation", "deploy_service"],
                    "default": "publish_site",
                    "description": (
                        "Onboarding goal code to evaluate: 'publish_site', 'add_feature', "
                        "'connect_automation', or 'deploy_service'."
                    ),
                },
                "target_app": {
                    "type": "string",
                    "description": "Optional connector slug (e.g. GMAIL, SLACK, SHOPIFY) when goal='connect_automation'.",
                },
                "requires_write": {
                    "type": "boolean",
                    "default": True,
                    "description": "Whether connect_automation requires a write_approved connection (default true).",
                },
            },
            "required": [],
        },
        permission_level="read",
        admin_only=False,
        tags=["pdlc", "onboarding", "site", "firebase", "deploy", "setup"],
        examples=[
            "check my site setup progress",
            "help me set up publishing a website from scratch",
            "what do I still need to publish a draft site",
            "check zero to site prerequisites",
        ],
    ))


def _register_bootstrap_site_pdlc(registry: ActionRegistry) -> None:
    hosting_csv = ", ".join(list_hosting_provider_ids()) or "google_firebase_hosting"
    registry.register(ActionDefinition(
        name="platform_bootstrap_site_pdlc",
        description=(
            "Bootstrap a zero-sandbox PDLC site app by picking an existing GitHub repository OR creating "
            "a brand-new private GitHub repository and linking it to an active cloud hosting deploy "
            f"target credential ({hosting_csv}). Always waits for the workspace owner/admin's confirmation "
            "click showing the target repository, hosting credential, and approval posture. Never changes "
            "workspace approval policy and never silently starts a workflow (offer "
            "platform_offer_workflow_start for draft-site-to-deploy afterward)."
        ),
        category="pdlc",
        parameters={
            "type": "object",
            "properties": {
                "deploy_credential_id": {
                    "type": "integer",
                    "description": f"Active cloud hosting deploy target credential ID ({hosting_csv}).",
                },
                "repository": {"type": "string", "description": "Existing GitHub repo ('owner/name'); mutually exclusive with create_repo_name."},
                "create_repo_name": {"type": "string", "description": "New private GitHub repo name; mutually exclusive with repository."},
                "org": {"type": "string", "description": "Optional GitHub org (required when creating a repo with a native GitHub App)."},
                "app_name": {"type": "string", "description": "Optional display name for the registered PDLC site app."},
                "default_branch": {"type": "string", "description": "Default branch name (defaults to 'main')."},
                "description": {"type": "string", "description": "Optional short description for a newly created private repository."},
            },
            "required": ["deploy_credential_id"],
        },
        permission_level="write",
        admin_only=True,
        tags=["pdlc", "site", "github", "firebase", "deploy", "bootstrap"],
        examples=[
            "bootstrap my draft site repository and Firebase hosting app",
            "create a private GitHub repo and connect it to Firebase Hosting for PDLC",
            "register my website repo for zero-to-site deployment",
            "link my GitHub repository to Firebase Hosting for draft site deploys",
        ],
    ))


def register_zero_to_site_actions(registry: ActionRegistry) -> None:
    """Register ``platform_check_site_setup`` and ``platform_bootstrap_site_pdlc``."""
    _register_check_site_setup(registry)
    _register_bootstrap_site_pdlc(registry)
