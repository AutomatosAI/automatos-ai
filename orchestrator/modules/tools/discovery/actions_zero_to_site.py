"""PRD-322 Wave 3 (US-304): Auto tools for Zero-to-Site setup & PDLC bootstrap.

- ``platform_check_site_setup`` (read-only): evaluates persisted workspace prerequisites for
  Zero-to-Site publishing (AI key, GitHub, Firebase Hosting, PdlcApp, workflow) and returns
  the exact next missing server-pinned A2UI card (zero secrets).
- ``platform_bootstrap_site_pdlc`` (write, ``admin_only=True``, ``OWNER_ONLY_ACTIONS``):
  halts on a human confirmation card showing target repo, hosting credential, and approval
  posture; on Approve click, picks/creates a private repo and registers a zero-sandbox
  ``PdlcApp`` without mutating approval policy or silently starting workflows (PRD-320 Rule 1).
"""
from __future__ import annotations

from .action_registry import ActionDefinition, ActionRegistry


def register_zero_to_site_actions(registry: ActionRegistry) -> None:
    """Register ``platform_check_site_setup`` and ``platform_bootstrap_site_pdlc``."""
    registry.register(ActionDefinition(
        name="platform_check_site_setup",
        description=(
            "Check what is already connected and what is still missing for publishing a draft website "
            "end-to-end (AI model key, GitHub connection, free Google Firebase Hosting deploy target, "
            "site repository / PDLC app, and draft-site-to-deploy workflow). Read-only and reload-safe: "
            "returns the exact next missing inline setup card (model_key@1, connect_app@1, or "
            "setup_connection@1) without ever asking for secrets in chat."
        ),
        category="pdlc",
        parameters={
            "type": "object",
            "properties": {
                "goal": {
                    "type": "string",
                    "description": "Onboarding goal to evaluate (defaults to 'publish_site').",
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
    registry.register(ActionDefinition(
        name="platform_bootstrap_site_pdlc",
        description=(
            "Bootstrap a zero-sandbox PDLC site app by picking an existing GitHub repository OR creating "
            "a brand-new private GitHub repository and linking it to an active Google Firebase Hosting "
            "credential. Always waits for the workspace owner/admin's confirmation click showing the "
            "target repository, hosting credential, and approval posture. Never changes workspace "
            "approval policy and never silently starts a workflow (offer platform_offer_workflow_start "
            "for draft-site-to-deploy afterward)."
        ),
        category="pdlc",
        parameters={
            "type": "object",
            "properties": {
                "deploy_credential_id": {
                    "type": "integer",
                    "description": "ID of an active google_firebase_hosting credential in this workspace.",
                },
                "repository": {
                    "type": "string",
                    "description": "Existing GitHub repository slug ('owner/name'). Mutually exclusive with create_repo_name.",
                },
                "create_repo_name": {
                    "type": "string",
                    "description": "Name of a new private GitHub repository to create. Mutually exclusive with repository.",
                },
                "org": {
                    "type": "string",
                    "description": "Optional GitHub organization name (required when creating a repo with a native GitHub App).",
                },
                "app_name": {
                    "type": "string",
                    "description": "Optional display name for the registered PDLC site app.",
                },
                "default_branch": {
                    "type": "string",
                    "description": "Default branch name (defaults to 'main').",
                },
                "description": {
                    "type": "string",
                    "description": "Optional short repository description when creating a new private repository.",
                },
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
