"""PRD-326 Wave 1 (US-101): Auto PDLC Concierge & Composio sync actions."""

from __future__ import annotations

from .action_registry import ActionDefinition, ActionRegistry

_READ_TAGS = ["pdlc", "concierge", "read"]
_WRITE_TAGS = ["pdlc", "concierge", "write"]


def _register_list_apps(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_pdlc_list_apps",
        description=(
            "List registered workspace PDLC apps with plain-English readiness status, linked "
            "repository and branch, 3-stage environment preset summary (dev/stg/prod), and "
            "active deploy bridge mode (gitops_pr | cluster_agent | custom_executor). Read-only."
        ),
        category="pdlc",
        parameters={"type": "object", "properties": {}, "required": []},
        permission_level="read",
        requires_confirmation=False,
        tags=_READ_TAGS,
        examples=[
            "list my PDLC apps",
            "what apps are connected to PDLC Studio",
            "show our registered apps and their deployment environments",
        ],
    ))


def _register_get_app(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_pdlc_get_app",
        description=(
            "Inspect one workspace PDLC app by UUID, returning full configuration, ordered "
            "environment promotion chain (dev/stg/prod), main baseline status, recent releases, "
            "and a plain-English human_checks missing-setup checklist. Read-only."
        ),
        category="pdlc",
        parameters={
            "type": "object",
            "properties": {
                "app_id": {"type": "string", "description": "UUID of the PDLC app in this workspace."},
            },
            "required": ["app_id"],
        },
        permission_level="read",
        requires_confirmation=False,
        tags=_READ_TAGS,
        examples=[
            "inspect PDLC app 11111111-1111-1111-1111-111111111111",
            "check the environment chain and setup checklist for this app",
            "what setup steps are missing before this app can release",
        ],
    ))


def _register_compile_spec(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_pdlc_compile_spec",
        description=(
            "Compile a locked PRD-306 grill_me_card@1 interview into a PRD-325 living_spec@1 "
            "Deliverable (defaulting to L2 ceremony for cross-island or production-impacting "
            "features), preserving PRD-306's GDPR other_text/answered_by erasure boundary."
        ),
        category="pdlc",
        parameters={
            "type": "object",
            "properties": {
                "source_message_id": {"type": "string", "description": "UUID of the chat message holding the locked grill_me_card@1."},
                "source_card_id": {"type": "string", "description": "Optional card id (gm_...) on that message."},
                "card": {"type": "object", "description": "Optional locked grill_me_card@1 object when compiling directly."},
                "app_id": {"type": "string", "description": "Optional target PDLC app UUID."},
                "title": {"type": "string", "description": "Feature title for the compiled Living Spec."},
                "ceremony_tier": {"type": "string", "enum": ["L0", "L1", "L2"], "default": "L2"},
                "risk_tier": {"type": "string", "default": "standard"},
            },
            "required": [],
        },
        permission_level="write",
        requires_confirmation=False,
        tags=_WRITE_TAGS,
        examples=[
            "compile my locked interview into an L2 living spec",
            "turn the completed grill_me_card into a living spec deliverable",
            "lock the requirements spec from my interview answers",
        ],
    ))


def _register_start_change(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_pdlc_start_change",
        description=(
            "Start a governed PDLC take-ticket-to-merge change run linked to a compiled "
            "spec_deliverable_id (and optional blueprint_id), returning a live change_timeline@1 "
            "card in chat. Always requires human confirmation."
        ),
        category="pdlc",
        parameters={
            "type": "object",
            "properties": {
                "app_id": {"type": "string", "description": "UUID of the target PDLC app."},
                "ticket_id": {"type": "integer", "description": "Workspace BoardTask ticket ID."},
                "spec_deliverable_id": {"type": "string", "description": "UUID of the compiled living_spec@1 Deliverable."},
                "blueprint_id": {"type": "string", "description": "Optional Automation Blueprint UUID."},
                "title": {"type": "string", "description": "Optional plain-English change title."},
            },
            "required": ["app_id", "ticket_id"],
        },
        permission_level="write",
        requires_confirmation=True,
        tags=_WRITE_TAGS,
        examples=[
            "start a governed PDLC change run for ticket 42 with my compiled living spec",
            "launch take-ticket-to-merge for this app and show the live change timeline",
            "kick off the PDLC delivery run from this locked spec",
        ],
    ))


def _register_list_changes(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_pdlc_list_changes",
        description=(
            "List recent workspace PDLC change runs with unified change_timeline@1 stage, "
            "PR number, VerificationScorecard status, environment promotion badges (dev/stg/prod), "
            "and run_id. Read-only."
        ),
        category="pdlc",
        parameters={
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 20},
            },
            "required": [],
        },
        permission_level="read",
        requires_confirmation=False,
        tags=_READ_TAGS,
        examples=[
            "list recent PDLC change runs",
            "show the status of my active feature changes across dev staging and prod",
            "what PDLC changes are waiting for production approval",
        ],
    ))


def _register_home(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_pdlc_home",
        description=(
            "PDLC's front page for the person who asks, in plain words: the changes that wait for them (whether each is safe to "
            "release, and why), what is being checked now, how each app stands, and what was finished this week. Use its sentences "
            "as they are: never call a change safe when its verdict is not 'safe'. Read-only."
        ),
        category="pdlc",
        parameters={"type": "object", "properties": {}, "required": []},
        permission_level="read",
        requires_confirmation=False,
        tags=_READ_TAGS,
        examples=[
            "which changes are waiting for me",
            "is anything safe to release",
            "how are our apps doing in PDLC",
        ],
    ))


def _register_sync_composio_connections(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_sync_composio_connections",
        description=(
            "Reconcile active Composio dashboard connections into this workspace's connection "
            "registry (workspace admin only). Strictly insert-only with scope_tier='read_only' "
            "so existing connections are never silently elevated; emits a PRD-313 audit event."
        ),
        category="pdlc",
        parameters={"type": "object", "properties": {}, "required": []},
        permission_level="write",
        admin_only=True,
        requires_confirmation=False,
        tags=["pdlc", "composio", "connections", "admin"],
        examples=[
            "sync my Composio dashboard connections",
            "refresh missing connected apps from Composio",
            "reconcile workspace Composio connections",
        ],
    ))


def _register_compose_blueprint(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_pdlc_compose_blueprint",
        description=(
            "Compose a sanitized automation_blueprint@1 draft strictly from a locked PRD-325 "
            "living_spec@1 Deliverable (never from untrusted PR/ticket prose), bundling deterministic "
            "PRD-324 companion webhook workflows (0 LLM tokens, mandatory PII redact_fields) and "
            "returning a connect_app@1 (write_approved) card if a write connector is still read_only. "
            "Always requires human confirmation."
        ),
        category="pdlc",
        parameters={
            "type": "object",
            "properties": {
                "app_id": {"type": "string", "description": "UUID of the target PDLC app."},
                "spec_deliverable_id": {"type": "string", "description": "UUID of the locked living_spec@1 Deliverable."},
                "source_run_id": {"type": "string", "description": "Optional PDLC WorkflowRun UUID."},
                "trigger_event": {"type": "string", "description": "Canonical app event name, e.g. shipment.received."},
                "webhook_profile": {"type": "string", "enum": ["ddef_hmac", "shopify_hmac", "standard_webhooks"], "default": "ddef_hmac"},
                "connector_action": {"type": "string", "description": "Deterministic Composio action, e.g. composio.gmail.gmail_send_email."},
                "redact_fields": {"type": "array", "items": {"type": "string"}, "description": "Additional PII field paths to redact."},
                "stg_allowlist": {"type": "array", "items": {"type": "string"}, "description": "Staging allowlist recipients (hashed, never stored in Git)."},
                "secret_delivery_mode": {"type": "string", "enum": ["external_secrets", "sealed_secrets", "cluster_agent"], "default": "external_secrets"},
            },
            "required": ["app_id", "spec_deliverable_id", "trigger_event", "connector_action"],
        },
        permission_level="write",
        requires_confirmation=True,
        tags=_WRITE_TAGS,
        examples=[
            "compose an automation blueprint for shipment notifications from my locked living spec",
            "create a cross-island companion webhook blueprint with ddef_hmac and Gmail send",
            "draft an automation_blueprint@1 linking this app feature to a zero-LLM companion workflow",
        ],
    ))


def _register_get_blueprint(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_pdlc_get_blueprint",
        description=(
            "Inspect a workspace Automation Blueprint by UUID, returning sanitized status, "
            "companion workflow metadata, PII redact_fields, secret fingerprints (zero secrets), "
            "and its blueprint_approval@1 card. Read-only."
        ),
        category="pdlc",
        parameters={
            "type": "object",
            "properties": {
                "blueprint_id": {"type": "string", "description": "UUID of the Automation Blueprint."},
            },
            "required": ["blueprint_id"],
        },
        permission_level="read",
        requires_confirmation=False,
        tags=_READ_TAGS,
        examples=[
            "show automation blueprint 11111111-1111-1111-1111-111111111111",
            "check the approval status and companion workflows for this blueprint",
            "inspect the PII redaction and secret delivery metadata for this automation blueprint",
        ],
    ))


def _register_list_clusters(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_pdlc_list_clusters",
        description=(
            "List registered outbound-pulling Automatos Cluster Agents for this workspace, "
            "returning online/degraded/offline/revoked status, last heartbeat timestamp, "
            "allowed namespaces, managed secret allowlists, and active key_id. Read-only."
        ),
        category="pdlc",
        parameters={"type": "object", "properties": {}, "required": []},
        permission_level="read",
        requires_confirmation=False,
        tags=_READ_TAGS,
        examples=[
            "list registered cluster agents",
            "show our connected Kubernetes clusters and their allowed namespaces",
            "check the heartbeat status of our outbound PDLC cluster agents",
        ],
    ))


def _register_list_deploy_targets(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_pdlc_list_deploy_targets",
        description=(
            "List all connected PDLC deploy targets in this workspace (the Hosting page) — unifying cloud hosting "
            "targets (e.g. Google Firebase Hosting) and outbound Kubernetes Cluster Agents — "
            "along with available provider catalog metadata. Supports optional 'provider' and "
            "'kind' ('cloud_hosting' or 'cluster_agent') filters. Read-only; never returns secrets."
        ),
        category="pdlc",
        parameters={
            "type": "object",
            "properties": {
                "provider": {
                    "type": "string",
                    "description": "Optional provider ID filter (e.g. 'google_firebase_hosting' or 'kubernetes_cluster_agent').",
                },
                "kind": {
                    "type": "string",
                    "enum": ["cloud_hosting", "cluster_agent"],
                    "description": "Optional target kind filter: 'cloud_hosting' or 'cluster_agent'.",
                },
            },
            "required": [],
        },
        permission_level="read",
        requires_confirmation=False,
        tags=_READ_TAGS,
        examples=[
            "list our connected deploy targets",
            "show all PDLC deploy targets including cloud hosting and Kubernetes clusters",
            "what hosting providers and cluster agents are connected in this workspace",
        ],
    ))


def register_pdlc_concierge_actions(registry: ActionRegistry) -> None:
    """Register all Wave 1, Wave 2A, Wave 2B & PRD-327 Auto PDLC Concierge actions."""
    _register_list_apps(registry)
    _register_get_app(registry)
    _register_compile_spec(registry)
    _register_start_change(registry)
    _register_list_changes(registry)
    _register_home(registry)
    _register_sync_composio_connections(registry)
    _register_compose_blueprint(registry)
    _register_get_blueprint(registry)
    _register_list_clusters(registry)
    _register_list_deploy_targets(registry)


__all__ = ["register_pdlc_concierge_actions"]
