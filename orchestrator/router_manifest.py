"""PRD-155 S3 — explicit router mount manifest + fail-loud loader.

Replaces main.py's historic ``try/except ImportError: x_router = None`` pattern,
which silently dropped routers whose import failed (two of them — ``api.auth`` and
``api.evaluation`` — failed on *every* boot and nobody noticed). Here the set of
conditionally-mounted routers is declared explicitly:

* ``optional=False`` (default) — the router is expected to exist. If it fails to
  import, boot raises :class:`RouterMountError` naming it, unless the operator has
  set ``ALLOW_DEGRADED_BOOT=true`` (read in ``config.py``), which downgrades the
  failure to a logged skip.
* ``optional=True`` — the router is gated on an optional integration (Composio,
  S3-Vectors). Absence is logged and skipped; never fatal.

The unconditionally-imported core routers (agents, workflows, documents, …) stay
as plain imports in main.py: a plain ``import`` already fails loud, so they need
no manifest entry. Only the previously-silent routers live here.
"""
from __future__ import annotations

import importlib
import logging
from dataclasses import dataclass
from typing import Callable

logger = logging.getLogger(__name__)

Importer = Callable[[str], object]


@dataclass(frozen=True)
class RouterSpec:
    """One conditionally-mounted router: ``getattr(import(module), attr)``."""

    module: str
    attr: str = "router"
    optional: bool = False

    @property
    def name(self) -> str:
        return f"{self.module}:{self.attr}"


class RouterMountError(RuntimeError):
    """Raised at startup when a required router fails to import."""


# Routers historically mounted inside `try/except ImportError` in main.py.
# Order here is the mount order; all have distinct path prefixes, so it does not
# interact with the catch-all ordering of the plain core routers in main.py.
MANIFEST_ROUTERS: tuple[RouterSpec, ...] = (
    RouterSpec("api.shopify"),
    RouterSpec("api.verticals"),  # PRD-183 S5: generic vertical provisioning (F076)
    RouterSpec("api.sites"),
    RouterSpec("api.composio", optional=True),
    RouterSpec("api.composio_agent_features", optional=True),  # an agent's action switches, own agents only
    RouterSpec("api.cloud_documents", optional=True),
    RouterSpec("api.admin_prompts"),
    RouterSpec("api.admin_prompt_cases"),  # PRD-294 US-201: a stored prompt's test cases
    RouterSpec("api.admin_prompt_runs"),  # PRD-294 US-203: a stored prompt's test runs
    RouterSpec("api.workspace_prompts"),  # PRD-307 §4.3: an agent persona's and a Playbook step's versions
    RouterSpec("api.workspace_prompt_tests"),  # PRD-307 §4.3: their test cases and runs
    RouterSpec("api.bug_reports", optional=True),
    RouterSpec("api.widget_email", optional=True),
    RouterSpec("api.api_keys"),
    RouterSpec("api.widgets.router"),
    RouterSpec("api.widget_marketplace"),
    RouterSpec("api.workspace_github"),
    RouterSpec("api.workspaces"),
    RouterSpec("api.budgets"),  # PRD-307 W1 — the workspace's spending limit (/api/workspaces/current/budget)
    RouterSpec("api.workspace_webhook_address"),  # PRD-293 US-409 — Replace the workspace's webhook address
    RouterSpec("api.activity"),
    RouterSpec("api.heartbeat"),
    RouterSpec("api.channels"),
    RouterSpec("api.slack_connect"),  # PRD-314 — Add to Slack: start and callback
    RouterSpec("api.slack_events"),  # PRD-314 — the shared Slack app's events (signature-checked, no auth)
    RouterSpec("api.voice_retell"),  # PRD-203 V·S4 — Retell streaming custom-LLM webhook
    RouterSpec("api.voice_speech"),  # Auto's server voice: speech as MP3 from voice-tts, and its voices
    RouterSpec("api.reports"),
    RouterSpec("api.deliverables"),
    RouterSpec("api.deliverable_thumbnails"),  # F353 — a document card's first-page picture
    RouterSpec("api.deliverable_knowledge"),  # F354 — "Add to Knowledge" on a Deliverable, and remove
    RouterSpec("api.board_tasks"),
    RouterSpec("api.board_task_rebrief"),  # PRD-252 R2 — Discuss: "Update ticket and re-queue"
    RouterSpec("api.board_task_pull_request"),  # Ticket PR fields — the owner takes a wrong pull request off
    RouterSpec("api.board_task_room"),  # PRD-297 W5 — A room from a ticket (US-501)
    RouterSpec("api.add_to_knowledge"),  # F305 — "Add to knowledge" on an approved card
    RouterSpec("api.add_report_to_knowledge"),  # F305 — ... and on a report
    RouterSpec("api.missions"),
    RouterSpec("api.missions", attr="agent_telemetry_router"),
    RouterSpec("api.mission_settings"),  # F282 — PATCH .../settings: the one check_each_step switch
    RouterSpec("api.workflow_calls"),  # PRD-320 — a signed call from another system starts a run
    RouterSpec("api.workflow_signals"),  # PRD-324 W3 — mid-flow wait_for_signal endpoints and signed callback ingress
    RouterSpec("api.workflow_drafts"),  # PRD-320 — proposed changes to workflows, which a person saves
    RouterSpec("api.workflow_definitions"),  # PRD-320 — workflows, their versions, and starting a run
    RouterSpec("api.workflow_repository"),  # PRD-320 — workflows that are kept in a repository
    RouterSpec("api.workflow_rules"),  # PRD-320 — standing rules: a yes that an admin gives ahead
    RouterSpec("api.workflow_runs"),  # PRD-320 — their runs, and what each one asks of people
    RouterSpec("api.pdlc_apps"),  # PRD-321 — PDLC apps connect, detect, and config routes
    RouterSpec("api.pdlc_approvals"),  # PRD-321 W1B — PDLC approval policy & GitHub account linking routes
    RouterSpec("api.pdlc_changes"),  # PRD-321 W1C — Prove a PR workflow, change proof views, and PDLC status
    RouterSpec("api.pdlc_home"),  # PDLC's front page in words, an app's open changes, and sending a change back
    RouterSpec("api.pdlc_specs"),  # PRD-325 W1 — Living Specs and Context Packet previews
    RouterSpec("api.pdlc_compound"),  # PRD-325 W3 — Governed Compound Learning queue and drills
    RouterSpec("api.pdlc_reviews"),  # PRD-323 W2 — Sovereign PR Review Bot runs, metrics, start, and config routes
    RouterSpec("api.pdlc_releases"),  # PRD-321 W3B — Signed releases via PRD-316 & after-release incident links
    RouterSpec("api.credentials_guided_setup"),  # IDEA-068 — direct browser-to-vault guided setup routes
    RouterSpec("api.assignments"),
    RouterSpec("api.scheduled_tasks"),
    # PRD-181 W11 governance + compliance surfaces.
    RouterSpec("api.approval_grants"),  # S2 — grant / revoke approvals (F060)
    # PRD-316: changes a person signs. The Executor's routes come first: /work and /hello are not change ids.
    RouterSpec("api.changes_executor"),
    RouterSpec("api.changes"),
    RouterSpec("api.approver_keys"),
    RouterSpec("api.gdpr"),             # S3/S4 — GDPR export + erasure cascade
    RouterSpec("api.workspace_move"),   # PRD-273 W1 — export a workspace to one file (job, status, one download)
    # PRD-196 (P2-15) — governance operator surface: audit-log + status (S3),
    # policy posture + budget editors (S4). Ws-admin gated at the router.
    RouterSpec("api.governance"),
    RouterSpec("api.governance_audit"),  # PRD-313: check the audit log, and its anchor
    RouterSpec("api.audit_feed"),  # PRD-313: the audit log, for a customer's own monitoring
    RouterSpec("api.audit_feed", "operator_router"),
    RouterSpec("api.legal_holds"),  # PRD-313: legal holds, and how long a workspace keeps its audit log
    RouterSpec("api.legal_holds", "operator_router"),
    # PRD-204 S11 -- watchlist read/cancel surface over the watch registry.
    RouterSpec("api.watches"),
    # PRD-228 -- the one new fleet-state route (GET /api/v1/fleet).
    RouterSpec("api.fleet"),
    # PRD-234 S1a -- the CLI host contract (pair / heartbeat / claim / events / result).
    # Every handler 404s unless CLI_RUNTIME_ENABLED (local edition only).
    RouterSpec("api.cli_hosts"),
    # PRD-245 W1 -- the loopback MCP endpoint a ticket session calls Automatos
    # through. Same gate as the host routes: 404 unless CLI_RUNTIME_ENABLED.
    RouterSpec("api.session_tools"),
    # PRD-299 US-101 -- Automatos over MCP (POST /api/v1/mcp) for a server key holding
    # mcp:connect, on the same wire. 404 unless MCP_SERVER_ENABLED; not edition-gated.
    RouterSpec("api.mcp_server"),
    # PRD-233 S6 -- the operator's profile (GET both editions, PUT local only).
    RouterSpec("api.profile"),
    # PRD-264 EUAI-10 (D16) -- the public detection route: a SHA-256 in, yes or no out,
    # rate-limited per IP. The one unauthenticated route of PRD-264.
    RouterSpec("api.provenance"),
    # PRD-266 US-016a -- content reports (POST /api/v1/reports): any member reports an
    # Auto message or a Deliverable. Authenticated; not PRD-76's api.reports.
    RouterSpec("api.content_reports"),
    # PRD-266 W1 Connect -- the Automatos Go backend: device discovery, pairing,
    # remote access (/api/v1/mobile/*).
    RouterSpec("api.mobile_devices"),
    # PRD-277 US-303 -- signing out, and an install admin ending sessions or deactivating a
    # person (/api/v1/auth/*). Every route 404s unless the edition issues sessions (enterprise).
    RouterSpec("api.auth_sessions"),
    # PRD-277 US-402 -- signing in with the organisation's identity provider
    # (/api/v1/auth/oidc/start, /callback). Both 404 unless the edition signs in with OIDC.
    RouterSpec("api.auth_oidc"),
    RouterSpec("api.auth_cli"),  # PRD-309 Wave 4: edition-aware brokered PKCE CLI auth
    # PRD-277 US-603 -- the page a phone's sign-in waits on (/api/v1/auth/oidc/phone/waiting,
    # /continue, /cancel): its confirmation cookie is the only credential. 404 unless the edition
    # signs in with OIDC.
    RouterSpec("api.phone_sign_in"),
    # PRD-277 US-501/US-502 -- the web app's who-am-I (/api/v1/auth/me, its credential the session
    # itself) and the sign-in page's provider name (/api/v1/auth/sign-in-page, public). Both 404
    # unless the edition issues sessions (enterprise).
    RouterSpec("api.auth_web"),
    # PRD-277 US-504 -- the Team page's people waiting for a workspace
    # (/api/workspaces/{workspace_id}/team/waiting): an install admin lists them and places one.
    RouterSpec("api.team_waiting"),
    # PRD-320 US-301 -- the groups of the workspace's people, for its admins (/api/workspaces/{workspace_id}/team/groups).
    RouterSpec("api.team_groups"),
    # PRD-266 W2 Push -- the operator's Expo answer (/api/v1/mobile/push-consent, local only)
    # and the workspace's question redaction (/api/v1/mobile/push-settings).
    RouterSpec("api.mobile_push"),
    # PRD-266 US-001 (§4.1) -- the discovery document (GET /.well-known/automatos.json).
    RouterSpec("api.well_known"),
    # PRD-268 W1 -- Proactive Auto: the suggestions (list, Start, Hide) and the check-in
    # runs (/api/proactive/*).
    RouterSpec("api.proactive"),
    # PRD-268 US-C10b (§6.4) -- the brief on open, once per person per local date
    # (POST /api/proactive/brief/open).
    RouterSpec("api.proactive_brief"),
    # PRD-268 US-C11e (§6.3) -- the person's own follow-ups: list and cancel
    # (/api/proactive/follow-ups*).
    RouterSpec("api.proactive_follow_ups"),
    # PRD-268 US-C18 (§6.11.3) -- readiness: what Auto depends on, and Check again
    # (/api/readiness, /api/readiness/check).
    RouterSpec("api.readiness"),
    # PRD-268 US-C20a (§6.11.4) -- an approval grant's ApprovalView@1
    # (GET /api/v1/approval-grants/{grant_id}/view).
    RouterSpec("api.approval_views"),
    # PRD-268 US-C22b (§6.11.5) -- calibration on day one: consent, the posted card, reject
    # and accept (/api/auto/calibration*). Ships off (CALIBRATION_ENABLED, K15).
    RouterSpec("api.auto_calibration"),
    # PRD-270 US-270-01 -- the hosted catalogue a local install's Sync with Automatos Cloud
    # reads (GET /api/marketplace/catalog): public, rate-limited per IP, 404 in the local edition.
    RouterSpec("api.marketplace_catalog"),
    # PRD-270 US-270-07a -- the public Marketplace reads a visitor browses
    # (GET /api/public/marketplace/{type}): display fields only, rate-limited per IP, 404 locally.
    RouterSpec("api.public_marketplace"),
    # PRD-270 US-270-03b -- Sync with Automatos Cloud (POST /api/marketplace/cloud-sync) and its
    # status (GET .../status): local edition only (404 hosted), workspace owners and admins.
    RouterSpec("api.marketplace_cloud_sync"),
    # PRD-270 US-270-12c -- the bundles the hosted catalogue lists
    # (GET /api/marketplace/catalog/bundles/{revision}): public, rate-limited per IP, 404 in the local edition.
    RouterSpec("api.marketplace_catalog_items"),
    # PRD-270 US-270-14a -- the local reads the web shows Cloud items with
    # (GET /api/marketplace/cloud-sync/items, .../items/{kind}/{key}/disclosure, .../updates): local edition only
    # (404 hosted), any member, the caller's workspace's copies only.
    RouterSpec("api.marketplace_cloud_items"),
    # PRD-277 US-704 -- which of Automatos's hosted services this install calls
    # (GET /api/hosted-services): any signed-in caller; the enterprise web app reads it.
    RouterSpec("api.hosted_services"),
    # PRD-281 / PRD-295 S0.2 -- staged credential key rotation admin routes (platform admin + step-up).
    RouterSpec("api.admin_credential_rotation"),
    # PRD-295 S1.1 -- in-core OAuth 2.0 PKCE start and callback routes (workspace:manage).
    RouterSpec("api.connectors_oauth"),
    # PRD-295 S2.2 -- workspace MCP-Out server registration, refresh, and removal (workspace:manage).
    RouterSpec("api.mcp_connectors"),
    # PRD-295 S2.4 -- durable exact-path inbound connector webhook receiver (per-connection HMAC auth).
    RouterSpec("api.connector_webhooks"),
    # PRD-288 W1 -- the modules this install knows, with their states for the workspace
    # (GET /api/modules, /api/modules/{module_id}): any member.
    RouterSpec("api.modules"),
    # PRD-288 W1 -- the operator adds, replaces or removes a module's package
    # (PUT/DELETE /api/modules/{module_id}/package): a system admin, after a fresh sign-in check.
    RouterSpec("api.module_packages"),
    # PRD-288 W3 -- a module's records (/api/modules/{module_id}/records...): a member by the module's own
    # keys, a manager in every state, the module's own key by records:read and records:write (§11.3).
    RouterSpec("api.module_records"),
    # PRD-288 W3 -- a module's described pages and a workspace's own versions of them
    # (/api/modules/{module_id}/pages/{page_id}...), §11.6.
    RouterSpec("api.module_pages"),
    # PRD-308 W1 -- workspace-scoped telemetry datasources (/api/dashboards/datasources...);
    # registered before api.dashboards so static /datasources matches before /{dashboard_id}.
    RouterSpec("api.dashboard_datasources"),
    # PRD-308 W2 -- authenticated live telemetry SSE stream (/api/dashboards/{dashboard_id}/stream).
    RouterSpec("api.dashboard_stream"),
    # PRD-308 W4 -- on-demand telemetry tile investigation (/api/dashboards/{dashboard_id}/tiles/{feed_key}/investigate).
    RouterSpec("api.dashboard_investigate"),
    # PRD-308 W3 -- workspace-scoped alert history (/api/workspaces/current/alerts).
    RouterSpec("api.workspace_alerts"),
    # PRD-300 W1 -- a workspace's dashboards, their versions and approval (/api/dashboards...), §5.10;
    # every route 404 while DASHBOARDS_ENABLED is off, a server key refused, members read, managers change.
    RouterSpec("api.dashboards"),
    RouterSpec("api.menu"),  # PRD-288 US-105 -- GET /api/menu: the one menu, any member
    RouterSpec("api.settings_overview"),  # PRD-293 US-213, US-208 -- GET /api/settings/{edition,attention}: any member
    # PRD-287 US-204 -- a workspace's named Azure OpenAI deployments: list, name, change, remove
    # (/api/marketplace/llm/azure/deployments*), owners and admins, the caller's workspace only.
    RouterSpec("api.azure_deployments"),
    # PRD-287 US-307 -- deployments on the install's own Azure OpenAI, every workspace's to choose: list,
    # name, change, remove (/api/models/azure/deployments*), a system admin only.
    RouterSpec("api.install_azure_deployments"),
    # PRD-287 US-401 -- the owner's limit: the switch and the list of chosen models, each change a preview
    # then a confirm (/api/models/limit/*); members read it, owners and admins change it, their workspace only.
    RouterSpec("api.model_limit"),
    # PRD-287 US-403, US-405 -- the agents that cannot run, with their fix, and moving agents to the default or
    # their fix through the checked save (/api/models/agents/*); members read, agent editors move, own workspace.
    RouterSpec("api.agent_model_moves"),
    # PRD-296 S1.1 -- Zero-Token Smart-HTTP Git Branch-Guard Proxy (/api/git-proxy/*);
    # authenticated by opaque short-lived gtok_* grants bound to workspace/task/repo/prefix.
    RouterSpec("api.git_proxy"),
    # PRD-296 Wave 4 -- Workspace coding sandbox status, live sessions, and kill switch (/api/sandboxes/*);
    # owners and admins (workspace:manage), own workspace only.
    RouterSpec("api.sandboxes"),
    # PRD-322 Wave 1 (US-103) -- Read-only unified workspace connections projection (GET /api/v1/connections);
    # NO_KEY + playbooks:read, PRD-318 D8/D12 role redaction, zero DB writes.
    RouterSpec("api.connections_registry"),
    # PRD-326 Wave 1/2A/2B -- PDLC 3-stage environments, blueprints, GitOps bridge & outbound Cluster Agent control plane.
    RouterSpec("api.pdlc_environments"),
    RouterSpec("api.pdlc_blueprints"),
    RouterSpec("api.pdlc_clusters"),
    # PRD-327 Wave 1 (US-103) -- Unified PDLC Deploy Targets API (cloud hosting + Cluster Agents).
    RouterSpec("api.pdlc_deploy_targets"),
    RouterSpec("api.trajectories"),
    # PRD-326 Wave 1 (US-101 / IDEA-076) -- Human-authenticated Shopify Custom App connect (workspace:manage).
    RouterSpec("api.shopify_custom_app"),
)


def load_routers(
    specs,
    *,
    allow_degraded: bool,
    importer: Importer = importlib.import_module,
):
    """Resolve each spec to its router object.

    Returns ``(mounted, failures)`` where ``mounted`` is ``[(spec, router), …]``
    and ``failures`` is ``[(spec, exception), …]``. Raises :class:`RouterMountError`
    if any *required* spec failed and ``allow_degraded`` is False.
    """
    mounted: list[tuple[RouterSpec, object]] = []
    failures: list[tuple[RouterSpec, Exception]] = []

    for spec in specs:
        try:
            module = importer(spec.module)
            router = getattr(module, spec.attr)
        except Exception as exc:  # noqa: BLE001 — a broken module is as fatal as a missing one
            failures.append((spec, exc))
            if spec.optional:
                logger.warning("Optional router %s not mounted: %s", spec.name, exc)
            continue
        mounted.append((spec, router))

    required_failures = [(s, e) for s, e in failures if not s.optional]
    if required_failures:
        names = ", ".join(s.name for s, _ in required_failures)
        if not allow_degraded:
            raise RouterMountError(
                f"Required router(s) failed to import: {names}. "
                f"Set ALLOW_DEGRADED_BOOT=true to boot without them."
            )
        for spec, exc in required_failures:
            logger.error(
                "DEGRADED BOOT: required router %s missing (ALLOW_DEGRADED_BOOT): %s",
                spec.name,
                exc,
            )

    return mounted, failures


def mount_manifest_routers(
    app,
    *,
    allow_degraded: bool,
    specs=MANIFEST_ROUTERS,
    importer: Importer = importlib.import_module,
):
    """Import + ``include_router`` every manifest spec on ``app``."""
    mounted, failures = load_routers(specs, allow_degraded=allow_degraded, importer=importer)
    for _spec, router in mounted:
        app.include_router(router)
    return mounted, failures
