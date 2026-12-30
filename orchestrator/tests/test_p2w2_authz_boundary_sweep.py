"""PRD-195 S2 (P2-14) — the authZ boundary sweep: every mutating route classified.

Source-of-truth-driven, the PRD-143 S16 idiom: the committed route manifest
(``reports/route-manifest.json``) is the contract, the LIVE app (probed in a
clean subprocess by ``tests/authz_sweep_probe.py``, DB-free — the
``test_route_manifest.py`` precedent) is the ground truth, and every mutating
route (POST/PUT/PATCH/DELETE) must be classified **exactly one** way:

(a) carries ``require_workspace_permission`` (the S2 gate — swept across the
    families by S3–S6);
(b) super-admin-locked router-wide (the PRD-143 obs tier — classified, never
    relaxed);
(c) ``require_workspace_admin``-gated (PRD-185 S12 — classified, never relaxed), or
    ``require_workspace_answerer``-gated (PRD-266 D16: the steps an owner, admin or
    editor may take; revoke stays workspace-admin), or ``require_grant_answerer``-gated
    (PRD-292: the approval-grant verbs grant, deny and answer, pinned below; a question
    is answered by a member too, any other grant by the answerer rule), or
    ``require_workspace_eraser``-gated (#1443: the workspace-admin gate, plus a closed
    workspace's owner finishing its erasure; the erase route only, pinned below);
(d) own non-hybrid auth (widget plane key auth, HMAC/secret webhooks, the
    Shopify machine lane) — enumerated explicitly, and structurally proven to
    NOT ride the shared hybrid dependency;
(e) public by design (``accept-invitation`` — verifies a Clerk JWT directly);
(f) admin-gated in the handler body via the shared ``caller_is_admin``
    helpers (the 8 admin-flavoured routers) — enumerated, and structurally
    proven by the endpoint source;
(g) its own explicit in-handler gate (credentials ``/resolve`` — admin/API-key
    only, S7 leaves its gate in place);
(h) TEMPORARY: a ``PENDING_FAMILY_*`` block, the visible debt each family
    story (S3–S6) shrinks to zero — a pending route that gains the gate must
    leave its block (asserted), and deleting an entry without gating the
    route fails the exactly-one classification.

An unclassified mutating route fails CI forever after — new routers can never
ship decorative roles again (dossier G.1 becomes a gate, not a metric).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ORCH_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ORCH_ROOT / "reports" / "route-manifest.json"

MUTATING_METHODS = {"POST", "PUT", "PATCH", "DELETE"}

# ---------------------------------------------------------------------------
# Classification sets — every entry commented with WHY it bypasses the gate
# ---------------------------------------------------------------------------

# Stale manifest rows: routes DELETED from the tree (PRD-172 F006 removed the
# unscoped workflow-execute lane) whose manifest regeneration never landed.
# They stay in the committed manifest because the frontend route-contract
# baseline still references the dead api-client callers; cleaning both sides
# belongs to the frontend workflow-surface cleanup. The sweep proves the app
# does NOT serve them.
STALE_MANIFEST_ENTRIES = {
    ("POST", "/api/workflows/execute"),
    ("POST", "/api/workflows/executions/"),
    ("POST", "/api/workflows/{workflow_id}/execute"),
}

# (e) Public by design — no workspace context exists yet for the caller.
PUBLIC_BY_DESIGN = {
    # Verifies the Clerk JWT directly; the invitee may not be a member of any
    # workspace yet (api/team.py public_router, dossier §B).
    ("POST", "/api/team/accept-invitation"),
    # PRD-266 §4.3 (AGENTS.md exception 1, approved 20 Oct 2026, #1253): a phone has no
    # account yet, so the one-time code a workspace admin minted is its only credential.
    # 404 unless AUTH_EDITION=local and LOCAL_REMOTE_ACCESS=paired; rate-limited per IP
    # before the code is read (api/mobile_devices.py).
    ("POST", "/api/v1/mobile/pair"),
    # PRD-277 US-603: a phone that signed in at the install's own OIDC start address has no token
    # yet, so the one-time code its app link received, with its PKCE verifier, is its only
    # credential. 404 unless the edition signs in with OIDC; rate-limited per IP in its own
    # bucket (phone_sign_in_exchange_ip) before the code is read (api/mobile_devices.py).
    ("POST", "/api/v1/mobile/sign-in/exchange"),
    # PRD-309 Wave 4 (D9, api/auth_cli.py): Automatos CLI PKCE S256 token exchange. The CLI has no
    # session token yet, so the 120s single-use authorization code + PKCE verifier bound to its
    # loopback redirect_uri is its only credential. 404 unless the edition issues sessions;
    # rate-limited per IP before the code is consumed.
    ("POST", "/api/v1/auth/cli/exchange"),
}

# (d) Own non-hybrid auth. Structurally enforced below: none of these may
# carry the shared hybrid dependency.
OWN_AUTH_ROUTES = {
    # Bearer-token machine ingest (core/monitoring/automatos_alerts.py).
    ("POST", "/api/alerts/ingest"),
    # HMAC-verified webhooks (GITHUB_WEBHOOK_SECRET / Composio signature /
    # URL-as-secret workspace key / recipe webhook) — hardening posture is
    # PRD-194 (P2-13) territory; classified here, not re-gated.
    ("POST", "/api/code-graph/webhook/github"),
    ("POST", "/api/composio/webhook"),
    ("POST", "/api/connectors/webhook"),
    # PRD-320 US-403: signed with the secret of the workflow that waits for it (services/workflow_engine/calls_in.py).
    ("POST", "/api/workflow-calls/{start_id}"),
    # PRD-324 US-302: signed mid-flow signal callback endpoint (services/workflow_engine/signals.py).
    ("POST", "/api/workflow-signals/{endpoint_id}"),
    # PRD-296 S1.1: Smart-HTTP Git Branch-Guard Proxy — authenticated by hashed short-lived
    # opaque gtok_* grants via HTTP Basic/Bearer (sandboxes hold no user/Clerk session).
    ("POST", "/api/git-proxy/{grant_id}/{owner}/{repo_git}/git-upload-pack"),
    ("POST", "/api/git-proxy/{grant_id}/{owner}/{repo_git}/git-receive-pack"),
    ("POST", "/api/github/webhook"),
    ("POST", "/api/webhooks/recipe/{webhook_id}"),
    ("POST", "/api/webhooks/ws/{workspace_key}"),
    # PRD-314: the shared Slack app's events (api/slack_events.py). Its credential is Slack's v0 signature
    # over the raw body (SLACK_SIGNING_SECRET, 5-minute window, 401 while unset), checked before the body is
    # parsed; Slack is not a signed-in person.
    ("POST", "/api/webhooks/slack/events"),
    # Retell call-lifecycle events webhook (PRD-207 S3) — HMAC fail-closed
    # (verify_webhook_signature; secret from DB system_settings), NOT the shared
    # hybrid dependency. The custom-LLM lane is a WebSocket route (Retell's
    # transport contract) authenticated by the minted call_id — WS routes never
    # appear in this HTTP manifest.
    ("POST", "/api/voice/retell/events"),
    # PRD-274 W5b: a product's server finds or creates its customers' workspaces (api/products.py). Its
    # credential is the product's own key (Authorization: Bearer, checked against the product's stored hash in
    # constant time; 401 otherwise), NOT the shared hybrid dependency: no person or workspace calls it.
    ("POST", "/api/products/{product_id}/workspaces"),
    # PRD-277 US-303 (api/auth_sessions.py): sign-out's credential is the caller's own session
    # (Authorization: Bearer ams_… or the session cookie, which must pass the cross-site check),
    # found by its token's hash and confirmed in constant time; NOT the shared hybrid dependency,
    # so a person in no workspace can still sign out. It ends that one session and nothing else.
    # 404 unless the edition issues sessions.
    ("POST", "/api/v1/auth/sign-out"),
    # PRD-277 US-603 (api/phone_sign_in.py): Continue and Cancel on the page a phone's sign-in waits
    # on. Their credential is the confirmation cookie (__Host-, HttpOnly, SameSite=Lax), found by its
    # token's hash and confirmed in constant time, after the US-302 cross-site check
    # (session_cookie.assert_cookie_request_allowed); NOT the shared hybrid dependency: nobody has a
    # session or a workspace yet. 404 unless the edition signs in with OIDC.
    ("POST", "/api/v1/auth/oidc/phone/continue"),
    ("POST", "/api/v1/auth/oidc/phone/cancel"),
    # PRD-274 W5c: the same key closes and restores one of the product's own workspaces (404 for any other).
    ("DELETE", "/api/products/{product_id}/workspaces/{workspace_id}"),
    ("POST", "/api/products/{product_id}/workspaces/{workspace_id}/restore"),
    # PRD-274: the same key sets one of its own workspaces' monthly credit cap (404 for any other).
    ("PATCH", "/api/products/{product_id}/workspaces/{workspace_id}"),
    # PRD-265 US-010: Stripe's webhook (api/billing_webhooks.py) — its credential is
    # the Stripe-Signature HMAC over the raw body (STRIPE_WEBHOOK_SECRET, 5-minute
    # tolerance, fail-closed 400/503), NOT the shared hybrid dependency: Stripe is
    # not a signed-in person.
    ("POST", "/api/v1/billing/webhooks/stripe"),
    # PRD-326 W1 (US-103): ArgoCD/Flux GitOps reconcile callback — HMAC-SHA256 verified
    # (X-Automatos-Signature-256 against PDLC_GITOPS_RECONCILE_SECRET), workspace-scoped.
    ("POST", "/api/v1/pdlc/gitops/reconcile-webhook"),
    # PRD-326 W2B (US-204): Outbound Cluster Agent machine-auth PoP endpoints (api/pdlc_clusters.py).
    # /register consumes a single-use SHA-256 bootstrap token; /poll and /jobs/{job_id}/report verify
    # BOTH rotating poll_credential (constant-time SHA-256) AND Ed25519 PoP signature (±60s skew);
    # /rotate-keys accepts either Ed25519 PoP agent auth OR human require_a_person + workspace:manage.
    ("POST", "/api/v1/pdlc/clusters/register"),
    ("POST", "/api/v1/pdlc/clusters/{cluster_id}/poll"),
    ("POST", "/api/v1/pdlc/clusters/{cluster_id}/jobs/{job_id}/report"),
    ("POST", "/api/v1/pdlc/clusters/{cluster_id}/rotate-keys"),
    # Shopify machine lane — _verify_internal_key shared-secret auth
    # (api/verticals.py provisioning + GDPR forwarding rides the same key).
    ("POST", "/api/verticals/{vertical}/gdpr/erase"),
    ("POST", "/api/verticals/{vertical}/gdpr/erase-subject"),
    ("POST", "/api/verticals/{vertical}/provision"),
    ("PATCH", "/api/verticals/{vertical}/provision/domains"),
    ("POST", "/api/shopify/connect"),
    ("POST", "/api/shopify/deactivate"),
    ("POST", "/api/shopify/events"),
    ("POST", "/api/shopify/provision"),
    ("POST", "/api/shopify/sync"),
    # PRD-261 theme publish (api/marketplace_themes_publish.py): the Design Kit's publish job's
    # bearer key, checked by require_publish_key against THEME_PUBLISH_KEY_SHA256 (sha256 +
    # hmac.compare_digest, 503 fail-closed while unset), never the shared hybrid dependency; it may
    # only list, approve and sign versions under THEME_PUBLISH_PUBLISHERS, as THEME_PUBLISH_ACTOR.
    ("POST", "/api/marketplace/themes/publish"),
    # Widget SDK plane — its own key auth (api/widgets/auth.py widget_auth +
    # require_permission, empty=deny since S1).
    ("POST", "/api/widgets/api/widget/documents/search"),
    ("POST", "/api/widgets/auth"),
    ("POST", "/api/widgets/callback"),
    ("POST", "/api/widgets/chat"),
    ("POST", "/api/widgets/data/query"),
    ("POST", "/api/widgets/docs/search"),
    # PRD-234 S1a — the CLI host machine lane (api/cli_hosts.py). Every route
    # 404s unless CLI_RUNTIME_ENABLED (local edition only; the boot guard refuses
    # the flag in saas). ``pair`` is authenticated by a one-time pairing code the
    # operator issued (admin-gated route); the rest by the ``X-CLI-Host-Token``
    # header resolved through its SHA-256 digest (require_cli_host, 401
    # fail-closed, host confined to its own workspace). None ride the shared
    # hybrid dependency — the operator surface (pairing-codes, list) does.
    ("POST", "/api/v1/cli-hosts/pair"),
    ("POST", "/api/v1/cli-hosts/{host_id}/claim"),
    ("POST", "/api/v1/cli-hosts/{host_id}/heartbeat"),
    ("POST", "/api/v1/cli-hosts/{host_id}/tasks/{task_id}/events"),
    # #848: a session's file, from a host that shares no folder with the backend —
    # the same host token, and the ticket must be this host's and still running.
    ("PUT", "/api/v1/cli-hosts/{host_id}/tasks/{task_id}/files"),
    ("POST", "/api/v1/cli-hosts/{host_id}/tasks/{task_id}/result"),
    # PRD-245 W1 — the loopback MCP endpoint a ticket SESSION calls Automatos
    # through. Its own credential: the per-ticket token minted at claim
    # (``resolve_session_token``), which resolves one running ticket and nothing
    # else, never a user. Not the shared hybrid dependency, and 404 unless
    # CLI_RUNTIME_ENABLED (local edition only).
    ("POST", "/api/v1/session-tools/mcp"),
    # PRD-299 US-101 — Automatos over MCP for a product's backend. Its own credential: a
    # server key holding mcp:connect (core/auth/server_key_gate.server_key_only), never a
    # person and never the shared hybrid dependency; 404 unless MCP_SERVER_ENABLED.
    ("POST", "/api/v1/mcp"),
    # PRD-303 §5.3 — a product's rooms, for its end users. Their own credential: a server key holding
    # rooms:manage or rooms:post (core/auth/server_key_gate.server_key_only), never a person and never the
    # shared hybrid dependency; 404 unless ROOMS_ENABLED and PRODUCTS_ENABLED.
    ("POST", "/api/product-rooms"),
    ("DELETE", "/api/product-rooms/{room_id}"),
    ("POST", "/api/product-rooms/{room_id}/members"),
    ("DELETE", "/api/product-rooms/{room_id}/members"),
    ("PATCH", "/api/product-rooms/{room_id}/members"),
    ("POST", "/api/product-rooms/{room_id}/messages"),
    ("POST", "/api/product-rooms/{room_id}/agent-posts"),
    # PRD-316 §11: what the Executor sends (api/changes_executor.py). Its own credential: a server key holding
    # changes:execute (core/auth/server_key_gate.server_key_only), never a person and never the shared hybrid
    # dependency. None of them can approve a change.
    ("POST", "/api/v1/changes/hello"),
    ("POST", "/api/v1/changes/{change_id}/draft"),
    ("POST", "/api/v1/changes/{change_id}/report"),
}

# PRD-274 §5.1: the product's own routes that only read. The sweep above classifies mutating routes only,
# so these are held by their own test below: each is served by api/products.py, on the product's key
# (``the_product``), and never rides the shared hybrid dependency, so no session, workspace key or
# public key reaches it. The callback signing secret is one of them.
PRODUCT_KEY_READ_ROUTES = {
    ("GET", "/api/products/{product_id}/workspaces"),
    ("GET", "/api/products/{product_id}/workspaces/{workspace_id}/callback-signing-secret"),
}
PRODUCT_ROUTES_PREFIX = "/api/products/"
PRODUCT_ROUTES_MODULE = "api.products"

# (f) Admin-gated in the handler body — the 8 admin-flavoured routers keep
# their in-handler `caller_is_admin` gates (super-admin-inclusive since S1).
# Structurally enforced below via the endpoint source.
ADMIN_GATED_IN_HANDLER = {
    ("DELETE", "/api/admin/plugins/{plugin_id}"),
    ("DELETE", "/api/admin/prompts/{prompt_id}/versions/{version_id}"),
    ("DELETE", "/api/admin/prompts/{prompt_id}/versions/{version_id}/note"),
    ("DELETE", "/api/admin/workspaces/{workspace_id}"),
    ("DELETE", "/api/marketplace/items/{item_id}"),
    ("POST", "/api/admin/plugins/backfill-categories"),
    ("POST", "/api/admin/plugins/import-github"),
    ("POST", "/api/admin/plugins/upload"),
    ("POST", "/api/admin/plugins/{plugin_id}/approve"),
    ("POST", "/api/admin/plugins/{plugin_id}/deactivate"),
    ("POST", "/api/admin/plugins/{plugin_id}/reject"),
    # PRD-294 §4.4: every prompts route calls `_require_admin(ctx)` (a system admin signed in as a
    # person, never a key) first in the handler; reset is Reset to default.
    ("POST", "/api/admin/prompts/{prompt_id}/reset"),
    ("POST", "/api/admin/prompts/{prompt_id}/rollback"),
    ("POST", "/api/admin/prompts/{prompt_id}/versions"),
    ("POST", "/api/admin/prompts/{prompt_id}/versions/{version_id}/activate"),
    # PRD-294 §4.5 (api/admin_prompt_cases.py): a prompt's test cases, the same `_require_admin(ctx)` first.
    ("POST", "/api/admin/prompts/{prompt_id}/cases"),
    ("PUT", "/api/admin/prompts/{prompt_id}/cases/{case_id}"),
    ("DELETE", "/api/admin/prompts/{prompt_id}/cases/{case_id}"),
    # PRD-294 §4.5 (api/admin_prompt_runs.py): start a prompt's test run, the same `_require_admin(ctx)` first.
    ("POST", "/api/admin/prompts/{prompt_id}/runs"),
    ("PATCH", "/api/admin/workspaces/{workspace_id}/plan"),
    ("POST", "/api/admin/workspaces/{workspace_id}/pause"),
    ("POST", "/api/admin/workspaces/{workspace_id}/purge"),
    ("POST", "/api/admin/workspaces/{workspace_id}/restore"),
    ("POST", "/api/admin/workspaces/{workspace_id}/resume"),
    ("POST", "/api/marketplace/items/{item_id}/approve"),
    ("POST", "/api/marketplace/items/{item_id}/toggle-featured"),
    # Skills git import is admin-only until a safe user-facing flow exists
    # (PRD-70 FIX-01).
    ("POST", "/api/v1/skills/sources/git"),
    # PRD-277 US-303 (api/auth_sessions.py): an install admin on the session lane (_require_admin:
    # caller_is_admin on a session context, nothing else), after step-up, ends sessions or
    # deactivates a person whose install role theirs satisfies. 404 unless sessions are issued.
    ("POST", "/api/v1/auth/sessions/{session_id}/revoke"),
    ("POST", "/api/v1/auth/people/{user_id}/sessions/revoke"),
    ("POST", "/api/v1/auth/people/{user_id}/deactivate"),
    # PRD-277 US-405: the same install admin, after step-up, gives a person an install-wide role
    # their own satisfies, and never leaves the install without an active install admin.
    ("POST", "/api/v1/auth/people/{user_id}/system-role"),
    # PRD-196 S7 DONE: api/gdpr.py's hand-rolled workspace-admin gate was
    # consolidated onto the canonical ``require_workspace_admin`` DEPENDENCY, so
    # /api/v1/gdpr/erase + /erase-subject now classify as workspace-admin (not
    # admin-in-handler) — removed from this set so they classify exactly once.
    ("PUT", "/api/widget-marketplace/widgets/{widget_id}/approve"),
    ("PUT", "/api/widget-marketplace/widgets/{widget_id}/suspend"),
    # PRD-207 S7: one-click arming — platform-admin gate in the handler body
    # (`_is_platform_admin(ctx)` → 403), not a shared dependency.
    ("POST", "/api/voice/arm"),
    # PRD-222 US-016 (W1·S10 / D9): the DEV onboarding-reset route gates in the
    # handler body (`_require_admin(ctx)` → 403, super-admin-inclusive) after a
    # feature-flag 404, not via a shared dependency. TEMPORARY, off by default.
    ("POST", "/api/workspaces/current/onboarding/reset"),
    # PRD-261 C-03a (C1-wire): the theme review queue. Platform-wide, not workspace-scoped:
    # every handler calls `_require_admin(ctx)` (`caller_is_admin`, super-admin-inclusive)
    # first. Submit and listing install are workspace-gated (bucket a), not listed here.
    # W-C1 L7: report-note, approve, deactivate and signature also carry a fresh step-up,
    # behind the same admin check run as a dependency (`require_theme_admin`, before the
    # step-up), so a non-admin gets the plain 403; the bucket is unchanged (the handler still
    # asserts `_require_admin(ctx)` first). Order pinned in test_prd261_c1_wire.py and
    # test_prd261_admin_themes.py.
    ("POST", "/api/admin/themes/{package_id}/approve"),
    ("POST", "/api/admin/themes/{package_id}/deactivate"),
    ("POST", "/api/admin/themes/{package_id}/reject"),
    ("POST", "/api/admin/themes/{package_id}/report-note"),
    ("POST", "/api/admin/themes/{package_id}/signature"),
    # PRD-261 C-05e/C-05h (C3-wire): theme revocations, platform-wide. Create and lift
    # (api/admin_theme_revocations.py) call `_require_admin(ctx)` (`caller_is_admin`) first in
    # the handler, behind the same admin check run as a dependency before a fresh step-up
    # (`require_revocation_admin`); the local edition's Check now
    # (api/admin_theme_revocation_sync.py) calls `_require_admin(ctx)` first, no step-up.
    ("POST", "/api/admin/themes/revocations"),
    ("POST", "/api/admin/themes/revocations/{revocation_id}/lift"),
    ("POST", "/api/admin/themes/revocations/sync/pull"),
    # PRD-281 / PRD-295 S0.2: staged credential key rotation admin routes
    # (api/admin_credential_rotation.py) call `_require_admin(ctx)` first behind `STEP_UP`.
    ("POST", "/api/admin/credentials/rotate/reencrypt"),
    ("POST", "/api/admin/credentials/rotate/report"),
    # PRD-265 US-007: grant/take-back a workspace's credits
    # (api/admin_credits.py adjust_workspace_credits) — platform-admin gate in
    # the handler body (`_require_platform_admin(ctx)` -> `caller_is_admin`,
    # 403), not a shared dependency. Also GET /api/v1/billing/summary|ledger
    # (api/billing.py) carry the credit read surface — both are GET-only, so
    # the mutating-routes sweep below does not classify them.
    ("POST", "/api/admin/workspaces/{workspace_id}/credits"),
    # PRD-265 US-007 (W2 v2): a Business offer for one workspace, bought on the
    # owner's own in-page Billing tab — no portal, no link (api/admin_credits.py
    # create_business_invite) — the same in-handler `_require_platform_admin(ctx)`
    # gate. POST /api/v1/billing/checkout and the api/billing_manage.py routes
    # carry `require_workspace_admin` and classify as workspace-admin on their own.
    ("POST", "/api/admin/workspaces/{workspace_id}/business-invite"),
    # PRD-274 W5a: products (api/admin_products.py): create, change, replace the key and delete call
    # `_require_admin(ctx)` (`caller_is_admin`, 403; 404 while PRODUCTS_ENABLED is off) first in the handler.
    ("POST", "/api/admin/products"),
    ("PATCH", "/api/admin/products/{product_id}"),
    ("POST", "/api/admin/products/{product_id}/key"),
    ("DELETE", "/api/admin/products/{product_id}"),
    # PRD-288 W1: a module's package (api/module_packages.py) reaches the whole install, so add,
    # replace and remove are a system admin's: `require_system_admin` then a fresh step-up as
    # dependencies, and `_require_admin(ctx)` (`caller_is_admin`, 403) first in the handler.
    ("PUT", "/api/modules/{module_id}/package"),
    ("DELETE", "/api/modules/{module_id}/package"),
    # PRD-313 US-303: the operator's legal holds on any workspace (api/legal_holds.py), a closed one included:
    # `require_system_admin` on the router, then a fresh step-up. Tested in test_prd313_w3_holds.py.
    ("POST", "/api/admin/workspaces/{workspace_id}/legal-holds"),
    ("POST", "/api/admin/workspaces/{workspace_id}/legal-holds/{hold_id}/lift"),
}

# (g) Own explicit in-handler gate.
OWN_GATE_IN_HANDLER = {
    # PRD-207 S1: the voice mint gates in the handler body — platform toggle,
    # armed creds, workspace toggle, cap, and a strict signed-in-user resolve
    # (403 "Live voice requires a signed-in user"); not a shared dependency.
    ("POST", "/api/voice/web-call"),
    # PRD-266 §4.3 (api/mobile_devices.py): a device belongs to a PERSON, so no workspace
    # permission or admin dependency fits. Each handler gates through ``_caller(db, ctx…)``
    # (404 without a workspace, 403 when no person stands behind the caller), and
    # services.mobile.devices confines the write to that person's devices in the caller's
    # workspace: any other device, another workspace's included, is 404.
    # register: device token or Clerk lane only (REGISTRAR_AUTH_TYPES, else 403); its own row.
    ("POST", "/api/v1/mobile/devices"),
    # update: the device's person only (devices._owned).
    ("PATCH", "/api/v1/mobile/devices/{device_id}"),
    # revoke: the device's person, or a workspace owner/admin (may_see_own_workspace_health).
    ("DELETE", "/api/v1/mobile/devices/{device_id}"),
    # rotate: the device lane on its own device, presenting its current token (else 404/409).
    ("POST", "/api/v1/mobile/devices/{device_id}/rotate"),
    # PRD-277 US-601: a pairing code pairs a device to its maker (``pairing_code_owner``). In local
    # it calls ``require_workspace_admin`` (the operator passes); in enterprise any person on the
    # session lane, in a workspace they are a member of, for themselves; a device or key is 403.
    ("POST", "/api/v1/mobile/pairing-codes"),
    # digest now (api/mobile_push.py _digest_asker): today's brief for the CALLER only, into
    # their own Auto thread. 404 without a workspace, 403 when no person stands behind the
    # caller or the person isn't a current member (services.mobile.digest.belongs, the
    # scheduled digest's own read); the body names nobody. One per person per interval.
    ("POST", "/api/v1/mobile/digest/now"),
    # PRD-309 Wave 4 (D9, api/auth_cli.py): Enterprise browser confirmation for CLI PKCE login.
    # Mints a 120s code for the CALLER's own identity only: gated by _require_enterprise_sessions
    # (404 outside Enterprise), HUMAN_ONLY (403 for sdk_key/api_key), STEP_UP (fresh auth_time),
    # same-origin CSRF check on cookie requests, and explicit SESSION_AUTH_TYPE check in handler.
    ("POST", "/api/v1/auth/cli/authorize"),
}

# The agent-tool RBAC fossil (api/permissions.py, vocabulary #5) — unmounted
# and deleted by S8 together with this set and its manifest rows.
FOSSIL_PENDING_DELETE: set = set()  # S8 DONE — api/permissions.py unmounted + deleted; tables dropped by prd195 migration

# ---------------------------------------------------------------------------
# (h) PENDING blocks — the visible debt. Each family story (S3–S6) gates its
# routes and shrinks its block to ZERO. Green at every merge; a gated route
# still listed here fails; an entry deleted without gating fails.
# ---------------------------------------------------------------------------

PENDING_FAMILY_AGENTS: set = set()  # S3 DONE — agents/skills/tools plane fully gated

PENDING_FAMILY_EXECUTION: set = set()  # S4 DONE — execution plane (Missions, board, Playbooks) fully gated

PENDING_FAMILY_CONTENT: set = set()  # S5 DONE — content plane (documents, knowledge, deliverables) fully gated

PENDING_FAMILY_WORKSPACE: set = set()  # S6 DONE — workspace/admin/config plane fully gated; sweep fully armed

# PRD-196 DONE: #531 landed require_workspace_admin on the approval-grant verbs,
# so they now classify as workspace-admin. Per #536's PR body this block gets its
# one-line deletion in the governance PR that merges after #531 — that is this
# PR (PRD-196). Emptied so the verbs classify exactly once (workspace-admin).
PENDING_SIBLING_PRS: set = set()

PENDING_BLOCKS = {
    "PENDING_FAMILY_AGENTS": PENDING_FAMILY_AGENTS,
    "PENDING_FAMILY_EXECUTION": PENDING_FAMILY_EXECUTION,
    "PENDING_FAMILY_CONTENT": PENDING_FAMILY_CONTENT,
    "PENDING_FAMILY_WORKSPACE": PENDING_FAMILY_WORKSPACE,
    "PENDING_SIBLING_PRS": PENDING_SIBLING_PRS,
}

# #1443: the one route a closed workspace's owner may reach, to finish an erasure that
# answered 503. Any other route carrying require_workspace_eraser fails the sweep.
WORKSPACE_ERASER_ROUTES = {("POST", "/api/v1/gdpr/erase")}

# PRD-292: the routes that decide an approval grant by its kind (require_grant_answerer). Any other
# route carrying it fails the sweep.
GRANT_ANSWERER_ROUTES = {
    ("POST", "/api/v1/approval-grants/{grant_id}/grant"),
    ("POST", "/api/v1/approval-grants/{grant_id}/deny"),
    ("POST", "/api/v1/approval-grants/{grant_id}/answer"),
}

# The PRD-143 obs tier modules that serve mutating routes — their su lock is
# classified and additionally asserted per-route (never relaxed).
SU_LOCKED_ENDPOINT_MODULES = {
    "api.analytics_api",
    "api.analytics_charts",
    "api.llm_analytics",
    "api.memory_stats",
    "api.reports",
}

# api.heartbeat (2026-09-16): the lock moved from the router to its obs routes,
# none of which mutates. Its mutating routes are workspace-gated and classify as
# gated[...] above: PUT /agents/{id}/config, POST /agents/{id}/run and
# PATCH /{id}/toggle (agents:update / agents:execute), and, since PRD-293 D28,
# POST /orchestrator/run (workspace:manage). tests/test_heartbeat_routes_workspace_gate.py
# pins the full table of that router.


# ---------------------------------------------------------------------------
# The probe — one clean subprocess, module-scoped
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def app_records():
    env = dict(os.environ)
    env.update(
        {
            # Unreachable Postgres: proves the probe (like dump_routes) is
            # DB-free; CI's real POSTGRES_* would work too, but the contract
            # is stronger this way.
            "POSTGRES_USER": "test",
            "POSTGRES_PASSWORD": "test",
            "POSTGRES_HOST": "127.0.0.1",
            "POSTGRES_PORT": "59432",
            "POSTGRES_DB": "test",
            "DATABASE_URL": "postgresql://test:test@127.0.0.1:59432/test",
        }
    )
    proc = subprocess.run(
        [sys.executable, str(Path("tests") / "authz_sweep_probe.py")],
        cwd=str(ORCH_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert proc.returncode == 0, (
        f"authz probe failed (rc={proc.returncode})\nSTDERR:\n{proc.stderr[-3000:]}"
    )
    return json.loads(proc.stdout)


def _app_mutating(records):
    return {
        (r["method"], r["path"]): r
        for r in records
        if r["method"] in MUTATING_METHODS
    }


def _manifest_mutating():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {
        (r["method"], r["path"])
        for r in manifest["routes"]
        if r["method"] in MUTATING_METHODS
    }


# ---------------------------------------------------------------------------
# The sweep
# ---------------------------------------------------------------------------

def test_manifest_and_app_agree(app_records):
    app_mut = set(_app_mutating(app_records))
    man_mut = _manifest_mutating()

    assert len(app_mut) >= 300, "mutating surface collapsed — probe broken?"

    # Stale rows are stale precisely because the app no longer serves them.
    served_stale = STALE_MANIFEST_ENTRIES & app_mut
    assert not served_stale, (
        f"'stale' manifest rows are actually served — reclassify: {sorted(served_stale)}"
    )

    missing_from_app = (man_mut - STALE_MANIFEST_ENTRIES) - app_mut
    assert not missing_from_app, (
        f"manifest mutating routes the app does not serve: {sorted(missing_from_app)}"
    )
    unmanifested = app_mut - man_mut
    assert not unmanifested, (
        "mutating routes served but missing from the committed manifest "
        f"(regenerate reports/route-manifest.json): {sorted(unmanifested)}"
    )


def test_manifest_sweep_no_unclassified_mutating_routes(app_records):
    app_mut = _app_mutating(app_records)

    pending_all = {}
    for block_name, block in PENDING_BLOCKS.items():
        for key in block:
            assert key not in pending_all, f"{key} in two PENDING blocks"
            pending_all[key] = block_name

    failures = []
    for key, rec in sorted(app_mut.items()):
        buckets = []
        if rec["perm"]:
            buckets.append(f"gated[{rec['perm']}]")
        if rec["su"]:
            buckets.append("su-locked")
        if rec["wsadmin"]:
            buckets.append("workspace-admin")
        if rec["wsanswer"]:
            buckets.append("workspace-answerer")
        if rec["wsgrant"]:
            buckets.append("grant-answerer")
        if rec["wseraser"]:
            buckets.append("workspace-eraser")
        if key in OWN_AUTH_ROUTES:
            buckets.append("own-auth")
        if key in PUBLIC_BY_DESIGN:
            buckets.append("public")
        if key in ADMIN_GATED_IN_HANDLER:
            buckets.append("admin-in-handler")
        if key in OWN_GATE_IN_HANDLER:
            buckets.append("own-gate")
        if key in FOSSIL_PENDING_DELETE:
            buckets.append("fossil")
        if key in pending_all:
            buckets.append(pending_all[key])

        if len(buckets) != 1:
            failures.append(f"{key[0]} {key[1]} -> {buckets or 'UNCLASSIFIED'}")
            continue

        bucket = buckets[0]
        if bucket == "own-auth" or bucket == "public":
            if rec["hybrid"]:
                failures.append(
                    f"{key[0]} {key[1]} classified {bucket} but rides the "
                    "shared hybrid dependency"
                )
        elif bucket == "workspace-eraser":
            if key not in WORKSPACE_ERASER_ROUTES:
                failures.append(
                    f"{key[0]} {key[1]} carries require_workspace_eraser, which only "
                    "the erase route may (WORKSPACE_ERASER_ROUTES)"
                )
        elif bucket == "grant-answerer":
            if key not in GRANT_ANSWERER_ROUTES:
                failures.append(
                    f"{key[0]} {key[1]} carries require_grant_answerer, which only "
                    "the approval-grant verbs may (GRANT_ANSWERER_ROUTES)"
                )
        elif bucket == "admin-in-handler":
            if not rec["admin_in_handler"]:
                failures.append(
                    f"{key[0]} {key[1]} classified admin-in-handler but the "
                    "endpoint source carries no shared admin assertion"
                )
        elif bucket == "own-gate":
            if not rec["own_gate_in_handler"]:
                failures.append(
                    f"{key[0]} {key[1]} classified own-gate but the endpoint "
                    "source carries no explicit gate"
                )
        elif bucket.startswith("PENDING_"):
            if rec["perm"]:
                failures.append(
                    f"{key[0]} {key[1]} is gated ({rec['perm']}) — delete it "
                    f"from {bucket}"
                )
            # (a sibling-owned route gaining require_workspace_admin flips to
            # two buckets above and fails exactly-one — same forcing function)

    assert not failures, (
        "authZ boundary sweep failures:\n  " + "\n  ".join(failures)
    )


def test_classification_sets_have_no_zombie_entries(app_records):
    """Every explicit classification entry must name a route the app actually
    serves — a deleted route must leave its set in the same PR."""
    app_mut = set(_app_mutating(app_records))
    for name, entries in {
        "PUBLIC_BY_DESIGN": PUBLIC_BY_DESIGN,
        "OWN_AUTH_ROUTES": OWN_AUTH_ROUTES,
        "ADMIN_GATED_IN_HANDLER": ADMIN_GATED_IN_HANDLER,
        "OWN_GATE_IN_HANDLER": OWN_GATE_IN_HANDLER,
        "FOSSIL_PENDING_DELETE": FOSSIL_PENDING_DELETE,
        **PENDING_BLOCKS,
    }.items():
        zombies = set(entries) - app_mut
        assert not zombies, f"{name} lists routes the app does not serve: {sorted(zombies)}"


def test_every_product_route_is_on_the_products_key_and_off_the_hybrid_lane(app_records):
    """PRD-274 §5.1: every route under /api/products/ is classified (own-auth when it changes something,
    PRODUCT_KEY_READ_ROUTES when it only reads), is served by api/products.py, and never rides the shared
    hybrid dependency."""
    served = {(r["method"], r["path"]): r for r in app_records if r["path"].startswith(PRODUCT_ROUTES_PREFIX)}
    assert PRODUCT_KEY_READ_ROUTES <= set(served), sorted(PRODUCT_KEY_READ_ROUTES - set(served))
    unclassified = sorted(set(served) - OWN_AUTH_ROUTES - PRODUCT_KEY_READ_ROUTES)
    assert not unclassified, f"product routes in no classification: {unclassified}"
    wrong = sorted(key for key, rec in served.items()
                   if rec["hybrid"] or rec["module"] != PRODUCT_ROUTES_MODULE)
    assert not wrong, f"product routes off the product's key: {wrong}"


def test_obs_tier_mutating_routes_stay_super_admin_locked(app_records):
    """PRD-143 lock honoured: every mutating route on an obs-tier module keeps
    require_super_admin — classified, never relaxed, never re-gated."""
    checked = 0
    for rec in app_records:
        if rec["method"] not in MUTATING_METHODS:
            continue
        if rec["module"] in SU_LOCKED_ENDPOINT_MODULES:
            checked += 1
            assert rec["su"], (
                f"{rec['method']} {rec['path']} on {rec['module']} lost its "
                "require_super_admin lock"
            )
    # 8 mutating routes across the five modules (2026-09-16: analytics_api 3,
    # analytics_charts 1, llm_analytics 1, memory_stats 2, reports 1) — below
    # that the sweep is not looking.
    assert checked >= 8, f"su sweep went vacuous (checked={checked})"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
