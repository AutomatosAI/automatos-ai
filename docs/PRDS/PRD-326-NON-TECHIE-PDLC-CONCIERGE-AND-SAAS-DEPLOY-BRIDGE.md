# PRD-326: Non-Techie PDLC Concierge, Cross-Island Automation Blueprint & SaaS Private-Cluster Deploy Bridge

**Status:** Approved (Wave 1–3 architecture grounded in the live 2026-12-30 Non-Techie Persona PDLC Walkthrough; §9 sign-off decisions D1–D4 locked 30 Dec 2026). Serves `IDEA-077` and `IDEA-076`.
**Owner:** Dave (daarthur) · **Reviewer:** Gerard Kavanagh
**Type:** Core PDLC UX & Control-Plane extension (`PRD-306` + `PRD-320` + `PRD-321` + `PRD-323` + `PRD-324` + `PRD-325` integration) + Hybrid SaaS-to-Private-Cluster Deploy Bridge.
**Repo:** `AutomatosAI/automatos-ai` (codebase audited at `fix/pdlc-composio-e2e-bugs @ f9908fdd4`, building on `origin/main @ 0783e9ee3`)
**Builds on:** PRD-181 (`ApprovalGrant`), PRD-273 (Workspace move/export), PRD-277 (Edition capabilities & safe HTTP methods), PRD-286 (Inline `connect_app@1` cards), PRD-296 (Git proxy & coding sandbox), PRD-299 (Route/action/CLI parity), PRD-306 (`grill_me_card@1` structured chat interviews), PRD-313 (Signed audit trail), PRD-316 (Signed change proposals), PRD-320 (Workflow Engine & Standing Rules), PRD-321 (PDLC: From Ticket to Release), PRD-322 (Zero-to-Site onboarding & `setup_connection@1`), PRD-323 (Sovereign PR/MR Review Bot), PRD-324 (SaaS webhook profiles, deterministic `composio.<app>.<action>`, PII `redact_fields`), PRD-325 (Living Specs, Progressive Context Packets, Verification Scorecards & Governed Compound Learning)

---

## 1. The problem & capability audit (`fix/pdlc-composio-e2e-bugs @ f9908fdd4`)

Automatos's underlying delivery and automation engines already work end-to-end: a live 2026-12-30 walkthrough proved that `PRD-325` Living Specs, `PRD-323` Sovereign PR Review Bot (catching 5 real defects for `\$0.006`), `PRD-324` deterministic webhook workflows (`\$0.00` LLM runtime cost with HMAC auth + PII redaction), segregated Kubernetes namespaces (`dev` / `stg` / `prod`), and `PRD-325` Compound Learnings all succeed together in production. Furthermore, pre-PRD bug-fix branch `fix/pdlc-composio-e2e-bugs` (`f9908fdd4`) already landed four foundational fixes: `POST /api/composio/connections/sync` + case-insensitive status lookups (`BUG-20261230-01`), PR Review Bot per-file diff bounding (`BUG-20261230-02`), Compound Stage B2 NLI `LLMManager.generate_response(messages=...)` signature (`BUG-20261230-03`), and external-repo `AGENTS.md`/`CLAUDE.md` fallback in Context Packets (`BUG-20261230-04`).

However, a genuinely non-technical Operations Lead or founder ("Alex") **still cannot complete an idea-to-production feature self-service**, and **cloud-hosted Automatos SaaS cannot deploy to a private Kubernetes/k3s cluster**, due to four verified structural gaps:

| Capability | Current state at `f9908fdd4` | Concrete gap proven by 2026-12-30 walkthrough |
| --- | --- | --- |
| **Auto PDLC Concierge & Connections UX (`GAP-NT-01..03`, `GAP-NT-05..07`, `IDEA-076`)** | `orchestrator/modules/tools/discovery/actions_pdlc_specs.py` exposes only 3 read-only PRD-325 tools (`platform_get_living_spec`, `platform_preview_context_packet`, `platform_get_verification_scorecard`). `actions_zero_to_site.py:platform_check_site_setup` (`services/onboarding/goal_prerequisites.py`) hardcodes `goal: publish_site`. `POST /api/composio/connections/sync` exists as an admin REST route (`api/composio.py`) but Auto has no tool to invoke it, Tools & Integrations has no "Sync from Composio" button, and Shopify OAuth gives no Protected Customer Data (PCD) guidance. | When Alex asks Auto in `/api/chat` to add a shipment-to-email feature, Auto cannot list registered PDLC apps, inspect baselines, compile specs, or start a change; `platform_check_site_setup` refuses non-site goals; Auto replies with prose instead of opening a clickable `grill_me_card@1` → `living_spec@1`; stale `composio_connections` rows mislead Auto into reporting *"No email app connected"*; `verify-releasable` surfaces opaque jargon (`missing release_executor_name, release_digest_field`); and progress is scattered across 5 separate screens with no unified Change Timeline. |
| **Cross-Island Feature ↔ Companion Workflow ↔ Secret Wiring (`GAP-NT-04`)** | App code changes live in `PRD-321`/`PRD-325` (`services/pdlc/take-ticket-to-merge.yaml`), business automations live in `PRD-324` (`services/workflow_engine/calls_in.py`, `webhook_profiles.py`), and environment secrets live outside Automatos. | Fulfilling *"when the factory receives a shipment, email ops"* requires coordinating three separate islands: (1) app webhook emitter + SSRF/idempotency/mode guardrails, (2) a deterministic `PRD-324` webhook workflow (`shopify_hmac` / `ddef_hmac` + `composio.<app>.<action>` + PII `redact_fields`), and (3) distinct per-environment HMAC secrets injected into `dev`/`stg`/`prod` without touching Git. Non-techies cannot wire YAML, `turn-on` secrets, write-tier OAuth elevation, and `kubectl create secret` manually. |
| **Multi-Environment Promotion & Hardened k3s/K8s Preset (`GAP-LOC-01`, `GAP-LOC-02`, `GAP-LOC-04`)** | `core/models/pdlc_apps.py` (`PdlcApp`) stores a single flat `release_executor_name` / `release_template_name` / `release_digest_field` / `release_resource`. `services/pdlc/release_state.py:verify_releasable_readiness` and `release_build.py` have no built-in Kubernetes/k3s deploy preset, no ordered `dev → stg → prod` promotion chain, and no multi-replica shared-state warning. | Every new PDLC app stalls at `level: checkable` until an engineer manually configures generic executor fields and authors isolated namespaces, `NetworkPolicy`, `ResourceQuota`, non-root `SecurityContext`, and `EMAIL_MODE=sandbox\|allowlist\|live` manifests by hand. Multi-replica `prod` pods silently diverge on in-memory dedup/metrics unless warned or backed by shared state. |
| **SaaS Private-Cluster Deploy Bridge (`SAAS-BLK-01..05`)** | Cloud-hosted Automatos SaaS cannot reach NAT-protected private k3s/VPC clusters (`kubectl apply`) or local registries (`localhost:5000`), cannot inject Kubernetes Secrets across the network boundary, and fails closed on SaaS coding sandboxes without an isolated sandbox runner (`SANDBOX_RUNNER_URL`). | A SaaS customer running an on-prem k3s or private VPC EKS/GKE cluster has zero sanctioned path to deploy attested container images or rotate per-env webhook secrets without opening dangerous inbound firewall holes. |

---

## 2. What people get

Non-technical ops leads, founders, and small builder squads gain a complete, zero-CLI, enterprise-governed **Idea → Interview → Spec → PR & Review → Companion Automation → `dev` → `stg` → Unified Approval → `prod` → Compound Learnings** journey across Local, Enterprise, and Cloud SaaS:

1. **Full Auto PDLC Concierge (`D4` + `IDEA-076`):** Auto gains native PDLC Studio & Connections tools (registered under canonical `platform_pdlc_*` action names: `platform_pdlc_list_apps`, `platform_pdlc_get_app`, `platform_pdlc_compile_spec`, `platform_pdlc_start_change`, `platform_pdlc_list_changes`, plus `platform_sync_composio_connections`), generalizes setup readiness across `publish_site`, `add_feature`, `connect_automation`, and `deploy_service`, automatically opens clickable `grill_me_card@1` interviews that compile straight into L2 `living_spec@1` deliverables, guides Shopify merchants through PCD-safe connection options, and renders one unified live **Change Timeline** card (`change_timeline@1`) in both chat and PDLC Studio.
2. **Built-In 3-Stage Environment Promotion & Hardened Kubernetes/k3s Preset (`D3`):** Every newly registered PDLC app ships with an enabled-by-default (workspace-overridable) 3-stage preset — **`dev` (sandbox, auto-deploy)** → **`stg` (allowlist + `[STG]` prefix, smoke-verified)** → **`prod` (live + explicit human approval)** — backed by opinionated namespace segregation, `NetworkPolicy`, `ResourceQuota`, and non-root `SecurityContext` templates, plus plain-English readiness guidance replacing opaque executor field errors.
3. **Cross-Island Auto-Composed Automation Blueprint (`D2`):** When a feature spans app code and a business automation (e.g. shipment event → email notification), Automatos composes a single **`automation_blueprint@1`** artifact bundling the L2 code spec, the companion `PRD-324` webhook workflow (`shopify_hmac` / `ddef_hmac` + deterministic `composio.<app>.<action>` at **\$0.00 LLM runtime cost** + automatic PII `redact_fields`), guided `write_approved` OAuth authorization when only a `read_only` Composio connection exists, and isolated per-environment HMAC secret minting — all gated behind **one unified human approval card before production** (`blueprint_approval@1`).
4. **Hybrid SaaS Private-Cluster Deploy Bridge (`D1`):** Cloud SaaS customers deploy safely to private k3s/EKS/GKE clusters with **zero inbound firewall holes**:
   - **Wave 1 — GitOps PR Release:** GitHub Actions builds and signs images into GHCR (`provenance_mode: github_attestations`), and Automatos opens a signed GitOps manifest bump PR (with External Secrets Operator / Sealed Secrets references — zero plaintext secrets in Git) watched by ArgoCD or Flux inside the private cluster.
   - **Wave 2B — Outbound-Pulling Automatos Cluster Agent:** A single `helm install automatos-agent` connects **outbound** over mTLS/HTTPS with Ed25519 Proof-of-Possession signing to Automatos SaaS, polls signed deploy and secret-sync jobs scoped strictly to declared namespaces and `automatos-managed` secrets (never cluster-admin), verifies image provenance digests, streams live rollout health back to `change_timeline@1`, and rolls back automatically on unhealthy pods.

---

## 3. Evidence from live 2026-12-30 walkthrough & pre-PRD fixes

All four architectural pillars are grounded directly in empirical live execution against a segregated k3s cluster (`dev` / `stg` / `prod`) and live Composio Gmail (`2026-12-30-non-techie-persona-pdlc-walkthrough.md`):

- **Zero-LLM-Cost Deterministic Production Runtime Verified:** Companion `PRD-324` webhook workflows (`shopify_hmac` + `transform` + `composio.gmail.gmail_send_email` + `redact_fields: [recipient_email]`) delivered live production notifications with **0 LLM tokens** and replay deduplication across 2 HA replicas (`X-Shopify-Webhook-Id`).
- **3-Tier Environment Guardrails Verified:** `dev` suppressed outbound mail in app code and via DNS-only `NetworkPolicy` (`suppressed_sandbox`); `dev` secrets returned `401` on `prod`; `stg` blocked non-allowlisted recipients (`blocked_allowlist`) and delivered allowlisted `[STG]` audit mail; `prod` failed closed without distinct HMAC signing secrets.
- **Pre-PRD Engine Bug Fixes Already Landed (`fix/pdlc-composio-e2e-bugs @ f9908fdd4`):**
  1. `BUG-20261230-01`: Case-insensitive `composio_connections.status` lookups + idempotent insert-only `POST /api/composio/connections/sync` (`api/composio_connection_state.py`, `api/composio.py`).
  2. `BUG-20261230-02`: Per-file diff bounding in `services/workflow_engine/checks/github_pr.py` and UTF-8 line-boundary truncation in `services/pdlc/pr_diff_mapper.py`.
  3. `BUG-20261230-03`: `services/pdlc/compound_nli.py` `LLMManager.generate_response(messages=...)` signature + `asyncio.to_thread` offload in `api/pdlc_compound.py`.
  4. `BUG-20261230-04`: External-repo `AGENTS.md`/`CLAUDE.md` fallback in `services/pdlc/context_graph.py`.

---

## 4. Concrete Schemas, API & Data Contracts

All YAML configs use the strict YAML 1.2 Core Schema loader (`orchestrator/services/pdlc/yaml12.py`). All new `GET` routes are strictly read-only (`PRD-277`, zero `db.commit()`/`db.flush()`).

### 4.1 Full Auto PDLC Concierge Tools & Generalized Readiness (`D4` + `IDEA-076`)

#### Native Auto Tool Surface (`platform_pdlc_*` Convention & Security Classification)
Registered via the standard discovery pattern (`orchestrator/modules/tools/discovery/actions_pdlc_concierge.py`, `handlers_pdlc_concierge.py`, `platform_executor.py`, `room_reads.py`, `driver_aware_actions.py`, `core/security/server_key_excluded.py`, `core/seeds/utterances/pdlc.yaml`, `consumers/chatbot/intent_classifier.py`). Every Auto action follows the repository's `platform_*` namespace (`platform_pdlc_*` mapping directly to Decision D4's conceptual PDLC concierge capabilities):

| Canonical Auto Tool Name | `server_key_excluded.py` Class | Permission & Gate | Purpose & Safety Invariant |
| --- | --- | --- | --- |
| `platform_pdlc_list_apps` *(D4: `pdlc_list_apps`)* | `A_PERSON_ONLY` | `read` (`playbooks:read`), read-only | Lists workspace `PdlcApp` rows with plain-English readiness status, linked repo/branch, environment preset summary (`dev`/`stg`/`prod`), and active deploy bridge mode (`gitops_pr` \| `cluster_agent` \| `custom_executor`). |
| `platform_pdlc_get_app` *(D4: `pdlc_get_app`)* | `A_PERSON_ONLY` | `read` (`playbooks:read`), read-only | Returns full app configuration, environment promotion chain, baseline status, recent releases, and plain-English missing-setup checklist (translating internal fields like `release_executor_name` into actionable setup cards). |
| `platform_pdlc_compile_spec` *(D4: `pdlc_compile_spec`)* | `A_PERSON_ONLY` | `write` (`playbooks:create`), requires locked `grill_me_card@1` | Compiles a locked `PRD-306` interview into a `PRD-325` `living_spec@1` Deliverable (defaulting to `L2` for cross-island or production-impacting features), preserving the `PRD-306` GDPR `other_text` / `answered_by` erasure boundary. |
| `platform_pdlc_start_change` *(D4: `pdlc_start_change`)* | `A_PERSON_ONLY` | `write` (`playbooks:create`, `requires_confirmation=True`) | Starts a governed `take-ticket-to-merge` change run linked to a compiled `spec_deliverable_id` (and optional `blueprint_id`), emitting a live `change_timeline@1` part on Auto's reply via `consumers/chatbot/turn_parts.py`. Never bypasses human confirmation or approval policy. |
| `platform_pdlc_list_changes` *(D4: `pdlc_list_changes`)* | `A_PERSON_ONLY` | `read` (`playbooks:read`), read-only | Lists recent workspace PDLC change runs with unified timeline stage, PR number, scorecard status, environment promotion badges (`dev`/`stg`/`prod`), and `run_id`. |
| `platform_sync_composio_connections` | `PLATFORM_ADMIN` (`admin_only=True`) | `write` (`workspace:manage`), idempotent | Calls `sync_dashboard_connections` (`api/composio_connection_state.py`) to reconcile active Composio dashboard accounts into `composio_connections` with conservative `scope_tier='read_only'` (never silently granting `'write_approved'` or `'full_write'`). |
| `platform_pdlc_compose_blueprint` *(Wave 2A)* | `A_PERSON_ONLY` | `write` (`playbooks:create`, `requires_confirmation=True`) | Composes an `automation_blueprint@1` draft strictly from a locked `grill_me_card@1` / `living_spec@1` (never from untrusted PR/ticket prose), surfacing a `connect_app@1` (`scope_tier="write_approved"`) card if a required write connector is currently `read_only`. |
| `platform_pdlc_get_blueprint` *(Wave 2A)* | `A_PERSON_ONLY` | `read` (`playbooks:read`), read-only | Fetches sanitized blueprint status, companion workflow metadata, PII `redact_fields`, and pending approval grant state (zero secrets). |
| `platform_pdlc_list_clusters` *(Wave 2B)* | `A_PERSON_ONLY` | `read` (`playbooks:read`), read-only | Lists registered outbound Cluster Agents, online/degraded heartbeat status, and allowed namespaces. |

#### Generalized Goal Readiness (`platform_check_site_setup` → Multi-Goal Evaluator)
Extend `orchestrator/services/onboarding/goal_prerequisites.py` and `actions_zero_to_site.py` (preserving backward compatibility for `goal="publish_site"`) to support four canonical goals:

| Goal Code | Prerequisites Evaluated (Read-Only, Reload-Idempotent) | Next Inline A2UI Card Emitted When Missing |
| --- | --- | --- |
| `publish_site` *(existing)* | LLM key → GitHub → Firebase Hosting → Site PDLC app → `draft-site-to-deploy` | `model_key@1` → `connect_app@1` → `setup_connection@1` |
| `add_feature` *(new)* | LLM key → GitHub → Target PDLC app registered (`pdlc_apps`) → Locked `living_spec@1` | `model_key@1` → `connect_app@1` → `setup_connection@1` → `grill_me_card@1` |
| `connect_automation` *(new)* | LLM key → Composio connection check (including `scope_tier` sufficiency for write actions vs `read_only`) → Target connector (Gmail/Slack/Shopify with PCD-safe path picker) → Companion workflow readiness | `model_key@1` → `connect_app@1` (`scope_tier="write_approved"` + `forceReauth=true` when upgrading from `read_only`, or Shopify PCD badge) → `setup_connection@1` |
| `deploy_service` *(new)* | GitHub App/Actions → Container registry (`ghcr.io` + `github_attestations`) → Environment preset (`dev`/`stg`/`prod`) → Deploy Bridge (`gitops_pr` repo OR online `cluster_agent`) | `connect_app@1` → `setup_connection@1` (`gitops_pr` or `cluster_agent` Helm install snippet) |

#### Resolving the Composio `read_only` Sync → Write Action Path (`IDEA-076` + `D2`)
`platform_sync_composio_connections` is strictly conservative and insert-only (`scope_tier='read_only'`) so syncing dashboard accounts never silently escalates privileges. To make write-capable automations (e.g. `composio.gmail.gmail_send_email`) seamless and safe for non-techies:
1. **Detection & Guided Write-Tier Authorization:** During `connect_automation` readiness evaluation or `platform_pdlc_compose_blueprint`, Automatos inspects the target `composio.<app>.<action>` tier. If the workspace only has a `read_only` connection for `<app>`, Automatos NEVER auto-elevates the row in place; instead, Auto emits an inline `connect_app@1` card requesting human OAuth authorization at `scope_tier="write_approved"` (`forceReauth=true`) explaining exactly which write action (e.g., *"Send shipment notification emails via Gmail"*) requires write access.
2. **Blueprint Grant Execution Wiring:** Update `orchestrator/core/composio/scope_tiers.py:_has_verified_approval` and `orchestrator/services/workflow_engine/checks/composio_actions.py:_has_run_approval_grant` so that an active, unexpired `ApprovalGrant` of `SUBJECT_PDLC_BLUEPRINT` (or a linked `SUBJECT_WORKFLOW_STEP` grant issued atomically when the human approves `approve-prod` on `blueprint_approval@1`) authorizes deterministic companion workflow execution on `write_approved` accounts — without ever needing `full_write` or per-shipment human prompts.

#### Auto Concierge Behavioral Contract (Chat → Interview → L2 Spec → Timeline)
When a user describes a non-trivial app feature or cross-island automation in `/api/chat`, Auto MUST:
1. Call `platform_pdlc_list_apps` + `platform_check_site_setup(goal="add_feature" | "connect_automation")` (and `platform_sync_composio_connections` only if a requested integration appears unconnected and the caller is a workspace admin).
2. Emit any missing connector/setup A2UI card (`connect_app@1` — including `write_approved` upgrade when needed — `setup_connection@1`, or Shopify PCD-safe guided picker).
3. Automatically invoke `platform_ask_interview` (`grill_me_card@1`, 3–5 plain-English business/safety questions covering trigger, recipient/guardrail mode, allowlist recipients, failure/retry behavior, and target environments) instead of asking unstructured prose questions.
4. On card lock, compile an L2 `living_spec@1` via `platform_pdlc_compile_spec` (plus confirmed `platform_pdlc_compose_blueprint` when cross-island), confirm launch via `platform_pdlc_start_change`, and render a live **`change_timeline@1`** card in chat.

#### Shopify PCD-Safe Guided Connection Picker (`IDEA-076`)
Exposed in Tools & Integrations (`frontend/components/tools/shopify-pcd-picker.tsx`) and inline A2UI (`setup_connection@1` variant `shopify_pcd_guide`), paired with a **"Sync from Composio"** control in `frontend/components/tools/your-apps-section.tsx` / `frontend/components/tools/tools-header.tsx`:
1. **Order / Fulfilment Event Automation (Recommended default):** Auto-generates a `PRD-324` `profile: shopify_hmac` webhook workflow with mandatory GDPR `redact_fields: ["customer.email", "shipping_address", "billing_address", "phone"]` and displays the exact webhook URL + setup instructions for Shopify Admin → Notifications → Webhooks.
2. **Full Store Admin API (Orders + Customers + Products):** Guided 2-minute single-store Shopify Custom App Admin token flow connecting to existing `/api/shopify/connect` (single-store Custom Apps are exempt from Partner App PCD review).
3. **Catalog-Only / Quick OAuth (Composio):** Explicitly badged `"Products & Shop only — Orders require Webhooks or Custom App"` so merchants never hit silent `403` PCD failures.

---

### 4.2 Unified Live Change Timeline (`change_timeline@1`)

Exposed via read-only `GET /api/v1/pdlc/changes/{run_id}/timeline` (also emitted as a `change_timeline@1` message part via `orchestrator/consumers/chatbot/turn_parts.py` into `Message.parts` and live SSE updates):

```json
{
  "schema_version": "change_timeline@1",
  "run_id": "22222222-2222-2222-2222-222222222222",
  "app_id": "11111111-1111-1111-1111-111111111111",
  "app_name": "acme-factory-sim",
  "title": "Notify ops by email when factory receives a shipment",
  "overall_status": "awaiting_prod_approval",
  "plain_english_summary": "Tested in Dev (sandbox) and verified in Staging (allowlist). Ready for your one-click Production approval.",
  "stages": [
    {"key": "spec", "label": "Spec Locked (L2)", "status": "completed", "ref": "spec_t7_gm_a1b2c3d4", "href": "/pdlc/changes/22222222-...#spec"},
    {"key": "code_pr", "label": "Pull Request #7", "status": "completed", "ref": "PR #7 (CI green)", "href": "https://github.com/acme/factory-sim/pull/7"},
    {"key": "review", "label": "AI Security Review", "status": "completed", "ref": "Attested (5 fixes verified)", "href": "/pdlc/changes/22222222-...#scorecard"},
    {"key": "blueprint", "label": "Companion Email Workflow", "status": "completed", "ref": "0 LLM tokens · PII redacted", "href": "/workflows/..."},
    {"key": "dev", "label": "Dev (Sandbox)", "status": "completed", "ref": "1/1 ready · emails suppressed", "environment": "dev"},
    {"key": "stg", "label": "Staging (Allowlist)", "status": "completed", "ref": "1/1 ready · [STG] audit passed", "environment": "stg"},
    {"key": "prod_approval", "label": "Approve for Production", "status": "action_required", "approval_grant_id": 914, "blueprint_id": "33333333-..."},
    {"key": "prod", "label": "Production (Live)", "status": "pending", "environment": "prod"},
    {"key": "learnings", "label": "Compound Learnings", "status": "pending", "count": 0}
  ],
  "deploy_bridge": {"mode": "gitops_pr", "gitops_pr_url": "https://github.com/acme/gitops/pull/42", "cluster_agent_id": null},
  "updated_at": "2026-12-30T14:00:00+00:00"
}
```

---

### 4.3 Built-In 3-Stage Environment Promotion & Hardened Kubernetes/k3s Preset (`D3`)

#### Default Preset (Enabled on Every New PDLC App, Overridable per Workspace)
Workspace setting `workspace.settings.pdlc_default_env_preset` defaults to `"three_stage_k8s"` (overridable to `"single_stage"` or `"custom"` by workspace admins). Creating a new `PdlcApp` automatically seeds three ordered `pdlc_app_environments` rows unless overridden:

| Stage (`stage_order`) | `env_name` | Default Namespace Pattern | Outbound Guardrail (`guardrail_mode`) | Promotion Policy | Replicas & Security Baseline |
| :---: | --- | --- | --- | --- | --- |
| **1** | `dev` | `<app_slug>-dev` | `sandbox` (`EMAIL_MODE=sandbox`, outbound suppressed in app + DNS-only `NetworkPolicy`) | Auto-deploy on PR/merge | `replicas: 1`, `runAsNonRoot: true`, `readOnlyRootFilesystem: true`, `capabilities.drop: ["ALL"]`, `automountServiceAccountToken: false`, `ResourceQuota` |
| **2** | `stg` | `<app_slug>-stg` | `allowlist` (`EMAIL_MODE=allowlist`, `[STG]` subject prefix, allowlist injected strictly via Secret) | Auto-promote after green `dev` smoke check | `replicas: 1`, `NetworkPolicy` allowing HTTPS egress only to server-pinned Automatos webhook host + DNS, `ResourceQuota`, non-root `SecurityContext` |
| **3** | `prod` | `<app_slug>-prod` | `live` (`EMAIL_MODE=live`, fail-closed without HMAC signing secret) | **Explicit Human `ApprovalGrant`** (`SUBJECT_PDLC_PROMOTION` or unified `SUBJECT_PDLC_BLUEPRINT`) + green `VerificationScorecard` + verified image digest | `replicas: 2` (HA, triggers Wave 3 shared-state check), `NetworkPolicy` egress pinned strictly to Automatos webhook host + DNS, `ResourceQuota`, non-root `SecurityContext`, `PodDisruptionBudget` |

#### `verify_releasable_readiness` Bridge Support & Plain-English Diagnostics
Update `orchestrator/services/pdlc/release_state.py:verify_releasable_readiness` so an app reaches `level: releasable` under any of the three supported bridge modes — **`gitops_pr`** (GHCR `image_repository` + `provenance_mode: github_attestations` + configured GitOps repo/branch + ESO/SealedSecrets mode), **`cluster_agent`** (online `PdlcClusterAgent` with matching `allowed_namespaces` + attested image repository), OR legacy **`custom_executor`** (`release_executor_name` / `release_template_name` / `release_digest_field` / `release_resource`). Preserve machine-readable `missing[]` fields for backward compatibility while adding `human_checks: [{code, title, plain_english, action_kind, setup_card_hint}]` via `services/pdlc/readiness_translator.py` so non-technical users see actionable setup cards instead of opaque field names.

---

### 4.4 Cross-Island Automation Blueprint (`automation_blueprint@1`) & Unified Approval (`D2`)

#### New `ddef_hmac` Webhook Profile & Body-Hash Replay Guard (`services/workflow_engine/webhook_profiles.py`, `calls_in.py`, `webhook_deliveries.py`)
Alongside existing `shopify_hmac`, `github_hmac`, `stripe_v1`, `standard_webhooks`, and `bearer_secret`, Wave 2A registers `ddef_hmac` (`DDEF_HMAC = "ddef_hmac"`):
- **Mandatory Headers:**
  - `X-Ddef-Signature-256`: `sha256=<hex>` or base64 HMAC-SHA256 computed over `f"{timestamp}.{raw_body}"` (or canonical raw bytes bound with timestamp).
  - `X-Ddef-Timestamp`: **Mandatory** Unix epoch seconds (`±300 s` skew guard); missing, malformed, or out-of-window timestamps fail closed with `401`.
  - `X-Ddef-Delivery-Id`: **Mandatory** idempotency/dedup key (max 200 chars).
- **Body-Hash Mismatch Guard (`409 Conflict`):** Explicitly extend `orchestrator/services/workflow_engine/calls_in.py` and `orchestrator/services/workflow_engine/webhook_deliveries.py` to enforce a `(workspace_id, start_id, delivery_key)` body-hash comparison against persisted `payload_sha256`:
  - Same `delivery_key` + matching `payload_sha256` → idempotent `200 deduplicated` (no duplicate run).
  - Same `delivery_key` + **different** `payload_sha256` → fail closed with **`409 Conflict`** (preventing payload-substitution attacks under a reused delivery ID).
- **Auto Secret Generation:** Supports server-side 32-byte CSPRNG secret minting (`generate_secret("ddef_hmac")`) for Automatos-managed app-to-workflow links (never echoing plaintext secrets into chat transcripts, deliverables, or Git).

#### Prompt-Injection Defense & Stage Gate (`D2`)
- **Trusted-Input-Only Blueprint Binding:** `services/pdlc/blueprint_composer.py` strictly forbids deriving `connector_action`, `redact_fields`, `env_name`, or `allowlist` values from untrusted PR heads, issue descriptions, commit messages, or repository files. Every one of those fields MUST come exclusively from a locked `grill_me_card@1` / `living_spec@1` answer or explicit human confirmation on `blueprint_approval@1`.
- **Staging Activation Gate (`POST /api/v1/pdlc/blueprints/{id}/stage`):** Requires `require_a_person` + `workspace:manage` + explicit human confirmation payload displaying the rendered `stg` `allowlist` recipients, `connector_action`, `webhook_profile`, and `redact_fields` preview before activating the staging companion workflow (`let-run`).

#### Canonical `automation_blueprint@1` Contract
Stored as a workspace-scoped `pdlc_automation_blueprints` row linked to `app_id`, `spec_deliverable_id`, and `source_run_id`:

```yaml
schema_version: "automation_blueprint@1"
blueprint_id: "bp_a1b2c3d4"
app_id: "11111111-1111-1111-1111-111111111111"
spec_deliverable_id: "44444444-4444-4444-4444-444444444444"
trigger_event: "shipment.received"
webhook_profile: "ddef_hmac"              # ddef_hmac | shopify_hmac | standard_webhooks
companion_workflows:
  - env_name: "stg"
    workflow_slug: "acme-factory-shipment-stg-audit"
    connector_action: "composio.gmail.gmail_send_email"
    required_scope_tier: "write_approved" # never auto-elevated from read_only; requires OAuth + ApprovalGrant
    llm_tokens_at_runtime: 0              # strictly deterministic transform + composio check
    subject_prefix: "[STG] "
    redact_fields: ["recipient_email", "customer_email", "shipping_address"]
    secret_env_key: "NOTIFICATION_WEBHOOK_SECRET"
    url_env_key: "NOTIFICATION_WEBHOOK_URL"
    status: "active"
  - env_name: "prod"
    workflow_slug: "acme-factory-shipment-notifier"
    connector_action: "composio.gmail.gmail_send_email"
    required_scope_tier: "write_approved"
    llm_tokens_at_runtime: 0
    subject_prefix: ""
    redact_fields: ["recipient_email", "customer_email", "shipping_address"]
    secret_env_key: "NOTIFICATION_WEBHOOK_SECRET"
    url_env_key: "NOTIFICATION_WEBHOOK_URL"
    status: "staged_pending_approval"     # activated atomically on unified pre-prod ApprovalGrant
secret_delivery:
  mode: "external_secrets"                # external_secrets | sealed_secrets | cluster_agent
  per_env_isolated: true                  # distinct CSPRNG secret minted per environment
  plaintext_in_git: false                 # hard invariant: ALWAYS false
prod_approval_grant_id: 914
digest_sha256: "<64-hex>"
```

#### Unified Human Approval Card (`blueprint_approval@1`) Before Production
Instead of forcing a non-techie to approve (1) a PR merge, (2) a workflow `let-run` activation, (3) secret rotation, and (4) a Kubernetes prod rollout across 4 separate UIs, `blueprint_approval@1` bundles all four into **one atomic human decision card** (`ApprovalGrant(subject_type=SUBJECT_PDLC_BLUEPRINT)`), rendered inline in chat (`frontend/components/chatbot/blueprint-approval-card.tsx` via `turn_parts.py` → `turn-parts.ts` → `thread-cards.tsx`) and in PDLC Studio:
- Shows: verified PR + `VerificationScorecard` green badge + attested GHCR image digest (`sha256:...`), companion workflow summary (`ddef_hmac` / `shopify_hmac`, deterministic `composio.<app>.<action>`, `write_approved` connection badge, **\$0.00 LLM cost**, `redact_fields` list), Staging verification proof (`[STG]` test passed), and target `prod` namespace + replica count.
- **Separation of Duties (`independent_approval_lock` & `PdlcApprovalSetting`):** `POST /api/v1/pdlc/blueprints/{id}/approve-prod` (`require_a_person` + `workspace:manage`) evaluates BOTH `editions.current().independent_approval_lock != editions.LOCK_OFF` (`"off"` | `"production_and_sensitive"` | `"all"`) AND workspace `PdlcApprovalSetting` (`core/models/pdlc_approvals.py`). When independent approval applies (always true for `prod` under `"production_and_sensitive"` / `"all"` or workspace `separate` policy), **self-approval is strictly blocked** if the approving actor: (a) authored any commit on the PR, (b) composed the blueprint, OR (c) turned on / staged the companion workflow.
- **Atomic Execution on Approval:**
  1. Verifies `is_authorising(grant)`, `VerificationScorecard.is_verified_good == True`, and `write_approved` (or higher) Composio connection status.
  2. Mints/rotates an isolated `prod` HMAC signing secret (distinct from `dev` and `stg`) and dispatches it strictly via the configured secret bridge (ESO external secret store reference, SealedSecret public-key encryption, or Cluster Agent `X25519` sealed-box job — **zero plaintext in Git or logs**).
  3. Activates (`let-run`) the `prod` companion `PRD-324` workflow bound to the minted secret's SHA-256 digest and links the `SUBJECT_PDLC_BLUEPRINT` grant so `scope_tiers._has_verified_approval` / `composio_actions._has_run_approval_grant` authorizes deterministic `write_approved` execution.
  4. Triggers the `prod` promotion (`gitops_pr` bump PR or `cluster_agent` signed deploy job) and records signed `PRD-313` audit events (`pdlc.blueprint.prod_approved`, `pdlc.secret.minted`, `pdlc.promotion.started`).

---

### 4.5 Hybrid SaaS Private-Cluster Deploy Bridge (`D1`)

#### Mode A — Wave 1: GitOps PR Release (`deploy_bridge_mode = "gitops_pr"`)
Zero inbound network access to customer clusters; works immediately with ArgoCD or Flux on any private k3s/EKS/GKE cluster:
1. **Build & Attest (`SAAS-BLK-02`):** App repository builds container images via GitHub Actions → GHCR (`ghcr.io/<owner>/<repo>@sha256:...`) emitting Sigstore/GitHub Build Provenance Attestations (`provenance_mode: github_attestations`, verified by existing `services/pdlc/build_provenance.py`).
2. **Signed GitOps Manifest Bump PR (`SAAS-BLK-01`):** For each promotion (`dev`, `stg`, `prod`), `services/pdlc/gitops_bridge.py` renders deterministic Kustomize/Helm overlay files under `clusters/<cluster_slug>/<env_name>/<app_slug>/` (pinning the exact immutable `@sha256:...` digest, hardened `Deployment`, `NetworkPolicy`, `ResourceQuota`, `Service`, and `ConfigMap` with `EMAIL_MODE`), commits via Automatos's GitHub App/proxy with DCO `Signed-off-by` + attestation metadata trailer, and opens a GitOps PR (`chore(deploy): promote <app> to <env> @ <short_digest>`).
3. **Zero-Plaintext Secret Bridge (`SAAS-BLK-05`):** Never commits Kubernetes `Secret` `stringData`/`data` in plaintext. Renders either:
   - **`ExternalSecret` (`external-secrets.io/v1beta1`)** referencing a configured `SecretStore`/`ClusterSecretStore` key path (`automatos/<workspace_slug>/<app_slug>/<env_name>/webhook`), OR
   - **`SealedSecret` (`bitnami.com/v1alpha1`)** encrypted client-side using the workspace's registered Bitnami Sealed Secrets public certificate (PEM stored non-secret on the bridge config; private key never leaves the customer cluster).
4. **Reconciliation Tracking:** Tracks GitOps PR merge status + optional ArgoCD/Flux webhook callback (HMAC-signed) to advance `change_timeline@1` to `Live`.

#### Mode B — Wave 2B: Outbound-Pulling Automatos Cluster Agent (`deploy_bridge_mode = "cluster_agent"`)
Best non-techie UX with **zero inbound firewall holes** and defense-in-depth cryptographic isolation:
1. **One-Command Bootstrap (Single-Use Token):** Workspace admin generates a short-lived (`15 min`), single-use bootstrap token (`bootstrap_token_hash` stored on `pdlc_cluster_agents`; marked `bootstrap_token_consumed_at` on first exchange and rejected thereafter) and runs one `helm install automatos-agent oci://ghcr.io/automatosai/charts/automatos-cluster-agent ...` command inside their private k3s/K8s cluster.
2. **Outbound-Only Mutual Auth + Ed25519 PoP Request Signing:** The agent generates an Ed25519 signing keypair and an `X25519` secret-encryption keypair in-cluster (stored in its own dedicated identity Secret `automatos-agent-identity`), exchanges the single-use bootstrap token over TLS 1.3 (`POST /api/v1/pdlc/clusters/register`), and receives a scoped cluster identity + short-lived **rotating poll credential** (`poll_credential_hash`, rotated automatically before expiry). Every subsequent `POST /api/v1/pdlc/clusters/{id}/poll` and `POST /api/v1/pdlc/clusters/{id}/jobs/{job_id}/report` request MUST carry BOTH the rotating poll credential AND an **Ed25519 Proof-of-Possession (PoP) signature** over `(HTTP_METHOD, request_path, X-Automatos-Timestamp ±60s, SHA-256(body))`. **Zero inbound ports or Ingress required.**
3. **Key Rotation (`POST /api/v1/pdlc/clusters/{id}/rotate-keys`) & `kid`:** Agents and workspace admins can rotate Ed25519/`X25519` keypairs zero-downtime via `POST /api/v1/pdlc/clusters/{id}/rotate-keys` (PoP-signed by the active key or admin-triggered). Every `signed_envelope` carries an explicit **`kid`** (Key ID) selecting the verification and decryption key.
4. **Namespace- & Secret-Scoped Least Privilege:** Helm chart creates `Role` + `RoleBinding` strictly for explicitly declared target namespaces (e.g. `acme-dev`, `acme-stg`, `acme-prod`) — **never `ClusterRole/cluster-admin`**. Secret write permissions (`update`/`patch`/`get`) are strictly constrained to **`automatos-managed` secrets** (explicitly named app secrets like `<app_slug>-webhook-secret` / `<app_slug>-env-config` via `resourceNames` or dedicated managed-secret naming policy — NEVER wildcard `*` `secrets` write that could touch `automatos-agent-identity` or Helm release secrets `sh.helm.release.v1.*`).
5. **Signed Job Polling, Seen-Nonce Replay Cache & Digest Verification:** Every `deploy`, `sync_secret`, `rollback`, or `ephemeral_sandbox_check` job envelope is signed by the SaaS control plane (`kid`, `nonce`, `expires_at <= 5 min`). Before applying any job, the agent:
   - Verifies envelope signature, `kid`, expiry, and checks an in-agent **seen-nonce replay cache** covering at least the full job TTL (`>= 5 min`) so crashed/retried `sync_secret` or `rollback` envelopes can NEVER replay;
   - Verifies `target_namespace in allowed_namespaces`, immutable `@sha256:` image digest matches the attested digest, and pod `SecurityContext` baseline (`runAsNonRoot: true`, `allowPrivilegeEscalation: false`) is intact.
6. **In-Cluster Secret Sync, Memory Zeroing & Ciphertext Purge:** For `sync_secret` jobs, the SaaS control plane encrypts the minted per-env HMAC secret directly to the agent's active `X25519` public key (`kid` tagged). The agent decrypts in memory, upserts the target `automatos-managed` K8s `Secret`, and **immediately zeros the decrypted byte buffers in memory**. Immediately upon `completed_at` or `expired`, the SaaS control plane **purges `pdlc_cluster_jobs.signed_envelope` ciphertext** from PostgreSQL, replacing it with a non-sensitive audit stub (`{purged: true, job_type, kid, digest}`).
7. **Isolated Ephemeral Sandbox Namespace (`US-302`):** When opt-in `ephemeral_sandbox_check` jobs are enabled, they execute strictly inside a **dedicated isolated namespace** (e.g. `automatos-sandbox`) with a default-deny egress `NetworkPolicy` and **ZERO RBAC or volume access to `dev`/`stg`/`prod` Secrets**.
8. **Live Rollout Streaming & Auto-Rollback:** Agent watches Deployment rollout progress, streams condition events over PoP-signed `/report`, updates `change_timeline@1` in real time, and executes automatic rollback to the previous healthy ReplicaSet if readiness probes fail within `rollout_timeout_seconds` (default `180s`).

---

### 4.6 Persistence Schema & Single-Head Alembic Migrations

Chaining cleanly onto the current Alembic head (`prd325_w3_compound_learnings_20261229`, verified across `29` `EXPECTED_HEAD =` files + `4` string-match tests + `test_prd325_w3_compound_learning.py` in `orchestrator/tests/` at `f9908fdd4`), with every new ORM model imported in `orchestrator/core/models/__init__.py` (so `init_test_db.py` and Alembic autogenerate discover all tables):

1. **Wave 1 Migration (`prd326_w1_pdlc_envs_and_gitops_20261230.py`):**
   - `pdlc_app_environments`: `id (UUID PK)`, `workspace_id (UUID FK workspaces.id ON DELETE CASCADE, indexed)`, `app_id (UUID FK pdlc_apps.id ON DELETE CASCADE, indexed)`, `env_name (String(32): dev | stg | prod | custom)`, `stage_order (Integer)`, `namespace (String(120))`, `guardrail_mode (String(32): sandbox | allowlist | live)`, `require_human_approval (Boolean)`, `replicas (Integer, default 1)`, `deploy_bridge_mode (String(32): gitops_pr | cluster_agent | custom_executor)`, `bridge_config (JSONB — non-secret GitOps repo/branch/path, ESO StoreRef, or SealedSecret public cert PEM; NEVER plaintext secrets)`, `network_policy_egress_hosts (JSONB — server-derived only)`, `resource_quota (JSONB)`, `last_deployed_digest (String(128), nullable)`, `last_release_id (UUID FK pdlc_releases.id ON DELETE SET NULL, nullable)`, `status (String(32))`, `created_at`, `updated_at`. Unique `(workspace_id, app_id, env_name)`.
   - `pdlc_environment_promotions`: `id (UUID PK)`, `workspace_id (UUID FK workspaces.id ON DELETE CASCADE, indexed)`, `app_id (UUID FK pdlc_apps.id ON DELETE CASCADE)`, `environment_id (UUID FK pdlc_app_environments.id ON DELETE CASCADE)`, `source_run_id (UUID FK workflow_runs.id ON DELETE SET NULL, nullable)`, `release_id (UUID FK pdlc_releases.id ON DELETE SET NULL, nullable)`, `blueprint_id (UUID nullable)`, `image_digest (String(128))`, `commit_sha (String(64))`, `approval_grant_id (Integer FK approval_grants.id ON DELETE SET NULL, nullable)`, `gitops_pr_url (String(512), nullable)`, `gitops_pr_number (Integer, nullable)`, `cluster_job_id (UUID nullable)`, `status (String(32): pending | awaiting_approval | pr_opened | deploying | verifying | live | failed | rolled_back)`, `health_summary (JSONB)`, `promoted_by (Integer FK users.id ON DELETE SET NULL, nullable)`, `created_at`, `updated_at`.
   - Extend `pdlc_apps` with nullable additive columns (`env_preset (String(32), default 'three_stage_k8s')`, `deploy_bridge_mode (String(32), default 'gitops_pr')`).
2. **Wave 2A Migration (`prd326_w2a_automation_blueprints_20261230.py`):**
   - `pdlc_automation_blueprints`: `id (UUID PK)`, `workspace_id (UUID FK workspaces.id ON DELETE CASCADE, indexed)`, `app_id (UUID FK pdlc_apps.id ON DELETE CASCADE)`, `spec_deliverable_id (UUID nullable)`, `source_run_id (UUID FK workflow_runs.id ON DELETE SET NULL, nullable)`, `trigger_event (String(120))`, `webhook_profile (String(32))`, `blueprint_yaml (Text — sanitized, zero secrets)`, `companion_workflow_ids (JSONB — map of env_name -> workflow_definition_id)`, `secret_metadata (JSONB — secret key names, SHA-256 fingerprints & rotation timestamps ONLY; NEVER secret values)`, `prod_approval_grant_id (Integer FK approval_grants.id ON DELETE SET NULL, nullable)`, `digest_sha256 (String(64))`, `status (String(32): draft | staged | awaiting_prod_approval | active | superseded | failed)`, `created_by (Integer nullable)`, `created_at`, `updated_at`.
3. **Wave 2B Migration (`prd326_w2b_cluster_agents_20261230.py`):**
   - `pdlc_cluster_agents`: `id (UUID PK)`, `workspace_id (UUID FK workspaces.id ON DELETE CASCADE, indexed)`, `name (String(120))`, `cluster_slug (String(120))`, `allowed_namespaces (JSONB — explicit app namespaces)`, `sandbox_namespace (String(120), nullable — dedicated isolated namespace e.g. 'automatos-sandbox')`, `managed_secret_names (JSONB — explicit allowlist of automatos-managed secret names)`, `key_id (String(64))`, `agent_public_key_ed25519 (Text)`, `secret_encryption_public_key_x25519 (Text)`, `bootstrap_token_hash (String(64), unique, nullable)`, `bootstrap_token_expires_at (DateTime, nullable)`, `bootstrap_token_consumed_at (DateTime, nullable)`, `poll_credential_hash (String(64), unique, nullable)`, `poll_credential_expires_at (DateTime, nullable)`, `status (String(32): pending_registration | online | degraded | offline | revoked)`, `agent_version (String(32), nullable)`, `last_heartbeat_at (DateTime, nullable)`, `capabilities (JSONB — deploy, sync_secret, ephemeral_sandbox)`, `created_by (Integer nullable)`, `revoked_at (DateTime, nullable)`, `created_at`, `updated_at`. Unique `(workspace_id, cluster_slug)`.
   - `pdlc_cluster_jobs`: `id (UUID PK)`, `workspace_id (UUID FK workspaces.id ON DELETE CASCADE, indexed)`, `cluster_agent_id (UUID FK pdlc_cluster_agents.id ON DELETE CASCADE, indexed)`, `promotion_id (UUID FK pdlc_environment_promotions.id ON DELETE SET NULL, nullable)`, `job_type (String(32): deploy | sync_secret | rollback | ephemeral_sandbox_check)`, `target_namespace (String(120))`, `key_id (String(64))`, `nonce (String(64), unique)`, `signed_envelope (JSONB — manifest/sealed-secret ciphertext + signature + kid + nonce + expires_at; ciphertext PURGED on completed_at/expired)`, `status (String(32): queued | leased | running | succeeded | failed | rolled_back | expired)`, `leased_at (DateTime, nullable)`, `completed_at (DateTime, nullable)`, `result_summary (JSONB)`, `created_at`, `updated_at`.
4. **Wave 3:** Zero Alembic migrations (webhook parity, sandbox config, and multi-replica templates reuse Wave 1–2 tables and `config.py`).
5. **`workspace_move/table_map.py`:** Classify all 5 new tables as `not_moved` (tied to install-local cluster credentials, `ApprovalGrant` rows, workflow runs, and GitOps PRs; zero raw secret columns).

---

### 4.7 `.automatos/app.yaml` Extensions (Protected Branch Only)

Update `orchestrator/services/pdlc/app_yaml.py` by adding `"environments"` and `"deploy_bridge"` to `ALLOWED_KEYS` (always loaded strictly via `BaseRefFileProvider` from the protected base branch). Validation MUST strictly **reject any secret values/tokens and any arbitrary egress hosts** inside `.automatos/app.yaml` (egress hosts are always server-derived from `config.py`):

```yaml
version: 1
check: "pytest -q"

environments:
  preset: "three_stage_k8s"      # three_stage_k8s (default) | single_stage | custom
  stages:
    - name: "dev"
      namespace: "acme-dev"
      guardrail_mode: "sandbox"
      replicas: 1
      auto_promote: true
    - name: "stg"
      namespace: "acme-stg"
      guardrail_mode: "allowlist"
      replicas: 1
      auto_promote: true
    - name: "prod"
      namespace: "acme-prod"
      guardrail_mode: "live"
      replicas: 2
      require_human_approval: true

deploy_bridge:
  mode: "gitops_pr"              # gitops_pr | cluster_agent
  gitops_repository: "acme/infra-gitops"
  gitops_branch: "main"
  secret_sync: "external_secrets" # external_secrets | sealed_secrets | cluster_agent
  cluster_slug: null             # required when mode == "cluster_agent"
```

---

## 5. Security, Privacy & Governance Invariants

1. **Zero plaintext secrets in Git, chat, deliverables, or DB job queues:** Per-environment HMAC secrets and email allowlists are NEVER written into GitOps PRs, `.automatos/app.yaml`, `living_spec@1`, `automation_blueprint@1`, `Message.parts`, or unencrypted `pdlc_cluster_jobs`. GitOps mode uses `ExternalSecret` or client-side public-key `SealedSecret`; Cluster Agent mode encrypts secrets to the agent's active `X25519` public key (`kid`), zeros decrypted buffers in agent memory immediately after apply, and purges `pdlc_cluster_jobs.signed_envelope` ciphertext upon `completed_at`/`expired`.
2. **Per-environment secret & blast-radius isolation:** `dev`, `stg`, and `prod` MUST receive distinct CSPRNG HMAC signing secrets and isolated Kubernetes namespaces (`NetworkPolicy` + `ResourceQuota`). A `dev` webhook secret MUST fail authentication (`401`) against `stg` and `prod` triggers; `dev` pods cannot reach external email/SaaS APIs (`EMAIL_MODE=sandbox` + DNS-only `NetworkPolicy`).
3. **Zero inbound firewall holes & hardened Cluster Agent (`D1`):** Neither Wave 1 (`gitops_pr`) nor Wave 2B (`cluster_agent`) ever exposes `kube-apiserver` or NodePorts. Cluster Agents separate single-use `bootstrap_token_hash` from rotating poll credentials + Ed25519 PoP request signing, support `/rotate-keys` + `kid`, maintain a seen-nonce replay cache covering the full job TTL (`<= 5 min`), restrict RBAC to namespace-scoped `Role`/`RoleBinding` on `automatos-managed` secrets only (never `cluster-admin` or agent identity/Helm secrets), and isolate `ephemeral_sandbox_check` jobs in a dedicated default-deny egress namespace (`automatos-sandbox`) with zero access to `dev`/`stg`/`prod` Secrets.
4. **Prompt-injection resistance & human blueprint staging (`D2`):** Every `platform_pdlc_*` Auto tool is classified `A_PERSON_ONLY` in `server_key_excluded.py` (`platform_sync_composio_connections` is `PLATFORM_ADMIN` / `admin_only=True`). `platform_pdlc_compose_blueprint` requires `permission_level="write"` and `requires_confirmation=True`. `POST /api/v1/pdlc/blueprints/{id}/stage` requires `require_a_person` + `workspace:manage` + explicit human confirmation showing the rendered `stg` allowlist and `connector_action`. Untrusted PR/ticket/repo text can NEVER populate `connector_action`, `redact_fields`, `env_name`, or `allowlist`.
5. **Unified pre-prod human approval & separation of duties (`D2`, `D3`):** `POST /api/v1/pdlc/blueprints/{id}/approve-prod` and `prod` promotions require `require_a_person` + `workspace:manage` + an unexpired `is_authorising(grant)` `ApprovalGrant` (`SUBJECT_PDLC_BLUEPRINT` / `SUBJECT_PDLC_PROMOTION`) + green `VerificationScorecard`. Enforces BOTH `editions.current().independent_approval_lock != editions.LOCK_OFF` (`"off"` | `"production_and_sensitive"` | `"all"`) AND workspace `PdlcApprovalSetting`, blocking self-approval when the approving actor authored the PR, composed the blueprint, or turned on the companion workflow.
6. **Conservative Composio reconciliation & `write_approved` grant path (`IDEA-076`):** `platform_sync_composio_connections` is insert-only with `scope_tier='read_only'` (never auto-elevating). Write actions require human OAuth elevation via inline `connect_app@1` (`scope_tier="write_approved"`) plus an active `SUBJECT_PDLC_BLUEPRINT` / linked `SUBJECT_WORKFLOW_STEP` `ApprovalGrant` verified in `scope_tiers._has_verified_approval` and `composio_actions._has_run_approval_grant`.
7. **`ddef_hmac` strict freshness & replay-mismatch defense:** `X-Ddef-Timestamp` (`±300 s`) is mandatory (`401` if absent/stale); `(workspace_id, start_id, delivery_key)` reuse with a mismatched `payload_sha256` fails closed with `409 Conflict`.
8. **GDPR PII redaction, `PRD-306` erasure boundary & zero-LLM runtime:** Auto-composed companion workflows mandate `redact_fields` on PII fields and run strictly deterministic `transform` + `composio.<app>.<action>` steps (`\$0.00` LLM runtime cost). `platform_pdlc_compile_spec` preserves `PRD-306`'s `other_text`/`answered_by` erasure boundary.
9. **Safe HTTP methods & `PRD-313` signed audit trail (`PRD-277`, `PRD-313`):** All new `GET` routes are strictly read-only (`0` writes). Every env preset change, Composio sync, blueprint stage/approval, secret mint/rotation (fingerprint only), GitOps PR open, cluster agent registration/key-rotation/revocation, and cluster job outcome emits a signed `AuditService` event.

---

## 6. Code-Size, Migration & Parity Engineering Discipline (`CLAUDE.md` / `AGENTS.md`)

Every Wave PR MUST pass all repository quality, migration, and parity gates before merge:

- **Code shape (`scripts/ci/check_changed_code_shape.py`, `frontend/scripts/check-changed-lines-eslint.js`, `ruff C901`):**
  - New Python modules `<= 800` lines (target `200–400` lines). Never grow an existing file past `800` lines (note `orchestrator/api/pdlc_apps.py` is currently `853` lines — place new environment, promotion, blueprint, timeline, and cluster routes in dedicated routers: `api/pdlc_environments.py`, `api/pdlc_blueprints.py`, `api/pdlc_clusters.py`).
  - Functions `<= 50` lines; React components `<= 150` lines; nesting depth `<= 4`; cyclomatic complexity `<= 10`.
- **Settings & imports:** All new settings — including typed `SANDBOX_RUNNER_URL`, `AUTOMATOS_PUBLIC_WEBHOOK_HOST`, and `WORKSPACE_WEBHOOK_REQUIRE_HMAC` — live strictly in `orchestrator/config.py` (zero `os.getenv`/`os.environ`, ruff `TID251`), registered in `orchestrator/reports/config-surface.json`; pass `lint-imports` (`orchestrator/.importlinter`).
- **Alembic single-head & model registry discipline:** Wave 1 chains onto `prd325_w3_compound_learnings_20261229`; Wave 2A chains onto Wave 1; Wave 2B chains onto Wave 2A; Wave 3 adds zero migrations. Every migration is idempotent under `create_all`, registers its ORM models in `orchestrator/core/models/__init__.py`, and updates all Alembic head pins across `orchestrator/tests/` (`29` `EXPECTED_HEAD =` files + `4` string-match tests + `test_prd325_w3_compound_learning.py`).
- **Manifests & Parity:** Regenerate in the same PR:
  - `orchestrator/reports/route-manifest.json` (`cd orchestrator && python -m scripts.dump_routes`)
  - `orchestrator/contracts/mcp-route-parity.json`
  - `orchestrator/reports/audit-coverage.json`
  - `orchestrator/services/workspace_move/table_map.py`
  - Register all Auto tools across `actions_*.py`, `handlers_*.py`, `platform_executor.py`, `room_reads.py`, `driver_aware_actions.py`, `consumers/chatbot/turn_parts.py`, `core/security/server_key_excluded.py`, `core/seeds/utterances/pdlc.yaml`, and `consumers/chatbot/intent_classifier.py`.
  - Sync `clients/automatos-cli/src/automatos_cli/commands/`, `docs/runbooks/automatos-cli.md`, keep `automatos agent-guide` `<= 250` tokens, and pass `test_prd302_w4_benchmark.py`.
- **Frontend discipline:** All HTTP calls go through `frontend/lib/api-client.ts` (never raw `fetch`), use semantic dark-mode tokens (`dark-variant-tokens.test.ts`), and pass `check-route-contract.js` + `tsc-baseline-check.js` + Vitest.

---

## 7. Concrete 4-PR Wave Delivery Plan (Waves 1, 2A, 2B, 3)

### Wave 1 — Full Auto PDLC Concierge (`D4` + `IDEA-076`), Built-In 3-Stage Env Promotion Preset (`D3`), SaaS GitOps PR Release Bridge (`D1` Wave 1) & Live Change Timeline (`US-101`–`US-105`)

**Goal:** Make Auto a true PDLC concierge from plain English to L2 Living Spec, ship the default 3-stage `dev → stg → prod` Kubernetes/k3s safety preset, unblock SaaS private-cluster deploys via **GitOps PR Release**, and render one unified **Change Timeline** in chat and PDLC Studio.

| Story | Deliverable | Verified Repo Paths (`orchestrator/`, `frontend/`, `clients/automatos-cli/`) |
| --- | --- | --- |
| **US-101** | **Full Auto PDLC Concierge Tools, Multi-Goal Setup Readiness & Shopify PCD Picker (`D4`, `IDEA-076`):** Register `platform_pdlc_list_apps`, `platform_pdlc_get_app`, `platform_pdlc_compile_spec`, `platform_pdlc_start_change`, `platform_pdlc_list_changes` (`A_PERSON_ONLY` in `server_key_excluded.py`), and `platform_sync_composio_connections` (`PLATFORM_ADMIN`, `admin_only=True`) in `actions_pdlc_concierge.py` / `handlers_pdlc_concierge.py`, wired into `platform_executor.py`, `room_reads.py`, `driver_aware_actions.py`, `core/seeds/utterances/pdlc.yaml`, and `consumers/chatbot/intent_classifier.py`. Generalize `services/onboarding/goal_prerequisites.py` and `actions_zero_to_site.py` / `handlers_zero_to_site.py` beyond `publish_site` to support `add_feature`, `connect_automation` (including `read_only` → `write_approved` `connect_app@1` upgrade detection), and `deploy_service`. Add **"Sync from Composio"** control in `frontend/components/tools/your-apps-section.tsx` / `frontend/components/tools/tools-header.tsx` and guided **Shopify PCD-Safe Connection Picker** (`frontend/components/tools/shopify-pcd-picker.tsx`). | `orchestrator/modules/tools/discovery/{actions_pdlc_concierge.py, handlers_pdlc_concierge.py}` *(new)*, `actions_zero_to_site.py`, `handlers_zero_to_site.py`, `platform_executor.py`, `room_reads.py`, `driver_aware_actions.py`, `orchestrator/services/onboarding/goal_prerequisites.py`, `orchestrator/core/security/server_key_excluded.py`, `orchestrator/core/seeds/utterances/pdlc.yaml`, `orchestrator/consumers/chatbot/intent_classifier.py`, `frontend/components/tools/{your-apps-section.tsx, tools-header.tsx, shopify-pcd-picker.tsx}` *(new)* |
| **US-102** | **Built-In 3-Stage Environment Promotion Model (`dev`/`stg`/`prod`), Hardened k3s/K8s Preset & `verify_releasable_readiness` Bridge Support (`D3`):** Single-head Alembic migration `prd326_w1_pdlc_envs_and_gitops_20261230.py` (chaining onto `prd325_w3_compound_learnings_20261229`, registering models in `core/models/__init__.py`, updating all `29` `EXPECTED_HEAD =` files + `4` string-match tests + `test_prd325_w3_compound_learning.py`, updating `table_map.py`) creating `pdlc_app_environments` and `pdlc_environment_promotions` + additive `pdlc_apps` columns. Create `core/models/pdlc_environments.py`, `services/pdlc/env_presets.py` (auto-seeding `dev=sandbox`, `stg=allowlist`, `prod=live + human approval` on new apps, workspace-overridable), `services/pdlc/k8s_manifest_renderer.py`, and `services/pdlc/readiness_translator.py`. Update `services/pdlc/release_state.py:verify_releasable_readiness` to support `gitops_pr` and `cluster_agent` alongside `custom_executor`. Add `"environments"` and `"deploy_bridge"` to `services/pdlc/app_yaml.py` `ALLOWED_KEYS` (rejecting secrets & arbitrary egress hosts). Add `SUBJECT_PDLC_PROMOTION = "pdlc_promotion"` to `core/models/approval_grants.py` and `core/services/approval_grants.py`. | `orchestrator/alembic/versions/prd326_w1_pdlc_envs_and_gitops_*.py` *(new)*, `orchestrator/core/models/{__init__.py, pdlc_environments.py, pdlc_apps.py, approval_grants.py}`, `orchestrator/core/services/approval_grants.py`, `orchestrator/services/pdlc/{env_presets.py, k8s_manifest_renderer.py, readiness_translator.py, release_state.py, app_yaml.py}`, `orchestrator/services/workspace_move/table_map.py`, `orchestrator/tests/*` Alembic head pins |
| **US-103** | **SaaS GitOps PR Release Bridge (`D1` Wave 1) & Environments REST API:** Create `services/pdlc/gitops_bridge.py` integrating GitHub Actions → GHCR `github_attestations` verification (`services/pdlc/build_provenance.py`), deterministic Kustomize/Helm overlay generation, `ExternalSecret` / `SealedSecret` reference rendering (zero plaintext secrets in Git), and signed GitOps manifest bump PR creation via GitHub App/proxy watched by ArgoCD/Flux. Add `api/pdlc_environments.py` router (`GET/PUT /api/v1/pdlc/apps/{app_id}/environments`, `POST /api/v1/pdlc/apps/{app_id}/environments/{env_name}/promote`, `GET /api/v1/pdlc/apps/{app_id}/promotions`, `POST /api/v1/pdlc/apps/{app_id}/gitops/preview`, `POST /api/v1/pdlc/gitops/reconcile-webhook` with HMAC verification) registered in `router_manifest.py`, emitting `PRD-313` signed audit events. | `orchestrator/services/pdlc/gitops_bridge.py` *(new)*, `orchestrator/api/pdlc_environments.py` *(new)*, `orchestrator/router_manifest.py`, `orchestrator/config.py`, `orchestrator/reports/{route-manifest.json, audit-coverage.json, config-surface.json}`, `orchestrator/contracts/mcp-route-parity.json` |
| **US-104** | **Unified Live Change Timeline (`change_timeline@1`) in Chat & PDLC Studio (`D4`):** Create `services/pdlc/timeline.py` aggregating Spec, Issue/PR, Review Attestation, Companion Workflows, `dev`/`stg`/`prod` promotions, ApprovalGrant, and Compound Learnings into read-only `GET /api/v1/pdlc/changes/{run_id}/timeline` (`api/pdlc_changes.py`). Add `modules/tools/execution/change_timeline_card.py` and wire `change_timeline@1` emission in `orchestrator/consumers/chatbot/turn_parts.py`. Build inline chat card `frontend/components/chatbot/change-timeline-card.tsx` (wired into `frontend/lib/chat/turn-parts.ts` & `frontend/components/proactive/thread-cards.tsx`) and PDLC Studio timeline + Environment Preset views (`frontend/components/pdlc/pdlc-change-timeline.tsx`, `frontend/components/pdlc/pdlc-environments-panel.tsx`, `frontend/lib/api/pdlc-environments.ts`). | `orchestrator/services/pdlc/timeline.py` *(new)*, `orchestrator/api/pdlc_changes.py`, `orchestrator/modules/tools/execution/change_timeline_card.py` *(new)*, `orchestrator/consumers/chatbot/turn_parts.py`, `frontend/lib/api/pdlc-environments.ts` *(new)*, `frontend/lib/chat/turn-parts.ts`, `frontend/components/chatbot/change-timeline-card.tsx` *(new)*, `frontend/components/proactive/thread-cards.tsx`, `frontend/components/pdlc/{pdlc-change-timeline.tsx, pdlc-environments-panel.tsx, pdlc-change-proof-view.tsx, pdlc-apps-view.tsx}` |
| **US-105** | **Wave 1 CLI Parity & Test Suite:** Add `automatos pdlc envs {list, apply-preset, promote}` and `automatos pdlc timeline <run_id>` in `clients/automatos-cli/src/automatos_cli/commands/pdlc_environments.py` (wired into `pdlc.py`) plus `automatos connections sync-composio` in `commands/connections.py`. Sync `docs/runbooks/automatos-cli.md`. Add comprehensive backend, CLI, and frontend Vitest tests. | `clients/automatos-cli/src/automatos_cli/commands/{pdlc.py, pdlc_environments.py, connections.py}`, `docs/runbooks/automatos-cli.md`, `orchestrator/tests/test_prd326_w1_concierge_envs_gitops.py` *(new)*, `clients/automatos-cli/tests/test_prd326_w1_cli.py` *(new)*, `frontend/components/pdlc/__tests__/pdlc-change-timeline.test.tsx` *(new)* |

**Wave 1 Verification Gate:**
- Backend pytest (`test_prd326_w1_concierge_envs_gitops.py`): All 6 Wave 1 Auto tools registered with `A_PERSON_ONLY` / `PLATFORM_ADMIN` guards (`platform_sync_composio_connections` insert-only `read_only`, never elevating); `platform_check_site_setup` evaluates all 4 goals cleanly; new PDLC apps seed `dev=sandbox`, `stg=allowlist`, `prod=live + human approval` by default; `verify_releasable_readiness` accepts `gitops_pr`, `cluster_agent`, and `custom_executor`; `app_yaml.py` rejects secrets/egress hosts in `environments:`/`deploy_bridge:`; GitOps PR bridge rejects unattested digests and blocks plaintext `Secret` emission; `prod` promotion enforces `editions.current().independent_approval_lock != editions.LOCK_OFF` + `PdlcApprovalSetting`; `GET /api/v1/pdlc/changes/{run_id}/timeline` is strictly read-only.
- Parity & hygiene: `check_changed_code_shape.py`, `ruff`, `lint-imports`, `test_prd209_alembic_single_head.py`, `test_prd273_w1_table_map.py`, `test_prd277_safe_methods_change_nothing.py`, `test_prd299_w1_route_parity.py`, `test_prd299_w1_action_list.py`, `test_prd313_w1_coverage.py`, `test_prd232_us005_utterance_corpus.py`, `test_prd302_w4_benchmark.py`, CLI pytest, and frontend Vitest (`pdlc-change-timeline.test.tsx`, `dark-variant-tokens.test.ts`, `check-route-contract.js`).

---

### Wave 2A — Cross-Island Companion Automation Blueprint, `ddef_hmac` & Unified Pre-Prod Approval Card (`D2`) (`US-201`–`US-203`)

**Goal:** Eliminate cross-island manual wiring by auto-composing code specs + companion zero-LLM-cost `PRD-324` webhook workflows + `write_approved` grant wiring + isolated per-env HMAC secrets behind **one unified pre-prod human approval card**.

| Story | Deliverable | Verified Repo Paths (`orchestrator/`, `frontend/`, `clients/automatos-cli/`) |
| --- | --- | --- |
| **US-201** | **Wave 2A Migration, Mandatory-Timestamp `ddef_hmac`, Body-Hash `409` Guard & Blueprint Composer (`D2`):** Single-head Alembic migration `prd326_w2a_automation_blueprints_20261230.py` (chaining onto Wave 1, registering `PdlcAutomationBlueprint` in `core/models/__init__.py`, updating Alembic head pins and `table_map.py`). Add `DDEF_HMAC = "ddef_hmac"` with **mandatory `X-Ddef-Timestamp` (`±300 s`)** to `services/workflow_engine/webhook_profiles.py`, and add `(workspace_id, start_id, delivery_key)` `payload_sha256` mismatch rejection (`409 Conflict`) in `services/workflow_engine/calls_in.py` and `services/workflow_engine/webhook_deliveries.py`. Create `core/models/pdlc_blueprints.py` and `services/pdlc/blueprint_composer.py` composing L2 `living_spec@1` + per-env deterministic `PRD-324` companion workflows (`shopify_hmac` / `ddef_hmac` + `composio.<app>.<action>` + mandatory PII `redact_fields` + **0 LLM tokens**), strictly forbidding untrusted PR/ticket text from setting `connector_action`, `redact_fields`, `env_name`, or `allowlist`. | `orchestrator/alembic/versions/prd326_w2a_automation_blueprints_*.py` *(new)*, `orchestrator/core/models/{__init__.py, pdlc_blueprints.py}`, `orchestrator/services/workflow_engine/{webhook_profiles.py, calls_in.py, webhook_deliveries.py}`, `orchestrator/services/pdlc/blueprint_composer.py` *(new)*, `orchestrator/services/workspace_move/table_map.py`, `orchestrator/tests/*` Alembic head pins |
| **US-202** | **Unified Pre-Prod Approval Card (`blueprint_approval@1`), `write_approved` Grant Integration & Secret Bridge (`D2`):** Register `SUBJECT_PDLC_BLUEPRINT = "pdlc_blueprint"` in `core/models/approval_grants.py` and `core/services/approval_grants.py`. Update `core/composio/scope_tiers.py:_has_verified_approval` and `services/workflow_engine/checks/composio_actions.py:_has_run_approval_grant` so an active `SUBJECT_PDLC_BLUEPRINT` (or linked `SUBJECT_WORKFLOW_STEP`) grant authorizes deterministic companion workflow execution on `write_approved` accounts (and emit inline `connect_app@1` `scope_tier="write_approved"` card whenever only a `read_only` connection exists). Create `services/pdlc/secret_bridge.py` minting distinct per-env CSPRNG HMAC secrets (`dev`/`stg`/`prod`, persisting SHA-256 fingerprints only). Add `api/pdlc_blueprints.py` (`POST /api/v1/pdlc/blueprints/compose`, `GET /api/v1/pdlc/blueprints/{id}`, `POST /api/v1/pdlc/blueprints/{id}/stage` requiring `require_a_person` + `workspace:manage` + explicit confirmation of rendered `stg` allowlist & `connector_action`, `POST /api/v1/pdlc/blueprints/{id}/approve-prod` enforcing `independent_approval_lock != editions.LOCK_OFF` + `PdlcApprovalSetting` blocking self-approval by PR author, blueprint composer, or workflow activator). Wire `blueprint_approval@1` in `modules/tools/execution/blueprint_approval_card.py` and `consumers/chatbot/turn_parts.py`. | `orchestrator/core/models/approval_grants.py`, `orchestrator/core/services/approval_grants.py`, `orchestrator/core/composio/scope_tiers.py`, `orchestrator/services/workflow_engine/checks/composio_actions.py`, `orchestrator/services/pdlc/secret_bridge.py` *(new)*, `orchestrator/api/pdlc_blueprints.py` *(new)*, `orchestrator/modules/tools/execution/blueprint_approval_card.py` *(new)*, `orchestrator/consumers/chatbot/turn_parts.py`, `orchestrator/router_manifest.py`, `orchestrator/reports/{route-manifest.json, audit-coverage.json}`, `orchestrator/contracts/mcp-route-parity.json` |
| **US-203** | **Wave 2A Auto Tools, CLI & Chat/Studio Blueprint UI:** Register `platform_pdlc_compose_blueprint` (`permission_level="write"`, `requires_confirmation=True`, `A_PERSON_ONLY`) and `platform_pdlc_get_blueprint` (`A_PERSON_ONLY`) in `actions_pdlc_concierge.py` / `handlers_pdlc_concierge.py` / `server_key_excluded.py` / `utterances/pdlc.yaml`. Add CLI `automatos pdlc blueprint {compose, show, stage, approve-prod}` (`commands/pdlc_blueprints.py`). Wire `blueprint_approval@1` in `frontend/lib/chat/turn-parts.ts` and `frontend/components/proactive/thread-cards.tsx`; build `frontend/components/chatbot/blueprint-approval-card.tsx`, `frontend/components/pdlc/pdlc-blueprint-panel.tsx`, and `frontend/lib/api/pdlc-blueprints.ts`. | `orchestrator/modules/tools/discovery/{actions_pdlc_concierge.py, handlers_pdlc_concierge.py}`, `orchestrator/core/security/server_key_excluded.py`, `clients/automatos-cli/src/automatos_cli/commands/{pdlc.py, pdlc_blueprints.py}`, `docs/runbooks/automatos-cli.md`, `frontend/lib/api/pdlc-blueprints.ts` *(new)*, `frontend/lib/chat/turn-parts.ts`, `frontend/components/proactive/thread-cards.tsx`, `frontend/components/chatbot/blueprint-approval-card.tsx` *(new)*, `frontend/components/pdlc/pdlc-blueprint-panel.tsx` *(new)*, `orchestrator/tests/test_prd326_w2a_blueprints.py` *(new)* |

**Wave 2A Verification Gate:**
- Backend pytest (`test_prd326_w2a_blueprints.py`): `ddef_hmac` returns `401` on missing/stale `X-Ddef-Timestamp`, deduplicates matching `(delivery_key, payload_sha256)`, and returns `409` on mismatched `payload_sha256`; untrusted PR/ticket text cannot override `connector_action`/`redact_fields`/`allowlist`; `stage` fails without `require_a_person` + `workspace:manage` + explicit preview confirmation; `read_only` Composio account triggers `connect_app@1` `write_approved` prompt instead of auto-elevating; `approve-prod` blocks self-approval when actor authored PR, composed blueprint, or turned on workflow under `independent_approval_lock != LOCK_OFF` / `PdlcApprovalSetting`, and authorizes deterministic `write_approved` execution via `scope_tiers._has_verified_approval` + `composio_actions._has_run_approval_grant` with `0` LLM tokens and zero plaintext secrets.
- Parity & hygiene: `check_changed_code_shape.py`, `ruff`, `lint-imports`, `test_prd209_alembic_single_head.py`, `test_prd273_w1_table_map.py`, `test_prd277_safe_methods_change_nothing.py`, `test_prd299_w1_route_parity.py`, `test_prd299_w1_action_list.py`, `test_prd313_w1_coverage.py`, `test_prd302_w4_benchmark.py`, CLI pytest, and frontend Vitest.

---

### Wave 2B — Outbound-Pulling Automatos Cluster Agent Control Plane, Runtime & Helm Chart (`D1` Wave 2) (`US-204`–`US-206`)

**Goal:** Ship the zero-inbound-port **Outbound-Pulling Automatos Cluster Agent** (`helm install`) with Ed25519 PoP request signing, key rotation, replay-safe signed jobs, `X25519` secret sync with memory zeroing & DB ciphertext purge, and live rollout streaming + auto-rollback.

| Story | Deliverable | Verified Repo Paths (`orchestrator/`, `services/cluster-agent/`, `charts/`, `frontend/`, `clients/automatos-cli/`) |
| --- | --- | --- |
| **US-204** | **Wave 2B Migration & Hardened Cluster Agent Control Plane (`D1` Wave 2):** Single-head Alembic migration `prd326_w2b_cluster_agents_20261230.py` (chaining onto Wave 2A, registering `PdlcClusterAgent` & `PdlcClusterJob` in `core/models/__init__.py`, updating Alembic head pins and `table_map.py`). Create `core/models/pdlc_clusters.py`, `services/pdlc/cluster_job_signer.py` (Ed25519/HMAC-SHA256 signed envelopes with `kid`, unique `nonce`, `<= 5 min` TTL, and `X25519` sealed-box secret payloads), and `services/pdlc/cluster_agent_service.py` (single-use `bootstrap_token_hash` + `bootstrap_token_consumed_at`, rotating `poll_credential_hash`, Ed25519 PoP verification on `/poll` and `/report`, key rotation via `/rotate-keys`, namespace & `managed_secret_names` allowlist enforcement, immediate **ciphertext purge** of `pdlc_cluster_jobs.signed_envelope` on `completed_at`/`expired`, rollout telemetry ingestion into `change_timeline@1`, revocation). Add `api/pdlc_clusters.py` (`POST /api/v1/pdlc/clusters/bootstrap-token`, `POST /api/v1/pdlc/clusters/register`, `GET /api/v1/pdlc/clusters`, `POST /api/v1/pdlc/clusters/{id}/poll`, `POST /api/v1/pdlc/clusters/{id}/jobs/{job_id}/report`, `POST /api/v1/pdlc/clusters/{id}/rotate-keys`, `POST /api/v1/pdlc/clusters/{id}/revoke`) registered in `router_manifest.py`. | `orchestrator/alembic/versions/prd326_w2b_cluster_agents_*.py` *(new)*, `orchestrator/core/models/{__init__.py, pdlc_clusters.py}`, `orchestrator/services/pdlc/{cluster_job_signer.py, cluster_agent_service.py}` *(new)*, `orchestrator/api/pdlc_clusters.py` *(new)*, `orchestrator/router_manifest.py`, `orchestrator/config.py`, `orchestrator/services/workspace_move/table_map.py`, `orchestrator/reports/{route-manifest.json, audit-coverage.json, config-surface.json}`, `orchestrator/contracts/mcp-route-parity.json`, `orchestrator/tests/*` Alembic head pins |
| **US-205** | **Cluster Agent Runtime & Single-Command Helm Chart (`charts/automatos-cluster-agent/`) (`D1` Wave 2):** Build minimal outbound-only agent binary/container (`services/cluster-agent/` — zero inbound listener, TLS 1.3 outbound poll with rotating credential + Ed25519 PoP request signing, `kid`-aware signature & attested `@sha256:` digest verification, **seen-nonce replay cache** covering full job TTL `>= 5 min`, namespace-scoped apply + `X25519` secret decryption with **explicit in-memory buffer zeroing** after `automatos-managed` Secret upsert, Deployment rollout watch + automatic rollback on failed readiness). Package as `charts/automatos-cluster-agent/` (`Chart.yaml`, `values.yaml`, per-namespace `Role`/`RoleBinding` strictly restricting secret writes to `automatos-managed` secret names — **never `ClusterRole/cluster-admin`** and never touching `automatos-agent-identity` or Helm release secrets — `runAsNonRoot: true`, `readOnlyRootFilesystem: true`, `capabilities.drop: ["ALL"]`, Helm unit tests in `charts/automatos-cluster-agent/tests/`). | `services/cluster-agent/` *(new)*, `charts/automatos-cluster-agent/{Chart.yaml, values.yaml, templates/*, tests/*}` *(new)* |
| **US-206** | **Wave 2B Auto Tool, CLI & Studio Clusters UI:** Register `platform_pdlc_list_clusters` (`A_PERSON_ONLY`) in `actions_pdlc_concierge.py` / `handlers_pdlc_concierge.py` / `server_key_excluded.py`. Add CLI `automatos pdlc cluster {bootstrap-token, list, jobs, rotate-keys, revoke, helm-values}` (`commands/pdlc_clusters.py`). Build `frontend/components/pdlc/pdlc-clusters-panel.tsx` (1-click Helm install generator, namespace & managed-secret allowlist editor, live heartbeat/key-rotation/revoke controls) and `frontend/lib/api/pdlc-clusters.ts`. | `orchestrator/modules/tools/discovery/{actions_pdlc_concierge.py, handlers_pdlc_concierge.py}`, `clients/automatos-cli/src/automatos_cli/commands/{pdlc.py, pdlc_clusters.py}`, `docs/runbooks/automatos-cli.md`, `frontend/lib/api/pdlc-clusters.ts` *(new)*, `frontend/components/pdlc/pdlc-clusters-panel.tsx` *(new)*, `orchestrator/tests/test_prd326_w2b_cluster_agent.py` *(new)* |

**Wave 2B Verification Gate:**
- Backend + Agent pytest (`test_prd326_w2b_cluster_agent.py`): Single-use `bootstrap_token_hash` rejects second registration; `/poll` and `/report` reject missing/invalid Ed25519 PoP signatures or expired poll credentials; `/rotate-keys` rotates `kid` cleanly without dropping queued jobs; Cluster Agent rejects replayed nonces from its TTL cache, rejects unallowed namespaces, rejects non-`automatos-managed` secret writes, rejects unattested digests, zeros decrypted secret buffers after upsert, and rolls back unhealthy rollouts automatically; `pdlc_cluster_jobs.signed_envelope` ciphertext is purged from PostgreSQL on `completed_at`/`expired`; Helm unit tests assert zero `ClusterRole` bindings, zero wildcard secret writes, and strict non-root pod security.
- Parity & hygiene: `check_changed_code_shape.py`, `ruff`, `lint-imports`, `test_prd209_alembic_single_head.py`, `test_prd273_w1_table_map.py`, `test_prd277_safe_methods_change_nothing.py`, `test_prd299_w1_route_parity.py`, `test_prd299_w1_action_list.py`, `test_prd313_w1_coverage.py`, `test_prd302_w4_benchmark.py`, Helm unittest, CLI pytest, and frontend Vitest.

---

### Wave 3 — Workspace Webhook Parity, Isolated SaaS/Cluster Sandbox, Multi-Replica State Guardrails & Golden-Path E2E Verification (`US-301`–`US-304`)

**Goal:** Align workspace webhook defense-in-depth controls with `PRD-324`, close SaaS isolated-sandbox and HA multi-replica state gaps, and verify the end-to-end non-techie golden path (**zero Alembic migrations**).

| Story | Deliverable | Verified Repo Paths (`orchestrator/`, `frontend/`, `services/cluster-agent/`) |
| --- | --- | --- |
| **US-301** | **Workspace Webhook Signature/Budget Parity & Server-Derived Egress Pinning (`SAAS-BLK-03`):** Add defense-in-depth HMAC signature verification and per-workspace rate & budget enforcement parity for workspace webhook routes (`orchestrator/api/webhooks.py`, controlled via typed `WORKSPACE_WEBHOOK_REQUIRE_HMAC` in `orchestrator/config.py`) alongside `PRD-324` webhook triggers. Automatically derive `NetworkPolicy` egress allowlist + `NOTIFICATION_ALLOWED_HOSTS` in `services/pdlc/k8s_manifest_renderer.py` strictly from `config.py` (`AUTOMATOS_PUBLIC_WEBHOOK_HOST` on SaaS vs cluster-internal service DNS on local/enterprise), paired with no-redirect SSRF guard validation in blueprint specs. | `orchestrator/api/webhooks.py`, `orchestrator/services/pdlc/k8s_manifest_renderer.py`, `orchestrator/config.py`, `orchestrator/reports/config-surface.json` |
| **US-302** | **Typed `SANDBOX_RUNNER_URL` Config & Isolated Cluster Agent Ephemeral Sandbox (`SAAS-BLK-04`):** Declare typed `SANDBOX_RUNNER_URL` on `orchestrator/config.py` + `orchestrator/reports/config-surface.json` (respecting ruff `TID251`) and surface plain-English readiness guidance when hosted sandboxes are not configured. Support an opt-in `ephemeral_sandbox_check` job type on the Wave 2B Cluster Agent (`services/pdlc/workflow_sandbox.py` + `services/cluster-agent/`) executing `app.check` / `pytest` strictly inside a **dedicated isolated namespace** (e.g. `automatos-sandbox`) with a default-deny egress `NetworkPolicy`, non-root `SecurityContext`, and **ZERO access to `dev`/`stg`/`prod` Secrets**. | `orchestrator/config.py`, `orchestrator/reports/config-surface.json`, `orchestrator/services/pdlc/workflow_sandbox.py`, `orchestrator/services/pdlc/cluster_agent_service.py`, `services/cluster-agent/`, `charts/automatos-cluster-agent/`, `orchestrator/services/onboarding/goal_prerequisites.py` |
| **US-303** | **Multi-Replica Shared-State Guardrails (`GAP-LOC-04`) & Day-2 Traceability Closure:** Detect `replicas > 1` on `prod` environments in `services/pdlc/env_presets.py` & `blueprint_composer.py`, emitting an explicit `living_spec@1` guardrail + `VerificationScorecard` advisory when an app declares `replicas > 1` with in-memory-only deduplication/metrics (recommending Redis/Postgres shared state and verifying upstream `X-Ddef-Delivery-Id` / `X-Shopify-Webhook-Id` dedup). Auto-wire `docs/runbook.md` + `ops/alerts.yml` checks into `verify-traceable` and surface post-deploy `PRD-325` Compound Learnings directly on `change_timeline@1`. | `orchestrator/services/pdlc/{env_presets.py, blueprint_composer.py, timeline.py, alert_rules.py}`, `frontend/components/pdlc/pdlc-change-timeline.tsx` |
| **US-304** | **Non-Techie Persona Golden-Path E2E Suite & Runbooks:** Ship automated E2E suite (`orchestrator/tests/test_prd326_w3_e2e_golden_path.py`) replaying Alex's full plain-English shipment-to-email journey across both `gitops_pr` and `cluster_agent` deploy bridges: plain-English chat → `platform_sync_composio_connections` (`read_only`) → `connect_app@1` (`write_approved` human OAuth) → `grill_me_card@1` → L2 `living_spec@1` → `automation_blueprint@1` → `dev` sandbox suppression → `dev` secret `401` on `prod` → `stg` allowlist block & `[STG]` pass → single unified `blueprint_approval@1` (with independent approval enforcement) → live deterministic `composio.gmail.gmail_send_email` (`0` LLM tokens, PII redacted) → replay `deduplicated` & body mismatch `409` → automatic rollback on bad prod probe → Compound Learning link on `change_timeline@1`. Add `docs/runbooks/pdlc-non-techie-concierge.md` and `docs/runbooks/automatos-cluster-agent.md`. | `orchestrator/tests/test_prd326_w3_e2e_golden_path.py` *(new)*, `docs/runbooks/{pdlc-non-techie-concierge.md, automatos-cluster-agent.md}` *(new)* |

**Wave 3 Verification Gate:**
- End-to-end + security pytest (`test_prd326_w3_e2e_golden_path.py`): Workspace webhook route enforces HMAC + per-workspace rate/budget parity when enabled; SaaS `NetworkPolicy` pins egress strictly to `AUTOMATOS_PUBLIC_WEBHOOK_HOST`; `SANDBOX_RUNNER_URL` is typed in `config.py` with zero `os.getenv`; Cluster Agent `ephemeral_sandbox_check` executes strictly inside `automatos-sandbox` with default-deny egress and zero RBAC/secret access to `dev`/`stg`/`prod`; `replicas > 1` triggers shared-state guardrail; full non-techie golden path passes for both `gitops_pr` and `cluster_agent` bridges with `0` plaintext secrets in any artifact, `0` LLM runtime tokens on webhook execution, and proven automatic rollback.
- Parity & hygiene: `check_changed_code_shape.py`, `ruff`, `lint-imports`, `test_prd277_safe_methods_change_nothing.py`, `test_prd299_w1_route_parity.py`, `test_prd299_w1_action_list.py`, `test_prd313_w1_coverage.py`, `test_prd302_w4_benchmark.py`, CLI pytest, and frontend Vitest.

---

## 8. Explicit Architectural Boundaries

- **Zero inbound cluster ports (D1):** Automatos SaaS NEVER stores customer `kubeconfig` credentials and NEVER initiates inbound TCP connections into a customer's Kubernetes API server or NodePorts. All private-cluster deploys run exclusively via Wave 1 `gitops_pr` or Wave 2B outbound-pulling `cluster_agent`.
- **Zero `cluster-admin` privileges & strict secret scoping (D1):** `charts/automatos-cluster-agent` binds strictly via namespace-scoped `Role`/`RoleBinding` to explicitly declared target namespaces and `automatos-managed` secrets only (never touching `automatos-agent-identity` or Helm release secrets). `ephemeral_sandbox_check` runs solely in a dedicated isolated namespace (`automatos-sandbox`) with zero access to `dev`/`stg`/`prod` Secrets.
- **Zero plaintext secrets in Git, chat, or persisted job queues (D1, D2):** Neither `gitops_pr` manifests, `.automatos/app.yaml`, `living_spec@1`, `automation_blueprint@1`, nor chat `Message.parts` may ever store or echo plaintext HMAC secrets or email allowlists; Cluster Agent `signed_envelope` ciphertext is purged immediately upon `completed_at`/`expired`, and decrypted buffers are zeroed in agent memory.
- **Zero silent privilege escalation on Composio sync (`IDEA-076`):** Reconciled dashboard accounts always default to `scope_tier='read_only'`. Write actions require explicit human `write_approved` OAuth via `connect_app@1` plus an active `SUBJECT_PDLC_BLUEPRINT` / linked `SUBJECT_WORKFLOW_STEP` `ApprovalGrant`.
- **Zero silent prod promotions or self-approval bypasses (D2, D3):** `prod` promotion and `prod` companion workflow activation strictly require an explicit human `ApprovalGrant` (`require_a_person`, honoring `editions.current().independent_approval_lock != editions.LOCK_OFF` and `PdlcApprovalSetting`, blocking self-approval by PR author, blueprint composer, or workflow activator) and green `VerificationScorecard`.

---

## 9. Sign-off Decisions (Locked 30 Dec 2026 by Dave)

| # | Decision | Locked Contract |
| --- | --- | --- |
| **D1** | **SaaS Private-Cluster Deploy Bridge** | **Hybrid** — **Wave 1** ships **GitOps PR Release** (GitHub Actions → GHCR with `github_attestations` + signed GitOps manifest bump PR watched by ArgoCD/Flux + External Secrets / Sealed Secrets); **Wave 2 (Wave 2B)** ships the **Outbound-Pulling Automatos Cluster Agent** (single `helm install`, mTLS/HTTPS outbound poll with Ed25519 PoP signing to SaaS, zero inbound firewall holes, streaming rollout health & secret sync). |
| **D2** | **Cross-Island Feature ↔ Companion Workflow ↔ Secret Wiring** | **Auto-composed Blueprint** — when a user requests a feature spanning app code + business automation (e.g. shipment → email), Automatos composes the code spec + companion `PRD-324` webhook workflow (`shopify_hmac` / `ddef_hmac` + deterministic `composio.<app>.<action>` + PII `redact_fields`) + per-env HMAC secret minting behind **one unified human approval card before prod**. |
| **D3** | **Default Environment Promotion & Safety Model** | **Built-in 3-stage preset (`dev=sandbox`, `stg=allowlist`, `prod=live + human approval`)** enabled by default on new PDLC apps (overridable per workspace), with namespace segregation, `NetworkPolicy`, `ResourceQuota`, and non-root `SecurityContext` templates. |
| **D4** | **Auto PDLC Concierge Scope** | **Full PDLC Concierge** — Auto gets native PDLC Studio & Connections tools (registered under canonical `platform_pdlc_*` names: `platform_pdlc_list_apps`, `platform_pdlc_get_app`, `platform_pdlc_compile_spec`, `platform_pdlc_start_change`, `platform_pdlc_list_changes`, plus `platform_sync_composio_connections`), generalizes setup readiness beyond `publish_site` (`add_feature`, `connect_automation`, `deploy_service`), auto-opens clickable `grill_me_card@1` interviews, compiles L2 specs, and renders a unified live **Change Timeline** card in chat & PDLC Studio. |
