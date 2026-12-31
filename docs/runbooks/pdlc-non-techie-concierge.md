# Runbook — Non-Techie PDLC Concierge & Automation Blueprints

**Audience:** Product managers, operations leads ("Alex"), and workspace administrators shipping app changes and companion business automations from plain-English chat to production without writing YAML, running `kubectl`, or handling raw secrets.

**Related runbooks:**
- [Automatos Cluster Agent (Private Kubernetes / k3s Bridge)](./automatos-cluster-agent.md)
- [Automatos CLI Reference](./automatos-cli.md)

---

## 1. End-to-End Plain-English Journey (Idea to Production)

A complete feature-plus-automation release moves through nine visible stages on one unified **Change Timeline** (`change_timeline@1`), shown both inline in chat with Auto and in **PDLC Studio**:

```text
Chat idea with Auto
  -> 1. Structured interview (grill_me_card@1)
  -> 2. Locked Living Spec (L2 living_spec@1)
  -> 3. Pull Request & AI Security Review (VerificationScorecard)
  -> 4. Companion Automation Blueprint (automation_blueprint@1)
  -> 5. Dev (Sandbox — emails suppressed, DNS-only egress)
  -> 6. Staging (Allowlist — [STG] prefix, human staging confirmation)
  -> 7. Single Unified Approval Card (blueprint_approval@1, separation of duties)
  -> 8. Production (Live HA — 2 replicas, isolated HMAC secret, auto-rollback)
  -> 9. Post-Deploy Compound Learnings (clickable links on change_timeline@1)
```

### Step 1 — Describe the idea in chat with Auto
Open chat and describe the business outcome in plain English (for example: *"When our factory app receives a shipment, email operations automatically"*).

Auto automatically runs read-only workspace checks (`platform_pdlc_list_apps` and multi-goal readiness across `publish_site`, `add_feature`, `connect_automation`, and `deploy_service`). If a prerequisite is missing — such as GitHub, an integration connector, or a deploy bridge — Auto renders a clickable inline setup card (`connect_app@1` or `setup_connection@1`) before starting the change.

### Step 2 — Answer the clickable interview (`grill_me_card@1`)
Instead of asking unstructured prose questions, Auto opens a short 3–5 question **`grill_me_card@1`** covering:
- **Trigger event** (for example, `shipment.received`)
- **Notification channel & guardrail mode** (sandbox in `dev`, allowlist in `stg`, live in `prod`)
- **Staging allowlist recipients** (for example, `ops-staging@example.com`)
- **Retry / failure behavior** and **target environments**

Submitting the card locks your decisions. Personal free-text answers preserve Automatos's GDPR erasure boundary (`other_text` / `answered_by`).

### Step 3 — Compile the L2 Living Spec (`living_spec@1`)
Once the interview is locked, Auto compiles an **L2 `living_spec@1`** deliverable (`platform_pdlc_compile_spec`) capturing functional behavior, security guardrails, PII redaction requirements, and acceptance checks. After your confirmation, Auto launches the change run (`platform_pdlc_start_change`) and attaches a live **`change_timeline@1`** card to the thread.

### Step 4 — Companion Automation Blueprint (`automation_blueprint@1`)
When a feature spans application code and an external business automation (such as sending an email or posting to Slack on a domain event), Automatos composes a single **`automation_blueprint@1`** linking the app spec to deterministic companion workflows:

- **Authenticated webhook profile:** Uses `ddef_hmac` (mandatory `X-Ddef-Timestamp` within ±300 seconds, `X-Ddef-Delivery-Id` idempotency key, and `409 Conflict` fail-closed protection if a reused delivery ID arrives with a different body hash) or `shopify_hmac`.
- **Deterministic `$0.00` LLM runtime cost:** Companion workflows run deterministic `transform` + `composio.<app>.<action>` steps (for example, `composio.gmail.gmail_send_email`) with **0 LLM tokens** at runtime.
- **Mandatory PII redaction:** Every blueprint explicitly lists PII fields in `redact_fields` (such as `recipient_email`, `customer_email`, `shipping_address`) so sensitive customer data is scrubbed from execution logs and telemetry.
- **Trusted-input-only binding:** `connector_action`, `redact_fields`, `env_name`, and `allowlist` values are derived strictly from your locked interview/spec and explicit human confirmation — never from untrusted PR descriptions, commit messages, or repository files.
- **Isolated per-environment secrets:** Distinct 32-byte CSPRNG HMAC signing secrets are minted per environment (`dev`, `stg`, `prod`) and never written in plaintext to Git, chat, specs, or deliverables.

### Step 5 — Automatic verification in `dev` (Sandbox)
Every new PDLC app ships with the default 3-stage Kubernetes/k3s safety preset (`three_stage_k8s`, overridable per workspace):

| Stage | Environment | Default Guardrail | Promotion Trigger | Default Replicas |
| :---: | --- | --- | --- | :---: |
| 1 | `dev` | `sandbox` (`EMAIL_MODE=sandbox` + DNS-only `NetworkPolicy`) | Auto-deploy on green PR / merge | `1` |
| 2 | `stg` | `allowlist` (`EMAIL_MODE=allowlist` + `[STG]` subject prefix) | Auto-promote after `dev` smoke check + human blueprint stage confirmation | `1` |
| 3 | `prod` | `live` (`EMAIL_MODE=live`, fail-closed without HMAC secret) | Explicit human `ApprovalGrant` + green `VerificationScorecard` | `2` (HA) |

In `dev`, outbound notifications are suppressed both in application code and by a DNS-only `NetworkPolicy`. A `dev` webhook secret always fails authentication (`401`) if sent to `stg` or `prod`.

### Step 6 — Allowlist verification in `stg` (Staging Preview Confirmation)
Before activating the staging companion workflow, an authorized workspace admin explicitly confirms the staging preview (`POST /api/v1/pdlc/blueprints/{id}/stage` in PDLC Studio, or via CLI):

```bash
automatos pdlc blueprint stage <blueprint_id> \
  --confirm \
  --connector-action composio.gmail.gmail_send_email \
  --webhook-profile ddef_hmac \
  --allowlist ops-staging@example.com \
  --redact-field recipient_email \
  --redact-field customer_email
```

Staging blocks any non-allowlisted recipient (`blocked_allowlist`) and prefixes allowlisted test notifications with `[STG] ` so ops can verify delivery end-to-end safely.

### Step 7 — Single Unified Pre-Production Approval (`blueprint_approval@1`)
Instead of approving a PR merge, workflow activation, secret rotation, and Kubernetes rollout in four separate screens, Automatos presents **one unified `blueprint_approval@1` card** in chat and PDLC Studio. It summarizes:
- Whether the automation was turned on in staging. The card does not know whether anybody tried it there, so look at the `[STG]` test yourself first
- Whether the checks and the review of the change passed (green `VerificationScorecard`)
- Whether the app it acts in is connected with permission to act (`write_approved`)
- Which fields are hidden in the delivery receipts (`redact_fields`)
- The signed build, in words, with its full digest and commit under **Build details**

**Technical details** holds the codes: the companion workflow profile (`ddef_hmac` / `shopify_hmac`), the connector action (`$0.00` LLM cost), the permission, the raw `redact_fields`, and the target `prod` namespace and replica count.

**Independent approval (separation of duties):** Production approval (`SUBJECT_PDLC_BLUEPRINT` / `SUBJECT_PDLC_PROMOTION`) enforces both edition-level `independent_approval_lock` (`production_and_sensitive` / `all`) and workspace `PdlcApprovalSetting`. When independent approval applies, **self-approval is blocked** if the approving user:
1. Authored any commit on the PR,
2. Composed the blueprint, or
3. Staged/activated the companion workflow.

Ask a second workspace admin to open the automation with **Review approval** and click **Approve automation** (the button reads **Approve automation and deploy app** where a connected cluster runs `prod`). The card finds the signed and released build of the change itself and shows it in plain words, so nobody types its digest or commit; when there is none, it says why and what to do next. It also says whether the person who reads it may approve, and why not. **Check again** looks for the newest state, and **Build details** holds the full digest and commit. An engineer can still open **Enter the build details by hand** (or run `automatos pdlc blueprint approve-prod <blueprint_id> --image-digest sha256:... --commit-sha <40-hex> --source-run-id <run_id>`). On approval, Automatos atomically verifies the scorecard and `write_approved` connector, mints and dispatches an isolated `prod` HMAC secret through the configured secret bridge, activates the `prod` companion workflow, records a `prod` promotion, and writes signed audit events. Approving an automation that is already on renews its approval and deploys nothing.

What the approval does to the app itself depends on how its `prod` environment is deployed, and the card says which one applies:

| `prod` is deployed by | What the approval does to the app |
| --- | --- |
| A connected cluster | Puts the build into `prod` right away. |
| GitOps, with a repository set | Opens a pull request. The app changes when somebody merges it. |
| GitOps, without a repository | Nothing. To release the app there, an engineer has to add the repository to the environment. |
| Your own deployment (custom executor) | Nothing: Automatos records the promotion, and your own deployment has to bring the build there. |

The build has to belong to the change (its merged commit or its final head), and its release has to be signed, finished and checked. A release that is still under check, or held until somebody looks at it, does not count yet. An environment that needs no approval (`dev` and `stg` by default) also takes a build that is not released yet, and says so. A build that failed, was rolled back, or has a rollback asked for is refused everywhere.

### Step 8 — Production Live Rollout & Multi-Replica Shared-State Checklist
Production deploys with `replicas: 2` (high availability), a `PodDisruptionBudget`, non-root `SecurityContext`, `ResourceQuota`, and an egress `NetworkPolicy` annotated with the server-derived Automatos webhook host. On standard Kubernetes NetworkPolicy without configured `bridge_config.egress_proxy_cidrs`, public HTTPS egress permits TCP port 443; enforce strict FQDN egress via an egress proxy (`egress_proxy_cidrs`) or an FQDN-capable CNI (such as Cilium or Calico).

**Multi-replica (`replicas > 1`) shared-state checklist:**
Whenever `prod` runs more than one replica, Automatos emits an explicit guardrail in `living_spec@1` and `VerificationScorecard`. Before approving production, verify:
- [ ] **No in-memory-only deduplication:** Delivery deduplication uses shared state (Redis or PostgreSQL) or relies on Automatos's upstream `(workspace_id, start_id, delivery_key)` deduplication (`X-Ddef-Delivery-Id` / `X-Shopify-Webhook-Id`).
- [ ] **No in-memory-only counters or rate limits:** Shared operational metrics and rate-limit counters are stored outside single-pod RAM so replicas do not diverge.
- [ ] **Idempotent webhook handling:** Retrying the same event with the same delivery ID returns an idempotent `200` without sending duplicate notifications.
- [ ] **Runbook & alert hooks present:** `docs/runbook.md` and `ops/alerts.yml` are linked for `verify-traceable` readiness.

### Step 9 — Post-Deploy Compound Learnings on `change_timeline@1`
After production rollout, governed **Compound Learnings** (invariants, pitfalls, test cases, and spec deltas extracted from PR reviews and operational verification) attach directly to the **Compound Learnings** stage of `change_timeline@1`:
- **In chat (`ChangeTimelineCard`):** Shows a compact learning count badge and direct link to inspect learnings.
- **In PDLC Studio (`PdlcChangeTimeline`):** Displays clickable learning badges with kind and governance status (`merged`, `applied_to_memory`, `patch_proposed`, `pending`) so teams can review and feed verified lessons into future Context Packets.

---

## 2. Tools & Integrations — Sync from Composio & Write Elevation

### Reconciling Connections ("Sync from Composio")
If you connected an account directly in your Composio dashboard and Auto still reports *"No email app connected"*, reconcile workspace connections without leaving Automatos:
- **UI:** Open **Tools & Integrations → Your Apps** and click **Sync from Composio**.
- **CLI:** Run `automatos connections sync-composio`.
- **Chat (workspace admins only):** Auto can invoke `platform_sync_composio_connections`.

**Conservative `read_only` default:** Syncing is strictly insert-only and registers every newly reconciled connection at `scope_tier="read_only"`. Syncing **never** silently upgrades an account to `write_approved` or `full_write`.

### Guided `write_approved` OAuth Elevation
When a blueprint requires a write action (such as `composio.gmail.gmail_send_email`) and the workspace only holds a `read_only` connection:
1. Automatos detects the insufficient tier during `connect_automation` readiness or blueprint composition.
2. Auto renders an inline **`connect_app@1`** card requesting human OAuth re-authorization (`forceReauth=true`) at `scope_tier="write_approved"`, stating the exact write action being authorized.
3. Once connected and after a human approves **`blueprint_approval@1`**, the active `SUBJECT_PDLC_BLUEPRINT` `ApprovalGrant` authorizes deterministic companion workflow execution on that `write_approved` account — without granting `full_write` and without prompting per shipment.

---

## 3. Shopify PCD-Safe Connection Picker

Shopify restricts access to **Orders** and **Customer** fields under Protected Customer Data (PCD). Standard multi-tenant OAuth apps frequently fail with silent `403` errors when reading orders. In **Tools & Integrations → Shopify** (or inline in chat), Automatos guides you to choose the right path:

| Path | Best For | How It Works | PCD / GDPR Safeguard |
| --- | --- | --- | --- |
| **1. Order / Fulfilment Event Automation *(Recommended)*** | Triggering emails, ops alerts, or downstream syncs when orders/fulfilments happen | Creates a `shopify_hmac` webhook workflow; paste the trigger URL in **Shopify Admin → Settings → Notifications → Webhooks** | Automatic GDPR `redact_fields`: `customer.email`, `shipping_address`, `billing_address`, `phone` |
| **2. Full Store Admin API (Orders + Customers + Products)** | Reading or updating orders, customers, and products from one store | Create a single-store Custom App in Shopify Admin and connect its Admin API token (`shpat_...`) via `/api/shopify/custom-app-connect` | Single-store Custom Apps are exempt from Partner App PCD review; token stored encrypted |
| **3. Catalog-Only / Quick OAuth (Composio)** | Product catalog and shop metadata only | Standard Composio OAuth flow | Explicitly badged **"Products & Shop only — Orders require Webhooks or Custom App"** so merchants avoid silent `403` failures |

---

## 4. Choosing a Deploy Bridge: `gitops_pr` vs `cluster_agent`

Both bridges deploy into private k3s, EKS, or GKE clusters with **zero inbound firewall holes** and **zero `kubeconfig` stored in Automatos SaaS**:

| Dimension | `gitops_pr` (GitOps PR Release) | `cluster_agent` (Outbound Cluster Agent) |
| --- | --- | --- |
| **How deploys reach the cluster** | Automatos verifies GHCR image attestations and opens a signed GitOps manifest bump PR watched by ArgoCD or Flux | Lightweight in-cluster agent polls Automatos outbound over TLS 1.3 with Ed25519 PoP signing and applies verified manifests locally |
| **Prerequisite in cluster** | Existing ArgoCD or Flux watching a GitOps repository | Single `helm install` (no ArgoCD/Flux required) |
| **Secret delivery** | `external_secrets` (`ExternalSecret` referencing a `SecretStore`) or `sealed_secrets` (client-side public-key `SealedSecret`) — zero plaintext in Git | `cluster_agent` (`X25519` + HKDF-SHA256 + AES-256-GCM sealed box decrypted in-cluster, memory-zeroed, and purged from control-plane DB) |
| **Live rollout & auto-rollback** | Via ArgoCD/Flux reconciliation + optional HMAC-signed reconcile webhook | Built-in live rollout streaming to `change_timeline@1` and automatic rollback on failed readiness probes |
| **Isolated ephemeral sandbox checks** | External `SANDBOX_RUNNER_URL` | Opt-in `ephemeral_sandbox_check` inside dedicated default-deny `automatos-sandbox` namespace |

Choose **`gitops_pr`** if your platform team already standardizes on ArgoCD/Flux and Git-reviewed infrastructure PRs. Choose **`cluster_agent`** if you want single-command onboarding, automated per-env secret sync, and built-in rollout streaming + auto-rollback. See [Automatos Cluster Agent Runbook](./automatos-cluster-agent.md) for installation and Day-2 operations.

---

## 5. `.automatos/app.yaml` Schema & Environment Configuration

`.automatos/app.yaml` is always loaded strictly from your repository's **protected base branch** (`BaseRefFileProvider`). Validation fails closed if any secret values/tokens or arbitrary egress hosts appear in the file (egress hosts are always derived server-side from Automatos configuration).

The schema validates optional `environments` and `deploy_bridge` blocks for policy compliance; **applying** environments and deploy bridges to a connected PDLC app is performed explicitly via the PDLC Environments API (`POST /api/v1/pdlc/apps/{app_id}/environments/preset`), PDLC Studio, or the CLI commands below (app auto-detection does not silently overwrite live environment or bridge bindings):

```yaml
version: 1
check: "pytest -q"

environments:
  preset: "three_stage_k8s"        # three_stage_k8s (default) | single_stage | custom
  stages:
    - name: "dev"
      namespace: "acme-dev"
      guardrail_mode: "sandbox"    # sandbox | allowlist | live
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
  mode: "gitops_pr"                # gitops_pr | cluster_agent
  gitops_repository: "acme/infra-gitops"
  gitops_branch: "main"
  secret_sync: "external_secrets"  # external_secrets | sealed_secrets | cluster_agent
  cluster_slug: null               # set to "<cluster-slug>" when mode == "cluster_agent"
```

### Quick CLI Inspection & Operations

```bash
# List app environments and verify 3-stage preset
automatos pdlc envs list <app_id>
automatos pdlc envs apply-preset <app_id> --preset three_stage_k8s

# Inspect unified Change Timeline from the terminal
automatos pdlc timeline <run_id>

# Inspect an Automation Blueprint and its approval readiness
automatos pdlc blueprint show <blueprint_id>
```
