# PRD-327: Unified Deploy Targets Abstraction & AWS Amplify V1 Provider

**Status:** Approved (Decisions D1–D5 locked by Dave in 5-round `/grill-me`, 30 Dec 2026; empirically validated by `EXP-071` on AWS `eu-north-1`; refined via Hydrogen adversarial codebase audit). Serves `IDEA-078` (and extends `IDEA-071` / `PRD-322` & `PRD-326`).
**Owner:** Dave (daarthur) · **Reviewer:** Gerard Kavanagh
**Type:** PDLC Control-Plane Abstraction + Cloud Hosting Deploy Target (`aws_amplify_hosting`) + UI/CLI Unification
**Repo:** `AutomatosAI/automatos-ai` (building on `origin/main @ 1551f905b`)
**Builds on:** PRD-181 (`ApprovalGrant`), PRD-277 (Edition capabilities & safe HTTP methods), PRD-291 (Core sidebar menu), PRD-299 (Route/action/CLI parity), PRD-313 (Signed audit trail), PRD-320 (Workflow Engine), PRD-321 (PDLC: From Ticket to Release), PRD-322 (Zero-to-Site onboarding, `ConnectionTypeSpec`, `setup_connection@1`, `google_firebase_hosting`), PRD-326 (Non-Techie PDLC Concierge & Outbound Kubernetes Cluster Agent)

---

## 1. Problem & Capability Audit (`origin/main @ 1551f905b`)

After `PRD-322` (Google Firebase Hosting) and `PRD-326` (Outbound Kubernetes Cluster Agent), Automatos has two disconnected deployment abstractions:

| Area | Current state at `1551f905b` | Concrete gap |
| --- | --- | --- |
| **Hardcoded hosting provider** | `google_firebase_hosting` is hardcoded across `orchestrator/services/onboarding/goal_prerequisites.py`, `orchestrator/services/pdlc/deploy_checks.py`, `orchestrator/services/pdlc/zero_to_site.py`, `orchestrator/modules/tools/discovery/card_question_site.py`, `actions_setup_cards.py`, `actions_zero_to_site.py`, `orchestrator/core/credentials/tester.py`, `orchestrator/core/credentials/service.py`, `orchestrator/api/credentials.py`, and `orchestrator/api/credentials_guided_setup.py`. | Adding AWS Amplify, Cloudflare Pages, or Vercel requires branching every onboarding check, workflow deploy step, credential tester, redactor, and zero-to-site bootstrap path. |
| **Split UX ("Clusters" vs "Deploy targets")** | PDLC Studio exposes a separate **Clusters** tab & sidebar sub-item (`/pdlc/clusters` rendering `<PdlcAppsView initialTab="clusters" />` inside `<PdlcGate>`) exclusively for `PdlcClusterAgent`, while Firebase Hosting lives under `/tools` → Deploy targets (`useUnifiedConnections`). | Builders must learn two mental models for what is conceptually one entity: **a Deploy Target** bound to an app's `dev` / `stg` / `prod` environments. |
| **No AWS quick-start deploy target** | `boto3==1.43.114` is already locked in `orchestrator/requirements.lock`, yet no AWS hosting provider exists. | AWS builders lack a \$0 free-tier quick-start deploy target equivalent to Firebase Spark, despite AWS Amplify's flat-rate **Basic (\$0/mo)** plan (overages off by default) and pure HTTPS zero-S3 `CreateDeployment` API (`EXP-071`). |

---

## 2. Locked Design Decisions (`D1`–`D5`, 30 Dec 2026)

- **D1 — Unified Façade Over Existing Tables (Zero Destructive Migrations):** Build a `DeployTargetProvider` protocol + registry + `/api/v1/pdlc/deploy-targets` façade over existing tables (`credentials` for cloud hosting targets, `pdlc_cluster_agents` for outbound Kubernetes Cluster Agents). Zero Alembic migrations required, zero downtime for existing `ddef-k3s` clusters, preserving vault-encrypted credentials vs Ed25519/X25519 agent crypto separation.
- **D2 — Unified Navigation (`Clusters` → `Deploy Targets`):** Rename PDLC's sidebar sub-item & tab from **Clusters** (`/pdlc/clusters`) to **Deploy Targets** (`/pdlc/targets`), keeping `/pdlc/clusters` as a backwards-compatible redirect. Preserve all Kubernetes Day-2 operations (Helm install snippet, key rotation, namespace allowlist, sealed secret sync, sandbox checks) inside the Kubernetes target's detail panel. Update **Tools & Integrations → Deploy targets** (`frontend/components/tools/deploy-targets-section.tsx`) to merge `/api/v1/pdlc/deploy-targets` into the `deploy_target` view while keeping `useUnifiedConnections` intact for all other capability filters (`all`, `actions`, `data_source`, `sandbox`, `observability`, `channel`).
- **D3 — AWS Amplify Dual-Auth (Parallel to Firebase):**
  - **Primary (SaaS / Enterprise):** Cross-Account IAM Role (`sts:AssumeRole` + unpredictable HMAC-SHA256 workspace `sts:ExternalId`) with a **1-click AWS CloudFormation Quick-Create** button when `AUTOMATOS_AWS_CFN_TEMPLATE_URL` (strictly validated `https://...s3...amazonaws.com/...` URL, required by AWS Console) and `AUTOMATOS_AWS_PRINCIPAL_ARN` are configured, plus downloadable CFN YAML / copyable `aws cloudformation deploy` CLI snippet for local installs.
  - **Fallback (Local / Solo):** Scoped IAM Access Key + Secret (zero `s3:*` permissions — only the 5 Amplify actions on the pinned App ARN).
- **D4 — Immutable Target Pinning & All-in-One CloudFormation Bootstrap:** Immutably pin `region`, `app_id`, `preview_branch` (default `preview`), and `live_branch` (default `main`) on the workspace credential (no runtime `app_id` override; updating target coordinates requires re-validation and invalidates prior unpromoted approvals). Ship a single CloudFormation template (`deploy/cloudformation/automatos-amplify-deploy-target.yaml`) that creates `AWS::Amplify::App` + `preview`/`main` branches + least-privilege `AWS::IAM::Role` scoped to `!GetAtt AmplifyApp.Arn` in one click, while also supporting **Bring Existing App ID** via a CloudFormation `Condition`.
- **D5 — Two-Wave Scope:**
  - **Wave 1:** Generic `DeployTargetProvider` registry, remove hardcoded `google_firebase_hosting` checks, unify PDLC `Clusters` → `Deploy Targets` (`/pdlc/targets` + redirect), Auto concierge tool parity (`platform_pdlc_list_deploy_targets`), and CLI `automatos pdlc targets list`.
  - **Wave 2:** `aws_amplify_hosting` V1 provider (`boto3.client('amplify')` zero-S3 `CreateDeployment` preview → approval → exact SHA-256 live promote, dual-auth, all-in-one CFN template + Quick-Create builder, SCP-aware region probe, `credential_types_seed.json` + `ConnectionTypeSpec` lockstep registration, and copyable custom-domain CNAME helper).
  - **Explicitly Deferred (V2 / Follow-ons):** `amplifygen3` Next.js SSR + serverless PostgreSQL 17 (pending GA in standard `botocore`/CLI), automatic Cloudflare `dns:write` CNAME wiring, and `cloudflare_pages` provider.

---

## 3. Wave 1 — Unified Deploy Targets Abstraction (`US-101`–`US-105`)

### US-101: Generic `DeployTargetProvider` Protocol & Registry
- Create `orchestrator/services/deploy_targets/protocol.py` defining:
  - `DeployTargetKind` (`"cloud_hosting"` | `"cluster_agent"`)
  - `DeployTargetSummary` (unified DTO: `id`, `provider`, `kind`, `name`, `status`, `region_or_location`, `url_or_endpoint`, `capabilities`, `metadata`, `created_at`, `updated_at`)
  - `PreviewDeployOutput` (`provider`, `target_ref`, `channel_or_branch`, `version_ref`, `preview_url`, `release_ref`, `file_count`, `uploaded_count`, `content_manifest_sha256`)
  - `LivePromoteOutput` (`provider`, `target_ref`, `version_ref`, `live_url`, `release_ref`)
  - `DeployTargetProvider` protocol (`provider_id`, `display_name`, `kind`, `supports_static_bundle`, `validate_credential`, `deploy_preview`, `promote_live`, `summarize_credential`).
- Create `orchestrator/services/deploy_targets/registry.py` registering providers and exposing:
  - `get_hosting_provider(provider_id)`, `list_hosting_provider_ids()`, `is_hosting_provider(provider_id)`, `list_provider_descriptors()`
  - `list_workspace_deploy_targets(db, workspace_id)` returning unified `DeployTargetSummary` rows across **all** active hosting `Credential` rows AND `PdlcClusterAgent` rows in one sorted list (workspace-scoped strictly by `workspace_id`).
- Wrap existing `firebase_hosting.py` in `orchestrator/services/deploy_targets/firebase_provider.py` (zero behavioral regression to `EXP-058` / `PRD-322` tests).

### US-102: Remove Hardcoded `google_firebase_hosting` Checks
- Refactor `orchestrator/services/onboarding/goal_prerequisites.py`: check any active credential whose `CredentialType.name` is in `list_hosting_provider_ids()` (defaulting onboarding setup card suggestions to connected/available hosting providers).
- Refactor `orchestrator/services/pdlc/deploy_checks.py`: dispatch `pdlc.deploy-preview` and `pdlc.promote-live` via `get_hosting_provider(cred_type_name)` instead of rejecting non-Firebase credentials. Preserve mandatory `ApprovalGrant` (`SUBJECT_WORKFLOW_STEP`) → `PromotionApproval` verification before any outbound live promote call.
- Refactor `orchestrator/services/pdlc/zero_to_site.py`, `orchestrator/modules/tools/discovery/card_question_site.py` (`_credential_label`), `actions_setup_cards.py`, and `actions_zero_to_site.py`: accept any active registered hosting provider credential for `deploy_credential_id` and record the actual `deploy_provider` on the registered `PdlcApp` (keeping existing Firebase defaults untouched).

### US-103: Unified API Endpoint & Auto Concierge Parity
- Add `orchestrator/api/pdlc_deploy_targets.py` (registered in `orchestrator/main.py`):
  - Enforces `require_a_person` (matching `pdlc_clusters.py` and `core/security/server_key_excluded.py`), `is_pdlc_enabled(db, ctx.workspace_id)`, and `playbooks:read` (for reads) / `workspace:manage` (for probes/mutations).
  - `GET /api/v1/pdlc/deploy-targets` — workspace-scoped list of all connected deploy targets (`cloud_hosting` + `cluster_agent`) with filters (`?provider=...`, `?kind=...`) and available provider catalog metadata.
  - `POST /api/v1/pdlc/deploy-targets/{target_id}/probe` — live connectivity probe delegating to the target's provider (or returning cluster agent heartbeat status for `cluster_agent`).
- Add Auto concierge read tool `platform_pdlc_list_deploy_targets` in `orchestrator/modules/tools/discovery/actions_pdlc_concierge.py` and wire across `handlers_pdlc_concierge.py`, `core/security/server_key_excluded.py` (`A_PERSON_ONLY`), `room_reads.py`, `driver_aware_actions.py`, `consumers/chatbot/auto.py`, `intent_classifier.py`, and `core/seeds/utterances/pdlc.yaml` (keeping `platform_pdlc_list_clusters` as a backwards-compatible alias).

### US-104: PDLC Sidebar & UI Unification (`Clusters` → `Deploy Targets`)
- Update `orchestrator/services/core_menu/entries.py`: rename PDLC child to `sub_entry(PDLC_ID, "targets", "Deploy Targets", f"{PDLC_HREF}/targets")` (updating description to `"Apps, change proofs, deploy targets & learnings"`), and update `orchestrator/tests/test_prd326_pdlc_menu.py` in lockstep.
- Add `frontend/app/pdlc/targets/page.tsx` rendering `<PdlcGate>{(status) => <PdlcAppsView moduleStatus={status} initialTab="targets" />}</PdlcGate>` and update `frontend/app/pdlc/clusters/page.tsx` to redirect cleanly to `/pdlc/targets`.
- Build `frontend/components/pdlc/pdlc-deploy-targets-panel.tsx` (strictly ≤ 150 lines per component, extracting sub-components cleanly):
  - Filter pills (`All`, `Cloud Hosting`, `Kubernetes Clusters`)
  - Unified target cards showing provider badge, status pill (`online` / `active` / `pending` / `offline`), region/endpoint, and quick actions (`Test connection`, and for K8s clusters the full Day-2 ops panel: Helm install, rotate key, revoke, sealed secret sync, sandbox check)
  - Quick Connect actions (`Connect Private Cluster`, `Connect Firebase Hosting`, and in Wave 2 `Connect AWS Amplify`)
- Update `frontend/components/tools/deploy-targets-section.tsx` to merge `/api/v1/pdlc/deploy-targets` (Cluster Agents + cloud hosting) into the `deploy_target` section/view while preserving `useUnifiedConnections` for all other capability filters.

### US-105: CLI Parity (`automatos pdlc targets`)
- Add `automatos pdlc targets list` and `automatos pdlc targets probe <id>` in `clients/automatos-cli/src/automatos_cli/commands/pdlc.py` (or a dedicated `pdlc_targets.py` sub-module), keeping existing `automatos pdlc cluster` commands (`pdlc_clusters.py`) fully intact as backwards-compatible aliases.

---

## 4. Wave 2 — `aws_amplify_hosting` V1 Provider (`US-201`–`US-205`)

### US-201: Errors, Validators, Secret Scrubbing & SCP-Aware Diagnostics
- Create `orchestrator/services/deploy_targets/aws_amplify_errors.py`:
  - Strict regex validators: `AWS_REGION_RE`, `AMPLIFY_APP_ID_RE` (`^[a-z0-9]{8,24}$`), `AMPLIFY_BRANCH_RE`, `AWS_ROLE_ARN_RE` (`^arn:aws(?:-[a-z]+)?:iam::\d{12}:role/[\w+=,.@/-]{1,512}$`), `AWS_EXTERNAL_ID_RE`, `AWS_ACCESS_KEY_ID_RE` (`^(?:AKIA|ASIA)[A-Z0-9]{16}$`), `DOMAIN_NAME_RE`.
  - `scrub_aws_secret_text()` redacting AWS access keys, session tokens, secret keys, and presigned `X-Amz-Signature` query params from every error message and audit log.
  - `translate_aws_error()` translating `AccessDeniedException` (explicitly detecting AWS Organizations SCP denials and surfacing the blocked region!), `NotFoundException` (missing App ID or branch), `LimitExceededException`, and `InvalidClientTokenId` into clear non-techie recovery steps.

### US-202: Dual-Auth (`AssumeRole` + HMAC `ExternalId` & Scoped IAM Keys) + CloudFormation Template
- Ship `deploy/cloudformation/automatos-amplify-deploy-target.yaml`:
  - Parameters: `AutomatosPrincipalArn`, `ExternalId`, `ExistingAppId` (optional — empty creates a new `AWS::Amplify::App` + `preview` & `main` branches with SPA rewrite rules), `AppName`, `PreviewBranchName` (default `preview`), `LiveBranchName` (default `main`).
  - Condition `CreateNewApp` (`!Equals [!Ref ExistingAppId, ""]`).
  - Creates `AWS::IAM::Role` with mandatory `sts:ExternalId` trust condition and inline policy permitting **strictly 5 Amplify actions** (`amplify:GetApp`, `amplify:GetBranch`, `amplify:CreateDeployment`, `amplify:StartDeployment`, `amplify:GetJob`) scoped to the single App ARN and its two branches — **zero `s3:*` permissions**.
  - Outputs: `DeployRoleArn`, `AmplifyAppId`, `PreviewUrl`, `LiveUrl`, `AwsRegion`.
- Create `orchestrator/services/deploy_targets/aws_amplify_auth.py`:
  - `derive_workspace_external_id(workspace_id)`: computes an unpredictable per-workspace `ExternalId` via `HMAC-SHA256(server_secret, f"aws-amplify-ext-v1:{workspace_id}")` (never exposing raw `workspace_id` alone as a guessable token).
  - `resolve_amplify_session_credentials(cred_data, workspace_id)`:
    - `auth_mode == "assume_role"`: validates `role_arn` + enforces the server-derived `external_id` for `workspace_id`, calls `boto3.client("sts", region_name=region).assume_role(RoleArn=..., RoleSessionName=..., ExternalId=..., DurationSeconds=900)`.
    - `auth_mode == "iam_keys"`: validates `access_key_id` + `secret_access_key` and returns scoped boto3 credentials.
  - `build_cfn_quick_create_url(region, external_id, app_name, existing_app_id=None)`: builds an AWS Console `quickcreate` URL **only** when `AUTOMATOS_AWS_CFN_TEMPLATE_URL` (strictly validated as an `https://` Amazon S3 URL on `*.amazonaws.com`) and `AUTOMATOS_AWS_PRINCIPAL_ARN` are configured on the server; otherwise returns `quick_create_available=False` alongside the downloadable YAML endpoint + `aws cloudformation deploy` CLI snippet.
  - Expose `GET /api/v1/pdlc/deploy-targets/aws-amplify/setup-meta` (guarded by `require_a_person` + `is_pdlc_enabled` + `workspace:manage`) returning Quick-Create availability, workspace `external_id`, downloadable YAML, and CLI snippet (zero secrets leaked).

### US-203: Pure HTTPS Zero-S3 Amplify Executor & Lockstep Connection Registration
- Create `orchestrator/services/deploy_targets/aws_amplify_hosting.py`:
  - Deterministic zip builder (`ZIP_DEFLATED`, fixed timestamp `(2026, 1, 1, 0, 0, 0)`, normalized safe POSIX paths rejecting `..`/symlinks/oversize files, bounded to `MAX_DEPLOY_FILES=200`, `MAX_SINGLE_FILE_BYTES=5 MiB`, `MAX_TOTAL_DEPLOY_BYTES=20 MiB`) computing `content_manifest_sha256`.
  - **DNS-pinned SSRF-safe presigned upload:** Strictly validates `zipUploadUrl` (`https`, host ending in `.amazonaws.com`, zero redirects escaping allowlist) and executes HTTP `PUT` through the DNS-pinned `web_access` client (matching `firebase_auth.send_pinned_google_request`) so private/link-local/metadata IPs are impossible.
  - `deploy_preview(...)`: calls `create_deployment(appId, branchName=preview_branch)` → DNS-pinned `PUT zipUploadUrl` → `start_deployment(appId, branchName, jobId)` → polls `get_job` (bounded timeout) → returns `PreviewDeployOutput` with `https://{preview_branch}.{app_id}.amplifyapp.com/` and `content_manifest_sha256`.
  - `promote_live(...)`: **fails closed** unless `PromotionApproval` (derived from `ApprovalGrant` `SUBJECT_WORKFLOW_STEP`) matches `(approved=True, grant_id non-empty, workspace_id == expected_workspace_id)` AND verifies the bundle's `content_manifest_sha256` matches the exact approved `expected_manifest_sha256` before deploying to `live_branch`.
  - `validate_credential(...)`: runs `get_app` + `get_branch` on pinned `region`/`app_id`/`preview_branch`/`live_branch`, returning clear SCP/IAM/branch diagnostics.
  - `get_custom_domain_cnames(...)`: optional helper calling `get_domain_association` (or `create_domain_association` on explicit admin action) to return copyable ACM verification + subdomain CNAME rows.
- Lockstep registration (satisfying `test_prd322_w1_connection_specs_contract.py`):
  - Add `aws_amplify_hosting` to `orchestrator/core/credentials/connection_specs.py` (`CONNECTION_TYPE_SPECS` + `SetupManifest` — auto-picked up by `orchestrator/modules/tools/execution/setup_card.py:setup_manifests_map()`)
  - Add `aws_amplify_hosting` to `orchestrator/core/database/credential_types_seed.json`
  - Add `aws_amplify_hosting` to `REAL_TESTABLE_TYPES` + `_test_aws_amplify_hosting` in `orchestrator/core/credentials/tester.py`
  - Add `secret_access_key` redaction & protected field rules in `orchestrator/core/credentials/service.py` and `orchestrator/api/credentials.py` (`_redact_credential_data`), plus field validation in `orchestrator/api/credentials_guided_setup.py`
  - Register `AwsAmplifyHostingProvider` in `DeployTargetRegistry`.

### US-204: Frontend `AwsAmplifySetupSection` & Custom-Domain CNAME Helper
- Add AWS Amplify Console & CloudFormation Quick-Create hosts to `ALLOWED_DEEP_LINK_URLS` in `frontend/components/onboarding/setup-connection-card.tsx` so `isAllowedSetupDeepLink()` admits them strictly.
- Create `frontend/components/onboarding/aws-amplify-setup-section.tsx` rendered inside `SetupConnectionCard` when `credentialType === 'aws_amplify_hosting'`:
  - Fetches `/api/v1/pdlc/deploy-targets/aws-amplify/setup-meta`
  - Shows **1-click "Launch CloudFormation Stack in AWS"** button when S3 template URL is configured, OR downloadable YAML + copyable `aws cloudformation deploy` snippet for local installs
  - Clean toggle between **Cross-Account IAM Role (Recommended)** (`role_arn`, `region`, `app_id`) and **Scoped IAM Access Keys (Local fallback)** (`access_key_id`, `secret_access_key`, `region`, `app_id`)
  - Explicit AWS Region selector (highlighting SCP-friendly region guidance)
- Add **Connect AWS Amplify** CTA in `PdlcDeployTargetsPanel` and `DeployTargetsSection`, plus a copyable CNAME table inside the Amplify target card when custom domain metadata is present.

### US-205: Security, Regression & Live Verification Suite
- Backend unit + security tests:
  - `test_prd327_w1_deploy_targets.py`: registry dispatch, removal of Firebase hardcoding across `goal_prerequisites`/`deploy_checks`/`zero_to_site`/`card_question_site`, unified `/api/v1/pdlc/deploy-targets` workspace isolation + `require_a_person` + `is_pdlc_enabled`, updated `test_prd326_pdlc_menu.py` (`Deploy Targets` at `/pdlc/targets`), Auto tool `platform_pdlc_list_deploy_targets`.
  - `test_prd327_w2_aws_amplify.py`: validator/scrubber tests, DNS-pinned SSRF rejection on spoofed `zipUploadUrl`, `PromotionApproval` + SHA-256 mismatch fail-closed tests, `AssumeRole` + HMAC `ExternalId` enforcement, SCP `AccessDeniedException` translation, CloudFormation Quick-Create S3-URL enforcement, `credential_types_seed.json` & `test_prd322_w1_connection_specs_contract.py` parity, secret redaction on credential read, custom-domain CNAME parsing.
- Frontend Vitest tests:
  - Unified `PdlcDeployTargetsPanel` rendering Firebase + Amplify + K8s Cluster Agent cards, filter tabs, K8s Day-2 drawer preservation, `/pdlc/clusters` redirect, `DeployTargetsSection` merging Cluster Agents without breaking `useUnifiedConnections` tabs, and `AwsAmplifySetupSection` dual-auth + Quick-Create rendering.
- CLI tests: `automatos pdlc targets list` + `automatos pdlc cluster` alias parity.

---

## 5. Non-Functional & Security Invariants

1. **Zero destructive schema migrations:** Wave 1 and Wave 2 introduce zero Alembic migrations (`credentials` + `pdlc_cluster_agents` remain intact; `aws_amplify_hosting` is seeded via `credential_types_seed.json`).
2. **Strict tenant & target pinning:** `workspace_id` isolation + `require_a_person` + `is_pdlc_enabled` on every route; `region`, `app_id`, `preview_branch`, and `live_branch` are locked to the stored credential (never overridable by LLM prompt or request payload).
3. **Confused-deputy defense:** Every Cross-Account `AssumeRole` call enforces an unpredictable server-derived HMAC-SHA256 `sts:ExternalId` bound to `workspace_id`; CloudFormation template enforces `StringEquals: { sts:ExternalId }`.
4. **SSRF & secret hygiene:** `zipUploadUrl` is restricted to HTTPS `*.amazonaws.com` hosts with DNS-pinned egress (`web_access`); AWS secrets, session tokens, and `X-Amz-Signature` parameters are scrubbed from all logs, exceptions, credential reads, and audit entries.
5. **Code-shape hygiene:** Every new/modified frontend component ≤ 150 lines, backend module ≤ 500 lines, function ≤ 60 lines (`check-changed-lines-eslint.js` = 0 errors, `ruff` = 0 errors).
