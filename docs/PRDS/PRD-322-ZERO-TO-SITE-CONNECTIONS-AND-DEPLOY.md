# PRD-322: Zero-to-Site — Unified Connection Manifest, Hosting Deploy Target, and Conversational PDLC Bootstrap

**Status:** Decisions locked (`D1`–`D6`, Dave `/grill-me`, 27 Dec 2026). Code audited at `origin/main @ bee173d37`. Serves `IDEA-070` (Wave 1), `IDEA-071`, and `IDEA-072`.
**Owner:** Dave (daarthur) · **Reviewer:** Gerard Kavanagh
**Type:** Core connections spine + deploy-target connector + lightweight PDLC starter profile.
**Repo:** `automatos-ai`
**Builds on:** PRD-286 (Tools in one place), PRD-287 (model key card), PRD-295 (in-boundary connectors), PRD-315 (five page rules), PRD-318 (Connections journey), PRD-320 (Workflows), PRD-321 (PDLC), Tracks A–D (`#2203`–`#2206`)

---

## 1. The problem

A person signs up for a brand-new Automatos account and tells Auto: *"Help me connect my AI key, connect GitHub, hook up free Google hosting, and publish a draft website with my approval before it goes live."*

Most of the engine already exists — `platform_show_key_card` (`PRD-287`), Composio + native `github_app` connections, `setup_connection@1` zero-secret guided setup (`#2204`), workflows (`PRD-320`), PDLC (`PRD-321`), and 3-layer configurable approval independence (`#2203`) — yet the journey stalls at three seams:

1. **Fragmented connection registration (`IDEA-070`):** External connections are split across 9 bespoke backend silos and drifting registries. `core/credentials/type_uses.py` omits `docker_sandboxes`, `cloudflare_sandbox`, and `jira_api_token` from `setup_card.py` and `credential_types_seed.json`, hiding them from `Settings → Credentials`. Every new connector (such as a hosting provider) must be hand-wired across 4+ files, and `/tools` has no unified capability view (`Deploy Targets`, `Sandboxes`, `Actions`, `Data Sources`).
2. **No lightweight hosting / deploy-target connector (`IDEA-071`):** Coding sandboxes (`#2205`) are ephemeral build containers, not live hosting targets. `PRD-321`'s only release path (`release-a-build.yaml`) requires an enterprise `ChangeExecutor` (`PRD-316`) and a Cosign/Fulcio signed container digest. There is no `$0` free-tier hosting connector (Google Firebase Hosting) that publishes a preview URL and promotes the exact approved version to live.
3. **No conversational Zero-to-Site chain or SaaS zero-sandbox PDLC path (`IDEA-072`):**
   - After saving a BYOK key on a trial SaaS workspace, `move_auto_after_key()` intentionally returns `CODE_CAN_RUN` and leaves Auto on the trial model with no switch offer.
   - Hosted SaaS disables local Docker (`allowed_sandbox_drivers == ()`), so PDLC cannot build a simple static/draft site without forcing the user to set up an external Docker host first.
   - Unconfigured fresh workspaces have no `pdlc_approval_settings` row, causing `resolve_slot_independence()` to fail-closed (`asker_may=False`) and deadlock a solo user on live approval.
   - Auto has no server-driven prerequisite chain or conversational repo + `PdlcApp` bootstrap (without hand-authoring `.automatos/app.yaml`).

---

## 2. What people get

A brand-new workspace goes from Turn 1 to a live, human-approved website **entirely in chat**, on the exact same production connection, workflow, and approval spine that scales up to regulated enterprise PDLC:

1. **Add an LLM key in chat:** Auto shows `platform_show_key_card` (zero secrets in chat), then offers a 1-click switch of Auto's default model to the newly unlocked provider.
2. **Connect GitHub & pick or create a repo:** Edition-smart connect (1-click Composio OAuth on SaaS; native `github_app` on Enterprise/self-hosted), followed by picking an existing repo or creating a new private repo and registering a `PdlcApp` automatically (`.automatos/app.yaml` committed in the draft PR).
3. **Connect Google Firebase Hosting (`$0` Spark tier):** Inline `setup_connection@1` card supporting **both** Service Account JSON (`roles/firebasehosting.admin`, zero OAuth app review, Enterprise Vault-Ref compatible) and Google OAuth 2.0 PKCE browser sign-in (when configured), backed by pure HTTPS Firebase Hosting REST API v1beta1 (zero CLI, zero Docker).
4. **Draft → Preview URL → Approval Card → Live URL:** Built-in `draft-site-to-deploy` workflow runs in zero-sandbox mode (`sandbox_mode: none`), opens a draft PR, publishes a live Firebase Hosting preview URL, posts the preview link + inline Approval Card in chat, and promotes **the exact immutable previewed version** to live production upon approval.

---

## 3. Evidence from engineering spikes (`EXP-053`–`EXP-060`)

All eight validation spikes passed (`met: yes`) against `origin/main @ bee173d37`, live PostgreSQL 16, and a live `$0` Spark Firebase Hosting project (`ddef-studios-9ec27`):

- **`EXP-053` (9/9 pytest):** Read-only `GET /api/v1/connections` projected all 9 silos (15 records) in **1 HTTP request** at **4.33 ms p95** (target `<= 150 ms`), 9 SQL queries (`saas`) / 8 (`enterprise`, Composio cleanly skipped), with 1-click local Cluster Prometheus auto-detection and PRD-318 D8/D12 role redaction.
- **`EXP-056` (7/7 pytest):** AST audit across 15 backend consumer sites confirmed exact drift (7 unseeded consumer types; 3/4 `setup_card.py` types hidden from `Settings → Credentials`; `test_prd318_us303_credential_type_uses.py` missed them due to `if match in seed_names`). Single 38-spec `ConnectionTypeSpec` table preserved exact PRD-318 pruning (`372`/`367` pruned) while mutation-tested CI gate deterministically caught drift.
- **`EXP-058` (26/26 pytest + live `$0` Spark proof on `ddef-studios-9ec27`):** Pure-`cryptography` RS256 + Firebase Hosting REST v1beta1 deployed a preview channel (`https://ddef-studios-9ec27--exp058-smoke-4r8pp0sr.web.app`) in **9.46 s** (HTTP 200 in 241 ms) and promoted exact version `dbe3907676b975b4` to `https://ddef-studios-9ec27.web.app` in **1.19 s** (HTTP 200 in 202 ms). Caught **three critical live-API facts**:
  1. Google blocks programmatic `:addFirebase` (`403 PERMISSION_DENIED`) until Firebase ToS is accepted once in `https://console.firebase.google.com/` (`test_connection` must translate `404 NOT_FOUND` to `FIREBASE_NOT_INITIALIZED` with that link).
  2. REST v1beta1 `ServingConfig.Rewrite` uses **`"path"`** (`{"glob": "**", "path": "/index.html"}`), NOT CLI `"destination"` (`400 INVALID_ARGUMENT`).
  3. Releasing to a missing preview channel returns **`HTTP 400`** (`"doesn't exist"`), NOT `404`, and existing-channel releases omit `.url` (must `GET /sites/{site}/channels/{channel}` to read the randomized preview URL).
- **`EXP-060` (7/7 real-Postgres pytest, 0 leaked rows across 190 tables):** Proved the full 5-step SaaS (`allowed_sandbox_drivers == ()`) journey with 0 manual YAML, 0 raw secrets in `Message.parts`, and 100% reload idempotency. Caught two critical `origin/main` behaviours:
  1. Unconfigured `pdlc_approval_settings` (`is_default=True`) causes `resolve_slot_independence()` to fail-closed (`asker_may=False`) for solo owners unless starter bootstrap explicitly configures `requester_may_approve` / `PdlcApprovalSetting(policy="flexible")` for non-regulated workspaces (Enterprise Layer 1 lock still overrides fail-closed).
  2. `move_auto_after_key()` skips moving Auto while trial credits remain active (`CODE_CAN_RUN`), requiring an explicit 1-click `suggested_default_model` offer.

---

## 4. Locked decisions (Dave `/grill-me`, 27 Dec 2026)

| ID | Decision |
| --- | --- |
| **D1** | **Scope:** Build the thinnest-slice demo wave in 3 sequential PRs: **Wave 1 (`IDEA-070` W1)** → **Wave 2 (`IDEA-071` Firebase Hosting)** → **Wave 3 (`IDEA-072` Zero-to-Site PDLC & chain)**. Defer OKF v0.3 (`EXP-054`), Channels migration (`EXP-055`), unified Policy Facade (`EXP-057`), and Cloud Run (`EXP-059`) to follow-up waves. |
| **D2** | **Wave 1 `/tools` UI:** Additive — ship `ConnectionTypeSpec`, `GET /api/v1/connections`, seed/`type_uses` drift fixes, and a unified Domain Category / Capability filter + Deploy Targets section on `/tools` while keeping the 4 PRD-315 folded developer blocks intact (zero regression to PRD-315 tests). |
| **D3** | **Firebase Hosting auth:** Support **both** Service Account JSON (`roles/firebasehosting.admin`, pure-`cryptography` RS256 + Enterprise Vault-Ref ARN/URI) **and** Google OAuth 2.0 PKCE browser redirect (reusing `core/credentials/drivers/oauth2_pkce.py` + `api/connectors_oauth.py`, offered automatically when `GOOGLE_FIREBASE_OAUTH_CLIENT_ID` is configured and falling back cleanly to Service Account JSON when unset). |
| **D4** | **GitHub bootstrap:** Edition-smart (1-click Composio GitHub OAuth on SaaS when Composio is enabled; native `github_app` on Enterprise/self-hosted) + let the user pick an existing repo OR create a new private repo, auto-registering `PdlcApp` and committing `.automatos/app.yaml` in the initial draft PR. |
| **D5** | **Solo vs team approval policy:** Starter `draft-site-to-deploy` workflow sets `requester_may_approve: true` (and persists `PdlcApprovalSetting(policy="flexible")` if unconfigured on non-regulated workspaces, explicitly stated in chat), while regulated workspaces and Enterprise Layer 1 (`ENTERPRISE_LOCK_INDEPENDENT_APPROVAL`) remain strictly fail-closed. |
| **D6** | **Post-BYOK & Turn-0:** Show an explicit 1-click **"Switch Auto to `<provider/model>`?"** offer after BYOK key save on trial SaaS; defer fresh local Turn-0 static key card to a follow-up wave. |

---

## 5. Architecture & wave breakdown

Each wave lands as one clean, self-contained PR in `AutomatosAI/automatos-ai`, reviewed locally by adversarial AppSec + SRE reviewers to `APPROVED` before push, with full CI green and CodeRabbit resolved before merge.

### Wave 1 — Unified Connection Manifest & Read Projection (`IDEA-070` Wave 1)

**Goal:** Establish one source of truth for connection/credential types and one read-only unified connections endpoint so every new integration (starting with Firebase Hosting in Wave 2) plugs into `/tools`, Vault, and chat automatically without drift.

| Story | Deliverable | Key Files |
| --- | --- | --- |
| **US-101** | **Single `ConnectionTypeSpec` registry & drift fix:** Create `orchestrator/core/credentials/connection_specs.py` holding the declarative `ConnectionTypeSpec` table (`id`, `domain_category`, `provider_kind`, `capabilities`, `edition_gate`, `use_group`, optional `setup_manifest`, `supports_vault_ref`). Generate `type_uses.USE_GROUPS` and `setup_card.SETUP_MANIFESTS` + `_ALIASES` from it. Seed missing active consumer types (`docker_sandboxes`, `cloudflare_sandbox`, `jira_api_token`) in `credential_types_seed.json`. Make `orchestrator/modules/tools/__init__.py` lazy so importing `setup_card`/`key_card` does not require Postgres env vars. | `orchestrator/core/credentials/connection_specs.py` *(new)*, `orchestrator/core/credentials/type_uses.py`, `orchestrator/modules/tools/execution/setup_card.py`, `orchestrator/core/database/credential_types_seed.json`, `orchestrator/modules/tools/__init__.py` |
| **US-102** | **CI drift contract gate:** Update `test_prd318_us303_credential_type_uses.py` (removing the `if match in seed_names` blind spot for explicit consumers) and add `tests/test_prd322_w1_connection_specs_contract.py` verifying 100% consumer coverage, exact PRD-318 unused-type pruning (`>= 365` pruned), and mutation-tested failure on unregistered types. | `orchestrator/tests/test_prd318_us303_credential_type_uses.py`, `orchestrator/tests/test_prd322_w1_connection_specs_contract.py` *(new)* |
| **US-103** | **Read-only `GET /api/v1/connections` projection:** Project all 9 non-LLM silos (`composio_connections`, `cloud_sync_config`, `workspace_tool_config:partner`, `workspace_tool_config:mcp`, `telemetry_datasources`, `sandbox_sessions` / `cli_hosts` / BYO sandbox credentials, `database_knowledge_sources`, `codegraph_projects`, `channel_connections`) + `deploy_target` credentials into one paginated/filterable response (`?category=&capability=&provider=`) with auto-detected Cluster Prometheus suggestion, edition gating (`calls_composio == False` skips Composio cleanly), and PRD-318 D8/D12 role redaction (zero secret/URL exposure to `viewer`/`editor`, zero raw secrets to any role). | `orchestrator/core/connections/registry.py` *(new)*, `orchestrator/api/connections_registry.py` *(new)*, `orchestrator/main.py` |
| **US-104** | **Additive `/tools` UI surface:** Add a lightweight unified Domain Category / Capability filter strip (`All`, `Actions`, `Data Sources`, `Deploy Targets`, `Sandboxes`, `Observability`, `Channels`) and a `Deploy Targets` section fed by `GET /api/v1/connections` on `/tools`, while leaving all 4 PRD-315 folded developer blocks and existing `/tools` tests completely intact. Regenerate `route-manifest.json`. | `frontend/hooks/use-unified-connections.ts` *(new)*, `frontend/components/tools/deploy-targets-section.tsx` *(new)*, `frontend/components/tools/tools-dashboard.tsx`, `frontend/route-manifest.json` |

**Wave 1 Security & Quality Invariants:**
- Zero schema migrations required (read-only projection over existing tables).
- `GET /api/v1/connections` `p95 <= 150 ms` on a 9-silo workspace, `<= 1` frontend round-trip, strictly workspace-scoped (`workspace_id` on every query).
- Never returns `encrypted_data`, `credential_encrypted`, `token_hash`, or channel secret config fields to any role.

---

### Wave 2 — Google Firebase Hosting Deploy Target Connector & Lightweight Executor (`IDEA-071`)

**Goal:** Make Google Firebase Hosting (`$0` Spark free tier) a first-class `deploy_target` connection with dual auth (Service Account JSON + Google OAuth2 PKCE), pure HTTPS REST v1beta1 preview/promote, and workflow checks usable by PDLC.

| Story | Deliverable | Key Files |
| --- | --- | --- |
| **US-201** | **`google_firebase_hosting` manifest & vault registration:** Register `google_firebase_hosting` in `ConnectionTypeSpec` (`domain_category="cloud_and_sandboxes"`, `provider_kind="automatos_native"`, `capabilities=("deploy_target",)`, `use_group="deploy_targets"`, `deep_link_url="https://console.firebase.google.com/"`, `required_scopes=["roles/firebasehosting.admin"]`, fields `project_id`, `site_id`, `service_account_json`, `supports_vault_ref=True`, setup steps explicitly naming the 1-time Firebase Console ToS click on the `$0` Spark plan). Add `console.firebase.google.com` to `ALLOWED_DEEP_LINK_HOSTS`. Seed `google_firebase_hosting` in `credential_types_seed.json`. | `orchestrator/core/credentials/connection_specs.py`, `orchestrator/modules/tools/execution/setup_card.py`, `orchestrator/core/database/credential_types_seed.json` |
| **US-202** | **Dual auth (RS256 Service Account JSON + Google OAuth2 PKCE) & live tester:** Implement pure-`cryptography` RS256 JWT → OAuth2 access token exchange (`token_uri` strictly allowlisted to `https://oauth2.googleapis.com/token`) AND wire Google OAuth 2.0 PKCE S256 sign-in (`https://www.googleapis.com/auth/firebase.hosting` + `https://www.googleapis.com/auth/cloud-platform.read-only`) via `core/credentials/drivers/oauth2_pkce.py` + `api/connectors_oauth.py` (gated on `GOOGLE_FIREBASE_OAUTH_CLIENT_ID`; cleanly hidden when unset). Register real `test_connection()` in `core/credentials/tester.py` probing `GET /v1beta1/projects/{project}/sites` with plain-English GCP error translation (`FIREBASE_NOT_INITIALIZED`, `SERVICE_DISABLED`, `PERMISSION_DENIED`, `RESOURCE_EXHAUSTED`). | `orchestrator/services/deploy_targets/firebase_auth.py` *(new)*, `orchestrator/services/deploy_targets/firebase_errors.py` *(new)*, `orchestrator/core/credentials/tester.py`, `orchestrator/api/connectors_oauth.py`, `frontend/components/tools/deploy-targets-section.tsx` |
| **US-203** | **Pure HTTPS REST v1beta1 `FirebaseHostingDeployExecutor`:** Implement `deploy_preview(files, channel_id, expire_ttl="7d")` and `promote_live(preview_result, requested_version_name, approval_grant)` over `https://firebasehosting.googleapis.com/v1beta1` (zero CLI, zero Docker): deterministic `mtime=0` gzip + SHA-256 `populateFiles`, `{"glob": "**", "path": "/index.html"}` default rewrite, `*.googleapis.com` `uploadUrl` SSRF guard, path-traversal/reserved-`"live"` filename rejection, auto-create preview channel on `404` or `400` (`"doesn't exist"`), `GET /sites/{site}/channels/{channel}` fallback for real randomized preview URL, and fail-closed immutable `version_name` + workspace + `GrantStatus.GRANTED` verification before any live release call. | `orchestrator/services/deploy_targets/__init__.py` *(new)*, `orchestrator/services/deploy_targets/firebase_hosting.py` *(new)* |
| **US-204** | **Workflow engine checks (`pdlc.deploy-preview` & `pdlc.promote-preview`):** Register both checks in `services/workflow_engine/checks/catalogue.py` and `services/pdlc/deploy_checks.py`. `pdlc.promote-preview` verifies (a) THIS workflow run has a completed `deploy-preview` step with immutable `version_name`, (b) THIS run's approval step is granted (respecting Track A 3-layer approval independence), and (c) promotes **that exact `version_name` and no other**, writing a `PRD-313` audit log entry. | `orchestrator/services/pdlc/deploy_checks.py` *(new)*, `orchestrator/services/workflow_engine/checks/catalogue.py`, `orchestrator/tests/test_prd322_w2_firebase_hosting.py` *(new)* |

**Wave 2 Security & Quality Invariants:**
- Private keys (`service_account_json`) and OAuth refresh tokens are stored strictly in encrypted `credentials` (Fernet or Enterprise Vault-Ref), redacted in every log/repr/API response, and never enter chat messages or LLM context.
- SSRF guards pin `token_uri`, `api_base`, and Firebase `uploadUrl` strictly to HTTPS Google hosts.
- `pdlc.promote-preview` fails closed with zero outbound HTTP calls on version mismatch, cross-workspace credential/grant, expired/revoked/non-`granted` approval, or missing completed preview step.

---

### Wave 3 — Zero-to-Site PDLC Profile & Goal-Driven Conversational Setup Chain (`IDEA-072`)

**Goal:** Enable a brand-new SaaS (or local) workspace to run the complete 5-step demo purely by chatting with Auto — LLM key → GitHub repo → Firebase Hosting → draft site preview URL → human approval → live production deploy — with zero manual YAML and zero local Docker requirement.

| Story | Deliverable | Key Files |
| --- | --- | --- |
| **US-301** | **Server-driven goal prerequisite evaluator + post-BYOK model switch offer:** Add `check_goal_prerequisites(db, workspace_id, goal="publish_site")` inspecting `user_api_keys`, GitHub bindings (edition-smart Composio vs `github_app`), `deploy_target` credentials, `PdlcApp`, and `draft-site-to-deploy` workflow, returning the exact next missing A2UI card (100% reload-idempotent). Extend key-card completion response & frontend card to surface a dismissible 1-click **"Switch Auto to `<provider/model>`?"** button when a user saves a BYOK key on a trial workspace (`CODE_CAN_RUN`). | `orchestrator/services/onboarding/goal_prerequisites.py` *(new)*, `orchestrator/api/user_api_keys.py`, `frontend/components/chat/model-key-card.tsx` |
| **US-302** | **Edition-smart GitHub repo bootstrap & zero-YAML `PdlcApp` registration:** Add `bootstrap_zero_to_site_pdlc(db, workspace_id, ...)` supporting (a) picking an existing repo OR creating a new private repo on the connected GitHub account (Composio on SaaS, native `github_app` on Enterprise/self-hosted), (b) auto-registering `PdlcApp` with `sandbox_mode="none"` and `deploy_credential_id` in `detected_config` (plus adding `sandbox_mode` to `services/pdlc/app_yaml.py:ALLOWED_KEYS`), and (c) resolving Track A's unconfigured-default solo-owner deadlock by persisting `PdlcApprovalSetting(policy="flexible")` when unconfigured on non-regulated workspaces (explicitly stated in chat; Enterprise Layer 1 lock still overrides fail-closed). | `orchestrator/services/pdlc/zero_to_site.py` *(new)*, `orchestrator/services/pdlc/app_yaml.py`, `orchestrator/api/pdlc.py` |
| **US-303** | **Built-in `draft-site-to-deploy` zero-sandbox workflow:** Ship `orchestrator/services/pdlc/draft-site-to-deploy.yaml`: (1) zero-sandbox draft site scaffold committed to `auto/draft-site-<slug>` branch + GitHub PR opened (committing `.automatos/app.yaml` automatically), (2) `pdlc.deploy-preview` publishing the PR branch files to Firebase Hosting preview channel and surfacing the clickable preview URL, (3) `approve-live` human approval step showing PR summary + clickable preview URL (`requester_may_approve: true` on non-regulated starter workspaces, overridden fail-closed by regulated/Enterprise Layer 1 locks), (4) PR merge + `pdlc.promote-preview` promoting the exact previewed version to live production URL. | `orchestrator/services/pdlc/draft-site-to-deploy.yaml` *(new)*, `orchestrator/services/pdlc/zero_to_site.py`, `orchestrator/services/pdlc/workflow_sandbox.py` |
| **US-304** | **Auto tools, utterance corpus, and E2E verification:** Register Auto platform actions (`platform_check_site_setup`, `platform_bootstrap_site_pdlc`) following `AGENTS.md` (tool + utterance corpus + Auto prompt guidance so Auto guides users conversationally without leaking secrets or making unbacked completion claims). Verify end-to-end with real-Postgres integration tests + live smoke test against `ddef-studios-9ec27`. | `orchestrator/modules/tools/discovery/actions_zero_to_site.py` *(new)*, `orchestrator/modules/tools/discovery/handlers_zero_to_site.py` *(new)*, `orchestrator/modules/tools/discovery/platform_actions.py`, `orchestrator/tests/test_prd322_w3_zero_to_site.py` *(new)* |

**Wave 3 Security & Quality Invariants:**
- Strictly zero raw secrets in persisted `Message.parts`, tool arguments, or LLM context (`key_card.py` + `setup_card.py` guards enforced on every turn).
- Strictly workspace-scoped: cross-tenant `deploy_credential_id`, `pdlc_app_id`, or `approval_grant_id` fails closed.
- Regulated workspaces (`separate_when_sensitive` / `always_separate`) and Enterprise Layer 1 (`ENTERPRISE_LOCK_INDEPENDENT_APPROVAL`) ALWAYS block self-approval on `approve-live` (`classify_step_sensitivity` monotonically classifies `approve-live` as `production`).
- Existing `PRD-321` container-sandbox PDLC workflows (`take-ticket-to-merge`, `prove-pull-request`, `release-a-build`) remain 100% unchanged.

---

## 6. Explicitly deferred to follow-up waves

- **OKF v0.3 ingestion & Knowledge Base labelling (`IDEA-070`, validated by `EXP-054`):** Queued for `IDEA-070` Wave 2.
- **Chat Channels migration into `/tools` & capability-driven `NotificationDispatcher` (`IDEA-070`, validated by `EXP-055`):** Queued for `IDEA-070` Wave 2 (including Discord/WhatsApp default-target config & consolidating the 4 hardcoded destination lists).
- **Unified Agent-to-Connection Policy Facade (`IDEA-070`, validated by `EXP-057`):** Queued for `IDEA-070` Wave 2 (including hardening `agent_apps.may_use_app` `workspace_id` check & `tool_executor.py` `inherited` propagation).
- **Google Cloud Run + Cloud Build deploy driver (`IDEA-071`, validated by `EXP-059`) & Cloudflare Pages driver:** Queued for `IDEA-071` Wave 2.
- **Fresh local-install Turn-0 static key card (`IDEA-072`):** Deferred per `D6`.

---

## 7. Verification & release gate

1. **Wave 1 PR:** `pytest` (all credential, `type_uses`, `setup_card`, connections registry, and PRD-318 tests) + frontend Vitest & ESLint + `import-linter` + `check_changed_code_shape.py` + dual adversarial local AppSec/SRE `APPROVED`.
2. **Wave 2 PR:** `pytest` (all Firebase auth/RS256/PKCE, REST v1beta1 executor, tamper/SSRF, GCP error translation, and workflow check tests) + live `$0` Spark smoke deploy to `ddef-studios-9ec27` + dual adversarial local AppSec/SRE `APPROVED`.
3. **Wave 3 PR:** `pytest` (full 5-step real-Postgres SaaS journey, reload idempotency, zero-secret audit, solo vs regulated/Enterprise Layer 1 approval matrix, utterance corpus, and claims-backed checks) + frontend Vitest + dual adversarial local AppSec/SRE `APPROVED`.
4. **End-to-end live demo pass:** Brand-new workspace → add LLM key via chat + 1-click model switch → connect GitHub + create private repo → connect Firebase Hosting (`ddef-studios-9ec27`) → run `draft-site-to-deploy` → open preview URL → click Approve in chat → verify live URL `https://ddef-studios-9ec27.web.app`.
