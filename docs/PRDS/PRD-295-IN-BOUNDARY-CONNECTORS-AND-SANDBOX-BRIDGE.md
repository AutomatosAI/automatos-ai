# PRD-295: In-Boundary Connectors — Custom Packs, In-Core Auth, Remote MCP-Out, and Native GitHub

**Status:** Draft RFC for owner decisions, 6 Dec 2026. Nothing in this PRD is built. **No decision stands automatically:** every decision in §7 names its decider (Gerard or Dave) and awaits explicit sign-off before Wave 0 starts.
**Author:** Dave · **Reviewers:** Gerard, Dave
**Grounded on:** `automatos-ai` `main @ 06e0158e3`.
**Labels:** **[T]** read in `automatos-ai` code at `06e0158e3`; **[B]** measured in pre-PRD live benchmarks (summary figures only); **[I]** proposed, to be confirmed during build; **[?]** open for decision.
**Relates to:** `PRD-275` (Partner tool packs), `PRD-281` (Credential key rotation), `PRD-282` (Operating a self-hosted install — `OUTBOUND_PRIVATE_ALLOW`), `PRD-283` (Antigravity CLI host), `PRD-286` (Tools in one place), `PRD-290` (What a module brings), `docs/module-host/_index.md`, `PRD-234`/`PRD-245` (CLI Session Mode & loopback MCP-In).
**Companion scope (proposed `PRD-296`, separately gated):** The host-side Git Branch-Guard Proxy and external `SandboxConnector` bridge for agentic code-execution workflows are outlined in §6 so the connector auth and policy contracts align cleanly, while being tracked as a separately gated companion PRD so Wave 0–2 connector delivery does not block on sandbox runtime verification.
**Type:** Extension. The credential store, partner tool packs, unified `/tools` surface, DNS-pinned outbound guard, GitHub App JWT minting, webhook verifier, `ActionDefinition` risk model, and module host all exist. This PRD aligns with `PRD-281` and `PRD-282`, extends them cleanly, and joins them into one in-boundary connector layer without adding a third-party broker.

---

## 1. Introduction & Why

Agents in Automatos reach third-party SaaS apps through Composio (`backend.composio.dev`), a hosted broker that holds OAuth tokens and sees payloads **[T]**. That works for Automatos SaaS, and it leaves two gaps for self-hosted and Enterprise installs:

1. **In-boundary SaaS & custom internal connectors.** Self-hosted and regulated Enterprise installs need agents to reach internal APIs, private git hosts (GitHub Enterprise Server, GitLab), and SaaS apps **with no hosted third-party broker in the path**. Today `PRD-275` supports `GET`-only public-HTTPS partner packs with static `generic_api` keys and no UI **[T]**.
2. **A clean foundation for external sandbox builds interacting with GitHub.** Full automated development workflows (issue → isolated sandbox build/test → ticket branch push → PR → human review) require native in-core GitHub App auth, curated PR/issue/check operations, untrusted tool-output fencing, and a zero-token host-side Git proxy boundary (§6) rather than routing repositories through Composio or injecting raw PATs into sandboxes.

### Why we do not rebuild Composio's "899 endpoints & 46 triggers"
Pre-PRD live benchmarks comparing a curated 12-operation declarative GitHub pack against `ghcr.io/github/github-mcp-server` (`v2.3.0`) and an audit of the top 20 enterprise systems established three constraints **[B]**:
- **Tool bloat degrades agents.** A curated 12-op declarative GitHub pack uses **~944–1,482 schema tokens** vs **~13,254 tokens** (43 PDLC tools) or **~28,326 tokens** (all 94 tools) on `github-mcp-server v2.3.0`, runs **22% faster** (`619 ms` vs `794 ms`), cuts payload size by **95.5%** via `response.keep` (`41 KB` → `1.8 KB`), and adds **0 extra pods / 0 image CVEs** **[B]**.
- **Official & customer-hosted Streamable HTTP MCP servers cover the long tail.** Where a clean HTTP MCP server exists (e.g. Linear, customer-hosted internal MCP), Automatos should speak MCP-Out directly behind its own auth, SSRF guard, and policy gate — while stripping raw MCP `icons` (which account for **48%–57%** of raw `tools/list` schema bytes) and failing closed on tool annotations (`github-mcp-server v2.3.0` leaves `destructiveHint` unset on `merge_pull_request`) **[B]**.
- **Code execution & `git push` are not REST problems.** Live testing in a local microVM proved a host-side Smart-HTTP `git-receive-pack` proxy can inject GitHub credentials strictly outside the sandbox (zero real tokens in sandbox `env` or `/proc/self/environ`) and hard-refuse pushes to `main` with HTTP `403` before GitHub is contacted **[B]**.

---

## 2. What exists today (`main @ 06e0158e3`)

All paths are under `orchestrator/` unless prefixed with `services/`, `frontend/`, or `docs/`.

| Area | Today **[T]** | Where |
|---|---|---|
| Partner tool packs (`PRD-275`) | Behind `PARTNER_TOOLS_ENABLED` (default `False`). `automatos-partner-pack/v1` is strictly `GET`-only, scalar params only (`string`/`integer`/`number`/`boolean`), `generic_api` credentials only, public HTTPS only, `response.keep` pruning, dual-grant (`configuration.agents` + `agent.configuration.partner_packs`), fail-closed `credential_audit_logs` write (`partner_call`). Stored in `workspace_tool_config` (`tool_id = "partner:<name>"`). Lean API turns already receive partner packs via `lean_grant_for()`. | `modules/tools/partner/{pack,request,client,shape,store,offer,runner}.py`, `api/partner_packs.py:63-96`, `consumers/chatbot/lean_turn.py:76-89` |
| Unified `/tools` UX (`PRD-286`) | Merged. 4-state lifecycle (`active`, `pending`, `disconnected`, `expired`) on `composio_connections`, `needs_connecting`, `connect_app@1` typed chat part, `mark_expired()` + expiry bell/Go push. | `api/tools.py`, `core/models/composio.py:41-52`, `core/composio/expired_connections.py:89-111`, `consumers/chatbot/turn_parts.py:12` |
| Edition switches | `HOSTED_SERVICE_SETTINGS` gates `calls_theme_revocations`, `calls_cloud_sync`, `calls_cloud_items` on the `enterprise` row (`editions.py:302-304`, `:335-339`); `edition_start_up.py` validates settings at start. **No `calls_composio` capability exists.** | `core/editions.py:85-215, 302-304, 335-339`, `core/edition_start_up.py` |
| Credential vault & `PRD-281` | Workspace-scoped Fernet `credentials` + `credential_audit_logs` + 31 seeded `credential_types`. When `CREDENTIAL_ENCRYPTION_KEY` is missing, `EncryptionService` logs a warning and writes a generated `.credential_key` file (`:115-123`); `rotate_key()` raises `NotImplementedError` (`:215-225`). **`PRD-281`** already specifies `CREDENTIAL_ENCRYPTION_KEYS_PREVIOUS`, fail-closed startup (except true first-run `local`), startup decryption check, and durable admin re-encrypt jobs (not yet implemented). | `core/credentials/{service,encryption,types,tester,destinations}.py`, `docs/PRDS/PRD-281-*` |
| GitHub App JWT minting | `github_auth.py` mints RS256 JWTs (`PyJWT`) and exchanges them for 50-min cached installation tokens — but reads global install env vars (`GITHUB_APP_ID`, etc.), requests unscoped tokens, hardcodes `api.github.com`, and bypasses `web_access.py`. | `modules/codegraph/github_auth.py:1-81`, `config.py:838-840` |
| Outbound SSRF guard & `PRD-282` | DNS-pinned `resolve_outbound_async()` + `build_pinned_request()` block RFC1918, loopback, link-local/IMDS (`169.254/16`), CGNAT, and IPv6 private/embedded ranges (`local` lets operator-saved destinations skip via `operator_destination_async`, `:210-218`; partner packs always take the strict path). **`PRD-282` (`PRD-282-OPERATING-A-SELF-HOSTED-INSTALL.md`, US-102/104)** already specifies `OUTBOUND_PRIVATE_ALLOW` (`purpose=host:port`, exact host + port, required `purpose`, `partner`/`model` only, refused in `saas`), not yet implemented (0 matches in `orchestrator/`). | `core/security/web_access.py:106-267`, `core/security/url_validator.py:18-77`, `docs/PRDS/PRD-282-OPERATING-A-SELF-HOSTED-INSTALL.md` |
| Risk & policy model | `ActionDefinition.permission_level` (`read`/`write`/`destructive`) and `requires_confirmation` already exist (`modules/tools/discovery/action_registry.py:57-70`). `classify_action()` reads them (`policy_document.py:235-272`) alongside `FAIL_CLOSED_RISK_CLASSES`, `COMPOSIO_DESTRUCTIVE_FAIL_CLOSED`, and `_EXTERNAL_TOOL_PREFIXES = ("composio_", "workspace_exec")`, falling back to `RISK_INTERNAL_WRITE` for unknown tools. | `modules/tools/discovery/action_registry.py:57-70`, `modules/policy/policy_document.py:235-272` |
| Untrusted external text fencing | Only `_fence_untrusted` in `api/webhooks.py:532` exists, covering inbound channel text. **External tool outputs are not fenced today.** | `api/webhooks.py:532` |
| Core Composio coupling | `api/workspace_github.py:114-250` (repo list + raw token URL clone), `services/ticket_pr_merge.py:223-300` (`ComposioToolExecutor` PR checks/merge), `api/recipe_executor.py`, `api/workflow_recipes.py`, `services/composio_sync_scheduler.py`, `modules/tools/execution/exec_composio.py`, `modules/tools/composio_tool_router.py`. | See paths |
| Inbound webhooks & locks | `POST /api/webhooks/ws/{workspace_key}` verifies HMAC-SHA256 & Slack v0; `services/webhook_dedup.py` marks Redis `SET NX EX` before routing (fails open on Redis outage); `POST /api/github/webhook` is a global-secret PRD-125 no-op stub. Distributed locks in core use **Postgres advisory locks** (`core/database/boot_lock.py`, `core/jobs/queue.py`), not Valkey. | `api/webhooks.py:51-154, 846`, `api/github_webhooks.py:56-150`, `services/webhook_dedup.py:97-124`, `core/database/boot_lock.py` |
| Module host sockets (`PRD-290`) | 12 sockets in `manifest.py:50-53`, including `partner-pack`, `signal-source`, and `service`. `content.py` does not validate `partner-pack` or `signal-source` yet; `switching.py` does not install them yet. | `services/module_host/{manifest,content,switching}.py` |
| Guardrail rule (`AGENTS.md`) | `AGENTS.md:58-59` states "Integrations go through Composio … Add no new third-party API clients" (with read-only partner packs as the sole exception). Guardrail changes require owner sign-off (`AGENTS.md:146`). | `AGENTS.md:58-59, 146` |
| Loopback MCP-In & CLI `--dev-box` | `/api/v1/session-tools/mcp` speaks hand-written zero-dep JSON-RPC 2.0 Streamable HTTP (`session_tools_rpc.py`); partner packs are excluded from CLI sessions (`session_tool_groups.py`). `cli-host`'s `--dev-box` injects static `GH_TOKEN` into sandbox env (Claude Code only). | `api/session_tools.py`, `services/session_tools_rpc.py`, `services/session_tool_groups.py`, `services/cli-host/automatos_cli_host/dev_box.py:53, 86-275` |

---

## 3. What stops it today

| # | Blocker | Where |
|---|---|---|
| B1 | **`AGENTS.md` forbids new non-Composio connector clients and write packs.** Requires an explicit owner-approved guardrail amendment before building Wave 1. | `AGENTS.md:58-59, 146` **[T]** |
| B2 | **No `calls_composio` edition switch or execution-layer gate.** Neither routes nor `ComposioToolExecutor` / schedulers / recipes check an edition capability. | `core/editions.py:302-304`, `modules/tools/execution/exec_composio.py` **[T]** |
| B3 | **Prerequisite `PRD-282` (US-102/104) and `PRD-281` (Wave 1) are not yet built.** Private/in-VPC connectors need `PRD-282`'s `OUTBOUND_PRIVATE_ALLOW`; storing OAuth refresh tokens and GitHub App PEMs needs `PRD-281`'s fail-closed key guard and staged multi-replica key rotation. | `core/security/web_access.py`, `core/credentials/encryption.py` **[T]** |
| B4 | **`ActionDefinition` does not distinguish `internal_write` vs `external_write`, and partner/MCP tools have no `ActionDefinition` registration.** Unknown tools fall back to `RISK_INTERNAL_WRITE`. | `modules/tools/discovery/action_registry.py:57-70`, `modules/policy/policy_document.py:235-272` **[T]** |
| B5 | **No untrusted-data fencing on external tool outputs.** Reading arbitrary GitHub issue/PR text or MCP output without fencing exposes write-capable agents to indirect prompt injection. | `api/webhooks.py:532` (channel text only) **[T]** |
| B6 | **`PRD-275` cannot perform writes, send JSON bodies, use OAuth2/GitHub App auth, or reach private hosts.** And `lean_grant_for()` (`lean_turn.py:76-89`) currently hands all assigned partner packs to lean turns, which would collide with write packs if not constrained. | `modules/tools/partner/*`, `consumers/chatbot/lean_turn.py:76-89` **[T]** |
| B7 | **No Remote / In-VPC MCP-Out client.** Must strip `icons` (48%–57% schema bloat) and must not blindly trust unverified servers' `readOnlyHint`/`destructiveHint` annotations. | Pre-PRD benchmark **[B]** |
| B8 | **Core GitHub flows are hardcoded to Composio.** `workspace_github.py` and `ticket_pr_merge.py` fail when Composio is disabled. | `api/workspace_github.py`, `services/ticket_pr_merge.py` **[T]** |
| B9 | **Inbound webhooks lack durable acceptance, GitHub failed-delivery recovery, WAF-safe exact paths, and a zero-ingress polling option.** Redis-only `seen_before` discards retries if routing fails and breaks on single-node cache maintenance. | `services/webhook_dedup.py`, `api/github_webhooks.py` **[T]** |
| B10 | **CLI Session Mode cannot call workspace connectors.** `session_tool_groups.py` excludes partner packs. | `services/session_tool_groups.py:38-73` **[T]** |

---

## 4. Goals, Non-Goals, and Proposed `AGENTS.md` Guardrail Amendment

### Goals
- **One unified connector layer across all editions** (`local`, `saas`, `enterprise`), surfaced in `PRD-286`'s `/tools` page with 4-state health (`active`, `pending`, `disconnected`, `expired`), `needs_connecting`, `connect_app@1` chat card, expiry alerts, and fail-closed audit logging.
- **Zero hosted connector broker required in Enterprise (or self-hosted).** `calls_composio` defaults to `False` in `enterprise` (`ENTERPRISE_CALLS_COMPOSIO=true` opt-in), enforced at **both routes and every execution/scheduler path**, plus an optional workspace-admin Settings toggle where the edition permits Composio.
- **Self-service Custom Connectors (`automatos-partner-pack/v2`).** Operators can author, import from OpenAPI, dry-run test, and install declarative HTTP packs with opt-in writes (policy-gated), JSON bodies, `generic_api` / `github_app` / `oauth2_pkce` (and later `aws_iam`/`mtls`) auth, and `PRD-282` exact-host private endpoints.
- **Safe Remote / In-VPC MCP-Out.** Zero-dependency Streamable HTTP client on `httpx` + `web_access.build_pinned_request()`, stripping `icons`, pinning `allow_tools`, fencing outputs, and applying strict fail-closed annotation precedence.
- **Native GitHub App auth for core repo/PR workflows & durable event ingestion.** Decouple `workspace_github.py` and `ticket_pr_merge.py` from Composio (preserving regulated Enterprise rules where PR merges are replaced by Executor/branch-forward flows), and add durable webhook acceptance + outbound polling/reconciliation.
- **Clean seam for companion `PRD-296` (External Sandbox & Zero-Token Git Branch-Guard Proxy, §6).**

### Non-Goals
- **No rebuilding Composio's 899 endpoints or 46 triggers per SaaS app.**
- **No third-party OAuth broker runtime (e.g. Nango) in Enterprise core.**
- **No removal of Composio on Automatos SaaS.**
- **No unsigned `stdio` MCP subprocesses spawned inside the orchestrator pod.** `stdio`-only vendor MCPs run out-of-process as customer-hosted HTTP sidecars.
- **No direct override of regulated Enterprise governance rules.** Enterprise installs that restrict partner packs to read-only, require Executor/signed-grant mutations, or restrict external signals to human-triaged tickets retain those policies unchanged (§5.4).

### Proposed `AGENTS.md` Guardrail Amendment (Decision D0 — requires Gerard's sign-off per `AGENTS.md:146`)
Replace `AGENTS.md:58-59` ("Integrations go through Composio … Add no new third-party API clients") with:
> **Integrations:** On `saas`, third-party SaaS apps may continue to route through Composio. For self-hosted, `enterprise`, and custom integrations, third-party systems connect through one of three in-boundary lanes — (1) declarative HTTP packs (`automatos-partner-pack/v1` or `v2`), (2) Streamable HTTP MCP-Out behind `web_access.py`, or (3) core auth drivers (`github_app`, `oauth2_pkce`, `aws_iam`, `mtls`) and the companion Git Branch-Guard Proxy — all using `CredentialStore`, fail-closed audit logging, untrusted-output fencing, and the Policy Gate. Add no bespoke per-vendor Python SDK clients to core.

---

## 5. Architecture — Three Orthogonal Planes, Four Execution Lanes

```mermaid
flowchart TB
  subgraph UX["Unified Surface (PRD-286 + Policy Gate)"]
    ToolsUI["/tools UI · Agent Picker · connect_app@1 Card · Expiry Alerts"]
    Policy["ActionDefinition Risk + Policy Gate · Approvals · Fail-Closed Audit · Tool-Output Fencing"]
  end

  subgraph Plane1["Plane 1 · Connection, Auth & Network (Built ONCE)"]
    Vault["CredentialStore (PRD-281 Multi-Key & Fail-Closed Boot + Fail-Closed Audit)"]
    Auth["Auth Drivers: generic_api | http_basic | github_app | oauth2_pkce | (aws_iam / mtls)"]
    Net["web_access.py (DNS-Pinned SSRF + PRD-282 exact purpose=host:port allowlist)"]
  end

  subgraph Plane2["Plane 2 · Four Pluggable Execution Lanes"]
    L1["Lane 1 · Declarative HTTP Pack (PRD-275 v2)"]
    L2["Lane 2 · Remote / In-VPC MCP-Out (Streamable HTTP)"]
    L3["Lane 3 · Native / Companion Connectors (GitHub Core + Companion PRD-296 Git Proxy / Sandbox)"]
    L4["Lane 4 · Composio Adapter (gated by calls_composio at routes & execution)"]
  end

  subgraph Plane3["Plane 3 · Durable Inbound Webhooks & Zero-Ingress Polling"]
    WH["POST /api/connectors/webhook (Exact WAF Path · HMAC · Durable PG Acceptance)"]
    Poll["Outbound Poller / GitHub Failed-Delivery Reconciler (Zero-Ingress Option)"]
    Map["Declarative Event → automatos-signal/v1 Mapper (Ticket-Only Default in Enterprise)"]
  end

  ToolsUI --> Policy
  Policy --> L1 & L2 & L3 & L4
  L1 & L2 & L3 --> Auth --> Vault
  L1 & L2 & L3 --> Net
  WH & Poll --> Map
```

---

### 5.1 Plane 1 — Connection, Auth & Network Plane

#### A. Edition capability `calls_composio` (Wave 0 — gated at routes AND execution)
- Add `calls_composio: bool` to `EditionCapabilities` (`core/editions.py`), register `"calls_composio": "ENTERPRISE_CALLS_COMPOSIO"` in `HOSTED_SERVICE_SETTINGS` (`:335-339`), and validate it in `core/edition_start_up.py` (refusing malformed values at startup).
- Defaults: `local=True`, `saas=True`, `enterprise=False`.
- Where the edition permits Composio (`calls_composio=True`), an admin Settings toggle (`composio_enabled`, default `True` on `saas`/`local`, configurable on opted-in `enterprise`) lets a workspace switch Composio off cleanly; when `calls_composio=False`, the toggle is locked off.
- **Execution-layer enforcement (not routes only):** Every Composio entry point checks `composio_allowed(workspace)` — `/api/composio/*`, Composio paths in `/api/tools/*`, `ComposioToolExecutor` / `modules/tools/execution/exec_composio.py`, `composio_tool_router.py`, `api/recipe_executor.py`, `api/workflow_recipes.py`, `services/composio_sync_scheduler.py`, `api/workspace_github.py`, and `services/ticket_pr_merge.py` — refusing execution cleanly (`403` / structured tool refusal) and skipping background sync jobs when disabled.

#### B. Dependency on `PRD-282` (`OUTBOUND_PRIVATE_ALLOW`) + Narrow Amendment (Wave 0)
- **Prerequisite:** Implement `PRD-282` US-102/104 as already specified on `main`:
  - `OUTBOUND_PRIVATE_ALLOW` entries use exact `purpose=host:port` (no wildcards, no CIDR ranges, missing port stops startup; `saas` refuses the setting outright).
  - `resolve_outbound()` / `resolve_outbound_async()` require an explicit `purpose` argument (no default `purpose="fetch"`).
  - Link-local / cloud metadata ranges (`169.254.0.0/16`, `fe80::/10`, `fd00:ec2::254`) stay unconditionally blocked regardless of allowlist.
- **Proposed amendment to `PRD-282` (Decision D3, for Gerard):** widen the allowed `purpose` enum from `{partner, model}` to `{partner, model, mcp, git_proxy}` while keeping `PRD-282`'s exact `host:port` rule intact. (No CIDR loosening in this PRD.)

#### C. Dependency on `PRD-281` Wave 1 (Credential Encryption & Staged Multi-Replica Rotation)
- **Prerequisite:** Do not invent a second key-rotation format. Adopt `PRD-281` Wave 1 directly:
  - Older keys live in `CREDENTIAL_ENCRYPTION_KEYS_PREVIOUS` (separate setting, `MultiFernet` decryption fallback).
  - Missing `CREDENTIAL_ENCRYPTION_KEY` stops startup in every edition except a true first-run `local` install with zero stored credentials, and a startup probe confirms the key decrypts stored rows.
  - Key rotation follows a **staged multi-replica rollout**: (1) deploy all replicas with `CREDENTIAL_ENCRYPTION_KEYS_PREVIOUS=<old>` and `CREDENTIAL_ENCRYPTION_KEY=<new>` (read both, write new), (2) run the durable `PRD-276` re-encrypt job behind admin step-up until zero rows remain on `<old>`, (3) remove `<old>` in a subsequent deploy.

#### D. Reusable Auth Drivers on `CredentialStore` (Wave 1; `aws_iam`/`mtls` Wave 3+)
Every driver lives under `orchestrator/core/credentials/drivers/`, never exposes secrets to the model, enforces **fail-closed audit logging** (if writing `credential_audit_logs` fails, the token/call is refused and no answer is returned), and surfaces `PRD-286` 4-state health (`active` / `pending` / `disconnected` / `expired`):

| Driver | Scope | Stored Fields (Fernet-encrypted) | Security & Runtime Rules |
|---|---|---|---|
| **Static HTTP** *(existing)* | Workspace | `generic_api` / `http_basic_auth` | Existing `bearer`, Basic, or validated `*Key`/`*Token` header. |
| **`github_app`** *(Wave 1, generalizes `codegraph/github_auth.py`)* | Workspace | `app_id`, `installation_id`, `private_key_pem`, optional `api_base_url` (default `https://api.github.com`; supports GHES), optional `allowed_repos` | Signs 9-min RS256 JWT (`PyJWT`), exchanges via `web_access.build_pinned_request(purpose="partner")` with **single-repo `repositories: [repo]` + minimal `permissions` narrowing** (never `workflows: write` for agent tokens). Caches per `(credential_id, repo, perm_set)` ≤45 min. Marks connection `expired` (`PRD-286` alert) if installation is revoked (`401`/`403`). |
| **`oauth2_pkce`** *(Wave 1)* | Explicit `scope_kind`: **`workspace`** or **`user`** | `client_id`, optional `client_secret` (BYO OAuth App), `authorize_url`, `token_url`, `scopes`, `access_token`, `refresh_token`, `expires_at`, optional `user_id` | Auth Code + S256 PKCE via `/api/connectors/{id}/oauth/start` + `/callback`. **CSRF `state`:** single-use, 10-min TTL, server-stored and bound to `(workspace_id, user_id, connection_id)`, plus exact redirect-URI allowlist. **User isolation:** `user`-scoped tokens are bound to `user_id` and refused on any other user's turn or background job. **Refresh lock:** serialized via **Postgres advisory lock** (`core/database/boot_lock.py` pattern). On `invalid_grant`, transitions `active -> expired` and fires `PRD-286` `notify_expired()`. |
| **`aws_iam` / `mtls`** *(Wave 3+ / Enterprise)* | Workspace | SigV4 / Pod Identity role config or PEM client cert + key + private CA bundle | Unlocks AWS-native services (e.g. Bedrock AgentCore, private API Gateway) and mTLS internal bank APIs using the same `CredentialStore` & audit boundary. |

---

### 5.2 Plane 2 — Execution Lanes, `ActionDefinition` Risk Model & Tool-Output Fencing

#### A. Extending `ActionDefinition` & `classify_action()` (Wave 0 — one risk model)
Do not introduce a parallel `ToolDescriptor` class. Extend the existing `ActionDefinition` contract (`modules/tools/discovery/action_registry.py:57-70`) and `policy_document.py:235-272`:
- Extend `ActionDefinition.permission_level` vocabulary to: `"read"` | `"internal_write"` | `"external_write"` | `"destructive"` (treating existing `"write"` as `"internal_write"` for backwards compatibility), keeping `requires_confirmation: bool`.
- Partner packs (`v1`/`v2`), MCP-Out tools, and Composio actions each materialize an `ActionDefinition` at offer/registration time (`v1` GET ops → `read`; `v2` non-GET ops → declared `external_write`/`destructive`; MCP-Out → §5.2C rules; Composio → existing `COMPOSIO_DESTRUCTIVE_FAIL_CLOSED` + `external_write`).
- `classify_action()` reads `ActionDefinition.permission_level` and `requires_confirmation` uniformly across all lanes, eliminating hardcoded `composio_` prefix checks while keeping `FAIL_CLOSED_RISK_CLASSES` intact.

#### B. Untrusted External Tool-Output Fencing (Wave 0 — dedicated story)
Because `_fence_untrusted` (`api/webhooks.py:532`) currently wraps inbound channel messages only **[T]**, Wave 0 adds a shared `fence_external_tool_output()` utility applied to **every** external connector output (Partner Pack v1/v2, MCP-Out, and Composio) before the text enters model context — clearly delimiting untrusted third-party data (issue bodies, PR comments, external records) from system instructions and recording fencing in tool telemetry.

#### C. Lane 1 — Custom & Curated Declarative HTTP Packs (`automatos-partner-pack/v2`, Wave 1)
Backward-compatible upgrade of `PRD-275` (`v1` packs stay untouched and immutable):

| Capability | `v1` (shipped) **[T]** | `v2` (PRD-295) **[I]** |
|---|---|---|
| Schema ID | `automatos-partner-pack/v1` | `automatos-partner-pack/v2` (`v1` remains supported) |
| HTTP methods | `GET` only | `method`: `"GET"` (default), `"POST"`, `"PUT"`, `"PATCH"`, `"DELETE"` |
| Risk metadata | None | `GET` defaults to `read`. Any non-`GET` op **must** declare `risk: "external_write" \| "destructive"` (refused at install if omitted; `requires_confirmation` defaults `True` on writes/destructives). |
| Parameters & body | Scalar query/path params | Path/query stay scalar; non-`GET` ops may declare `body` JSON Schema (max nesting depth `4`, max serialized body `32 KB`, `additionalProperties: false`). |
| Auth drivers | `generic_api` only | `generic_api`, `http_basic_auth`, `github_app` (each op declares minimum `permissions` + `{owner}/{repo}` template), `oauth2_app_connection` (and `aws_iam`/`mtls` when added). |
| Network | Public HTTPS only | Uses `web_access.resolve_outbound_async(url, purpose="partner")` under `PRD-282`'s exact `partner=host:port` allowlist. |
| Rate & concurrency caps | None | Defaults: `max_concurrency = 4`, `max_calls_per_minute = 60` per workspace pack. |
| Lean API turns (`lean_turn.py`) | Receives all assigned `v1` packs | **`lean_grant_for()` filters to `risk == "read"` ops by default** so lean turns with claim-checking skipped never gain unguarded external writes. Write-capable lean grants require an explicit workspace opt-in and keep claim-checking enabled. |
| Audit & output hygiene | Fail-closed `partner_call` audit + `response.keep` | Same fail-closed audit + `response.keep` + `fence_external_tool_output()`. |
| UI, CLI & Module Host | API only | `/tools` Custom Connectors tab (author/upload JSON, dry-run `read` op, connect credential, assign agents) + `import_openapi_pack.py` CLI. Module-host `partner-pack` socket validated in `content.py` and toggled in `switching.py` (data-only modules remain open-core eligible; regulated Enterprise write rules noted in §5.4). Opt-in `connectors` group in `services/session_tool_groups.py` (fixed per-agent at session start). |

- **Reference 12-op GitHub Pack (`github_pdlc_v2.json`):** `list_issues`, `get_issue`, `list_prs`, `get_pr`, `get_pr_diff`, `list_check_runs`, `get_file`, `search_code` (`read`); `create_pr`, `comment_issue_or_pr`, `update_pr_labels` (`external_write`); `merge_pr` (`destructive`, `requires_confirmation=True`, disabled in regulated Enterprise mode per §5.4).

#### D. Lane 2 — Remote & In-VPC MCP-Out (Wave 2)
- **Transport:** Zero-dependency Streamable HTTP client (`orchestrator/modules/tools/mcp_out/`) built on `httpx` + `web_access.resolve_outbound_async(url, purpose="mcp")` + `build_pinned_request()`, `trust_env=False`, no redirects, `30 s` timeout, `1 MB` cap, fail-closed audit logging, and `fence_external_tool_output()`.
- **Schema hygiene:** Strips `icons` on `tools/list` ingestion (saving 48%–57% schema bytes **[B]**), enforces explicit `allow_tools` allowlist and `max_tools <= 30`, and preserves dual-grant agent ceilings (`server.agents` ∩ `agent.configuration.mcp_servers`).
- **Strict Annotation Precedence & Trust Rule (no blind trust of remote hints):**
  1. **`destructiveHint is True` ALWAYS wins** — even if `readOnlyHint` is also `True` → `permission_level = "destructive"`, `requires_confirmation = True`.
  2. **`readOnlyHint is not True`** (false or omitted, catching `merge_pull_request` with `destructiveHint: None` **[B]**) → `permission_level = "external_write"`, `requires_confirmation = True`.
  3. **`readOnlyHint is True` (and `destructiveHint is not True`)**: skips approval **only** if the server is marked `trust_read_only_hints = True` by a workspace admin **or** the admin explicitly approved that tool in `allow_tools` during review; otherwise defaults to `requires_confirmation = True` so an untrusted remote MCP server cannot bypass approvals by lying in its tool annotations.

#### E. Native GitHub Core Decoupling (Wave 2b)
- **`api/workspace_github.py`:** Prefers the workspace's active `github_app` connection (Plane 1) for repo listing and short-lived read-only clone credentials; falls back to Composio only when `composio_allowed(workspace)` is `True`.
- **`services/ticket_pr_merge.py`:** Prefers `github_app` for PR readiness/check runs and (on `local`/`saas` and non-regulated self-hosted installs) human-approved PR merge; falls back to Composio only when `composio_allowed(workspace)` is `True`. In regulated Enterprise installs (§5.4), core PR merging stays disabled in favor of approver-signed grants / branch-forward landing.

---

### 5.3 Plane 3 — Durable Inbound Webhooks & Zero-Ingress Polling (Wave 2b)

- **WAF-compatible exact path:** Expose `POST /api/connectors/webhook` (an exact static path — avoiding per-UUID paths that fail strict Enterprise WAF >8 KB body rules) identifying the connection via a fixed `X-Automatos-Connection` header or `connection_id` query param, verified by that connection's HMAC-SHA256 / Slack v0 secret.
- **Durable acceptance before duplicate acknowledgment (no dropped retries):**
  - Do **not** rely on Redis `webhook_dedup.seen_before()` before routing.
  - On valid HMAC signature, insert a row into Postgres `connector_webhook_events` (`UNIQUE(connection_id, delivery_id)`, status `accepted`) and enqueue a durable `PRD-276` processing job **in the same Postgres transaction**, then return `202 Accepted`.
  - Duplicate deliveries hit the `UNIQUE` constraint cleanly; processing failures retry via the durable queue (never silently discarded), and single-node cache maintenance causes zero `503`s.
- **Zero-ingress polling & GitHub failed-delivery reconciliation:**
  - Because GitHub does **not** automatically redeliver failed webhook deliveries, and many Enterprise networks block inbound webhooks altogether, ship an opt-in **outbound polling & reconciliation worker** (`PRD-276` scheduled job) that polls `GET /app/hook/deliveries` (replaying any failed/missed deliveries) or polls configured read endpoints (`since` cursor) into the exact same `connector_webhook_events` table.
- **Declarative `automatos-signal/v1` mapping & Enterprise signal governance:**
  - Packs / `signal-source` parts map provider payloads into `automatos-signal/v1` (`source`, `kind`, `subject`, `severity`, `payload`, `dedup_key`).
  - **Default routing in `enterprise`:** signals **only create/update a human-triaged Board Ticket** (external text never auto-starts agents or Playbooks without a person, respecting Enterprise signal rules). Auto-triggering Playbooks/Watches from webhooks is opt-in on `local`/`saas` only.
  - Retires the dead `api/github_webhooks.py` global-secret stub.

---

### 5.4 Regulated Enterprise Alignment Boundaries

To ensure zero conflict with Enterprise install governance, the following explicit boundaries apply in `enterprise` edition unless amended by the Enterprise owner:
1. **Partner-pack writes vs read-only Enterprise packs:** `v1` stays immutable and read-only. In `enterprise` edition, write-capable `v2` packs are gated behind an install-level switch (`ENTERPRISE_PARTNER_WRITES_ENABLED`, default `False`), keeping regulated partner mutations routed through the Executor until an amending Enterprise decision updates the module standard.
2. **PR merge vs branch-forward Executor landing:** In `enterprise` edition, `ticket_pr_merge.py`'s merge action stays disabled by default (`ENTERPRISE_CORE_PR_MERGE_ENABLED=False`), preserving approver-signed grants and branch-forward landing while keeping read-only PR/check inspection active.
3. **External signals:** Ticket-only by default in `enterprise` (§5.3); no autonomous agent/Playbook triggers from untrusted external webhooks.
4. **Egress & WAF:** Private/GHES/MCP endpoints require matching explicit install egress rules (port 443) and `PRD-282` `OUTBOUND_PRIVATE_ALLOW` entries; large GitHub webhooks use the exact `/api/connectors/webhook` path.

---

## 6. Companion Track (Proposed `PRD-296`, Separately Gated): Zero-Token Git Branch-Guard Proxy & External `SandboxConnector`

To avoid blocking Wave 0–2 connectors on cloud sandbox verification and Enterprise cluster topology decisions, the code-execution PDLC bridge is specified here as a **separately gated companion PRD (`PRD-296`)** consuming Plane 1 (`github_app`, `aws_iam`) and Lane 1 (`github-pdlc` v2 pack):

### 6.1 Host-Side Smart-HTTP Git Branch-Guard Proxy
- **Transport:** Requires **TLS (`https://`)** for any non-loopback connection (plain `http://` permitted on `127.0.0.1` / loopback local dev only).
- **Ticket Git Grant:** Short-lived opaque `gtok_*` token bound to `{workspace_id, task_id, credential_id, repo, allowed_branch_prefix: "automatos/task-<id>-", allow_delete: false, allow_tags: false}`. **Zero real GitHub tokens enter the sandbox `env`, disk, or `/proc/self/environ`.**
- **Exact Smart-HTTP endpoints:**
  - `GET /info/refs?service=git-upload-pack` & `POST /git-upload-pack`: mints single-repo `contents: read` token via Plane 1 `github_app`, proxies clone/fetch.
  - `GET /info/refs?service=git-receive-pack`: mints single-repo `contents: read` token, proxies GitHub's ref advertisement back to `git push` so discovery works cleanly (optionally filtering advertised refs to default branch + ticket prefix).
  - `POST /git-receive-pack`: parses every pkt-line ref-update header (`<old-oid> <new-oid> <refname>`) **before forwarding upstream**:
    - Allows pushes **only** to `refs/heads/<allowed_branch_prefix>*`; hard-refuses `main`, `master`, `release/*`, tags, and other tickets' branches with HTTP `403` and a fail-closed audit row before GitHub is contacted.
    - Refuses deletes (`<new-oid> == 0000...0000`) when `allow_delete=False`.
    - **Force-push semantics:** Because a pkt-line header alone cannot prove ancestry without unpacking objects, force-pushes are **explicitly allowed within the ticket's own exclusive `automatos/task-<id>-*` prefix** (where only that ticket writes); strict fast-forward enforcement outside the prefix is moot because all non-prefix refs are already `403`-refused.
    - **Token scope:** Mints single-repo `permissions: {"contents": "write"}` ONLY — **never `workflows: write`**, so a sandbox push cannot add or modify `.github/workflows/`.
- **CI secret-exposure boundary (important):** Pushing agent-written code to `automatos/*` branches triggers repository CI workflows. Repositories adopting automated PDLC **must** withhold deployment/signing secrets from `push`/`pull_request` workflows on `automatos/*` branches (e.g. via protected GitHub Actions environments requiring human approval before any secret-bearing job runs).

### 6.2 `SandboxConnector` Protocol & Verification Status
```python
class SandboxConnector(Protocol):
    async def create_session(self, spec: SandboxSpec) -> SandboxHandle: ...
    async def sync_repo(self, handle: SandboxHandle, grant: GitGrant) -> RepoSyncResult: ...
    async def exec(self, handle: SandboxHandle, argv: Sequence[str], *, timeout_s: int = 300) -> ExecResult: ...
    async def copy_files(self, handle: SandboxHandle, files: Mapping[str, bytes]) -> None: ...
    async def read_artifacts(self, handle: SandboxHandle, paths: Sequence[str]) -> Dict[str, bytes]: ...
    async def destroy_session(self, handle: SandboxHandle) -> None: ...
```
- `exec` takes an **`argv` sequence** (never a shell string) to prevent shell-quoting bugs.
- `proxy_only` egress requires an explicit dependency strategy (pre-baked dependency layers in the signed sandbox image, an internal package mirror, or an explicit egress allowlist entry for package registries) so `pytest`/`npm ci` works offline.
- **Honest verification status today:**
  - **Live-verified:** local Docker microVM (`sbx`) + Branch-Guard Proxy (`git clone`, `pytest`, ticket-branch push, `HEAD:main` HTTP `403`, zero tokens in `/proc/self/environ`) **[B]**.
  - **Built-in shell verified only (custom PDLC image UNVERIFIED — Phase 2 open):** AWS Bedrock AgentCore built-in Code Interpreter and Azure ACA Dynamic Sessions built-in `Shell` were tested air-gapped, but neither ships `git`/`pytest`/`uv`; custom container/runtime images (`AgentCore Runtime` in VPC + IAM boundary fit, and `ACA Dynamic Sessions CustomContainer` in VNet) remain **unverified** and must pass Phase 2 before building cloud drivers.
  - **Enterprise K8s topology note:** Because Enterprise API pods hold no cluster token and network policies/registries are chart-fixed, an in-cluster Kubernetes sandbox driver must run as a **dedicated sandbox-runner service/controller** (not from the API pod directly), using signed images from the customer's registry and explicit chart-defined egress rules.

---

## 7. Decisions (All Open for Sign-Off Before Wave 0)

| # | Decision | Decider | Proposed Recommendation | Rationale |
|---|---|---|---|---|
| **D0** | `AGENTS.md` guardrail amendment (§4) | **Gerard** | Scope Composio-only rule to `saas`; permit declarative HTTP packs (`v1`/`v2`), Streamable HTTP MCP-Out, and core auth drivers everywhere. | Required by `AGENTS.md:146` before Wave 1 begins. |
| **D1** | `calls_composio` edition switch + Settings toggle | **Gerard** | `EditionCapabilities.calls_composio` (`False` default in `enterprise`, `ENTERPRISE_CALLS_COMPOSIO` opt-in, validated in `edition_start_up.py`), enforced at routes AND execution; optional workspace Settings toggle when edition allows. | Matches existing `hosted_services_by_setting` pattern and prevents non-route bypasses. |
| **D2** | In-core OAuth2/App JWT vs embedded broker (Nango) | **Gerard & Dave** | In-core Python drivers (`github_app`, `oauth2_pkce`, later `aws_iam`/`mtls`) on `CredentialStore` with Postgres advisory locks for refresh. | Zero extra runtime/DB/CVE surface in Enterprise; reuses `PRD-286` `/tools` and fail-closed audit. |
| **D3** | `PRD-282` `OUTBOUND_PRIVATE_ALLOW` amendment | **Gerard** | Depend on `PRD-282` US-102/104 (`purpose=host:port` exact, required `purpose`, refused in `saas`); amend allowed purposes to add `mcp` and `git_proxy` (no CIDRs). | Zero contradiction with `PRD-282` on `main`. |
| **D4** | Credential encryption & staged key rotation | **Gerard** | Depend on `PRD-281` Wave 1 (`CREDENTIAL_ENCRYPTION_KEYS_PREVIOUS`, fail-closed boot, startup decrypt probe, staged multi-replica re-encrypt job). | Zero contradiction with `PRD-281`; safe across rolling replica upgrades. |
| **D5** | Unified risk model on `ActionDefinition` | **Dave** | Extend `ActionDefinition.permission_level` (`read`/`internal_write`/`external_write`/`destructive`) + `requires_confirmation`; remove hardcoded `composio_` prefix logic in `classify_action()`. | One risk model across built-ins, packs, MCP-Out, and Composio. |
| **D6** | External tool-output fencing | **Dave** | Add shared `fence_external_tool_output()` covering all external connector & MCP outputs in Wave 0. | Mitigates indirect prompt injection before enabling write packs. |
| **D7** | `automatos-partner-pack/v2` writes & Enterprise gate | **Gerard** | Ship `v2` (writes require explicit `risk`, JSON body ≤4 depth / 32 KB, `v1` untouched); keep writes off by default in `enterprise` (`ENTERPRISE_PARTNER_WRITES_ENABLED=false`) until regulated Enterprise write rules are amended. | Unblocks custom connectors on `local`/`saas` without breaking read-only Enterprise pack rules. |
| **D8** | Lean API turns with `v2` packs | **Dave** | `lean_grant_for()` exposes `read` ops only by default; write-capable lean grants require explicit opt-in and keep claim-checking enabled. | Prevents silent collision with `#1782` lean claim-check bypass. |
| **D9** | Primary GitHub API surface | **Dave** | Curated 12-op `github-pdlc` v2 pack as default; official `github-mcp-server` supported via optional Lane 2 MCP-Out. | 9×–20× fewer schema tokens, 22% faster, 95.5% payload reduction, 0 extra CVEs **[B]**. |
| **D10** | MCP-Out transport & fail-closed annotation rules | **Gerard** | Zero-dep Streamable HTTP on `httpx` + `web_access`, stripping `icons`. Precedence: `destructiveHint=True` wins over `readOnlyHint=True`; non-`readOnlyHint` fails closed as `external_write`; `readOnlyHint=True` skips approval only on admin-trusted servers or admin-pinned `allow_tools`. | Defeats missing `destructiveHint` and untrusted-server annotation spoofing. |
| **D11** | Durable webhook acceptance, WAF exact path & polling | **Gerard & Dave** | Exact path `POST /api/connectors/webhook`, Postgres `connector_webhook_events` (`UNIQUE`) + `PRD-276` durable job before `202`, plus outbound poller / GitHub failed-delivery reconciler; ticket-only default in `enterprise`. | Eliminates dropped retries, single-node cache `503`s, WAF 8 KB rejections, and autonomous external webhook triggers in Enterprise. |
| **D12** | Core GitHub migration (`workspace_github` & `ticket_pr_merge`) | **Dave** | Prefer workspace `github_app`, fall back to Composio iff `composio_allowed`; keep core PR merge disabled by default in `enterprise` (`ENTERPRISE_CORE_PR_MERGE_ENABLED=false`). | Zero SaaS regression; respects Enterprise branch-forward landing. |
| **D13** | Module-host `partner-pack` socket & CLI Session Mode group | **Gerard** | Validate `partner-pack` data parts in `content.py` (`v1` always; `v2` writes governed by edition switch); add opt-in `connectors` group in `session_tool_groups.py`. | Clean module plug-in without touching PRD-290 sockets or prompt-cache stability. |
| **D14** | Split Git Proxy + `SandboxConnector` into companion `PRD-296` | **Gerard & Dave** | Ship Waves 0–2 (`PRD-295`) first; promote §6 into `PRD-296` once Phase 2 cloud sandbox spike + Enterprise sandbox-runner topology are decided. | Unblocks custom connectors and native GitHub immediately without waiting on sandbox decisions. |

---

## 8. Phased Waves & Stories (`PRD-295`)

### Wave 0 — Foundations, Guardrails & Prerequisites (3 small PRs)
- **S0.1 · `AGENTS.md` amendment + `calls_composio` (routes & execution) + `PRD-282` US-102/104 (`OUTBOUND_PRIVATE_ALLOW`) (M)**
  - **Files:** `AGENTS.md`, `orchestrator/core/editions.py`, `orchestrator/core/edition_start_up.py`, `orchestrator/config.py`, `orchestrator/core/security/web_access.py`, `orchestrator/api/{composio,tools}.py`, `orchestrator/modules/tools/execution/exec_composio.py`, `orchestrator/modules/tools/composio_tool_router.py`, `orchestrator/services/composio_sync_scheduler.py`, tests.
  - **Acceptance:**
    - [ ] `editions.for_name("enterprise").calls_composio` is `False` by default, validated by `edition_start_up.py`; when `False`, both `/api/composio/*` AND `ComposioToolExecutor` / schedulers / recipes refuse Composio execution cleanly.
    - [ ] `PRD-282` US-102/104 `OUTBOUND_PRIVATE_ALLOW` (`purpose=host:port`, exact host + port, required `purpose`, refused in `saas`) passes tests for `partner`, `model`, `mcp`, `git_proxy`; IMDS `169.254.169.254` remains unconditionally refused.
- **S0.2 · `PRD-281` Wave 1 Credential Hardening & Staged Rotation (M)**
  - **Files:** `orchestrator/core/credentials/encryption.py`, startup check, `PRD-276` re-encrypt job behind admin step-up, tests.
  - **Acceptance:**
    - [ ] Missing `CREDENTIAL_ENCRYPTION_KEY` stops startup except true first-run `local` with 0 credentials; startup decryption probe verifies stored ciphertext; `CREDENTIAL_ENCRYPTION_KEYS_PREVIOUS` supports zero-downtime multi-replica staged rotation.
- **S0.3 · `ActionDefinition` Risk Extension + External Tool-Output Fencing (S)**
  - **Files:** `orchestrator/modules/tools/discovery/action_registry.py`, `orchestrator/modules/policy/policy_document.py`, `orchestrator/modules/tools/untrusted_output.py`, `orchestrator/modules/tools/partner/offer.py`, `orchestrator/modules/tools/unified_executor.py`, tests.
  - **Acceptance:**
    - [ ] `ActionDefinition.permission_level` supports `read` / `internal_write` / `external_write` / `destructive`; `classify_action()` reads it uniformly for partner packs, MCP-Out, and Composio.
    - [ ] All external connector outputs pass through `fence_external_tool_output()` before reaching the model, with unit tests verifying boundary markers and prompt-injection neutralization.

### Wave 1 — In-Core Auth Plane + Custom Connectors (`automatos-partner-pack/v2`) + `/tools` UI (3 PRs)
- **S1.1 · Plane 1 Auth Drivers: `github_app` & `oauth2_pkce` (M)**
  - **Files:** `orchestrator/core/credentials/types.py`, `orchestrator/core/credentials/drivers/{github_app,oauth2_pkce}.py`, `orchestrator/api/connectors_oauth.py`, `orchestrator/modules/codegraph/github_auth.py`, tests.
  - **Acceptance:**
    - [ ] `github_app` mints single-repo, minimal-permission installation tokens (never `workflows: write`) via `web_access.build_pinned_request()`, supports custom GHES `api_base_url`, caches ≤45 min, enforces fail-closed audit logging, and marks `expired` on revocation.
    - [ ] `oauth2_pkce` enforces single-use 10-min CSRF `state` bound to `(workspace_id, user_id, connection_id)`, exact redirect-URI allowlist, `workspace` vs `user` scope isolation (rejecting cross-user token access), Postgres advisory lock on refresh, fail-closed audit, and `PRD-286` `notify_expired()` on `invalid_grant`.
- **S1.2 · `automatos-partner-pack/v2` + Reference 12-op GitHub Pack + Lean Guard (M)**
  - **Files:** `orchestrator/modules/tools/partner/{pack,request,client,store,offer,runner}.py`, `orchestrator/modules/tools/partner/packs/github_pdlc_v2.json`, `orchestrator/consumers/chatbot/lean_turn.py`, tests.
  - **Acceptance:**
    - [ ] `v1` packs pass unchanged; `v2` supports `POST`/`PUT`/`PATCH`/`DELETE` with mandatory `risk`, bounded JSON Schema `body` (depth ≤4, ≤32 KB), `github_app`/`oauth2_app_connection` auth, `purpose="partner"` private hosts, rate/concurrency caps, fail-closed audit, and `fence_external_tool_output()`.
    - [ ] `ENTERPRISE_PARTNER_WRITES_ENABLED=false` blocks write ops in `enterprise`; `lean_grant_for()` offers `read` ops only by default on lean turns.
- **S1.3 · `/tools` Custom Connectors UI + OpenAPI Importer + Module Host & CLI Session Wiring (M)**
  - **Files:** `orchestrator/api/{tools,partner_packs}.py`, `frontend/app/(dashboard)/tools/*`, `orchestrator/scripts/import_openapi_pack.py`, `orchestrator/services/module_host/{content,switching}.py`, `orchestrator/services/session_tool_groups.py`, tests.
  - **Acceptance:**
    - [ ] `/tools` shows workspace custom packs & `github_app`/`oauth2_pkce` connections with 4-state health, live dry-run test on a `read` op, and agent assignment picker; `import_openapi_pack.py` generates valid `v2` packs.
    - [ ] Module `partner-pack` data parts validate in `content.py` and switch on/off without losing credentials; CLI Session Mode opt-in `connectors` group exposes assigned packs without mutating mid-session tool lists.

### Wave 2 — Remote & In-VPC MCP-Out + Native GitHub Decoupling + Durable Webhooks/Polling (4 PRs)
- **S2.1 · Zero-Dep Streamable HTTP MCP-Out Client & Strict Policy Adapter (M)**
  - **Files:** `orchestrator/modules/tools/mcp_out/{client,registry,runner}.py`, `orchestrator/modules/tools/{tool_router,unified_executor}.py`, tests.
  - **Acceptance:**
    - [ ] Connects via `httpx` + `web_access.build_pinned_request(purpose="mcp")`, strips `icons` on `tools/list`, enforces `allow_tools` & `max_tools <= 30`, fail-closed audit, and `fence_external_tool_output()`.
    - [ ] Strict precedence tests: `destructiveHint=True` beats `readOnlyHint=True`; missing/false `readOnlyHint` fails closed as `external_write` + approval; `readOnlyHint=True` skips approval only on admin-trusted servers or admin-reviewed `allow_tools`.
- **S2.2 · Workspace MCP Server Routes & `/tools` UI (S)**
  - **Files:** `orchestrator/api/{mcp_connectors,tools}.py`, `frontend/app/(dashboard)/tools/*`, tests.
  - **Acceptance:**
    - [ ] Workspace admins can register, test, review & pin `allow_tools`, toggle `trust_read_only_hints`, assign agents, refresh schemas, and remove MCP servers in `/tools`.
- **S2.3 · Native GitHub Core Decoupling (`workspace_github.py` & `ticket_pr_merge.py`) (S)**
  - **Files:** `orchestrator/api/workspace_github.py`, `orchestrator/services/ticket_pr_merge.py`, tests.
  - **Acceptance:**
    - [ ] With `calls_composio=False` and an active `github_app` connection, repo listing, read-only clone credential issuance, and PR readiness checks work natively; core PR merge works on `local`/`saas` and stays off by default in `enterprise` (`ENTERPRISE_CORE_PR_MERGE_ENABLED=false`).
- **S2.4 · Durable Exact-Path Webhook Receiver + Zero-Ingress Poller / GitHub Delivery Reconciler (M)**
  - **Files:** `orchestrator/api/connector_webhooks.py`, `orchestrator/core/models/connector_webhooks.py`, `orchestrator/services/{connector_signals,connector_poller}.py`, `orchestrator/api/github_webhooks.py` (retire dead stub), tests.
  - **Acceptance:**
    - [ ] `POST /api/connectors/webhook` verifies HMAC, persists `connector_webhook_events` (`UNIQUE(connection_id, delivery_id)`) + enqueues `PRD-276` job in one transaction before returning `202`; routing failures retry cleanly without losing events or requiring Redis.
    - [ ] Outbound poller / GitHub failed-delivery reconciler recovers missed events and works with zero inbound internet access; `enterprise` creates human-triaged tickets only by default.

### Companion Track (`PRD-296`, Separately Gated After Phase 2 Sandbox Verification)
- **Git Branch-Guard Proxy** (TLS required off-loopback, `GET /info/refs?service=git-receive-pack` + `POST /git-receive-pack` pkt-line inspector, `contents: write` only / never `workflows: write`, exclusive ticket-prefix force-push allowed, non-prefix HTTP `403`).
- **`SandboxConnector` protocol** (`create_session`, `sync_repo`, `exec(argv)`, `copy_files`, `read_artifacts`, `destroy_session`) with `docker_local` first, dedicated in-cluster Kubernetes sandbox-runner service for Enterprise, and cloud microVM drivers (`ACA Dynamic Sessions CustomContainer`, `AWS AgentCore Runtime`) only after Phase 2 verification confirms custom-image & IAM fit.

---

## 9. Security Model & Risks

| Threat / Risk | Mitigation |
|---|---|
| Indirect prompt injection via external GitHub issues, PR comments, or MCP responses | Dedicated `fence_external_tool_output()` (S0.3) wraps all external tool outputs; `response.keep` strips untrusted metadata; writes require Policy Gate approval; lean turns remain read-only by default (D8). |
| Untrusted remote MCP server spoofs `readOnlyHint: true` or omits `destructiveHint` | `destructiveHint: true` always wins; any tool where `readOnlyHint is not True` fails closed to `external_write` + approval; `readOnlyHint: true` only skips approval on admin-trusted servers or admin-pinned `allow_tools` (D10). |
| Composio still invoked via background scheduler, Playbook, or tool executor when disabled | `calls_composio` enforced at every route AND execution/scheduler entry point (S0.1). |
| Cross-user OAuth token misuse or callback CSRF | Explicit `scope_kind` (`workspace` vs `user`, bound to `user_id`), single-use 10-min `state` bound to `(workspace_id, user_id, connection_id)`, exact redirect-URI allowlist, Postgres advisory lock on refresh (S1.1). |
| SSRF / Cloud IMDS (`169.254.169.254`) via private connector or MCP URL | Strict `PRD-282` `purpose=host:port` exact allowlist (`saas` refuses it), DNS-pinned `build_pinned_request()`, redirects refused, IMDS unconditionally blocked (S0.1). |
| Audit log dropped silently or multi-replica key rotation breaks in-flight tokens | Fail-closed `credential_audit_logs` write on every driver/lane; `PRD-281` staged multi-replica `MultiFernet` rollout + durable re-encrypt job (S0.2). |
| Webhook event loss on routing error, Redis maintenance, WAF 8 KB cap, or GitHub outage | Exact path `POST /api/connectors/webhook`, Postgres transactional acceptance + `PRD-276` retry queue (zero Redis dependency), plus scheduled GitHub delivery reconciliation / outbound polling (S2.4). |
| *(Companion `PRD-296`)* Sandbox steals GitHub creds, pushes to `main`, modifies `.github/workflows/`, or triggers secret-bearing CI on untrusted code | Zero real tokens in sandbox (`gtok_*` over TLS only); pkt-line HTTP `403` on non-prefix refs; push token never carries `workflows: write`; repos must gate secret-bearing CI jobs behind required-approval environments on `automatos/*` branches (§6.1). |

---

## 10. Open Questions & Verify at Build

1. **GitHub App Manifest creation helper in `/tools` (`[?]`):** Adding a 2-click GitHub App manifest flow (`POST /settings/apps/new`) in S1.3 cuts self-hosted GitHub App setup from 10 minutes to 30 seconds. Recommended: include in S1.3 for `local`/self-hosted.
2. **Verify at build:**
   - Live `github_app` single-repo + minimal-permission token narrowing on both `github.com` and custom `api_base_url` (mock GHES), confirming `workflows` permission is never granted.
   - Live MCP-Out `tools/list` `icons` stripping and strict annotation precedence against `ghcr.io/github/github-mcp-server`.
   - Confirm `api/recipe_executor.py`, `api/workflow_recipes.py`, and `services/composio_sync_scheduler.py` produce zero 500s or spurious retries when `calls_composio=False`.
   - Confirm `POST /api/connectors/webhook` handles >8 KB GitHub payloads, duplicate deliveries, and mid-routing failures without losing events.
