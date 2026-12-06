# PRD-295: In-Boundary Connectors & Sandbox Bridge — Custom Connectors, Remote MCP-Out, and Zero-Token GitHub PDLC

**Status:** Draft for review, 6 Dec 2026. Nothing in this PRD is built yet. Decisions D1 to D16 (§7) each carry a recommendation, and the recommendation stands unless the owner changes it.
**Owner:** Dave · **Reviewer:** Gerard
**Grounded on:** `automatos-ai` `main @ 06e0158e3` and `automatos-product` `origin/main @ 76d364d` (`IDEA-029`, `IDEA-023`, `IDEA-006`, `EXP-004`, `EXP-005`).
**Labels:** **[T]** read in `automatos-ai` code at `06e0158e3`; **[P]** verified in `automatos-product` spikes (`EXP-004`, `EXP-005`, Top-5 vendor MCP audit) at `76d364d`; **[I]** intended, to be confirmed during build; **[?]** open for decision.
**Relates to:** `PRD-275` (Partner tool packs), `PRD-281` (Credential key rotation, draft), `PRD-282` (Outbound SSRF guard), `PRD-283` (Antigravity CLI host), `PRD-286` (Tools in one place), `PRD-288` / `PRD-290` (Module host & sockets), `PRD-234`/`PRD-245` (CLI Session Mode & loopback MCP-In).
**Type:** Extension. The credential store, partner tool packs, unified `/tools` surface, DNS-pinned outbound guard, GitHub App JWT minting, webhook verifier, and module host all exist. This PRD widens and joins them into one in-boundary connector and external-sandbox bridge without adding a third-party broker.

---

## 1. Introduction & Why

Agents in Automatos reach third-party SaaS apps through Composio (`backend.composio.dev`), a hosted broker that holds OAuth tokens and sees payloads **[T]**. That works for Automatos SaaS, and it breaks two core goals:

1. **Custom & Enterprise (in-boundary) connectors (`IDEA-029`).** Self-hosted, homelab, and regulated Enterprise installs need agents to reach internal APIs, private git hosts (GitHub Enterprise Server, GitLab), and SaaS apps **without a hosted third-party broker in the path**. Today `PRD-275` supports `GET`-only public-HTTPS partner packs with static `generic_api` keys and no UI **[T]**.
2. **Full Agentic PDLC with external sandbox builds (`IDEA-006`).** Taking a ticket from issue → code change → tests/build inside an isolated external sandbox (Docker microVM, Kubernetes pod, Azure ACA Dynamic Sessions, AWS Bedrock AgentCore Runtime) → feature branch push → PR → human approval → merge requires two things Composio cannot safely provide:
   - **`git` over HTTPS inside an ephemeral sandbox** without handing a raw GitHub token, GitHub App private key, or signing key to untrusted code running inside the sandbox;
   - **focused PR/issue/check/merge operations** routed through Automatos's Policy Gate and Approvals, decoupled from Composio.

### Why we do not rebuild Composio's "899 endpoints & 46 triggers"
Live benchmarking in `EXP-004` (`automatos-product` `insights/2026-12-03-github-pack-vs-mcp-spike.md`, `met: yes`) and our Top-20 enterprise systems audit (`IDEA-029`) proved three things **[P]**:
- **Tool bloat hurts agents.** A curated 12-operation declarative GitHub pack uses **~944–1,482 schema tokens** vs **13,254 tokens** (PDLC toolsets) or **28,326 tokens** (all 94 tools) on `github/github-mcp-server v2.3.0`, runs **22% faster** (`619 ms` vs `794 ms`), shrinks responses by **95.5%** via `response.keep` (`41 KB` → `1.8 KB`), and adds **0 pods / 0 CVEs** (vs 2 HIGH CVEs in `github-mcp-server v2.3.0`) **[P]**.
- **Vendors maintain MCP servers for the long tail.** Where an official or customer-hosted Streamable HTTP MCP server exists (e.g. Linear, Atlassian DC OSS, Snowflake/Postgres, customer internal MCP), Automatos should speak MCP-Out directly behind its own auth, SSRF guard, and policy gate — not wrap 50 SDKs **[P]**.
- **Code execution & `git push` are not REST problems.** `EXP-005` proved live inside Docker `sbx v0.55.0` that a **host-side Smart-HTTP `git-receive-pack` Branch-Guard Proxy** lets a sandbox `git clone`, run `pytest`, and `git push` to a ticket branch (`1,782 ms`) with **zero real GitHub tokens in sandbox `env` or `/proc/self/environ`**, while hard-refusing `git push origin HEAD:main` with HTTP `403` (`612 ms`) before GitHub is ever contacted **[P]**.

---

## 2. What exists today (`main @ 06e0158e3`)

All paths are under `orchestrator/` unless prefixed with `services/`, `frontend/`, or `docs/`.

| Area | Today **[T]** | Where |
|---|---|---|
| Partner tool packs (`PRD-275`) | Behind `PARTNER_TOOLS_ENABLED` (default `False`). `automatos-partner-pack/v1` is strictly `GET`-only, scalar params only (`string`/`integer`/`number`/`boolean`), `generic_api` credentials only, public HTTPS only, `response.keep` pruning, dual-grant (`configuration.agents` + `agent.configuration.partner_packs`), mandatory `credential_audit_logs` write (`partner_call`). Stored in `workspace_tool_config` (`tool_id = "partner:<name>"`). | `modules/tools/partner/{pack,request,client,shape,store,offer,runner}.py`, `api/partner_packs.py:63-96` |
| Unified `/tools` UX (`PRD-286`) | Merged. 4-state lifecycle (`active`, `pending`, `disconnected`, `expired`) on `composio_connections`, `needs_connecting`, `connect_app@1` typed chat part, `mark_expired()` + expiry bell/Go push. | `api/tools.py`, `core/models/composio.py:41-52`, `core/composio/expired_connections.py:89-111`, `consumers/chatbot/turn_parts.py:12` |
| Edition switches | `HOSTED_SERVICE_SETTINGS` gates `calls_theme_revocations`, `calls_cloud_sync`, `calls_cloud_items` in `enterprise`. **No `calls_composio` capability exists.** | `core/editions.py:85-215, 305, 335-339` |
| Credential vault | Workspace-scoped Fernet `credentials` + `credential_audit_logs` + 31 seeded `credential_types` (`generic_api`, `oauth2_token`, `http_basic_auth`, `github_api`, etc.). Missing `CREDENTIAL_ENCRYPTION_KEY` silently auto-generates a new key; `rotate_key()` raises `NotImplementedError`. | `core/credentials/{service,encryption,types,tester,destinations}.py`, `core/credentials/encryption.py:46-98, 215-225` |
| GitHub App JWT minting | `github_auth.py` already mints RS256 JWTs (`PyJWT`) and exchanges them for 50-min cached installation tokens — but reads global env vars (`GITHUB_APP_ID` etc.), requests unscoped tokens, hardcodes `api.github.com`, and bypasses `web_access.py`. | `modules/codegraph/github_auth.py:1-81`, `config.py:838-840` |
| Outbound SSRF guard (`PRD-282`) | DNS-pinned `resolve_outbound_async()` + `build_pinned_request()` unconditionally block RFC1918, loopback, link-local/IMDS (`169.254/16`), CGNAT, and IPv6 private/embedded ranges. **Wave 1 (`OUTBOUND_PRIVATE_ALLOW` + `purpose`) is not built yet** (0 matches in `orchestrator/`). | `core/security/web_access.py:106-267`, `core/security/url_validator.py:18-77` |
| Policy risk classification | `_EXTERNAL_TOOL_PREFIXES = ("composio_", "workspace_exec")`; `classify_action()` maps Composio/workspace_exec to `RISK_EXTERNAL` and classifies every other unknown tool (including read-only partner packs and future MCP tools) as `RISK_INTERNAL_WRITE`. | `modules/policy/policy_document.py:235-272` |
| Core GitHub-via-Composio coupling | `api/workspace_github.py:114-250` hardcodes Composio for repo listing + raw token URL injection into `git_clone`; `services/ticket_pr_merge.py:223-300` hardcodes `ComposioToolExecutor` for PR checks & merge; `api/recipe_executor.py` & `api/workflow_recipes.py` couple Playbooks/triggers to Composio. | `api/workspace_github.py`, `services/ticket_pr_merge.py`, `api/recipe_executor.py`, `api/workflow_recipes.py` |
| Inbound webhooks | `POST /api/webhooks/ws/{workspace_key}` verifies HMAC-SHA256 & Slack v0; `services/webhook_dedup.py` deduplicates in Redis (fails open on outage); `POST /api/github/webhook` uses a global secret and is a PRD-125 no-op stub. | `api/webhooks.py:51-154, 846`, `api/github_webhooks.py:56-150`, `services/webhook_dedup.py:97-124` |
| Module host sockets (`PRD-288`/`290`) | 12 sockets in `manifest.py:50-65`, including `partner-pack`, `signal-source`, and `service`. `content.py` does not validate `partner-pack` or `signal-source` yet; `switching.py` does not install them yet. | `services/module_host/{manifest,content,switching}.py` |
| Loopback MCP-In & CLI `--dev-box` | `/api/v1/session-tools/mcp` speaks hand-written zero-dep JSON-RPC 2.0 Streamable HTTP (`session_tools_rpc.py`); partner packs are excluded from CLI sessions (`session_tool_groups.py`). `cli-host`'s `--dev-box` injects raw static `GH_TOKEN` into sandbox env and scrubs logs after the fact (Claude Code only). | `api/session_tools.py`, `services/session_tools_rpc.py`, `services/session_tool_groups.py`, `services/cli-host/automatos_cli_host/dev_box.py:53, 86-275` |
| External sandbox runners | No ephemeral per-ticket `SandboxConnector` exists in `orchestrator/`; `services/workspace-worker/` is a shared long-lived container. | `modules/tools/execution/exec_workspace.py`, `services/workspace-worker/` |

---

## 3. What stops it today

| # | Blocker | Where |
|---|---|---|
| B1 | **No `calls_composio` edition switch.** Enterprise installs cannot disable Composio by default through `editions.current()`. | `core/editions.py:305, 335-339` **[T]** |
| B2 | **Private/in-VPC endpoints are unconditionally blocked.** `web_access.py` has no `OUTBOUND_PRIVATE_ALLOW` or `purpose` parameter, so GHES, Jira DC, and in-VPC MCP servers fail SSRF checks. | `core/security/web_access.py:106-218` **[T]** |
| B3 | **Credential store is not enterprise-hardened for OAuth refresh tokens & App private keys.** Missing `CREDENTIAL_ENCRYPTION_KEY` silently generates a fresh key on boot, and `rotate_key()` raises `NotImplementedError`. | `core/credentials/encryption.py:46-98, 215-225` **[T]** |
| B4 | **Policy plane misclassifies non-Composio connectors.** `classify_action()` hardcodes `composio_` prefixes and falls back to `RISK_INTERNAL_WRITE` for unknown tools — both over-restricting read-only packs and under-restricting destructive MCP/write tools. | `modules/policy/policy_document.py:235-272` **[T]** |
| B5 | **`PRD-275` cannot perform writes, send JSON bodies, use OAuth2/App JWT, or reach private hosts.** Every custom connector is stuck at read-only public GETs with static API keys and no UI. | `modules/tools/partner/{pack,request,client,store}.py` **[T]** |
| B6 | **No Remote / In-VPC MCP-Out client.** Automatos has MCP-In (`session_tools_rpc.py`), not MCP-Out (`IDEA-023`); also `EXP-004` showed raw MCP servers bloat schemas with `icons` (48%–57%) and omit `destructiveHint` on `merge_pull_request`. | `automatos-product` `EXP-004` **[P]** |
| B7 | **Core GitHub flows are hardcoded to Composio.** Workspace repo listing/cloning (`workspace_github.py`) and human-approved PR checks/merge (`ticket_pr_merge.py`) stop working when Composio is off. | `api/workspace_github.py:114-250`, `services/ticket_pr_merge.py:223-300` **[T]** |
| B8 | **No zero-token Git boundary or `SandboxConnector` for external sandbox builds.** `dev_box.py` injects raw `GH_TOKEN` into sandbox env (readable by any test/script inside the sandbox), and `orchestrator/` has no adapter to launch external sandboxes (Docker `sbx`, K8s, ACA Dynamic Sessions, AWS AgentCore Runtime). | `services/cli-host/.../dev_box.py:212-216` **[T]**, `EXP-005` **[P]** |
| B9 | **No declarative inbound webhook-to-signal route.** Triggers are tied to Composio (`workflow_recipes.py`) while `api/github_webhooks.py` is a dead global-secret stub. | `api/workflow_recipes.py:111-166`, `api/github_webhooks.py:56-150` **[T]** |
| B10 | **CLI Session Mode cannot call workspace connectors.** `session_tool_groups.py` omits partner packs and connectors, so session-mode agents cannot use custom workspace connectors. | `services/session_tool_groups.py:38-73` **[T]** |

---

## 4. Goals and Non-Goals

### Goals
- **One unified connector model across all editions** (`local`, `saas`, `enterprise`), surfaced in `PRD-286`'s `/tools` page with the same 4-state lifecycle (`active`, `pending`, `disconnected`, `expired`), `needs_connecting`, `connect_app@1` chat card, expiry alerts, and audit trail.
- **Zero hosted connector broker required in Enterprise (or homelab).** `calls_composio` defaults to `False` in `enterprise` (opt-in via `ENTERPRISE_CALLS_COMPOSIO=true`) and stays `True` in `saas`/`local`.
- **Self-service Custom Connectors without writing Python.** Operators and module authors can author, import (from OpenAPI), validate, test, and install `automatos-partner-pack/v2` packs with opt-in writes, JSON bodies, `generic_api` / `github_app` / `oauth2_pkce` auth, and private in-VPC hosts.
- **Safe Remote / In-VPC MCP-Out.** Workspaces can attach Streamable HTTP MCP servers behind DNS-pinned SSRF protection, pinned tool allowlists, `icons` stripping, untrusted-text quarantine, and fail-closed `readOnlyHint` policy gating.
- **End-to-end zero-token Agentic PDLC with external sandboxes.** An agent can claim a ticket, spin up an isolated external sandbox (local Docker `sbx`, K8s pod, Azure ACA Dynamic Sessions, or AWS AgentCore Runtime), `git clone` via a **host-side Smart-HTTP Git Branch-Guard Proxy** (zero real GitHub tokens inside the sandbox; protected branches hard-refused at HTTP `403`), run tests/builds, push a ticket branch, open a PR via the GitHub connector, and let a human review & merge via native GitHub App auth.
- **Module-host plug-in ready.** Modules (`PRD-288`/`PRD-290`) can ship `partner-pack` and `signal-source` data parts that validate at install and switch on/off cleanly without losing credentials or audit logs.

### Non-Goals
- **No rebuilding Composio's 899 endpoints or 46 triggers per SaaS app.** Curated packs cover the 8–15 core operations; official/in-VPC MCP servers cover deeper surfaces; Composio remains available on SaaS.
- **No third-party OAuth broker runtime (e.g. Nango) in Enterprise core.** Adding a Node/TS service and second database schema adds supply-chain and compliance surface we do not need when `CredentialStore` and `PRD-286` already exist in Python/FastAPI.
- **No raw GitHub tokens, GitHub App private keys, or artifact signing keys inside any agent sandbox.** Sandboxes receive only an opaque per-ticket proxy capability token. Separate signed builds & Executor release grants stay outside the coding sandbox (`IDEA-006`).
- **No removal of Composio on Automatos SaaS.** Existing SaaS connections, Playbooks, and triggers keep working untouched.
- **No arbitrary unsigned `stdio` MCP subprocesses spawned inside the orchestrator pod.** In-core MCP-Out speaks Streamable HTTP only; any `stdio`-only vendor MCP runs out-of-process as a customer-hosted sidecar (`service` part) behind an HTTP bridge.

---

## 5. Architecture — Three Orthogonal Planes, Four Execution Lanes

Instead of coupling Auth, Tool Execution, and Webhooks into one vendor monolith per app, every connector plugs into three orthogonal planes:

```mermaid
flowchart TB
  subgraph UX["Unified Surface (PRD-286 + Policy Gate)"]
    ToolsUI["/tools UI · Agent Picker · connect_app@1 Card · Expiry Alerts"]
    Policy["Policy Gate (ConnectorToolRisk) · Approvals · Audit Log · Untrusted-Text Quarantine"]
  end

  subgraph Plane1["Plane 1 · Connection, Auth & Network (Built ONCE)"]
    Vault["CredentialStore (Fail-Closed Encryption + Multi-Key Hook + Audit)"]
    Auth["Auth Drivers: generic_api | http_basic | github_app (app_jwt) | oauth2_pkce"]
    Net["web_access.py (DNS-Pinned SSRF + OUTBOUND_PRIVATE_ALLOW by purpose)"]
  end

  subgraph Plane2["Plane 2 · Four Pluggable Execution Lanes"]
    L1["Lane 1 · Declarative HTTP Pack (PRD-275 v2)"]
    L2["Lane 2 · Remote / In-VPC MCP-Out (Streamable HTTP)"]
    L3["Lane 3 · Native / Service Connectors (Git Branch-Guard Proxy + SandboxConnector)"]
    L4["Lane 4 · Composio Adapter (gated by calls_composio)"]
  end

  subgraph Plane3["Plane 3 · Inbound Triggers (Built ONCE)"]
    WH["POST /api/connectors/{connection_id}/webhook (HMAC + Dedup)"]
    Map["Declarative Event → automatos-signal/v1 Mapper"]
    Route["Board Inbox · Watches · Playbooks"]
  end

  ToolsUI --> Policy
  Policy --> L1 & L2 & L3 & L4
  L1 & L2 & L3 --> Auth --> Vault
  L1 & L2 & L3 --> Net
  WH --> Map --> Route
```

---

### 5.1 Plane 1 — Connection, Auth & Network Plane

#### A. Edition capability `calls_composio` (Wave 0)
- Add `calls_composio: bool` to `EditionCapabilities` (`core/editions.py`) and register `"calls_composio": "ENTERPRISE_CALLS_COMPOSIO"` in `HOSTED_SERVICE_SETTINGS` (`:335-339`).
- Defaults: `local=True`, `saas=True`, `enterprise=False` (opt-in via `ENTERPRISE_CALLS_COMPOSIO=true`).
- When `calls_composio` is `False`: `/api/composio/*` and Composio marketplace/sync/connect routes return `403` with a clear enterprise message pointing to in-boundary connectors; `/api/tools/*` and `/tools` UI continue working seamlessly over Lanes 1–3.

#### B. Purpose-scoped outbound private-host allowlist (Wave 0 — completes PRD-282 Wave 1 seam)
- Extend `resolve_outbound()` / `resolve_outbound_async()` (`core/security/web_access.py`) with `purpose: str = "fetch"`.
- Add `OUTBOUND_PRIVATE_ALLOW` env setting (comma-separated entries of `<purpose>:<host-or-cidr>`, e.g. `connector:github.corp.internal,mcp:10.42.0.0/16`).
- Allowed purposes for private hosts: `partner`, `connector`, `mcp`, `git_proxy` only. General web fetches (`fetch`), webhooks/callbacks (`callback`), and link-local cloud metadata (`169.254.0.0/16`, `fe80::/10`, `fd00:ec2::254`) remain **unconditionally blocked** regardless of configuration.
- DNS-pinned IP resolution (`build_pinned_request`), `trust_env=False`, `verify=True` (with optional workspace/install CA bundle for private CAs), and no-3xx-redirect enforcement remain mandatory on every private-host call.

#### C. Fail-closed credential encryption & rotation seam (Wave 0 — aligns with PRD-281)
- In `enterprise` and `saas` editions, `EncryptionService.__init__()` (`core/credentials/encryption.py:46-98`) **must fail closed at startup** if `CREDENTIAL_ENCRYPTION_KEY` is absent (never silently generating an ephemeral key that orphans stored OAuth refresh tokens or GitHub App private keys on pod restart). Local dev retains auto-generate to `.credential_key`.
- Accept comma-separated Fernet keys in `CREDENTIAL_ENCRYPTION_KEY` via `cryptography.fernet.MultiFernet` (first key encrypts, all keys decrypt) and implement `rotate_key()` (replacing `NotImplementedError` at `:215-225`) so key rotation works without downtime.

#### D. Reusable Auth Drivers on `CredentialStore` (Wave 1)
All drivers live under `orchestrator/core/credentials/drivers/`, never return secrets to the LLM, emit `credential_audit_logs` on every token mint/access, and surface 4-state health (`active` / `pending` / `disconnected` / `expired`) into `PRD-286`'s `/tools` surface:

| Driver | Credential Type | Stored Fields (Fernet-encrypted) | Runtime Behaviour |
|---|---|---|---|
| **Static HTTP** *(existing)* | `generic_api`, `http_basic_auth` | `base_url`, `api_key` / `username`+`password`, `auth_header` | Injects `Authorization: Bearer` / `Basic` / validated `*Key`/`*Token` header. |
| **`github_app`** *(new, generalizes `codegraph/github_auth.py`)* | `github_app` | `app_id`, `installation_id`, `private_key_pem`, optional `api_base_url` (default `https://api.github.com`, supports GHES), optional `allowed_repos` (`["owner/repo", ...]`) | Signs 9-min RS256 JWT via `PyJWT`, exchanges via `web_access.build_pinned_request` at `POST {api_base_url}/app/installations/{installation_id}/access_tokens` with **minimal `repositories` + `permissions` narrowing**, caches per `(credential_id, repo, perm_set)` in memory/Valkey for ≤45 min. Marks connection `expired` (via `PRD-286` alert) if GitHub returns `401`/`403` installation revoked. |
| **`oauth2_pkce`** *(new)* | `oauth2_app_connection` | `client_id`, optional `client_secret` (BYO OAuth App), `authorize_url`, `token_url`, `scopes`, `access_token`, `refresh_token`, `expires_at`, optional `pkce_verifier` | Standard Authorization Code + S256 PKCE flow via `/api/connectors/{id}/oauth/start` + `/callback` (with optional RFC 7591 Dynamic Client Registration for MCP OAuth 2.1). Refreshes tokens under a **distributed Valkey/Postgres advisory lock** (preventing concurrent refresh-token rotation races). On refresh failure (`invalid_grant`), transitions status `active -> expired` and fires `PRD-286` `notify_expired()` (bell + Go push). |

---

### 5.2 Plane 2 — Execution Lanes & Policy Risk Model

#### A. Unified `ConnectorToolRisk` in the Policy Plane (Wave 0)
Replace hardcoded `composio_` prefix matching in `modules/policy/policy_document.py:235-272` with explicit tool risk metadata carried on every `ToolDescriptor`:
- `risk`: `read` | `internal_write` | `external_write` | `destructive`
- `requires_approval`: `bool` (default `False` for `read`, `True` for `external_write` and `destructive` unless workspace policy explicitly relaxes an operation)
- `classify_action()` reads `tool_risk` first (falling back to existing `platform_*` / `composio_` / `RISK_INTERNAL_WRITE` rules only for legacy descriptors without `tool_risk`).
- Every connector tool call output is wrapped in the existing untrusted-external-data boundary before entering model context.

#### B. Lane 1 — Custom & Curated Declarative HTTP Packs (`automatos-partner-pack/v2`, Wave 1)
Backward-compatible upgrade of `PRD-275` (`v1` packs continue to parse and run identically):

| Field / Capability | `v1` (shipped) **[T]** | `v2` (PRD-295) **[I]** |
|---|---|---|
| Schema ID | `automatos-partner-pack/v1` | `automatos-partner-pack/v2` (both accepted) |
| HTTP methods | `GET` hardcoded | `method`: `"GET"` (default), `"POST"`, `"PUT"`, `"PATCH"`, `"DELETE"` |
| Risk metadata | None (classified `internal_write`) | `GET` defaults to `risk: "read"`. Any non-`GET` op **must** declare `risk: "external_write" \| "destructive"` (and optional `requires_approval`, default `true` on `destructive` and `external_write`). Validation refuses a write op without explicit `risk`. |
| Request parameters & body | Scalar query/path params only | Path/query params stay scalar; non-`GET` ops may declare `body` JSON Schema (nested objects/arrays allowed, bounded to max depth `4`, max serialized body `32 KB`, `additionalProperties: false`). |
| Auth drivers | `generic_api` only | Declares `auth_types: ["generic_api" \| "http_basic_auth" \| "github_app" \| "oauth2_app_connection"]`; for `github_app`, each op declares minimum GitHub `permissions` (e.g. `{"pull_requests": "write"}`) and repo template (`{owner}/{repo}`) so Plane 1 mints single-repo narrowed tokens. |
| Network | Public HTTPS only | Uses `web_access.resolve_outbound_async(url, purpose="partner")`, unlocking `OUTBOUND_PRIVATE_ALLOW` for private/GHES/internal enterprise APIs while preserving DNS pinning and IMDS blocks. |
| Rate & concurrency caps | None | Per-pack defaults: `max_concurrency = 4`, `max_calls_per_minute = 60` (configurable per workspace install). |
| Response shaping | `response.keep` (1–60 dotted paths, max `6,000` chars) | Kept intact (95.5% payload reduction verified in `EXP-004`). |
| UI & authoring | API only (`PUT /api/partner-packs/{name}`) | Unified `/tools` UI ("Custom Connectors" tab: upload/edit JSON, run live dry-run test on a `read` op, connect credential, assign to agents) + CLI `automatos-connector import-openapi <spec.yaml>` generating a validated `v2` pack for selected endpoints. |
| Module host & CLI sessions | Not wired | `module_host/content.py` validates `partner-pack` data parts with `parse_pack()`; `switching.py` registers/pauses them on switch-on/off. CLI Session Mode (`services/session_tool_groups.py`) adds an opt-in `connectors` tool group (fixed per-agent at session start, preserving PRD-245 D2 prompt-cache stability). |

- **Reference Pack Shipped with Wave 1 (`github-pdlc` v2 pack — 12 ops from `EXP-004`):**
  - Read ops (`risk: "read"`): `list_issues`, `get_issue`, `list_prs`, `get_pr`, `get_pr_diff`, `list_check_runs`, `get_file`, `search_code`.
  - Write ops (`risk: "external_write"`, policy-gated): `create_pr`, `comment_issue_or_pr`, `update_pr_labels`.
  - Destructive/privileged op (`risk: "destructive"`, `requires_approval: true`): `merge_pr` (also callable directly by human-Approve lane in `ticket_pr_merge.py`).

#### C. Lane 2 — Remote & In-VPC MCP-Out (`IDEA-023` Out, Wave 2)
- **Transport:** Zero-dependency Streamable HTTP MCP client (`orchestrator/modules/tools/mcp_out/`) built directly on `httpx` (`requirements.in` already pins `httpx>=0.27.0,<1.0.0` **[T]**) + `web_access.resolve_outbound_async(url, purpose="mcp")` + `build_pinned_request()`. No new third-party SDK dependency; guarantees DNS-pinned SSRF, `trust_env=False`, no redirects, `30 s` timeout, and `1 MB` response cap.
- **Discovery & Schema Hygiene:**
  - `POST /api/connectors/mcp` registers a workspace MCP server (`slug`, `url`, `credential_id` from Plane 1, `allow_tools: list[str]` explicit allowlist or pinned toolset, `max_tools <= 30`, `tool_risk_overrides`).
  - **Mandatory `icons` stripping** during `tools/list` ingestion (`EXP-004` measured embedded MCP `icons` at **48%–57%** of raw schema bytes **[P]**).
  - Caches normalized tool schemas per `(workspace_id, server_id)` with manual refresh + `PRD-286` health status (`active` / `expired` / `disconnected`).
- **Fail-Closed Policy Rule (EXP-004 safety catch):**
  - `EXP-004` discovered that `github/github-mcp-server v2.3.0` leaves `annotations.destructiveHint` **unset (`None`)** on `merge_pull_request`, setting only `readOnlyHint: false` **[P]**.
  - Therefore MCP-Out **never trusts `destructiveHint` alone**:
    - `annotations.readOnlyHint is True` → `risk: "read"` (unless overridden higher by operator).
    - `annotations.destructiveHint is True` → `risk: "destructive"`, `requires_approval: True`.
    - **Anything else** (`readOnlyHint` is `False` or absent) → **fail closed as `risk: "external_write"`, `requires_approval: True`** unless the workspace admin explicitly relaxes that specific tool in `tool_risk_overrides`.
- **Agent Assignment Ceiling:** Follows `PRD-275`'s dual-grant rule — an agent only sees tools from an MCP server if both the server's `agents` list and the agent's `configuration.mcp_servers` allow it.

#### D. Lane 3 — Zero-Token Git Branch-Guard Proxy & External `SandboxConnector` (Wave 3)
This is the core PDLC bridge (`IDEA-006` + `EXP-005`) that lets external sandbox builds interact with GitHub safely.

##### 1. Host-Side Smart-HTTP Git Branch-Guard Proxy (`orchestrator/services/git_proxy/`)
Proven live in `EXP-005` **[P]**:
- **Minting a Ticket Git Grant:** When Automatos dispatches a PDLC task to an external sandbox (or CLI host), the orchestrator creates a short-lived opaque ticket capability token (`gtok_<random>`, TTL = task timeout, bound in Postgres/Valkey to `{workspace_id, task_id, credential_id, repo: "owner/repo", allowed_branch_prefix: "automatos/task-<id>-", allow_delete: false, allow_tags: false, allow_force_push: false}`).
- **What enters the sandbox:** ONLY:
  - `GIT_PROXY_URL=http(s)://<proxy-host>/git/<grant_id>/owner/repo.git`
  - `GIT_PROXY_TOKEN=gtok_<random>` (configured via `http.extraHeader` or git credential helper pointing strictly at `GIT_PROXY_URL`).
  - **Zero GitHub PATs, zero GitHub App private keys, zero GitHub installation tokens ever enter the sandbox `env`, disk, or `/proc/self/environ`.**
- **Host-side request handling:**
  - `GET /info/refs?service=git-upload-pack` & `POST /git-upload-pack` (clone/fetch): validates `gtok_*`, mints a single-repo `contents: read` installation token via Plane 1 `github_app` driver, proxies to `{git_base_url}/{owner}/{repo}.git/...` via `web_access.build_pinned_request()`.
  - `GET /info/refs?service=git-receive-pack` & `POST /git-receive-pack` (push): **parses every pkt-line ref-update header (`<old-oid> <new-oid> <refname>`) BEFORE forwarding a single byte upstream**:
    - Refuses any ref not matching `refs/heads/<allowed_branch_prefix>*` (blocking `refs/heads/main`, `refs/heads/master`, `refs/heads/release/*`, `refs/tags/*`, and other tickets' branches) with HTTP **`403 Forbidden`** and an audit log row (`git_push_denied`) before GitHub is contacted.
    - Refuses branch deletion (`<new-oid> == 0000...0000`) when `allow_delete=False`, and non-fast-forward force pushes when `allow_force_push=False`.
    - Only if every ref passes does the proxy mint a single-repo `contents: write` installation token and forward the packfile to GitHub, writing a `git_push_allowed` audit row (`repo`, `ref`, `new_oid`, `task_id`).
- **Upgrades `cli-host --dev-box` too (optional follow-up):** `services/cli-host/automatos_cli_host/dev_box.py` can point `git` at the same Branch-Guard Proxy instead of injecting raw `GH_TOKEN` into the local sandbox environment.

##### 2. `SandboxConnector` Protocol (`orchestrator/services/sandbox/`)
A minimal 4-method Python protocol so PDLC tickets run identically across homelab, Kubernetes, Azure, and AWS:

```python
class SandboxConnector(Protocol):
    async def create_session(self, spec: SandboxSpec) -> SandboxHandle: ...
    async def exec(self, handle: SandboxHandle, cmd: str, *, timeout_s: int = 300) -> ExecResult: ...
    async def copy_files(self, handle: SandboxHandle, files: Mapping[str, bytes]) -> None: ...
    async def destroy_session(self, handle: SandboxHandle) -> None: ...
```

- `SandboxSpec` carries: `image_ref` (pinned digest in Enterprise), `cpu`, `memory_mb`, `ttl_seconds`, `egress_mode` (`"proxy_only"` | `"airgapped"`), `git_grant` (proxy URL + opaque `gtok_*` token, never a GitHub token), and `env` (non-secret build vars only).
- **Drivers (same contract, selectable per workspace in `/tools` → Sandboxes):**
  1. **`docker_local` (Wave 3a — ships first):** Local Docker / `sbx` microVM (`EXP-005`: `2.4 s` cold start, `155–245 ms` exec, zero cloud cost — immediately testable on `dave-ubuntu` homelab and developer laptops).
  2. **`k8s_pod` (Wave 3a — Enterprise in-cluster):** Ephemeral hardened Kubernetes `Job`/Pod in dedicated sandbox namespace (`NetworkPolicy` allowing egress **only** to Automatos's Git Branch-Guard Proxy and internal package mirror; IMDS blocked; `readOnlyRootFilesystem`, non-root, no service account token mount).
  3. **`aca_dynamic_sessions` (Wave 3b — Azure Enterprise):** Dedicated `CustomContainer` pool in customer VNet (`EXP-005` Azure verified: `409 ms` cold start, `$0.03/session-hr`, Hyper-V isolation, `EgressDisabled` + private link to Git Branch-Guard Proxy; notes 1 pool/region PAYG cap and `Azure ContainerApps Session Executor` RBAC).
  4. **`aws_agentcore_runtime` (Wave 3b — AWS Enterprise):** Custom ECR image in `VPC` mode (`EXP-005` AWS verified: Firecracker microVM, IAM auth, `bedrock-agentcore:*` actions fitted within `automatos-bootstrap.yaml`'s 6,144-char `PermissionsBoundary`).
- **Agent tools exposed for a sandboxed PDLC task:** `sandbox_run` (`risk: "internal_write"`, executes command inside the ticket's isolated sandbox with bounded stdout/stderr tail), `sandbox_git_push` (runs `git push` through the Branch-Guard Proxy), and `sandbox_read_artifact` / `sandbox_write_file`. No shell runs on the orchestrator host.

##### 3. Native GitHub Core Decoupling (Wave 3)
- **`api/workspace_github.py`:** If the workspace has an active `github_app` connection (Plane 1), `GET /github/repos` lists installation repos via `github_app` + `web_access`, and `POST /github/clone` issues a short-lived Branch-Guard grant (or single-repo read token) instead of injecting a raw Composio token URL into queued tasks. Falls back to Composio only when `calls_composio` is `True` and no `github_app` connection exists.
- **`services/ticket_pr_merge.py`:** `github_connected()`, `_readiness()` (PR status + check runs), and human-approved PR merge route through the workspace's `github_app` connection first, falling back to Composio only when `calls_composio` is `True`.

---

### 5.3 Plane 3 — Generic Inbound Webhooks & Triggers (`automatos-signal/v1`, Wave 3)

- **Endpoint:** `POST /api/connectors/{connection_id}/webhook` (reusing `api/webhooks.py` HMAC-SHA256 / Slack v0 signature checks and `services/webhook_dedup.py`).
- **Fail-closed dedup option in Enterprise:** Add `WEBHOOK_DEDUP_FAIL_CLOSED` (default `True` in `enterprise`, `False` in `local`) so a Redis outage returns `503` (triggering provider retry) instead of silently bypassing replay protection.
- **Declarative Event Mapper:** A pack (`v2`) or module `signal-source` part may declare `webhooks[]` mapping inbound provider headers/event types (e.g. GitHub `pull_request.opened`, `check_suite.completed`, `issues.labeled`) via dotted paths into an `automatos-signal/v1` envelope (`source`, `kind`, `subject`, `severity`, `payload`, `dedup_key`).
- Signals route cleanly into Board Inbox, Watches, and Playbooks — removing Composio lock-in from `TriggerSubscription` (`api/workflow_recipes.py`) and retiring the dead `api/github_webhooks.py` stub.

---

## 6. End-to-End Agentic PDLC Walkthrough (With Security Boundaries)

1. **Trigger:** A GitHub Issue (or Board Ticket) arrives via Plane 3 webhook (or operator creates a ticket in Automatos) assigned to a PDLC agent with the `github-pdlc` pack (Lane 1) and a `SandboxConnector` (Lane 3).
2. **Read & Plan:** Agent reads issue context via `github_get_issue` (`risk: "read"`, single-repo read token minted by Plane 1 `github_app`, pruned by `response.keep`).
3. **Isolated Build & Test:** Orchestrator provisions an ephemeral sandbox (`docker_local` / `k8s_pod` / `aca_dynamic_sessions` / `aws_agentcore_runtime`) and mints a ticket-scoped Git grant (`allowed_branch_prefix = "automatos/task-42-"`). Inside the sandbox, the agent runs `git clone $GIT_PROXY_URL`, edits code, runs `pytest` / `ruff` / build — with **zero GitHub credentials in `env` or filesystem** and **zero signing keys**.
4. **Branch-Guarded Push:** Agent creates branch `automatos/task-42-fix-parser` and runs `git push`. The host-side Branch-Guard Proxy verifies the pkt-line ref matches `refs/heads/automatos/task-42-*`, injects a single-repo `contents: write` token on the host side, and pushes. Any attempt to push `main` or a tag returns HTTP `403` locally before touching GitHub.
5. **PR Creation (Policy-Gated):** Agent calls `github_create_pr` (`risk: "external_write"`) with head `automatos/task-42-fix-parser` and test summary. CI runs in GitHub Actions (separate signed build, outside the agent's sandbox).
6. **Human Review & Merge:** Automatos displays PR readiness + check runs (`ticket_pr_merge.py` via native `github_app`). When a human clicks **Approve & Merge** in Approvals, Automatos merges via `github_app` (or hands off to the Executor module for regulated release grants). Sandbox is destroyed on turn end.

---

## 7. Decisions

| # | Decision | Recommendation | Rationale |
|---|---|---|---|
| **D1** | Edition switch for Composio | **`calls_composio` on `EditionCapabilities`**, `False` by default in `enterprise` (`ENTERPRISE_CALLS_COMPOSIO` opt-in), `True` in `saas`/`local`. | Matches `calls_cloud_sync` / `calls_theme_revocations` pattern in `core/editions.py` (`[T]`). |
| **D2** | In-core OAuth2 vs embedded Nango | **In-core Python `oauth2_pkce` + `github_app` drivers on `CredentialStore`.** | Avoids a second Node/TS runtime + second DB schema + image/CVE maintenance in Enterprise; integrates directly with `PRD-286` `/tools` and Fernet audit logs. |
| **D3** | Private-host SSRF allowlist (`PRD-282` Wave 1) | **Implement purpose-scoped `OUTBOUND_PRIVATE_ALLOW` in Wave 0** (`partner`, `connector`, `mcp`, `git_proxy` only; IMDS/loopback metadata always blocked). | Unblocks GHES, Jira DC, and in-VPC MCP servers without weakening general `platform_web_fetch` SSRF protection. |
| **D4** | Credential encryption startup & rotation | **Fail closed in `enterprise`/`saas` when `CREDENTIAL_ENCRYPTION_KEY` is missing; add `MultiFernet` + `rotate_key()` in Wave 0.** | Storing OAuth refresh tokens and GitHub App PEMs must never risk silent key regeneration on pod restart (`encryption.py:94-98` `[T]`). |
| **D5** | Policy risk model | **Explicit `risk` (`read`\|`internal_write`\|`external_write`\|`destructive`) + `requires_approval` on `ToolDescriptor`, read first by `classify_action()`.** | Retires hardcoded `composio_` prefix assumptions (`policy_document.py:235-272` `[T]`). |
| **D6** | `PRD-275` schema evolution | **Backward-compatible `automatos-partner-pack/v2`** (`v1` stays valid). Writes require explicit `risk`; JSON `body` capped at depth 4 / 32 KB. | Preserves existing Orderly/v1 packs while unlocking custom CRUD & GitHub packs. |
| **D7** | Primary GitHub API surface | **Ship curated 12-op `github-pdlc` v2 pack as default**; support official `github-mcp-server` as optional Lane 2 MCP-Out. | `EXP-004` proved 9×–20× fewer schema tokens, 22% faster latency, 95.5% payload reduction, and 0 CVEs vs `github-mcp-server v2.3.0` (`[P]`). |
| **D8** | MCP-Out transport & dependency | **Zero-dependency Streamable HTTP client on `httpx` + `web_access.build_pinned_request()`**, stripping `icons` on ingestion. | Guarantees DNS-pinned SSRF, strict caps, 48%–57% schema savings (`EXP-004` `[P]`), and zero SDK bloat; `stdio` MCP stays out-of-process behind an HTTP sidecar. |
| **D9** | MCP-Out tool approval default | **Fail closed on any MCP tool where `annotations.readOnlyHint is not True`** (`external_write`, `requires_approval=True`). | Directly defeats `EXP-004`'s `merge_pull_request` (`destructiveHint: None`) trap (`[P]`). |
| **D10** | Sandbox Git credential custody | **Host-side Smart-HTTP `git-receive-pack` Branch-Guard Proxy with opaque per-ticket capability tokens (`gtok_*`).** | Zero real GitHub tokens inside sandbox `env` or `/proc/self/environ`; HTTP `403` on protected branches before contacting GitHub (`EXP-005` `[P]`). |
| **D11** | First `SandboxConnector` drivers | **Ship `docker_local` (homelab/dev) + `k8s_pod` (in-cluster Enterprise) in Wave 3a; `aca_dynamic_sessions` + `aws_agentcore_runtime` in Wave 3b.** | Delivers working end-to-end PDLC immediately on Dave's `dave-ubuntu` server and Enterprise K8s clusters, with cloud microVM pools plugging into the exact same 4-method protocol. |
| **D12** | GitHub App token scoping | **Always narrow `POST /access_tokens` to single `repositories: [repo]` + minimal `permissions` per operation/grant.** | Limits blast radius even if a host-side token were ever leaked. |
| **D13** | Module host `partner-pack` socket | **Validate `partner-pack` data parts in `content.py` via `parse_pack()`; register/pause in `switching.py` without touching credentials.** | Keeps data-only connector modules open-core eligible (`Manifest.data_only == True` `[T]`) and cleanly separable from PRD-290. |
| **D14** | CLI Session Mode access to connectors | **Add opt-in `connectors` tool group in `services/session_tool_groups.py`**, pinned per-agent at session start. | Lets Antigravity/Claude/Codex session-mode agents use custom connectors without breaking PRD-245 D2 prompt-cache stability. |
| **D15** | Webhook dedup failure mode | **`WEBHOOK_DEDUP_FAIL_CLOSED=true` default in `enterprise`** (returns `503` on Redis outage so provider retries), `false` in `local`. | Prevents duplicate/replayed triggers in regulated installs during cache blips. |
| **D16** | `workspace_github.py` & `ticket_pr_merge.py` migration | **Prefer workspace `github_app` connection; fall back to Composio only when `calls_composio=True`.** | Zero regression for SaaS users while making Enterprise & homelab 100% Composio-free. |

---

## 8. Phased Waves & Stories

### Wave 0 — Foundations & Security Prerequisites (2 small PRs)
- **S0.1 · `calls_composio` edition switch + `OUTBOUND_PRIVATE_ALLOW` purpose-scoped SSRF (S)**
  - **Files:** `orchestrator/core/editions.py`, `orchestrator/config.py`, `orchestrator/core/security/web_access.py`, `orchestrator/api/composio.py`, `orchestrator/api/tools.py`, plus unit tests.
  - **Acceptance:**
    - [ ] `editions.for_name("enterprise").calls_composio` is `False` by default and `True` iff `ENTERPRISE_CALLS_COMPOSIO=true`.
    - [ ] `resolve_outbound_async(url, purpose="partner")` allows RFC1918/private hosts explicitly matched by `OUTBOUND_PRIVATE_ALLOW`, while `purpose="fetch"` and IMDS `169.254.169.254` remain unconditionally refused.
- **S0.2 · Fail-closed credential encryption + `MultiFernet` rotation + `ConnectorToolRisk` in Policy Plane (S)**
  - **Files:** `orchestrator/core/credentials/encryption.py`, `orchestrator/modules/policy/policy_document.py`, `orchestrator/modules/tools/partner/offer.py`, plus unit tests.
  - **Acceptance:**
    - [ ] `EncryptionService` refuses to start in `enterprise`/`saas` when `CREDENTIAL_ENCRYPTION_KEY` is unset; `MultiFernet` decrypts with older keys and `rotate_key()` re-encrypts cleanly.
    - [ ] `classify_action()` reads explicit `tool_risk` metadata (`read` partner ops classify as `RISK_READ`, `external_write`/`destructive` ops trigger approvals without needing a `composio_` prefix).

### Wave 1 — Custom Connectors (`PRD-275 v2`) + GitHub App & OAuth2 Auth + `/tools` UI (3 PRs)
- **S1.1 · Plane 1 Auth Drivers: `github_app` (`app_jwt`) & `oauth2_pkce` (M)**
  - **Files:** `orchestrator/core/credentials/types.py`, `orchestrator/core/credentials/drivers/{github_app,oauth2_pkce}.py`, `orchestrator/api/connectors_oauth.py`, `orchestrator/modules/codegraph/github_auth.py` (refactored to share JWT helper), tests.
  - **Acceptance:**
    - [ ] Workspace-scoped `github_app` mints single-repo, minimal-permission installation tokens via `web_access.build_pinned_request()`, supports custom GHES `api_base_url`, caches ≤45 min, and logs every mint in `credential_audit_logs`.
    - [ ] `oauth2_pkce` completes Auth Code + S256 PKCE, serializes token refresh behind a distributed lock, and calls `PRD-286` `notify_expired()` on `invalid_grant`.
- **S1.2 · `automatos-partner-pack/v2` + Reference 12-op GitHub PDLC Pack (M)**
  - **Files:** `orchestrator/modules/tools/partner/{pack,request,client,store,runner}.py`, `orchestrator/modules/tools/partner/packs/github_pdlc_v2.json`, tests.
  - **Acceptance:**
    - [ ] Existing `v1` packs pass unchanged; `v2` supports `POST`/`PUT`/`PATCH`/`DELETE` with mandatory `risk`, bounded JSON Schema `body` (depth ≤4, ≤32 KB), `github_app`/`oauth2_app_connection` credentials, `purpose="partner"` private hosts, and per-pack rate/concurrency caps.
    - [ ] Write op without `risk` is refused at install; `destructive` op holds for human approval in Policy Gate; `response.keep` pruning and mandatory `partner_call` audit write hold on every call.
- **S1.3 · Unified `/tools` Custom Connector UI + OpenAPI Importer + Module Host & CLI Session Wiring (M)**
  - **Files:** `orchestrator/api/tools.py`, `orchestrator/api/partner_packs.py`, `frontend/app/(dashboard)/tools/*`, `orchestrator/scripts/import_openapi_pack.py`, `orchestrator/services/module_host/{content,switching}.py`, `orchestrator/services/session_tool_groups.py`, tests.
  - **Acceptance:**
    - [ ] `/tools` lists workspace custom packs & `github_app`/`oauth2_pkce` connections with 4-state health (`active`/`pending`/`disconnected`/`expired`), test-connection button, and agent assignment picker.
    - [ ] `import_openapi_pack.py` converts selected OpenAPI 3.x endpoints into a valid `v2` pack that passes `parse_pack()`.
    - [ ] Module `partner-pack` data parts validate in `content.py` and switch on/off without deleting credentials; CLI Session Mode agents with `connectors` group can invoke assigned packs.

### Wave 2 — Remote & In-VPC MCP-Out (`IDEA-023` Out) (2 PRs)
- **S2.1 · Zero-Dep Streamable HTTP MCP-Out Client & Fail-Closed Policy Adapter (M)**
  - **Files:** `orchestrator/modules/tools/mcp_out/{client,registry,runner}.py`, `orchestrator/modules/tools/tool_router.py`, `orchestrator/modules/tools/unified_executor.py`, tests (including fake Streamable HTTP MCP server).
  - **Acceptance:**
    - [ ] Connects via `httpx` + `web_access.build_pinned_request(purpose="mcp")`, injects Plane 1 auth (`bearer`/`github_app`/`oauth2_pkce`), strips `icons` on `tools/list`, enforces `allow_tools` and `max_tools <= 30`.
    - [ ] Any MCP tool without `annotations.readOnlyHint == True` (including `destructiveHint: None` like `merge_pull_request`) fails closed as `external_write` (`requires_approval=True`) unless explicitly overridden by a workspace admin.
- **S2.2 · Workspace MCP Server Routes & `/tools` UI (S)**
  - **Files:** `orchestrator/api/mcp_connectors.py`, `orchestrator/api/tools.py`, `frontend/app/(dashboard)/tools/*`, tests.
  - **Acceptance:**
    - [ ] Workspace admins can add, test, refresh schemas, pin `allow_tools`, assign agents, and delete remote/in-VPC MCP servers from `/tools`.

### Wave 3 — External Sandbox + Zero-Token GitHub PDLC Bridge + Generic Triggers (4 PRs)
- **S3.1 · Host-Side Smart-HTTP Git Branch-Guard Proxy (M)**
  - **Files:** `orchestrator/services/git_proxy/{grants,pktline,proxy}.py`, `orchestrator/api/git_proxy.py`, tests.
  - **Acceptance:**
    - [ ] Issues opaque per-ticket `gtok_*` grants scoped to one repo and one `allowed_branch_prefix`.
    - [ ] Live test proves `git clone` and `git push origin automatos/task-1-fix` succeed while `git push origin HEAD:main`, `git push origin :branch`, and `git push origin v1.0` return HTTP `403` before any upstream request reaches GitHub, with zero GitHub tokens visible to the client and every allow/deny logged.
- **S3.2 · `SandboxConnector` Interface + `docker_local` & `k8s_pod` Drivers (M)**
  - **Files:** `orchestrator/services/sandbox/{base,docker_local,k8s_pod,tools}.py`, tests.
  - **Acceptance:**
    - [ ] End-to-end PDLC integration test: ticket creates sandbox → clones repo via Branch-Guard Proxy → edits file → runs `pytest` → pushes `automatos/task-<id>-*` → opens PR via `github-pdlc` v2 pack → destroys sandbox.
    - [ ] Inspection inside sandbox confirms zero GitHub tokens, zero signing keys, and zero orchestrator DB creds in `env` or `/proc/self/environ`.
    - [ ] *(Wave 3b follow-up PRs add `aca_dynamic_sessions` and `aws_agentcore_runtime` drivers behind the same 4-method `SandboxConnector` protocol.)*
- **S3.3 · Decouple `workspace_github.py` & `ticket_pr_merge.py` from Composio (S)**
  - **Files:** `orchestrator/api/workspace_github.py`, `orchestrator/services/ticket_pr_merge.py`, tests.
  - **Acceptance:**
    - [ ] With `calls_composio=False` and an active `github_app` connection, workspace repo listing, cloning (via Branch-Guard grant), PR readiness checks, and human-approved PR merge all pass end-to-end.
- **S3.4 · Generic Connector Webhook Receiver → `automatos-signal/v1` (S)**
  - **Files:** `orchestrator/api/connector_webhooks.py`, `orchestrator/services/webhook_dedup.py`, `orchestrator/services/connector_signals.py`, `orchestrator/api/github_webhooks.py` (retire dead stub), tests.
  - **Acceptance:**
    - [ ] `POST /api/connectors/{connection_id}/webhook` verifies per-connection HMAC secret, enforces `WEBHOOK_DEDUP_FAIL_CLOSED` in Enterprise, maps GitHub `issues` / `pull_request` / `check_suite` events to `automatos-signal/v1`, and routes into Board Inbox / Playbooks.

---

## 9. Security Model & Risks

| Threat / Risk | Mitigation |
|---|---|
| Malicious test/dependency inside external sandbox steals GitHub credentials | **Zero real tokens in sandbox.** Only an opaque `gtok_*` bound to one repo + one ticket branch prefix enters the sandbox; the host-side Branch-Guard Proxy mints and injects the single-repo installation token outside the sandbox (`EXP-005` `[P]`). |
| Sandbox agent pushes directly to `main`, overwrites tags, or force-pushes | Host-side Smart-HTTP `git-receive-pack` pkt-line inspector parses every ref-update line and returns HTTP `403` before contacting GitHub; GitHub branch protection acts as defense-in-depth. |
| Sandbox agent approves/merges its own PR or signs release artifacts | `github_create_pr` and `github_merge_pr` run through Automatos's Policy Gate (human approval required for merge); `github_app` installation grants no artifact-signing keys; separate CI/Executor handles signing & release (`IDEA-006`). |
| SSRF / Cloud IMDS (`169.254.169.254`) via private connector URLs | `OUTBOUND_PRIVATE_ALLOW` is purpose-scoped (`partner`/`connector`/`mcp`/`git_proxy` only), DNS-pinned via `web_access.build_pinned_request()`, redirects refused, and IMDS/link-local ranges are unconditionally denied. |
| Destructive MCP tool spoofed as benign (`destructiveHint: None`) | Fail-closed policy (D9): any MCP tool where `readOnlyHint is not True` is treated as `external_write` + `requires_approval=True` (`EXP-004` `[P]`). |
| Prompt injection in GitHub issue/PR comments or MCP responses | All connector & MCP outputs pass through untrusted-text quarantine; `response.keep` strips superfluous fields; writes/merges require Policy Gate approval. |
| OAuth refresh-token race or lost Fernet key on pod restart | Distributed Valkey/Postgres advisory lock per connection during refresh; fail-closed startup guard when `CREDENTIAL_ENCRYPTION_KEY` is missing in `enterprise`/`saas` + `MultiFernet` rotation (D4). |

---

## 10. Open Questions & Verify at Build

1. **Git Branch-Guard Proxy deployment topology (`[?]`):** Should the Branch-Guard Proxy run inside the `backend` FastAPI app (`/api/git-proxy/...`, simplest for local/homelab and single-chart Enterprise) or as a dedicated lightweight sidecar container (separating large packfile streaming memory from API workers)? *Recommended:* Start as an isolated router/service with streaming async generators (`httpx.AsyncClient.stream`) in Wave 3a, with a clean boundary so high-volume Enterprise installs can split it into its own pod later without changing the protocol.
2. **GitHub App installation UX on homelab (`local`) vs `enterprise`:** GitHub App manifest creation (`POST /settings/apps/new`) lets a self-hosted operator create a private GitHub App in 2 clicks. Worth adding a small "Create GitHub App" manifest helper button in `/tools` during S1.3? *Recommended:* Yes — cuts homelab/Enterprise GitHub App setup from 10 minutes to 30 seconds.
3. **Verify at build:**
   - Live GitHub App token narrowing (`repositories` + `permissions`) on both `github.com` and custom `api_base_url` (mock GHES).
   - Live `git clone` / `git push` / `HEAD:main` `403` test against real GitHub through the production Branch-Guard Proxy from inside a `docker_local` container on `dave-ubuntu`.
   - Live MCP-Out `tools/list` `icons` stripping and fail-closed `merge_pull_request` approval hold against `ghcr.io/github/github-mcp-server`.
   - Confirm `api/recipe_executor.py` and `api/workflow_recipes.py` degrade gracefully (no 500s) when `calls_composio=False`.
