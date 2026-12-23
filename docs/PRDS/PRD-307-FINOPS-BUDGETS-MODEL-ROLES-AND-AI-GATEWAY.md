# PRD-307: FinOps Hard Budgets, Model-Role Governance, AI Gateway Attribution & Partner Scale

**Status:** Wave 1 is built (#2090, #2099; §10). Wave 3 is built: honest cost figures (§4.3 item 1), approved on 22 Dec 2026 (§11), and workspace prompt versions (§4.3 item 2), approved on 23 Dec 2026 (§12). Waves 2 and 4 are still a draft: D3 to D7 and D9 to D12 (§9) await owner approval (`[?]`).
**Owner:** Dave · **Reviewer:** Gerard
**Grounded on:** `automatos-ai` `main @ 6fb3d0ca5` (plus companion bugfix PR `#1936` and open PR `#1522` for `PRD-274` §8), read on 13 Dec 2026. Numbered `PRD-307` (next free number after `PRD-303` in open PR `#1934`, and draft `PRD-304`–`PRD-306`).
**Labels:** **[T]** verified in `automatos-ai` code at `6fb3d0ca5`; **[S]** verified empirically in local/cloud spike (`spike/exp-010-external-ai-gateway` @ `8b0c89de3`); **[I]** intended, to be built under this PRD; **[?]** open for owner decision.
**Relates to:** `PRD-223` (Model Catalog & `MODEL_ROLES`), `PRD-240` / `PRD-282` (Outbound Pinned HTTP & Private Allowlist), `PRD-265` (Credit Ledger & Billing Gate), `PRD-274` (Server Keys, Products & §8 open PR `#1522`), `PRD-275` (Partner Tool Packs), `PRD-284` (Install Provider Lock & `WORKSPACE_KEYS_ALLOWED`), `PRD-285` (Your Own Model Server), `PRD-287` (`unpriced_call.py`), `PRD-294` (System Prompt Governance), `PRD-295` (Partner Packs v2).
**Type:** Core FinOps governance, AI Gateway interop, and Partner Platform feature PRD. **Phase 1 (Waves 1–2)** covers FinOps budgets, AI Gateway attribution, and model-role enforcement; **Phase 2 (Waves 3–4)** covers ROI/workspace prompt governance and Partner Scale v2 and can be approved or split into a follow-up PRD independently. Multi-workspace org-wide rollups and enterprise RBAC overlays live in `automatos-enterprise` atop the Core primitives defined here.

---

## 1. Introduction

Automatos already ships strong primitives for LLM execution (`PRD-223`, `PRD-284`, `PRD-285`), credit metering (`PRD-265`), partner monthly credit caps (`PRD-274` §8, open PR `#1522`), prompt management (`PRD-294`), and partner APIs (`PRD-274`, `PRD-275`, `PRD-295`). Four concrete gaps remain for FinOps governance on BYOK/enterprise installs and for scaling embedded partner fleets:

1. **No per-workspace USD spend ceilings outside SaaS credit metering.** Installs where `editions.current().billing` is `False` (local/enterprise) or SaaS workspaces on BYOK keys bypass `services/credits/gate.py` **[T]**. The existing `daily_spend_guard.py` is global-only, off by default (`SPEND_CEILING_USD=0`), checked only at autonomous start (blind to interactive/server-key chat and mid-loop turns), and fails open on DB error **[T]**. Open PR `#1522` (`PRD-274` §8) adds per-product-workspace monthly **credit** caps (`products.workspace_monthly_credit_cap`, `product_workspace_spend`, `WorkspaceCapReachedError`), but does not cover USD caps on non-credit installs or BYOK workspaces.
2. **AI Gateway attribution & partial provider/model-role enforcement.** Self-hosted endpoints (`own_server`) intentionally book `$0.00` via `_own_server_price` (`usage_tracker.py:173`, `PRD-285` §5.4) and emit no per-agent FinOps/DLP attribution headers **[T]**. `PRD-284`'s `LOCKED_PROVIDERS` (`model_policy_install.py:50`) lists only `{"bedrock", "own_server"}` (omitting `azure` and `ai_gateway`), accepts only a single `ENTERPRISE_LLM_PROVIDER` value, and leaves `WORKSPACE_KEYS_ALLOWED=true` by default on enterprise installs **[T]**. Meanwhile 5 of the 6 `PRD-223` `MODEL_ROLES` (`coding`, `research`, `drafting`, `background`, `experimental`) are not enforced by `check_model_for_agent()` (`core/llm/model_policy.py`) **[T]**.
3. **Silent `$0` KPI error swallowing & ungated workspace prompt changes (Phase 2).** Playbook runs lack rolled-up USD cost and failed-run wasted-token splits; `get_cost_tracker`, `get_agent_performance`, and `get_approval_gates` in `kpi_api.py` swallow DB errors as `200` empty/`$0` payloads **[T]**. `PRD-294` intentionally scoped prompt governance to install-wide `system_prompts` (excluding workspace personas/Playbooks and allowing un-evaluated promotion per `D18`); governed teams need opt-in version history and promotion gates for workspace agent personas (`api/personas.py:254`) and Playbooks.
4. **Partner Scale operational friction (Phase 2).** Failed webhook callbacks lack DLQ/replay, `seed_roster_once` skips existing workspaces, product key rotation (`POST /api/admin/products/{id}/key`) is instant cutover while workspace SDK keys (`api/api_keys.py`) have no rotate endpoint, OpenAPI import (`import_openapi_pack.py`) is CLI/JSON-only, partner rate limits (`partner/limits.py`) are process-local, and Studio Look defaults cannot be set per product.

---

## 2. What exists today

| Capability | Current behavior (`main @ 6fb3d0ca5` + open PRs `#1522`, `#1936`) | Where |
|---|---|---|
| SaaS credit gate & `#1522` cap | `LLMManager` calls `services/credits/gate.py:before_platform_call`; bypassed when `editions.current().billing` is `False` or on BYOK. Open PR `#1522` adds `products.workspace_monthly_credit_cap`, `product_workspace_spend`, and `WorkspaceCapReachedError` (credits only) | `orchestrator/core/llm/manager.py`, `orchestrator/services/credits/gate.py`, PR `#1522` **[T]** |
| Daily spend guard | Single global cap (`SPEND_CEILING_USD`), off by default, queries `SELECT COALESCE(SUM(total_cost), 0) FROM llm_usage` (`daily_spend_guard.py:188-198`), autonomous-start-only, fails open on DB error; `$0` subscription CLI sessions exempt | `orchestrator/services/daily_spend_guard.py` **[T]** |
| Usage & cost tracking | `UsageTracker.track()` already accepts `reported_cost` (`usage_tracker.py:329-405`, `reported_cost` at `:345`, applied `:391-397`) and resolves prices with source taxonomy (`route` \| `model` \| `catalogue` \| `estimate` \| `none`) plus `core/llm/unpriced_call.py` (`PRD-287 D28`); `_own_server_price` (`usage_tracker.py:173-183`) deliberately books `$0.00` for `own_server` (`PRD-285` §5.4) | `orchestrator/core/llm/usage_tracker.py`, `orchestrator/core/llm/unpriced_call.py` **[T]** |
| Install provider lock (`PRD-284`) | `LOCKED_PROVIDERS = frozenset({"bedrock", "own_server"})` read from `config.ENTERPRISE_LLM_PROVIDER` (`config.py:768`); single-provider only; `WORKSPACE_KEYS_ALLOWED` defaults `true` across all editions | `orchestrator/core/llm/model_policy_install.py`, `model_policy_locks.py`, `config.py` **[T]** |
| AI Gateway attribution spike | Proven live (`8b0c89de3`): `ai_gateway` lock + `X-Automatos-Workspace/Agent/Role/Actor` + W3C `traceparent` headers passed 10/10 locally and 5/5 on live Azure APIM (`-0.2 ms` steady-state median overhead; Pod Workload Identity covers interactive + unattended runs) | `spike/exp-010-external-ai-gateway` **[S]** |
| Model roles (`PRD-223`) | 6 `MODEL_ROLES` defined, but `check_model_for_agent()` checks `approved_roles` only when `orchestrator_seat=True` and fails open on DB lookup error; `Agent` has no `model_role` column | `orchestrator/core/llm/model_policy.py` **[T]** |
| KPI & ROI reads | `kpi_api.py:250` `tasks_completed` fixed in PR `#1936`; `playbook-metrics` fails loud (`500`), while `cost-tracker`, `agent-performance`, and `approval-gates` (`kpi_api.py:379-387`) swallow DB errors as `200` empty/`$0` | `orchestrator/api/kpi_api.py` **[T]** |
| Prompt governance (`PRD-294`) | Draft/live/rollback + eval harness for install-wide `system_prompts` only (intentionally excluding workspace personas/Playbooks and allowing un-evaluated promotion per `D18`); `PUT /api/agents/{id}/persona` overwrites in-place | `orchestrator/core/services/prompt_versions.py`, `api/admin_prompts.py`, `api/personas.py` **[T]** |
| Partner tools, keys & callbacks | Partner HTTP `gzip`/`deflate` fixed in PR `#1936`; callbacks lack DLQ/replay; `seed_roster_once` skips existing workspaces; product key rotation (`api/admin_products.py:11`) is instant cutover; workspace SDK keys (`api/api_keys.py`) have no rotate route; `partner/limits.py` is process-local | `orchestrator/services/run_callbacks.py`, `api/products.py`, `api/admin_products.py`, `api/api_keys.py`, `modules/tools/partner/limits.py` **[T]** |

---

## 3. Goals and non-goals

### Goals

- **Phase 1 — Wave 1: Synchronous USD Budget Engine (`WorkspaceBudget`) reconciled with `PRD-274` `#1522`.** Enforce daily and monthly USD budgets per workspace synchronously inside `LLMManager` across all LLM lanes (interactive chat, server-key turns, `/execute`, MCP-In, Playbooks, Missions, autonomous board tasks, BYOK, and enterprise), backed by an indexed rollup table + TTL-bounded in-flight reservations, 50%/80%/95% alerts, and explicit fail-closed/fail-open semantics. On SaaS Products (`PRD-274`), **extend PR `#1522`'s `products` / `product_workspace_spend` cap mechanism** with optional USD ceilings rather than introducing a duplicate parallel table, with clear credit-vs-USD precedence.
- **Phase 1 — Wave 2: Full `PRD-223` model-role enforcement & AI Gateway FinOps parity.** Add `Agent.model_role` (with deterministic fallback mapping), enforce all 6 `MODEL_ROLES` across saves and runtime dispatch, extend `LOCKED_PROVIDERS` with `azure`, `ai_gateway`, and multi-provider `ENTERPRISE_LLM_PROVIDERS`, drive enterprise default `WORKSPACE_KEYS_ALLOWED=false` via a capability field on `core.editions.EditionCapabilities` (`editions.py:85`), propagate sanitized `X-Automatos-*` + `traceparent` headers on install gateways (and opt-in MCP-Out servers only), and integrate trusted gateway cost headers & operator rate cards into `usage_tracker.py`'s existing `reported_cost` + price-source pipeline.
- **Phase 2 — Wave 3 (independently approvable): Honest ROI metrics & opt-in workspace prompt governance.** Fail loud on all KPI/cost/approval-gates DB errors, add Playbook USD cost + wasted-token splits, add workspace-scoped prompt versioning for agent personas and Playbooks, and add an opt-in `PROMPT_REQUIRE_PASSING_EVAL` promotion gate (explicitly overriding `PRD-294` `D18` only when opted in).
- **Phase 2 — Wave 4 (independently approvable): Partner Scale v2 primitives.** Callback DLQ + replay, idempotent `sync-roster`, 24 h dual-secret key rotation grace on product keys and workspace SDK keys (`STEP_UP` + `ModuleKeyRevokeRefused`), `GET /api/products/{id}/usage` and `/errors`, YAML/JSON OpenAPI pack import API, Redis-backed partner rate limits, and `default_studio_look`.

### Non-goals (this PRD)

- **Multi-workspace OrgBudget rollups, department/cost-center hierarchies, and enterprise read-only FinOps roles.** Those live in `automatos-enterprise` atop Core's workspace-scoped tables and APIs.
- **Entra Agent ID OBO (`act` / `xms_act_fct`) token exchange.** Deferred (Pod Workload Identity + attribution headers cover both interactive and unattended runs).
- **Changing SaaS Stripe pricing tiers or trial credit pools.** Handled separately in draft `PRD-304`.
- **Adding `"callback"` to `OUTBOUND_PRIVATE_ALLOW` by default.** Remains an enterprise operator configuration choice.

---

## 4. Design

### 4.1 Wave 1 — Synchronous USD Budget Engine (Reconciled with `PRD-274` `#1522`)

1. **Schema (`orchestrator/core/models/budgets.py` + Alembic migration):**
   - `workspace_budgets`: `workspace_id` (PK/FK `ON DELETE CASCADE`), `daily_limit_usd` (`Numeric(12, 4)`, nullable), `monthly_limit_usd` (`Numeric(12, 4)`, nullable), `hard_stop` (`Boolean`, default `True`), `fail_closed_on_error` (`Boolean`, default `True`), `alert_thresholds` (`JSONB`, default `[50, 80, 95]`), `alert_webhook_url` (nullable, validated via `resolve_outbound(..., purpose="callback")`), `updated_by`, `updated_at`.
   - `workspace_budget_spend`: dedicated indexed rollup table `(workspace_id, period_kind ['day'|'month'], period_key, accrued_usd, unpriced_calls_count, updated_at)` updated atomically in `UsageTracker.track()` (matching `#1522`'s `product_workspace_spend` pattern — avoiding hot `SUM(total_cost)` scans over `llm_usage` as `daily_spend_guard.py:188-198` does today **[T]**). Classified in `services/workspace_move/table_map.py` as **not moved** (alongside billing/spend tables per `PRD-273`).
   - `budget_reservations`: short-lived optimistic reservations `(id, workspace_id, estimated_usd, expires_at)` with `RESERVATION_TTL_SECONDS = 300`, written only for workspaces that have an active budget row (zero DB overhead for unbounded workspaces). Embeddings and rerank calls settle into `workspace_budget_spend` without writing per-call reservation rows by default (keeping hot-path DB write volume bounded; chat/agent/tool-loop LLM turns reserve and settle in `finally`).
   - `budget_alert_events`: deduplicated threshold notifications keyed by `(workspace_id, period_key, threshold_pct)`.
   - **Reconciliation with `PRD-274` §8 (`#1522`):** Do NOT create a duplicate `product_workspace_budgets` table. On credit-metered SaaS Products, `#1522`'s `products.workspace_monthly_credit_cap` + `product_workspace_spend` (`WorkspaceCapReachedError`) remains the primary **credit** ceiling. Where a partner runs BYOK or sets a USD ceiling, extend `products` / `product_workspaces` with an optional `monthly_budget_usd` column checked by the same `services/budgets/gate.py` seam. **Precedence when both exist:** whichever limit hits first stops the call (`credits/gate.py` enforces credit balance & `#1522` credit cap first on platform-billed calls; `budgets/gate.py` enforces workspace & product USD ceilings across all calls including BYOK and enterprise).
2. **Synchronous enforcement seam (`services/budgets/gate.py`):**
   - Hooked inside **`LLMManager`** (`orchestrator/core/llm/manager.py`, beside `services/credits/gate.py:before_platform_call` **[T]**) before every model call (`$0` subscription CLI sessions remain exempt per `daily_spend_guard.py:18` **[T]**).
   - **Fast-path & `D2` failure semantics (resolving the lookup chicken-and-egg):** Maintain a short-TTL (`30 s`) in-memory map `workspace_id -> has_budget: bool` (invalidated immediately on `PUT /api/workspaces/current/budget`, refreshed on cache miss).
     - When `has_budget` is cached `False`: zero DB round-trip.
     - When `has_budget` is cached `True` (or unknown on cold start when `BUDGET_GATE_FAIL_CLOSED_ON_COLD_ERROR=true`): a DB error during spend/reservation lookup respects `fail_closed_on_error` (default `True` → `503 budget_check_unavailable`); on cold start when `BUDGET_GATE_FAIL_CLOSED_ON_COLD_ERROR=false` (default on `local`), an unknown workspace fails open with a loud warning so a transient DB blip does not block installs that never configured a budget.
   - When `hard_stop=True` and projected spend (`accrued_usd + active_reservations + estimate`) exceeds daily or monthly ceiling: raises `BudgetExceededError` mapped to HTTP `402` (or structured tool refusal `budget_exceeded` in autonomous loops, pausing the task cleanly).
3. **API (`orchestrator/api/budgets.py`, registered in `orchestrator/reports/route-manifest.json` and `contracts/mcp-route-parity.json`):**
   - `GET /api/workspaces/current/budget` (`members:read`): returns limits, UTC day/month spend, utilization %, `unpriced_calls_count`, and recent alert statuses. **`alert_webhook_url` is redacted (or omitted, returning only `alert_webhook_configured: bool`) for non-managers** so `viewer`/`editor` callers cannot read secret webhook URLs/tokens.
   - `PUT /api/workspaces/current/budget` (`workspace:manage` + `require_step_up` + route-level `refuse_server_key` FastAPI dependency matching `api/dashboards_common.py:43-50` / `api/dashboards.py:30` so `ak_srv_` server keys can never raise or disable their own workspace budget): audited update of limits, hard-stop mode, and alert thresholds.
   - `PATCH /api/products/{product_id}/workspaces/{workspace_id}` (extending `#1522`'s `the_product` route): accepts optional `monthly_budget_usd` alongside `#1522`'s `credit_cap`.

### 4.2 Wave 2 — AI Gateway Attribution, Rate Cards & Full Model-Role Governance

1. **Provider lock extensions (`core/llm/model_policy_install.py`, `model_policy_locks.py`, `core/editions.py`, `config.py`):**
   - Extend `LOCKED_PROVIDERS` (`model_policy_install.py:50`) with `"azure"` and `"ai_gateway"`.
   - Add `ENTERPRISE_LLM_PROVIDERS` (comma-separated multi-provider list, e.g. `azure,bedrock`) while keeping `ENTERPRISE_LLM_PROVIDER` (`config.py:768` **[T]**) as a backward-compatible single-value alias.
   - Drive the edition default for `WORKSPACE_KEYS_ALLOWED` via a capability field on `core.editions.EditionCapabilities` (`editions.py:85`, e.g. `workspace_keys_default: bool` — `False` on `enterprise`, `True` on `local`/`saas`) instead of branching on raw `AUTH_EDITION == "enterprise"`, honoring the codebase's edition-capability invariant.
2. **Per-call attribution headers (`core/llm/gateway_headers.py`):**
   - When `AI_GATEWAY_ATTRIBUTION_HEADERS_ENABLED=true` (default `true` whenever install-level `ai_gateway` or `own_server` is active), attach CRLF-stripped headers on every outbound install-gateway LLM call: `X-Automatos-Workspace`, `X-Automatos-Agent`, `X-Automatos-Role`, `X-Automatos-Actor` (`user:<id> | server_key:<id> | autonomous:<source>`, opaque IDs only — never emails), and W3C `traceparent`.
   - **MCP-Out tenant hygiene:** Never attach `X-Automatos-*` headers to third-party MCP-Out servers by default; attach ONLY on MCP-Out connectors explicitly marked `send_attribution_headers=true` by a workspace/install manager.
3. **Gateway cost ingestion & rate cards aligned with `usage_tracker.py` (`core/llm/usage_tracker.py`, `core/llm/unpriced_call.py`):**
   - Reuse `UsageTracker.track(..., reported_cost=...)` (`usage_tracker.py:329-405` **[T]**): parse `AI_GATEWAY_COST_HEADER` (default `x-litellm-response-cost`) with strict finite non-negative float bounds **ONLY from operator-configured install gateways** (`ai_gateway` / install-level `own_server` — NEVER from workspace-supplied BYOK URLs) and pass it into `reported_cost`.
   - Preserve `PRD-285` §5.4 (`_own_server_price` = `$0.00` when an operator runs a self-hosted GPU server with no rate card and no gateway cost header). Add an opt-in operator rate-card table/config (`model_rate_cards`: `input_per_1m_usd`, `output_per_1m_usd`, `cached_input_per_1m_usd`) evaluated inside `resolve_price()` ahead of the `$0.00` fallback when configured.
   - Extend `resolve_price()`'s in-memory `source` taxonomy (`gateway_header` alongside `route | model | catalogue | estimate | none`) and increment `workspace_budget_spend.unpriced_calls_count` inside `UsageTracker.track()` whenever `source == "none"` (`unpriced_call.py`, `PRD-287 D28`), avoiding an unnecessary new column on every `llm_usage` row.
4. **Enforce all 6 `PRD-223` `MODEL_ROLES` (`core/llm/model_policy.py` + `core/models/core.py`):**
   - Add nullable `Agent.model_role` (`String(32)`, enum over `orchestrator`, `coding`, `research`, `drafting`, `background`, `experimental`) with deterministic fallback mapping by call site / `agent_type` when `NULL`.
   - Enforce `check_model_for_agent()` for all 6 roles on **agent create/update** AND at **runtime dispatch** controlled by `MODEL_ROLE_ENFORCEMENT_MODE` (`"warn"` default for legacy unmigrated rows vs `"enforce"` fail-closed; see **D7**). Fail closed on catalog DB lookup error when `"enforce"`.

### 4.3 Wave 3 (Phase 2 — Independently Approvable) — Honest ROI Telemetry & Workspace Prompt Governance

1. **Fail-loud KPI routes & ROI breakdown (`orchestrator/api/kpi_api.py`):**
   - Align `get_cost_tracker`, `get_agent_performance`, and `get_approval_gates` (`kpi_api.py:379-387` **[T]**) with `get_playbook_metrics`: log exception and return HTTP `500` with a fixed safe message instead of `200` empty/`$0`.
   - Add `GET /api/kpi/roi-summary?period=30d`: returns total USD spend, cost per completed task, per-playbook USD cost (`recipe_id`, `runs`, `success_runs`, `total_cost_usd`, `cost_per_success_usd`), and wasted-token split (`failed_cost_usd`, `failed_tokens`, `wasted_spend_pct`).
2. **Workspace Agent & Playbook Prompt Versioning (`core/services/prompt_versions.py`, `api/personas.py`, `api/workflow_recipes.py`):**
   - *Explicit scope expansion beyond `PRD-294`:* `PRD-294` intentionally excluded workspace personas/Playbooks and allowed un-evaluated promotion (`D18`). This wave adds a workspace-scoped version table (`workspace_prompt_versions` keyed by `(workspace_id, target_kind ['agent_persona'|'playbook_step'], target_id, version_number)`) keeping install-wide `system_prompts` cleanly separated from tenant data.
   - Adds opt-in `PROMPT_REQUIRE_PASSING_EVAL` (default `false` — preserving `PRD-294` `D18` by default; explicit owner-approved override when enabled) and an opt-in weekly drift sweep job (`prompts.eval_drift_sweep`).

### 4.4 Wave 4 (Phase 2 — Independently Approvable) — Partner Scale v2

1. **Callback DLQ & replay (`services/run_callbacks.py`, `api/products.py`):** Persist exhausted callbacks in `callback_dead_letters` (status code, error class, payload hash) and expose `POST /api/products/{id}/callbacks/replay` (`the_product`).
2. **Fleet roster upgrades (`POST /api/products/{id}/sync-roster`, `the_product`):** Idempotently reconcile agent/playbook/skill template updates across existing customer workspaces (dry-run mode + opt-in `force=true`, never clobbering workspace-edited fields by default).
3. **24-hour dual-secret key rotation grace (`core/services/api_key_service.py`, `api/api_keys.py`, `api/admin_products.py`):** Add `POST /api/api-keys/{id}/rotate` (`workspace:manage` + `require_step_up` + `ModuleKeyRevokeRefused` per `PRD-288` D17) and extend `POST /api/admin/products/{id}/key` with `grace_hours` (default `24`, max `168`, immediate revoke).
4. **Partner observability & self-service pack import:** `GET /api/products/{id}/usage` and `/errors` (`the_product`) filterable by `external_id`; `POST /api/partner-packs/import-openapi` (`PARTNER_TOOLS_ENABLED` + `workspace:manage`) accepting YAML or JSON OpenAPI 3.x; Redis-backed sliding-window rate limits in `modules/tools/partner/limits.py` (cleanly falling back to process-local when Redis is unconfigured); and `default_studio_look` on product settings.

---

## 5. Security & Compatibility Invariants

- **Header sanitization & MCP-Out opt-in:** All `X-Automatos-*` values strip `\r`, `\n`, and control characters, use opaque identifiers only, and attach to MCP-Out servers ONLY when explicitly opted in per connector.
- **Cost-header trust boundary:** `AI_GATEWAY_COST_HEADER` is parsed ONLY from operator-configured install gateways, never from workspace-supplied BYOK endpoints.
- **Principal, step-up & secret redaction guards:** `PUT /api/workspaces/current/budget` and `POST /api/api-keys/{id}/rotate` enforce `require_step_up` and route-level `refuse_server_key` (`api/dashboards_common.py:43-50`); `alert_webhook_url` passes `resolve_outbound(..., purpose="callback")` on save and delivery and is never returned to non-managers on `GET /budget`.
- **Repo contract gates:** Every new route is registered in `orchestrator/reports/route-manifest.json`, covered by `test_p2w2_authz_boundary_sweep.py`, and every new table is classified in `services/workspace_move/table_map.py`.

---

## 6. Migration & Rollback

- **`SPEND_CEILING_USD` (`daily_spend_guard.py`) fate:** Retain `SPEND_CEILING_USD` as an install-wide emergency backstop during rollout; when a workspace has a `workspace_budgets` row, `budgets/gate.py` is authoritative for that workspace and `daily_spend_guard.py` remains untouched for installs without per-workspace budgets (deprecate only in a future release after adoption).
- **`WORKSPACE_KEYS_ALLOWED` upgrade compatibility on enterprise:** Flipping the enterprise default from `true` to `false` (D3) is a breaking change for any existing enterprise install relying on workspace-level BYOK keys without setting `WORKSPACE_KEYS_ALLOWED=true` explicitly. Release notes and the enterprise Helm chart upgrade checklist MUST require existing BYOK enterprise installs to pin `WORKSPACE_KEYS_ALLOWED=true` before upgrading (or migrate to install-level `ai_gateway`/`bedrock`/`azure` keys).
- **Rollback:** All new tables (`workspace_budgets`, `workspace_budget_spend`, `budget_reservations`, `budget_alert_events`, `model_rate_cards`, `workspace_prompt_versions`, `callback_dead_letters`) are purely additive; disabling budget enforcement or rolling back the API binary leaves existing LLM, credit (`#1522`), and prompt flows untouched.

---

## 7. Waves, Verification Plan & How We Will Know It Worked

| Wave | Deliverables | Automated Tests (`$0` local) |
|---|---|---|
| **Wave 1 (Phase 1)** | `workspace_budgets`, `workspace_budget_spend`, `budget_reservations`, `budgets/gate.py` in `LLMManager`, `api/budgets.py`, `#1522` USD extension | Real-DB pytest: hard-stop across chat/execute/MCP/autonomous loops, concurrent reservation race & TTL expiry, cached-`has_budget` fail-closed/fail-open, server-key refusal + `STEP_UP` on `PUT /budget`, webhook URL redaction for non-managers, `#1522` credit-vs-USD precedence |
| **Wave 2 (Phase 1)** | `azure` + `ai_gateway` + `ENTERPRISE_LLM_PROVIDERS`, `EditionCapabilities.workspace_keys_default`, `X-Automatos-*` headers + MCP-Out opt-in, `reported_cost` gateway header + rate cards, `Agent.model_role` + all 6 `MODEL_ROLES` | Unit + loopback gateway mock: header propagation, CRLF stripping, MCP-Out non-leak, BYOK cost-header rejection, `PRD-285` `$0` own_server preservation, `warn` vs `enforce` role modes |
| **Wave 3 (Phase 2)** | Fail-loud KPI routes, `GET /api/kpi/roi-summary`, `workspace_prompt_versions` + opt-in `PROMPT_REQUIRE_PASSING_EVAL` + drift job | Real-DB pytest: DB failure returns `500` (never `$0`), wasted-token math, rollback & eval promotion gate |
| **Wave 4 (Phase 2)** | Callback DLQ/replay, `sync-roster`, 24 h dual-secret rotation (`ModuleKeyRevokeRefused`), product usage/errors, YAML/JSON OpenAPI importer, Redis partner rate limits, `default_studio_look` | API contract & real-DB tests across all partner endpoints; `the_product` & `STEP_UP` auth tests; Redis + in-memory fallback tests |

### How we will know it worked (Success Criteria)

1. **Zero silent budget overruns on budgeted workspaces:** Under a 10-way concurrent burst test in local real-DB pytest, total settled spend stays within `limit + 1 in-flight call` and the next call returns `402 budget_exceeded` (or pauses the autonomous task cleanly), with `< 5 ms` p95 gate latency and `0 ms` DB overhead for unbudgeted workspaces.
2. **100% gateway attribution & zero BYOK cost spoofing:** Every outbound install-gateway call carries valid, CRLF-free `X-Automatos-*` + `traceparent` headers; BYOK endpoints ignore `AI_GATEWAY_COST_HEADER` in 100% of test cases; unopted MCP-Out connectors receive zero `X-Automatos-*` headers.
3. **Zero unapproved model-role dispatches in `enforce` mode:** All 6 `MODEL_ROLES` are verified by automated policy tests across create, update, and dispatch paths.
4. **Zero silent `$0` KPI lies (Phase 2):** Simulated DB failure on `cost-tracker`, `agent-performance`, `approval-gates`, and `roi-summary` returns HTTP `500` in 100% of routes.

---

## 8. Open Risks

- **Concurrent burst overshoot & crashed-turn reservation leaks:** Mitigated by optimistic per-call `budget_reservations` (`RESERVATION_TTL_SECONDS = 300`, settled/released in `finally`) and excluding high-frequency embeddings/rerank from reservation writes.
- **Unpriced custom gateway models:** Custom models lacking both a trusted gateway cost header and an operator rate card stay `price_source="none"` (`unpriced_call.py`). Surfacing `unpriced_calls_count` on `GET /api/workspaces/current/budget` prevents silent `$0` blind spots without breaking `PRD-285` §5.4 self-hosted `$0` deployments.

---

## 9. Decisions (Awaiting Owner Approval)

| # | Decision | Recommendation | Status |
|---|---|---|---|
| **D1** | Where should `WorkspaceBudget` live — Apache-2.0 Core or `automatos-enterprise`? | **Apache-2.0 Core** (reconciled with `#1522`'s `PRD-274` cap); multi-workspace `OrgBudget` rollups live in `automatos-enterprise` | **Approved, 22 Dec 2026** |
| **D2** | How should `budgets/gate.py` handle DB lookup errors without blocking unbudgeted installs? | Cache `has_budget` per workspace (`30 s` TTL, invalidated on `PUT /budget`): **fail closed (`503`)** when `has_budget=True` and `fail_closed_on_error=True`; configurable cold-start behavior (`BUDGET_GATE_FAIL_CLOSED_ON_COLD_ERROR`, default `false` on local, `true` on enterprise) | **Approved, 22 Dec 2026** |
| **D3** | Flip enterprise default of `WORKSPACE_KEYS_ALLOWED` to `false` via `EditionCapabilities.workspace_keys_default`? | **Yes** (with explicit upgrade release note requiring BYOK enterprise installs to pin `WORKSPACE_KEYS_ALLOWED=true`) | **[?]** |
| **D4** | Multi-provider lock configuration format? | Add `ENTERPRISE_LLM_PROVIDERS` (comma-separated) while retaining `ENTERPRISE_LLM_PROVIDER` (`config.py:768`) as single-value alias | **[?]** |
| **D5** | Header values for `X-Automatos-Actor` & MCP-Out attachment? | **Opaque IDs only** (`user:<id>`, `server_key:<id>`, `autonomous:<source>`); attach to MCP-Out servers **only** when explicitly opted in per connector | **[?]** |
| **D6** | Cost precedence & trust boundary inside `usage_tracker.py`? | **`reported_cost` from install gateway header (never BYOK) > operator `model_rate_cards` > existing `resolve_price` (`route\|model\|catalogue\|estimate`) > `PRD-285` `$0` / `unpriced_call`** | **[?]** |
| **D7** | How should `MODEL_ROLES` enforcement roll out to existing agents? | Enforce strictly on **all new/updated agent saves**; at runtime, default `MODEL_ROLE_ENFORCEMENT_MODE="warn"` for legacy `NULL`-role agents and `"enforce"` (fail-closed) on explicit opt-in | **[?]** |
| **D8** | Approve Phase 2 (Waves 3–4) inside `PRD-307` or split into a separate PRD? | **Keep as independently approvable Phase 2** here (or split if owner wants Phase 1 FinOps shipped first); `PROMPT_REQUIRE_PASSING_EVAL` defaults `false` (preserving `PRD-294` `D18` unless opted in) | **Wave 3 approved** (item 1 on 22 Dec, item 2 on 23 Dec 2026); Wave 4 **[?]** |
| **D9** | Dual-secret key rotation default grace period? | **24 hours default** (`0`–`168` h, immediate revoke), covering product keys and workspace SDK keys (`STEP_UP` + `ModuleKeyRevokeRefused`) | **[?]** |
| **D10** | Should `sync-roster` overwrite workspace-edited agent prompts? | **No by default** (additive + untouched-hash updates only; explicit `force=true` flag for full reset) | **[?]** |
| **D11** | Partner tool rate limits without Redis? | Redis sliding window when `REDIS_URL` is configured; clean fallback to process-local limiter on single-node/`:lite` installs | **[?]** |
| **D12** | Entra Agent ID OBO token exchange? | **Defer** (Pod Workload Identity + attribution headers cover both interactive and unattended runs) | **[?]** |

---

## 10. Wave 1 build contract (22 Dec 2026)

Where this section and §4.1 differ, this section holds. It was checked against `main @ 7f8696b9a`.

### 10.1 What a person gets

An owner or admin opens **Settings → Limits**, sets a daily limit, a monthly limit or both in US dollars, and chooses what happens at the limit: **stop** or **only warn**. The card shows spend so far today and this month against each limit. The workspace's owners and admins are told at 50%, 80% and 95%, and when work stops. At the limit, the next model call is refused with a message that names the limit, the amount spent, when it resets and where to change it. When the daily limit is above the monthly one, the form notes that the monthly limit will be reached first; it saves all the same.

### 10.2 How it fits the decisions already made

- **PRD-293 D27 stands: no limit by default.** A workspace with no row in `workspace_budgets` behaves exactly as it does today, and no migration creates a row.
- **`daily_spend_guard.py` keeps its rule that a person's chat is never blocked.** That guard is the operator's, for the whole install, and is unchanged. A workspace limit is different because the workspace's own manager chose **stop**, so it covers every lane, chat included. The form says so before saving.
- **The periods are UTC calendar days and months.** The operator's guard keeps its own spend day (`SPEND_DAY_START_HOUR`). The card states the reset time, so the two are not confused.
- **`task_token_budget` and the credit gate stay as they are.** Whichever limit is reached first stops the call.
- **A workspace reset keeps the limit.** The limit, the spend of its periods and the record of what people were told survive a reset; reservations may go. The spend never goes down when it is added up again, since a reset deletes the usage rows and the money is spent all the same. Deleting the workspace removes everything.

### 10.3 Rules the build must hold

1. **One gate.** The check runs in `LLMManager._credit_gate`, beside `before_platform_call`. It applies to a workspace's own keys and to editions that do not bill, which the credit gate lets through. The decision engine's own client (`core/llm/decisions/typesafe_client.py`) calls its provider without the manager, so it asks the same gate itself; at the limit it makes no call and its caller goes on as with the engine off. Planning and re-planning on the coordinator's tick name their Mission's workspace, so they are gated and booked as they are on a request.
2. **Settled from the ledger's own write.** `UsageTracker.track` adds the call's cost to `workspace_budget_spend` in the same transaction as its `llm_usage` row, so the two cannot disagree.
3. **A limit set mid-period counts what was already spent.** Saving a first limit fills the current day and month from `llm_usage`.
4. **Reservations.** A call on a limited workspace reserves its estimate and releases it in `finally`, on success, failure and cancellation. A reservation left by a crash expires after `RESERVATION_TTL_SECONDS`. Reserving is atomic per workspace, so parallel calls cannot all pass on the same remaining amount. A refusal caused only by other calls' reservations is temporary: the call waits for them off the event loop, holding no lock, connection or transaction, asks again every half second for at most `WAIT_FOR_CALLS_SECONDS` (60), and is refused only if it still does not fit. Work is held only when the spend itself is at the limit, or when that wait ran out.
5. **No cost for a workspace with no limit.** Its answer is cached for 30 seconds. A save clears the cache in the process that served it; other processes see the change within 30 seconds, and the form says so.
6. **Failure (D2).** With a limit known and `fail_closed_on_error` on, a failed read refuses the call with `503 budget_check_unavailable`. On a cold start with nothing known, `BUDGET_GATE_FAIL_CLOSED_ON_COLD_ERROR` decides: `false` on local and hosted, `true` on enterprise.
7. **Unpriced calls are counted and shown.** A call with no known price cannot count towards a dollar limit. The card says how many there were.
8. **Work that stops is not lost, and what it changed is never done twice without a person.** A board ticket, Mission or Playbook that meets the limit is held with the reason and is not marked as a success.
   - It comes back by itself when the limit is raised or the period turns over, if the stopped run changed nothing.
   - It waits for a person when the run made any call that changed something, when that cannot be told, or when a limit stops it for the second time. A ticket and a Playbook ask a question on their card; a Mission stays paused (`spending_limit_asks`) until someone resumes it.
   - A check the limit refuses is no verdict. The step goes back to `completed`, the Mission pauses, and on resume the check runs again without redoing the step. The same holds for the check of the whole Mission.
   - Held tickets and Playbooks are released by a timer on the shared scheduler (`services/budgets/releases.py`), so also with `BOARD_DISPATCH_ENABLED=false`; the board's dispatch tick does it too. Paused Missions resume on the coordinator's tick.
   - Every other way in records a stop as not done: a scheduled task keeps the sentence in `last_error` and tells the conversation it came from; a webhook answers `status: error` with the code; a trigger logs it; a channel's health shows it. Someone outside the workspace (a channel's or a website's visitor) reads "I can't answer right now. Please try again later.", never the workspace's figures.
9. **Who may change it.** Reading needs `members:read`. Changing needs `workspace:manage` and step-up, is refused to server keys and agents, and is audited.
10. **Notices** go through `NotificationDispatcher`, once per threshold per period.

### 10.4 Not in this pull request

- **A dollar limit per product workspace** (`monthly_budget_usd`, §4.1 item 1). It extends the route in #1522 (`PATCH /api/products/{product_id}/workspaces/{workspace_id}`). A product's workspace is a workspace, so its own manager can already set the limit above.
- **`alert_webhook_url`.** Workspaces already have webhook, Slack and Telegram destinations for notices; a second address for one kind of notice would duplicate them.

### 10.5 Done when

- Real-database tests cover: chat, `/execute`, MCP and board work stopping at the limit; warn-only never stopping; ten parallel calls overshooting by at most one call; release on error and on cancellation; expiry of a leaked reservation; a first limit counting earlier spend; the day and month turning over; both failure modes; a refused check that marks nothing verified; a stopped run that changed something never rerun by itself; a second stop going to a person; a wait for calls under way; a reset that keeps the limit; server-key refusal; step-up; and one workspace never seeing another's limit or spend.
- A workspace with no limit makes no additional query per call once cached, shown by a query count.
- Frontend tests cover the card with no limit, under, near, at and over the limit, for a manager and for a viewer.

---

## 11. Wave 3, honest cost figures: as built (22 Dec 2026)

This is §4.3 item 1 alone. Where this section and §4.3 differ, this section holds. Item 2 (workspace prompt versions, `PROMPT_REQUIRE_PASSING_EVAL`, the drift sweep) is §12.

### 11.1 What a person gets

**Analytics → LLM & Costs** has a block, **What the work cost**, for the range chosen at the top of the page:

- the cost of one finished task, one finished Mission and one successful Playbook run;
- the spend on work that failed, and its share of all spend;
- where the spend went: finished, failed, cancelled or closed, still open, and everything else. These add up to the page's total cost;
- each Playbook's runs, cost, cost for each successful run and spend on failed runs, the 20 costliest first.

A read that fails says so and offers **Retry**. It never shows $0. The Command Center's Cost Tracker and Agent Performance widgets, and a dashboard fed by them, now show a failed read as not loaded too.

Auto, an agent or a server key asks the same question with `platform_get_cost_breakdown` and `group_by: work`.

### 11.2 How it is worked out

1. **One source.** `services/llm_usage/work_cost.py` reads the rows the Costs page sums (`llm_usage`, without the OpenRouter activity sync's copies) and places each on the work named by its `execution_id`: a ticket, a Mission or a Playbook run of the same workspace. A Mission step's card counts to its Mission and a Playbook step's card to its run, so nothing is counted twice. No table or column is added.
2. **Outcomes.** Finished: a ticket `done`, a Mission or run `completed`. Failed: `failed`. Stopped: `cancelled`, or a ticket `closed`, which says nothing about the work. Open: any other status. Everything else: chats, agents' check-ins, sessions opened in a terminal, embeddings, and work deleted since.
3. **Planning is the Mission's spend** (approved 22 Dec 2026). The planner's calls, for a first plan and a re-plan, are booked to their Mission (`services/mission_cost.planning_booked_to`), from chat and on the coordinator's tick alike. So a Mission's cost, its page and its own budget count them, and a Mission near its budget can pause sooner. Credits are charged as before: a plan made in a heartbeat, a scheduled run or a check-in keeps that lane, which the trial never pays for. Planning booked before this change stays under everything else.
4. **The cost of one finished piece** is everything spent on the work that ended (finished, failed and stopped) divided by the pieces that finished. A run that failed twice before it worked cost all three.
5. **A subscription has no dollar figure.** A piece whose every call ran on one (a Claude Code session) is counted and named, and is not in the average. With no finished piece that used an API, the average is null, shown as a dash with the reason.
6. **A piece that began before the period** counts what it spent inside the period.

### 11.3 The routes

- `GET /api/kpi/roi-summary?period=1d|7d|30d|90d`, for workspace owners and admins as every `/api/kpi` route. §4.3 names its figures; the cost of a completed task is `tasks.cost_per_finished_usd`, and `missions` and `playbook_runs` carry the same shape.
- `cost-tracker`, `agent-performance` and `approval-gates` answer a failed read with 500 and one fixed sentence, as `playbook-metrics` does. They answered 200 with zeros before.
- `cost-tracker` also counted every OpenRouter dollar twice where the activity sync runs. It now sums the rows the Costs page sums.

### 11.4 Done when

- Real-database tests: each call placed once, with the outcomes adding up to the Costs page's total; the averages with failed, stopped and subscription work; a Playbook's runs and costs; the period and the workspace; the cost tracker without the sync's copies; the action giving the route's figures; all four routes answering 500 on a database that fails.
- Frontend tests: the figures, a dash with its reason, "plan" in place of $0, a failed read with its button, and an empty period.

---

## 12. Wave 3, workspace prompt versions: as built (23 Dec 2026)

This is §4.3 item 2. Where this section and §4.3 differ, this section holds. The operator's guide is [the stored prompts runbook](../runbooks/stored-prompts.md).

### 12.1 What a person gets

A button, **Versions and tests**, sits beside the words of an agent's persona (the agent's Persona tab), of Auto's personality (Settings → Auto) and of each saved step of a Playbook (the Playbook editor). It opens what Settings → Prompts already gives the install's own prompts, for that one text:

- every change of the words, who made it and when, whichever page, tool or key it came through;
- drafts, compared with the words in use, line by line;
- test cases, and a test that asks each case twice, with the draft and with the words in use, side by side;
- **Make live** and **Roll back**, each with a reason.

An operator can switch on two things for the whole install, both off by default: a changed prompt goes live only after it passes its tests (`PROMPT_REQUIRE_PASSING_EVAL`), and a weekly check that prompts nobody changed still pass (`PROMPT_EVAL_DRIFT_SWEEP_ENABLED`).

### 12.2 How it works

1. **The words stay where they are.** An agent's persona, a workspace persona and a Playbook's steps are still the only text a run reads. `workspace_prompt_versions` is their history. Making a version live writes its words there, in one transaction with the record and the audit row.
2. **Every writer is recorded, without knowing it.** The listener that writes the audit trail sees each change of `agents`, `personas` and `workflow_recipes` as it is saved and hands it to `services/workspace_prompts/capture.py`. A workspace persona's change counts for every agent that speaks with it. SQL written past the application, and a shared persona edited for every workspace, are recorded at the next change.
3. **History begins at the first change.** The upgrade adds three tables and fills none.
4. **A test makes the call the agent would make**: its own chat turn, or the step as its run sends it, on the agent's own model. An agent that works as a session on its owner's machine cannot be asked here, so the workspace's default model answers, and the estimate says so. A tool call in an answer is shown, never run. Memory is not searched and a step's `pre_exec` command is not run.
5. **The workspace pays for its tests**, inside its spending limits (§10), as for its agents' other calls. They are booked as `workspace_prompt_test`.
6. **The gate** (`services/workspace_prompts/gate.py`). On, a draft goes live only when its latest finished test passed every case, for a stored prompt and a workspace's own alike. A save on a page, by a tool or by a key that changes words in use is refused with the way forward: the person's words go into the dialog as a draft. Still allowed: Roll back, Reset to default, the first words of an agent with no history, a new step, taking a persona away, a personality Automatos ships, a module's newer default, the install's own updates and a workspace import. It guards against a slip: whoever may edit a Playbook can still delete a step and add another.
7. **The weekly check** (`services/prompt_drift.py`): Mondays at 05:00 UTC, one prompt every two minutes. It runs each prompt's cases on the words in use. A case that passed when it was last answered, was not edited since and fails now has drifted. A drifted prompt files one ticket in Review, for a person, and no other while that one is open. The words are not changed.
8. **Who.** Reading needs `agents:read` or `playbooks:read`, changing `agents:update` or `playbooks:update`. Auto's words are the workspace's settings, so changing them needs `workspace:manage`. A server key or an agent does not get these routes; what they change through their own tools is recorded with their name.
9. **A workspace that moves** to another install takes its words, not their versions, cases or runs.

### 12.3 The routes

`/api/workspace-prompts/{target_kind}/{target_id}`, with the sub-paths and shapes of `/api/admin/prompts/{id}`: `versions`, `compare`, `changes`, `rollback`, `cases`, `runs`, `runs/estimate`. There is no reset. `target_kind` is `agent_persona` (`target_id`: the agent's number, or `auto`) or `playbook_step` (`<the Playbook's number>:<the step's id>`).

### 12.4 Done when

- Real-database tests: a change through each route and tool becomes a version, with who made it; the first change keeps the words it replaced; make live, roll back and delete, with their audit rows; another workspace's prompt answered 404; each permission; the gate refusing and allowing what 12.2 lists; a run's calls, cost and limits; the sweep, its runs and its one ticket.
- A migration test on a database `create_all` built, and on one it did not.
- Frontend tests: the button in its three places, a draft tested and made live, a refusal with the typed words kept, read-only people, and leaving with unsaved words.
