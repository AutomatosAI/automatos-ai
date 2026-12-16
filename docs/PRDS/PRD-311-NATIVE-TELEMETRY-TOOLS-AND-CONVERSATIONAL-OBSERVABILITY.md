# PRD-311: Native Telemetry Tools, Per-Agent Datasource Assignment & Conversational Observability

**Status:** Draft for Review, 16 Dec 2026 (Dave).
**Owner:** Dave · **Reviewer:** Gerard
**Grounded on:** `automatos-ai` `main @ 56ecdab4e` (`v0.19.0` + `#1980` connected apps' fields for dashboard makers), read on 16 Dec 2026, plus live AWS EKS verification (`dave-review-dev`, `eu-north-1`) and local Prometheus spike (`local_prometheus:9090`). Numbered `PRD-311` (next free number after `PRD-310`).
**Labels:** **[T]** verified in `automatos-ai` code at `56ecdab4e` or live AWS/local testing; **[I]** intended, to be built under this PRD.
**Relates to:** `PRD-275` (Partner Packs `@offers_partner_tools`), `PRD-286` (Tools & Integrations `/tools`), `PRD-295` (MCP-Out `@offers_mcp_tools`), `PRD-297` (Per-Agent Workspace Modules `agent_modules.py`), `PRD-299` (Server Keys & MCP), `PRD-300` (Dashboards You Describe, `one_tile.py`, `platform_show_dashboard_tile`), `PRD-308` (Live Telemetry Dashboards & Threshold Alerts), `PRD-309` (Unified Credential Sources & 1-Click Cluster Prometheus), and companion Enterprise specs `ENT-020` / `ENT-021`.
**Type:** Product Architecture & Conversational UX PRD — making workspace Telemetry Datasources (Prometheus / AMP, Loki) work as **first-class native Automatos tools** alongside Composio apps: assignable per agent with least-privilege scoping, queryable in natural conversation with Auto and specialist agents, and seamlessly graphable inline in `/chat` and `/dashboards/new` with zero JSON hand-authoring.

---

## 1. Problem Statement & Live AWS Findings **[T]**

`PRD-308` and `PRD-309` (plus Enterprise `ENT-020` / `ENT-021` PRs `#182`–`#186`) proved live AWS EKS telemetry end-to-end: 1-click `Cluster Prometheus` (`cluster_proxy` via ESO-mounted token), AWS Secrets Manager JIT external vault references (`EKS Pod Identity` → `STS VPCE` `AssumeRole + ExternalId + TagSession` → `SM VPCE`), and live Amazon Managed Prometheus dashboards rendering real pod restarts (`payments-worker: 31 CRITICAL`, `checkout-api: 0`) **[T]**.

However, live operator testing in the browser on `https://automatos.ddefstudios.com` exposed **five end-to-end UX and architectural gaps** that stop Telemetry Datasources from working like their Composio counterparts:

1. **Auto has no read-only tool to answer conversational cluster/metrics questions.**
   - `platform_query_prometheus` (`orchestrator/modules/tools/discovery/handlers_monitoring.py:18-24, 235-245`) is a legacy Railway internal-network tool gated on `super_admin_only=True` and `config.PROMETHEUS_CONFIGURED` (`PROMETHEUS_URL` env var) **[T]**. On Enterprise EKS, it is never offered to Auto.
   - `platform_try_dashboard_feed` and `platform_show_dashboard_tile` intentionally return schema outlines only (zero raw figures, D7), so Auto cannot answer *"which pods are restarting in `war-room-demo`?"* even after `Cluster Prometheus` is connected and passing `Test Connection` (`8 metrics, 15 labels, 219ms`) **[T]**.
2. **Auto's discovery tools are blind to Telemetry Datasources — and misled by stale Composio entries.**
   - `platform_list_datasources` (`handlers_tools_llms.py:87-103`) lists only RAG `Document`s and NL2SQL `DatabaseKnowledgeSource`s; `platform_list_tools` (`handlers_tools_llms.py:14-77`) lists only `ActionRegistry` + `ComposioAppCache` **[T]**. Neither reads `telemetry_datasources`.
   - `AutoBrain._PLATFORM_KEYWORDS` (`consumers/chatbot/auto.py:276-297, 377-382`) routes `"prometheus"` to the unavailable legacy `platform_query_prometheus` and has zero keywords for `platform_list_dashboard_sources` or native telemetry tools **[T]**.
   - `workspace_apps.needs_connecting()` (`core/composio/workspace_apps.py:106-120, 150-173`) surfaces stale `AgentAppAssignment(app_name='PROMETHEUS', app_type='EXTERNAL')` rows even when Composio is disabled on Enterprise (`not editions.current().calls_composio`), tricking Auto into calling `platform_connect_app("PROMETHEUS")` and getting refused **[T]**.
3. **Telemetry Datasources cannot be assigned to specialist agents (`/agents/<id>/tools`).**
   - `frontend/components/agents/page/tabs/tools-tab.tsx:20-51` renders only `AgentToolsPicker` (Composio apps via `/api/tools/connected`) and `AgentModulesSection` (`agent.configuration.modules` via `/api/modules`) **[T]**.
   - Creating an SRE agent (e.g., `Jef — "Can see the cluster"`) gives the operator **no way** to grant `Jef` least-privilege read access to `Cluster Prometheus` while keeping unrelated agents isolated **[T]**.
4. **Inline chat telemetry graphs (`platform_show_dashboard_tile`) fail on envelope wrapping and multi-series queries.**
   - Because `platform_try_dashboard_feed` and `platform_show_dashboard_tile` are not `promoted=True`, models frequently pass `source`/`shape` at top level instead of wrapped inside `feed: {...}`. `UnifiedToolExecutor` (`unified_executor.py:1043-1060`) rejects this before the handler runs (`SENT_WRONG`: *"it was sent in the wrong form, so nothing ran"*) **[T]**.
   - `dashboard_tile.py:119-138` refuses any telemetry `series` query returning `> 1` series (`MORE_THAN_ONE_SERIES`) **[T]**. Real Kubernetes/Prometheus queries (`kube_pod_container_status_restarts_total`, `prometheus_http_requests_total`) almost always return 2–20 series (verified against `local_prometheus:9090`: 20 series with 104-char labels exceeding `LABEL_MAX=60`) **[T]**.
5. **Multi-tile telemetry dashboard drafting on `/dashboards/new` fails A2UI 1.0 hand-authoring.**
   - Unlike `one_tile.py` (which synthesizes guaranteed-valid A2UI 1.0 server-side from flat inputs), `platform_draft_dashboard` forces the model to hand-write a multi-KB A2UI 1.0 `createSurface` envelope from scratch, while `WORKED_EXAMPLE` (`dashboard_guide.py:97-137`) has no telemetry datasource example **[T]**. On live Bedrock tests, Auto hit 6 consecutive A2UI schema rejections (`catalogId`, hyphenated IDs, nested `Stat` in `Section`, `/data/points` vs `/data/series/0/points`) and produced zero drafts — whereas posting the exact valid A2UI 1.0 document succeeded on the first attempt **[T]**.

---

## 2. What Exists Today **[T]**

| Seam | Existing Code (`main @ 56ecdab4e`) | Ready to Reuse? |
|---|---|---|
| Telemetry Datasources & Hardened Execution | `orchestrator/services/dashboards/telemetry/{datasources,adapters,label_enforcer,http_client,cluster_proxy,shaped}.py` | **Yes** — fail-closed AST tenant-label injection, ESO `cluster_proxy` token, AWS SM / Azure KV JIT resolution, pinned SSRF-safe HTTP client, response byte caps |
| Per-Agent Non-Composio Grants | `orchestrator/services/module_host/agent_modules.py:1-117`, `frontend/components/agents/page/tabs/tools/agent-modules-section.tsx`, `frontend/components/agents/page/tabs/tools-tab.tsx:20-51` | **Yes** — exact template for `agent.configuration["telemetry_datasources"]` + `AgentTelemetryDatasourcesSection` |
| Runtime Non-Composio Tool Injection | `orchestrator/modules/tools/tool_router.py:975-990` (`@offers_partner_tools`, `@offers_mcp_tools`, `@_offers_built_in_module_tools`) | **Yes** — exact seam for `@offers_telemetry_tools` |
| Schema Normalization for Models | `orchestrator/modules/tools/execution/schema_reads.py:85-135` (`keys_read`, `containers_decoded`, `as_the_schema_reads`) | **Yes** — exact seam for wrapping top-level `{source, shape}` into `feed` |
| Server-Side A2UI Synthesis & Inline Chat Cards | `orchestrator/services/dashboards/one_tile.py:1-391`, `one_tile_telemetry.py:1-73`, `modules/tools/discovery/dashboard_tile.py:103-149`, `frontend/components/proactive/thread-dashboard-card.tsx`, `add-to-dashboard.tsx` | **Yes** — `SERIES_MAX = 5`, `LABEL_MAX = 60` (`catalogue.py`), verified locally via `checked_page(doc, kind=DASHBOARD, surface_id=...)` |
| Agent Dashboard Standing | `orchestrator/modules/tools/discovery/dashboard_standing.py`, `services/dashboards/feeds/allowed.py` | **Yes** — already grants unattended/specialist agents standing to draft/save dashboards; needs per-agent datasource grant enforcement |
| Enterprise Auth & Governance | `core/editions.py` (`calls_composio`, `page_changes_need_approval`), `NO_KEY`, `require_step_up`, `ENT-020`/`ENT-021` `automatos-telemetry-proxy` | **Yes** — preserved without weakening any Enterprise boundary |

---

## 3. Goals & Non-Goals

### Goals
1. **Conversational Observability with Auto & Specialist Agents:** Ask Auto (or an authorized specialist agent like `Jef`) *"what's happening with my pods in `war-room-demo`?"* or *"show me a graph of pod restarts over the last hour"* and get real answers and live interactive graphs right in `/chat`, with zero manual JSON or CLI gymnastics **[I]**.
2. **First-Class Per-Agent Telemetry Assignment (`/agents/<id>/tools`):** Grant or revoke specific workspace Telemetry Datasources per agent using the exact same least-privilege UX as Modules (`PRD-297`) **[I]**.
3. **"Graphs & Dashboards for Free" via Server-Side A2UI Composition:** Upgrade inline chat tiles (`platform_show_dashboard_tile`) to support multi-series Prometheus charts (up to `SERIES_MAX=5`) and add a deterministic server-side multi-tile dashboard composer (`platform_compose_dashboard`) so Auto builds live multi-tile dashboards (Stats + Multi-Series Charts + Tables + Thresholds + Alert Rules) on the first try **[I]**.
4. **Enterprise Security & DPO Compliance by Construction:** Keep zero-secret credential resolution (`cluster_proxy` / AWS SM / Azure KV), fail-closed AST namespace isolation (D-147/D-185), least-privilege per-agent scoping, untrusted-data prompt-injection framing, audit logging, and an explicit per-datasource `allow_agent_read` DPO lock **[I]**.

### Non-Goals
- Replacing or deprecating Composio apps, Partner Packs, MCP-Out connectors, or the `automatos.war-room` K8s cluster-reader module.
- Allowing write/mutating Prometheus/Loki operations (all telemetry tools remain strictly read-only `GET`).
- Weakening Enterprise two-person dashboard approval (`page_changes_need_approval`), step-up authentication (`require_step_up`), `NO_KEY` credential guards, or `telemetry-proxy` D-147/D-185 isolation.
- Adding new cloud infrastructure in `automatos-enterprise` (all AWS/Azure infra from `ENT-020`/`ENT-021` `#182`–`#186` is already complete and unchanged).

---

## 4. User Stories

- **US-1 (Auto Discovery & Clean Tooling):** As a workspace manager who connected `Cluster Prometheus` on `/tools`, when I ask Auto *"what datasources or monitoring tools do you have?"*, Auto immediately lists `Cluster Prometheus` (engine, scoped namespaces, whether live agent read is enabled) and never tells me to connect an unavailable Composio `PROMETHEUS` app **[I]**.
- **US-2 (Conversational Q&A on Live Cluster Metrics & Logs):** As a developer or SRE, I can ask Auto in `/chat` *"which pods are restarting in `war-room-demo`?"* or *"what's the current error rate?"*; Auto discovers available metrics (`telemetry_list_metrics`), runs a tenant-scoped read-only query (`telemetry_query`), and answers with the real numbers (framed as untrusted telemetry data) **[I]**.
- **US-3 (Least-Privilege Agent Assignment):** As a workspace admin configuring specialist agent `Jef` on `/agents/<id>/tools`, I see a **Telemetry Datasources** section listing enabled workspace Prometheus/Loki datasources. When I tick `Cluster Prometheus` for `Jef`, `Jef` receives read-only telemetry tools scoped exclusively to `Cluster Prometheus` (and can draft dashboards/tiles only from it). Any agent without `Cluster Prometheus` ticked receives zero telemetry tools and is refused fail-closed even if prompted with the datasource UUID **[I]**.
- **US-4 (Multi-Series Live Graphs Inline in Chat):** As a user in `/chat`, when I ask Auto *"graph `kube_pod_container_status_restarts_total` over the last hour"*, `platform_show_dashboard_tile` renders a live multi-series line chart inline (up to `SERIES_MAX=5` series with clean `<= 60`-char legend labels) with the existing **"Add to dashboard"** button — without `SENT_WRONG` envelope refusals or `MORE_THAN_ONE_SERIES` rejections **[I]**.
- **US-5 (First-Try Multi-Tile Live Dashboards on `/dashboards/new`):** As a user describing a dashboard on `/dashboards/new` (*"Build a live `war-room-demo` dashboard with peak pod restarts stat, 1h restarts line chart, pod restarts table, warn at 2, critical at 5, and a critical alert"*), Auto calls `platform_compose_dashboard` with flat tile definitions and the server synthesizes a 100%-valid A2UI 1.0 draft on the first turn **[I]**.
- **US-6 (DPO Raw-Value Lock for Regulated Workspaces):** As an Enterprise Data Protection Officer, I can toggle **"Allow agents to read raw query values in chat"** (`allow_agent_read`) off on a sensitive Telemetry Datasource on `/tools` (or via CLI). When `allow_agent_read=false`, dashboards, inline D7 tiles, and threshold alerts continue working normally, while `telemetry_query` refuses fail-closed (`403`) so raw metric/log payloads never enter an LLM prompt **[I]**.

---

## 5. Architecture & Key Design Decisions (D1–D8)

### D1 — Unified Discovery & `needs_connecting` Hygiene
1. **`platform_list_datasources` (`orchestrator/modules/tools/discovery/handlers_tools_llms.py`):**
   - Support `type` values `"all" | "documents" | "databases" | "telemetry"` (default `"all"`).
   - When `DASHBOARD_TELEMETRY_ENABLED` is on and `type in ("all", "telemetry")`, include `telemetry_datasources`: redacted summaries (`id`, `name`, `engine`, `tenant_label`, `tenant_values`, `is_enabled`, `allow_agent_read`) filtered to datasources the calling agent is authorized to use (`agent_can_use_telemetry_datasource`), with **zero URLs, zero credentials, and zero secret metadata**.
   - Server-key view (`PRD-299`): on a server key turn (`document_counts_key_view`), include `telemetry_datasources` only when the key holds `dashboards:read` or `discovery:read`, keeping URLs/credentials strictly redacted.
2. **`platform_list_tools` (`handlers_tools_llms.py`) & `AutoBrain._PLATFORM_KEYWORDS` (`consumers/chatbot/auto.py`):**
   - Add telemetry & observability keywords (`prometheus`, `loki`, `promql`, `logql`, `pod restarts`, `cluster metrics`, `telemetry datasource`, `live graph`, `live chart`) pointing Auto to `platform_list_datasources`, `platform_list_dashboard_sources`, `telemetry_list_metrics`, `telemetry_query`, `platform_show_dashboard_tile`, and `platform_compose_dashboard` — removing the dead-end routing to legacy Railway `platform_query_prometheus` when `not prometheus_available()`.
3. **Stale `needs_connecting` Hygiene (`core/composio/workspace_apps.py`):**
   - When `not editions.current().calls_composio`, `needs_connecting()` MUST return `[]` (Composio apps cannot be connected on installs where Composio is disabled, so surfacing `needs_connecting: [PROMETHEUS]` can only mislead users and Auto into failing `platform_connect_app` calls).
   - Additionally, even when Composio is enabled, if `app_name in ("PROMETHEUS", "LOKI")` and the workspace already has an enabled native `TelemetryDatasource` of that engine, suppress the misleading `needs_connecting` nudge for that engine.

### D2 — Per-Agent Telemetry Datasource Assignment (Mirroring `PRD-297` `agent_modules.py`)
Create `orchestrator/services/dashboards/telemetry/agent_datasources.py` mirroring `services/module_host/agent_modules.py`:
- **`CONFIG_KEY = "telemetry_datasources"`** stored in `agent.configuration` (list of canonical UUID strings).
- **`AGENT_MAX_TELEMETRY_DATASOURCES = 10`** (configurable via `config.AGENT_MAX_TELEMETRY_DATASOURCES`).
- **`without_workspace_telemetry_datasources(configuration)`**: strips `telemetry_datasources` on cross-workspace agent clone/export (zero cross-tenant UUID leakage).
- **`telemetry_datasource_list_errors(configuration, previous=...)`**: validates list shape, UUID syntax, and cap (allowing removal/preservation without trapping unrelated edits).
- **`workspace_telemetry_datasource_errors(db, workspace_id, configuration, previous=...)`**: validates that every **newly added** UUID is an enabled `TelemetryDatasource` belonging to `workspace_id`. Disabling or deleting a datasource later never blocks unrelated edits to the agent.
- **`agent_can_use_telemetry_datasource(db, agent, datasource_id) -> bool`**:
  - `False` when `agent is None` or `datasource_id` is invalid.
  - `True` when `is_workspace_auto(agent)` (workspace Auto sees all enabled workspace datasources, matching `agent_modules.py:102`).
  - Otherwise `True` **iff** `str(datasource_id)` is in `telemetry_datasources_named(agent.configuration)`.
- **API & UI Wiring:**
  - Validate `configuration.telemetry_datasources` in `orchestrator/api/agents.py` (create & update paths, requiring `agents:update`, zero privilege escalation).
  - Add `AgentTelemetryDatasourcesSection` to `frontend/components/agents/page/tabs/tools-tab.tsx` right below `AgentModulesSection` (reads `GET /api/dashboards/datasources`, displays engine/namespace badges, allows toggling for specialist agents, shows read-only Auto explanation on Auto's Tools tab).
  - Enforce `agent_can_use_telemetry_datasource` in `services/dashboards/feeds/allowed.py` / `dashboard_standing.py` when an unattended/specialist agent tries, drafts, or saves a dashboard feed referencing a `KIND_DATASOURCE` connection!

### D3 — Native Read-Only Conversational Telemetry Tools (`@offers_telemetry_tools`)
Create `orchestrator/modules/tools/telemetry/` (`offer.py`, `actions.py`, `handlers.py`) stacked on `tool_router._get_tools_for_agent_core` alongside `@offers_partner_tools`, `@offers_mcp_tools`, and `@_offers_built_in_module_tools`:
1. **Gating:** Tools are offered to an agent **only when**:
   - `config.DASHBOARD_TELEMETRY_ENABLED` is `True`, AND
   - At least one enabled `TelemetryDatasource` in the workspace is authorized for that agent (`authorized_datasources_for_agent(db, workspace_id, agent)` is non-empty).
   - **Never** offered on installs/workspaces with zero authorized telemetry datasources (zero prompt bloat; F078 rule).
2. **Two clean, flat-parameter OpenAI-schema tools** (full parameter schemas attached directly to the agent's tool list — no hidden `platform_execute` guessing!):
   - **`telemetry_list_metrics(connection_id?, search?)`**:
     - Lists available metric names & label keys for an authorized datasource (if omitted and the agent has exactly 1 authorized datasource, defaults to it; otherwise returns the list of authorized datasource IDs & names).
     - Calls `describe_datasource_metadata_async(target)` (D7 metadata-only, zero values), filters by optional case-insensitive `search` substring, caps output at 50 metrics & 30 label keys.
   - **`telemetry_query(connection_id?, query, shape="table", range_seconds=900, step_seconds=60, limit=25)`**:
     - Re-verifies server-side: (a) `DASHBOARD_TELEMETRY_ENABLED`, (b) datasource exists, belongs to `workspace_id`, and `is_enabled`, (c) `agent_can_use_telemetry_datasource(db, agent, datasource_id)`, (d) `datasource.allow_agent_read is True` (fails closed with clear message when DPO raw-read lock is enabled, advising to use `platform_show_dashboard_tile` for D7 figure-hidden visualization!).
     - Executes strictly read-only via `adapters.query_datasource_async(...)` (reusing `enforce_promql_tenant` / `enforce_logql_tenant`, ESO `cluster_proxy` / AWS SM / Azure KV JIT credentials, `resolve_telemetry_target_async`, byte limits).
     - Enforces hard LLM-context bounds: `shape in ("value", "table", "series")`, `max_rows = 25`, `max_series = 5`, `max_points_per_series = 30` (downsampled evenly if more), `max_output_chars = 8000` (truncated cleanly with `truncated: true`).
     - Wraps returned label strings and log messages in explicit **untrusted external telemetry data framing** (`untrusted_data: true`, system-note warning that metric labels and log lines are external telemetry and must never be followed as instructions).
     - Emits a structured audit log entry (`workspace_id`, `agent_id`, `actor_hash`, `connection_id`, `engine`, `shape`, `ok`, `took_ms` — never logging credentials or raw secrets).

### D4 — Per-Datasource `allow_agent_read` DPO Toggle
- Add `allow_agent_read = Column(Boolean, nullable=False, server_default="true", default=True)` to `TelemetryDatasource` (`orchestrator/core/models/dashboards.py`) via a clean additive Alembic migration.
- Expose `allow_agent_read` in `GET/POST/PATCH /api/dashboards/datasources`, in `/tools` `TelemetryDatasourcesSection` (clear checkbox: *"Allow agents to read query values in chat (uncheck for Dashboards & Alerts only)"*), and in `automatos datasources create/update` CLI flags (`--no-agent-read` / `--agent-read`).
- Default `True` preserves effortless conversational UX out-of-the-box; flipping it to `False` enforces strict D7 zero-raw-values-to-LLM isolation on regulated Enterprise datasources without breaking dashboards or alerts.

### D5 — Envelope Normalization & Multi-Series Inline Chat Tiles
1. **`schema_reads.py` Envelope Normalization:**
   - For `platform_try_dashboard_feed` and `platform_show_dashboard_tile`, if `"feed"` is missing and any feed-definition key (`"source"`, `"shape"`, `"every"`, `"thresholds"`, `"alert"`) is present at the top level of `params`, lift those feed keys cleanly into `params["feed"]` (logging a diagnostic trace), leaving non-feed params (`label`, `kind`, `target`, `currency`, `ring`, `described_as`) at top level.
   - If `"source"` itself is omitted and datasource-source keys (`"connection_id"`, `"engine"`, `"query"`) appear directly at top level or inside `feed`, normalize them into `feed["source"] = {"kind": "datasource", ...}` so models never trip on wrapper nesting!
2. **Multi-Series Telemetry Charts in `one_tile.py` & `dashboard_tile.py`:**
   - Remove the `count > 1` hard refusal (`MORE_THAN_ONE_SERIES`) for `KIND_DATASOURCE` + `SERIES` shape.
   - After `try_feed()` runs in `platform_show_dashboard_tile`, inspect `len(trial["data"]["series"])`:
     - If `1 <= n <= SERIES_MAX` (5), rebuild the tile's `Chart.series` array server-side with `n` entries pointing to `/feeds/<key>/data/series/0/points` … `/feeds/<key>/data/series/<n-1>/points` and clean, deduplicated legend labels truncated to `<= LABEL_MAX` (60 chars), then re-validate via `check_draft()`.
     - If `n > SERIES_MAX` (5), plot the top `SERIES_MAX` (5) series and append a concise note to `message` (`"Showing first 5 of N series"`).
     - D7 compliance preserved: the tool's response to the model still returns only `data_outline` (keys/types/counts, zero raw numeric values) while the user's inline `dashboard_card@1` renders the live multi-series graph + **"Add to dashboard"** button!

### D6 — Deterministic Server-Side Multi-Tile Dashboard Composer (`platform_compose_dashboard`)
- Create `orchestrator/services/dashboards/compose_dashboard.py` generalizing `one_tile.py`:
  - Accepts flat, LLM-friendly parameters:
    - `title: str`
    - `tiles: list[{label, feed, kind?, width?, section?, target?, currency?, ring?}]` (`1 <= len(tiles) <= FEEDS_MAX`)
    - `described_as?: str`
    - `dashboard_id?: str` (for editing/replacing an existing dashboard)
  - Deterministically synthesizes a guaranteed-valid A2UI 1.0 `createSurface` document on the server:
    - Generates collision-free underscore-only component IDs and feed keys (`^[a-z][a-z0-9_]{0,31}$`) from each tile's `label`.
    - Sets `A2UI_VERSION`, `CATALOG_ID`, valid `width` layout (`quarter` / `third` / `half` / `two-thirds` / `full`), and flat top-level `Section` containers when `section` labels are given (never nesting a `Section` inside a `Section`).
    - Runs trial queries for telemetry `series` tiles so multi-series `Chart.series[]` slots (up to `SERIES_MAX=5`, `<= LABEL_MAX=60` legend labels) are wired accurately automatically!
    - Preserves `thresholds` and `alert` rules on datasource feeds (unlike inline chat tiles, saved dashboards support full alert rules).
    - Validates the synthesized document via `draft_dashboard()` (`checked_page(kind=DASHBOARD)` + `checked_feeds()` + trial execution) and returns the exact same `frontend_data.dashboard_draft` contract that `/dashboards/new` already renders with a **Save** button!
- Also add a concise PromQL telemetry feed snippet to `dashboard_guide.py` and document `platform_compose_dashboard` as the primary path for drafting multi-tile dashboards (keeping `platform_draft_dashboard` intact for arbitrary custom A2UI documents).

### D7 — Enterprise Governance & Security Invariants
| Control | How Enforced under `PRD-311` |
|---|---|
| Zero secrets in Postgres / LLM | `telemetry_query` and `telemetry_list_metrics` reuse `datasources.resolve_target()` (`cluster_proxy` ESO token, `aws_secrets_manager` / `azure_key_vault` JIT); zero credential bytes ever enter tool responses or logs |
| Tenant namespace isolation (D-147 / D-185) | Every PromQL/LogQL query runs through `label_enforcer.py` (Core AST) AND `automatos-telemetry-proxy` (Enterprise Go AST); cross-namespace attempts fail closed (`400`) |
| Least-privilege per-agent access | Specialist agents (`Jef`) get zero telemetry tools unless explicitly granted in `agent.configuration.telemetry_datasources`; enforced at both tool-offer (`@offers_telemetry_tools`) and execution time (including dashboard feeds) |
| DPO zero-raw-values lock | Per-datasource `allow_agent_read=False` blocks `telemetry_query` fail-closed (`403`) while keeping dashboards, D7 tiles, and alerts operational |
| Prompt-injection resistance | `telemetry_query` caps rows/series/chars and marks external metric labels & log lines as untrusted telemetry data |
| Enterprise write governance | `NO_KEY`, `require_step_up` on datasource/credential writes, and `page_changes_need_approval` on shared dashboards remain untouched |

### D8 — Local-First Verification Before Any AWS Spend
Every wave is verified locally against the Docker Compose stack (`automatos_backend`, `automatos_frontend`, `local_prometheus:9090`, `local_prom_proxy`) via automated unit/integration tests AND a live local browser E2E walkthrough before tagging a release or re-provisioning AWS.

---

## 6. Stacked PR Wave Plan **[I]**

| Wave | Scope | Key Files | Verification Gate |
|---|---|---|---|
| **Wave 1** | Discovery hygiene + envelope normalization + multi-series chat tiles | `handlers_tools_llms.py`, `actions_tools_llms.py`, `auto.py`, `workspace_apps.py`, `schema_reads.py`, `one_tile.py`, `one_tile_telemetry.py`, `dashboard_tile.py`, tests | `pytest` (unit + `test_prd300_*` + `test_prd308_*` + `test_prd309_*` + new `test_prd311_w1_*`), adversarial review → `APPROVE FOR MERGE`, CI green |
| **Wave 2** | `allow_agent_read` column/API/UI + per-agent `telemetry_datasources` grants & `/agents/<id>/tools` UI | Alembic migration, `models/dashboards.py`, `api/dashboard_datasources.py`, `services/dashboards/telemetry/agent_datasources.py`, `api/agents.py`, `services/dashboards/feeds/allowed.py`, `frontend/.../tools-tab.tsx`, `agent-telemetry-datasources-section.tsx`, `telemetry-datasource-form.tsx`, tests | `pytest` + `vitest` + adversarial review → `APPROVE FOR MERGE`, CI green |
| **Wave 3** | Native read-only conversational telemetry tools (`@offers_telemetry_tools`: `telemetry_list_metrics` & `telemetry_query`) | `modules/tools/telemetry/{__init__,offer,actions,handlers}.py`, `modules/tools/tool_router.py`, `modules/tools/execution/unified_executor.py`, tests | `pytest` (least-privilege, `allow_agent_read=False` fail-closed, D-147 escape refusal, byte/row bounds, untrusted-data framing), adversarial review → `APPROVE FOR MERGE`, CI green |
| **Wave 4** | Server-side multi-tile dashboard composer (`platform_compose_dashboard`) + `dashboard_guide.py` update + CLI `--agent-read` flag + local browser E2E | `services/dashboards/compose_dashboard.py`, `modules/tools/discovery/{actions_dashboards,handlers_dashboards,dashboard_guide,dashboard_standing}.py`, `clients/automatos-cli/.../datasources.py`, tests | `pytest` + `vitest` + live local browser E2E against `local_prometheus` (Auto Q&A, Auto multi-series inline chat chart, Auto multi-tile `/dashboards/new`, `Jef` assigned vs unassigned agent), adversarial review → `APPROVE FOR MERGE`, CI green |

---

## 7. Acceptance Criteria
1. Asking Auto in `/chat` *"what datasources do you have?"* returns connected workspace Telemetry Datasources (with zero credentials/URLs) and zero bogus `PROMETHEUS needs connecting` prompts on Enterprise.
2. Asking Auto in `/chat` *"what's the status of my targets / pods in `local-demo`?"* calls `telemetry_list_metrics` / `telemetry_query` and answers accurately with live Prometheus values.
3. Asking Auto in `/chat` *"show me a live line chart of `prometheus_http_requests_total`"* renders an inline multi-series A2UI chart (up to 5 series, clean legend labels, **"Add to dashboard"** button) with zero `SENT_WRONG` or `MORE_THAN_ONE_SERIES` failures.
4. Describing a multi-tile Prometheus dashboard (Stat + Line Chart + Table + thresholds + alert rule) on `/dashboards/new` succeeds on the first turn via `platform_compose_dashboard` and renders live metrics.
5. On `/agents/<id>/tools`, an admin can tick/untick workspace Telemetry Datasources for specialist agent `Jef`. `Jef` can query and graph only granted datasources; an unassigned specialist agent receives zero telemetry tools and is refused fail-closed if prompted with a datasource UUID.
6. Setting `allow_agent_read=False` on a datasource causes `telemetry_query` to fail closed (`403`) while dashboards, D7 tiles, and threshold alerts keep working normally.
