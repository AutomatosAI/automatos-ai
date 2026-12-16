# PRD-311: Native Telemetry Tools, Per-Agent Datasource Assignment & Conversational Observability

**Status:** Draft for Review (Rev 2 — Pass 1 adversarial review findings addressed), 16 Dec 2026 (Dave).
**Owner:** Dave · **Reviewer:** Gerard
**Grounded on:** `automatos-ai` `main @ 56ecdab4e` (`v0.19.0` + `#1976` + `#1980` connected apps' fields for dashboard makers), read on 16 Dec 2026, plus live AWS EKS verification (`dave-review-dev`, `eu-north-1`) and local Prometheus spike (`local_prometheus:9090`). Numbered `PRD-311` (next free number after `PRD-310`).
**Labels:** **[T]** verified in `automatos-ai` code at `56ecdab4e` or live AWS/local testing; **[I]** intended, to be built under this PRD.
**Relates to:** `PRD-275` (Partner Packs `@offers_partner_tools`), `PRD-286` (Tools & Integrations `/tools`), `PRD-289` (Room Action Classes), `PRD-295` (MCP-Out `@offers_mcp_tools` & S0.3 `untrusted_output.py`), `PRD-297` (Per-Agent Workspace Modules `agent_modules.py`), `PRD-299` (Server Keys & MCP), `PRD-300` (Dashboards You Describe, `one_tile.py`, `platform_show_dashboard_tile`), `PRD-303` (End-Users in Rooms), `PRD-308` (Live Telemetry Dashboards & Threshold Alerts), `PRD-309` (Unified Credential Sources & 1-Click Cluster Prometheus), and companion Enterprise specs `ENT-020` / `ENT-021`.
**Type:** Product Architecture & Conversational UX PRD — making workspace Telemetry Datasources (Prometheus / AMP, Loki) work as **first-class native Automatos tools** alongside Composio apps: assignable per agent with least-privilege scoping, queryable in natural conversation with Auto and specialist agents, and seamlessly graphable inline in `/chat` and `/dashboards/new` with zero JSON hand-authoring, while preserving every Enterprise RBAC, room-isolation, D7/DPO, and zero-secret boundary.

---

## 1. Problem Statement & Live AWS Findings **[T]**

`PRD-308` and `PRD-309` (plus Enterprise `ENT-020` / `ENT-021` PRs `#182`–`#186`) proved live AWS EKS telemetry end-to-end: 1-click `Cluster Prometheus` (`cluster_proxy` via ESO-mounted token), AWS Secrets Manager JIT external vault references (`EKS Pod Identity` → `STS VPCE` `AssumeRole + ExternalId + TagSession` → `SM VPCE`), and live Amazon Managed Prometheus dashboards rendering real pod restarts (`payments-worker: 31 CRITICAL`, `checkout-api: 0`) **[T]**.

However, live operator testing in the browser on `https://automatos.ddefstudios.com` exposed **five end-to-end UX and architectural gaps** that stop Telemetry Datasources from working like their Composio counterparts:

1. **Auto has no read-only tool to answer conversational cluster/metrics questions.**
   - `platform_query_prometheus` (`orchestrator/modules/tools/discovery/handlers_monitoring.py:18-24, 235-245`) is a legacy Railway internal-network tool gated on `super_admin_only=True` and `config.PROMETHEUS_CONFIGURED` (`PROMETHEUS_URL` env var) **[T]**. On Enterprise EKS, it is never offered to Auto.
   - `platform_try_dashboard_feed` and `platform_show_dashboard_tile` intentionally return schema outlines only (zero raw figures, D7), so Auto cannot answer *"which pods are restarting in `war-room-demo`?"* even after `Cluster Prometheus` is connected and passing `Test Connection` (`8 metrics, 15 labels, 219ms`) **[T]**.
2. **Auto's discovery tools are blind to Telemetry Datasources — and misled by stale Composio entries.**
   - `platform_list_datasources` (`handlers_tools_llms.py:87-103`) lists only RAG `Document`s and NL2SQL `DatabaseKnowledgeSource`s; `platform_list_tools` (`handlers_tools_llms.py:14-77`) lists only `ActionRegistry` + `ComposioAppCache` **[T]**. Neither reads `telemetry_datasources`.
   - `AutoBrain._PLATFORM_KEYWORDS` (`consumers/chatbot/auto.py:276-297, 377-382`) routes `"prometheus"` to the unavailable legacy `platform_query_prometheus` and has zero keywords for `platform_list_dashboard_sources` **[T]**.
   - `workspace_apps.needs_connecting()` (`core/composio/workspace_apps.py:106-120, 150-173`) surfaces stale `AgentAppAssignment(app_name='PROMETHEUS', app_type='EXTERNAL')` rows even when Composio is disabled on Enterprise (`not editions.current().calls_composio`), tricking Auto into calling `platform_connect_app("PROMETHEUS")` and getting refused **[T]**.
3. **Telemetry Datasources cannot be assigned to specialist agents (`/agents/<id>/tools`).**
   - `frontend/components/agents/page/tabs/tools-tab.tsx:20-51` renders only `AgentToolsPicker` (Composio apps via `/api/tools/connected`) and `AgentModulesSection` (`agent.configuration.modules` via `/api/modules`) **[T]**.
   - Creating an SRE agent (e.g., `Jef — "Can see the cluster"`) gives the operator **no way** to grant `Jef` least-privilege read access to `Cluster Prometheus` while keeping unrelated agents isolated **[T]**.
4. **Inline chat telemetry graphs (`platform_show_dashboard_tile`) fail on envelope wrapping and multi-series queries.**
   - Because `platform_try_dashboard_feed` and `platform_show_dashboard_tile` are not `promoted=True`, models frequently pass `source`/`shape` at top level instead of wrapped inside `feed: {...}`. `UnifiedToolExecutor` (`unified_executor.py:1043-1060`) rejects this before the handler runs (`SENT_WRONG`: *"it was sent in the wrong form, so nothing ran"*) **[T]**.
   - `dashboard_tile.py:119-138` refuses any telemetry `series` query returning `> 1` series (`MORE_THAN_ONE_SERIES`, pinned by `test_prd300_tile_tool.py:372-379`) **[T]**. Real Kubernetes/Prometheus queries (`kube_pod_container_status_restarts_total`, `prometheus_http_requests_total`) routinely return 2–20 series (verified against `local_prometheus:9090`: 20 series with 104-char labels exceeding `LABEL_MAX=60`) **[T]**.
5. **Multi-tile telemetry dashboard drafting on `/dashboards/new` fails A2UI 1.0 hand-authoring.**
   - Unlike `one_tile.py` (which synthesizes guaranteed-valid A2UI 1.0 server-side from flat inputs), `platform_draft_dashboard` forces the model to hand-write a multi-KB A2UI 1.0 `createSurface` envelope from scratch, while `WORKED_EXAMPLE` (`dashboard_guide.py:97-137`) has no telemetry datasource example **[T]**. On live Bedrock tests, Auto hit 6 consecutive A2UI schema rejections (`catalogId`, hyphenated IDs, nested `Stat` in `Section`, `/data/points` vs `/data/series/0/points`) and produced zero drafts — whereas posting the exact valid A2UI 1.0 document succeeded on the first attempt **[T]**.

---

## 2. What Exists Today **[T]**

| Seam | Existing Code (`main @ 56ecdab4e`) | Key Constraints to Respect |
|---|---|---|
| Telemetry Datasources & Hardened Execution | `orchestrator/services/dashboards/telemetry/{datasources,adapters,label_enforcer,http_client,cluster_proxy,shaped}.py` | Always load snapshot via `load_enabled_datasource_snapshot`, release DB transaction (`db.rollback()` / short-lived session as in `datasources.py:696`), then `materialize_target_async` before network I/O |
| Per-Agent Non-Composio Grants | `orchestrator/services/module_host/agent_modules.py:1-117`, `frontend/components/agents/page/tabs/tools/agent-modules-section.tsx`, `tools-tab.tsx:20-51` | Cross-workspace clone stripping lives at `api/marketplace_submitted_config.py:26`, `modules/tools/discovery/cascade_installer.py:151`, and agent clone paths; `editor` holds `agents:update` without `workspace:manage` (`modules/policy/roles.py:111-116`) |
| Runtime Non-Composio Tool Injection | `orchestrator/modules/tools/tool_router.py:975-990` (`@offers_partner_tools`, `@offers_mcp_tools`, `@_offers_built_in_module_tools`), `partner/runner.py:387, 409-417` | Must enforce surface/room/widget/server-key gates, `executor._widget_gate`, `executor._policy_gate_check` inside `scoped_action_definition`, and skip `capture_tool_outcome` memory persistence |
| Canonical Untrusted-Data Boundary | `orchestrator/modules/tools/untrusted_output.py:18, 47-93` | Set `EXTERNAL_SOURCE_KEY: f"telemetry:{engine}"` on query outputs so `ToolResultFormatter.format_for_llm` applies canonical backtick-escaping & spoof-proof `[BEGIN/END UNTRUSTED EXTERNAL DATA]` framing |
| Schema Normalization & Calling-Agent Plumbing | `orchestrator/modules/tools/execution/schema_reads.py:85-135`, `record_tool_agent.py:47-53`, `driver_aware_actions.py:22-28` | `platform_list_datasources` and `platform_show_dashboard_tile` are not yet in `record_tool_agent._tracks_calling_agent`; `platform_list_datasources` is not yet in `DRIVER_AWARE_ACTIONS` |
| Server-Side A2UI Synthesis & Guide Budget | `one_tile.py:1-391`, `one_tile_telemetry.py:1-73`, `dashboard_tile.py:103-149`, `dashboard_card.py:27, 93-106`, `dashboard_guide.py:18-19` | `SERIES_MAX = 5`, `LABEL_MAX = 60`, `CARD_MAX_BYTES = 16 KiB`; `dashboard_guide.feed_rules()` (`rules` part) is at **1,868 / 1,900 tokens** (enforced by `test_prd300_auto_reads_the_whole_guide.py:133-168`) — **add zero text to `feed_rules()`** |
| Global Action Parity & Room/Key Gates | `server_key_actions.py`, `server_key_route_actions.py`, `server_key_excluded.py`, `room_reads.py`, `question_turns.py`, `dashboard_standing.py`, `contracts/page-manifest.json` | Every new `platform_*` action must be registered across all 6 parity gates (`test_prd299_w1_action_list.py`, `test_prd289_w1_room_action_classes.py`, `test_prd300_w2_menu.py`); `platform_list_datasources` is in `ALLOWED_IN_A_ROOM` & `READ_IN_A_LATER_RUN` (`room_reads.py:106, 320`) |

---

## 3. Goals & Non-Goals

### Goals
1. **First-Class Per-Agent Telemetry Assignment (`/agents/<id>/tools`):** Grant or revoke specific workspace Telemetry Datasources per agent with strict least-privilege scoping across both conversational tools and dashboard/tile tools (`PRD-297` pattern) **[I]**.
2. **Conversational Observability with Auto & Specialist Agents:** Ask Auto (or an authorized specialist agent like `Jef`) *"what's happening with my pods in `war-room-demo`?"* or *"show me a graph of pod restarts over the last hour"* and get real answers and live interactive graphs right in `/chat`, with zero manual JSON or CLI gymnastics **[I]**.
3. **"Graphs & Dashboards for Free" via Server-Side A2UI Composition:** Upgrade inline chat tiles (`platform_show_dashboard_tile`) to support multi-series Prometheus charts (up to `SERIES_MAX=5`, re-checking `card_part` 16 KiB and preserving D7 privacy) and add a deterministic server-side multi-tile dashboard composer (`platform_compose_dashboard`) so Auto builds live multi-tile dashboards on the first try **[I]**.
4. **Strict Enterprise Security, Room Isolation & DPO Compliance by Construction:** Fail-closed room/end-user/widget/server-key isolation, explicit human workspace RBAC, zero-secret vault/ESO resolution, fail-closed AST namespace isolation (D-147/D-185), canonical `untrusted_output.py` prompt-injection framing, zero raw telemetry persisted to agent memory, and an explicit per-datasource `allow_agent_read` DPO switch **[I]**.

### Non-Goals
- Replacing Composio apps, Partner Packs, MCP-Out connectors, or the `automatos.war-room` K8s cluster-reader module.
- Allowing write/mutating Prometheus/Loki operations (all telemetry tools remain strictly read-only `GET`).
- Allowing external room end-users (`PRD-303`), public chat widgets, workspace `viewer`s, or `discovery:read` server keys to query or enumerate internal Telemetry Datasources.
- Weakening Enterprise two-person dashboard approval (`page_changes_need_approval`), `require_step_up`, `NO_KEY`, or `automatos-telemetry-proxy` D-147/D-185 isolation.
- Modifying cloud infrastructure in `automatos-enterprise` (all AWS/Azure infra from `ENT-020`/`ENT-021` `#182`–`#186` is complete and unchanged).

---

## 4. User Stories

- **US-1 (Least-Privilege Agent Assignment):** As a workspace manager (`workspace:manage`) configuring specialist agent `Jef` on `/agents/<id>/tools`, I see a **Telemetry Datasources** section listing enabled workspace Prometheus/Loki datasources. When I tick `Cluster Prometheus` for `Jef`, `Jef` receives read-only telemetry tools scoped exclusively to `Cluster Prometheus` (and can draft/query dashboards only from it). Any agent without `Cluster Prometheus` ticked receives zero telemetry tools and is refused fail-closed across both chat and dashboard tools even if prompted with the datasource UUID **[I]**.
- **US-2 (Auto Discovery & Clean Tooling):** As a workspace manager who connected `Cluster Prometheus` on `/tools`, when I ask Auto in a personal `/chat` *"what datasources or monitoring tools do you have?"*, Auto immediately lists `Cluster Prometheus` (redacted metadata only — zero credentials/URLs) and never tells me to connect an unavailable Composio `PROMETHEUS` app **[I]**.
- **US-3 (Conversational Q&A on Live Cluster Metrics & Logs):** As an authorized workspace operator (`owner` / `admin` / `editor`) on a personal `/chat` with Auto or an authorized specialist agent `Jef`, when `allow_agent_read=true` on the datasource, I can ask *"which pods are restarting in `war-room-demo`?"* — the agent discovers available metrics (`telemetry_list_metrics`), runs a tenant-scoped read-only query (`telemetry_query`), and answers accurately with untrusted-data framing **[I]**.
- **US-4 (Multi-Series Live Graphs Inline in Chat):** As a workspace manager in `/chat`, when I ask Auto *"graph `kube_pod_container_status_restarts_total` over the last hour"*, `platform_show_dashboard_tile` renders a live multi-series line chart inline (up to `SERIES_MAX=5` series, re-validated against the 16 KiB `card_part` cap) with the **"Add to dashboard"** button — with zero `SENT_WRONG` envelope refusals or `MORE_THAN_ONE_SERIES` rejections **[I]**.
- **US-5 (First-Try Multi-Tile Live Dashboards on `/dashboards/new`):** As a workspace manager describing a dashboard on `/dashboards/new`, Auto calls `platform_compose_dashboard` with flat tile definitions and the server synthesizes a 100%-valid A2UI 1.0 draft on the first turn **[I]**.
- **US-6 (DPO Raw-Value Lock for Regulated Workspaces):** As an Enterprise DPO, pre-existing datasources and newly created Enterprise datasources start with `allow_agent_read=false` (fail-closed D7 zero-raw-values-to-LLM posture) while single-operator/local installs default to `allow_agent_read=true`; managers can toggle `allow_agent_read` per datasource on `/tools` or via CLI (`--agent-read` / `--no-agent-read`) **[I]**. When `allow_agent_read=false`, dashboards, D7 tiles (using neutral series labels so zero raw telemetry labels persist in Postgres/LLM reads), and threshold alerts work normally while `telemetry_query` fails closed (`403`) **[I]**.

---

## 5. Architecture & Key Design Decisions (D1–D8)

### D1 — Per-Agent Telemetry Datasource Assignment & `allow_agent_read` Model
1. **Per-Datasource `allow_agent_read` Column (`orchestrator/core/models/dashboards.py`):**
   - Additive Alembic migration adds `allow_agent_read = Column(Boolean, nullable=False, server_default="false", default=False)` so **pre-existing Enterprise rows remain strictly D7 zero-raw-values fail-closed** on upgrade.
   - At creation time (`POST /api/dashboards/datasources`), when the caller omits `allow_agent_read`:
     - Single-operator / local installs (`not editions.current().multi_person`): default **`True`** (effortless conversational UX out-of-the-box).
     - Multi-person / Enterprise / SaaS installs (`editions.current().multi_person`): default **`False`** (DPO fail-closed by default), with an explicit 1-click toggle right on the `/tools` datasource form/card (including the 1-click `Cluster Prometheus` card/row) and `--agent-read` / `--no-agent-read` CLI flags (`POST`/`PATCH` stay protected by `NO_KEY`, `workspace:manage`, and `require_step_up`).
2. **Per-Agent Grants (`orchestrator/services/dashboards/telemetry/agent_datasources.py` — mirroring `agent_modules.py`):**
   - `CONFIG_KEY = "telemetry_datasources"` in `agent.configuration` (deduplicated list of canonical UUID strings; max `AGENT_MAX_TELEMETRY_DATASOURCES = 10`).
   - `without_workspace_telemetry_datasources(configuration)` invoked alongside `without_workspace_modules` at all cross-workspace clone/export sites (`api/marketplace_submitted_config.py:26`, `modules/tools/discovery/cascade_installer.py:151`, and agent clone routes in `api/agents.py`).
   - `telemetry_datasource_list_errors(configuration, previous=...)` and `workspace_telemetry_datasource_errors(db, workspace_id, configuration, previous=...)`: validate shape/UUIDs/cap and require every **newly added** UUID to be an enabled `TelemetryDatasource` in `workspace_id`. Deleting or disabling a datasource later leaves stale UUIDs that fail closed at offer/execution time and never trap unrelated edits or prevent removal.
   - **Privilege Escalation Guard (`api/agents.py`):** Because `editor` holds `agents:update` without `workspace:manage` (`modules/policy/roles.py:111-116`), adding **new** entries to `configuration.telemetry_datasources` requires **`workspace:manage`** (owner/admin). Preserving existing entries or removing them stays allowed under `agents:update`.
   - `agent_can_use_telemetry_datasource(db, agent, datasource_id) -> bool`:
     - `False` if `agent is None` or `datasource_id` is invalid.
     - `True` if `is_workspace_auto(agent)` (Auto sees all enabled workspace datasources, matching `agent_modules.py:102`).
     - Otherwise `True` **iff** `str(datasource_id)` is listed in `telemetry_datasources_named(agent.configuration)`.
3. **Unified Per-Agent Enforcement Across Dashboard & Tile Tools (Chat AND Unattended):**
   - Add `platform_show_dashboard_tile` to `record_tool_agent._tracks_calling_agent` (alongside existing `MAKER_ACTIONS`).
   - Plumb the server-verified calling agent (`_agent_id` stripped-then-injected by `record_tool_agent`, plus `MakerCaller(kind="agent")` on unattended runs) into `list_sources` (overview + `datasource=<id>` metadata probe), `admit_trial`, `check_draft`, `checked_version`, `built_tile`, and `compose_dashboard` so an unassigned specialist agent (`Jef` without `Cluster Prometheus` granted) is refused fail-closed in **both** interactive `/chat` turns and unattended runs.
4. **Frontend UI (`frontend/components/agents/page/tabs/tools-tab.tsx`):**
   - Add sibling `AgentTelemetryDatasourcesSection` card below `AgentModulesSection` reading `GET /api/dashboards/datasources`, displaying engine/namespace/`allow_agent_read` badges, allowing managers to toggle datasources for specialist agents (read-only for non-managers/viewers, Auto explanation note on Auto's Tools tab).

### D2 — Unified Discovery & `needs_connecting` Hygiene
1. **`platform_list_datasources` (`handlers_tools_llms.py`, `actions_tools_llms.py`, `record_tool_agent.py`, `driver_aware_actions.py`):**
   - Add `platform_list_datasources` to `DRIVER_AWARE_ACTIONS` and `record_tool_agent._tracks_calling_agent` so it always knows the server-verified driving user and calling agent.
   - Support `type` values `"all" | "documents" | "databases" | "telemetry"` (default `"all"`).
   - Return `telemetry_datasources` (redacted summaries: `id`, `name`, `engine`, `tenant_label`, `tenant_values`, `is_enabled`, `allow_agent_read` — zero credentials/URLs) **only when ALL of the following hold**:
     - `config.DASHBOARD_TELEMETRY_ENABLED` is `True`,
     - NOT `in_a_room_turn()`, NOT `widget_turn()`, NOT `asked_by_an_end_user()`, NOT `nobodys_authority()` (closing `room_reads.py:106, 320` end-user leakage!),
     - On a server-key turn: ONLY if `key_reads("dashboards:read")` is held (never `discovery:read` — preserving `test_prd299_w3_key_reads_workspace.py:172-179`), AND `tenant_values` are omitted on key turns,
     - On a human turn: caller has at least workspace `editor`/`admin`/`owner` role (never `viewer` or `None`),
     - Filtered to datasources authorized for the calling agent (`agent_can_use_telemetry_datasource`).
2. **Stale `needs_connecting` Hygiene (`core/composio/workspace_apps.py`):**
   - When `not editions.current().calls_composio`, `needs_connecting()` returns `[]` (Composio apps cannot be connected on installs where Composio is disabled).
   - When Composio is enabled, if `app_name in ("PROMETHEUS", "LOKI")` and the workspace already has an enabled native `TelemetryDatasource` for that engine, suppress that engine from `needs_connecting()`.
3. **`AutoBrain._PLATFORM_KEYWORDS` (`consumers/chatbot/auto.py`):**
   - Only reference actions that actually exist in `ActionRegistry` (`platform_list_datasources`, `platform_list_dashboard_sources`, `platform_show_dashboard_tile`, and in Wave 4 `platform_compose_dashboard`); stop boosting unavailable legacy Railway `platform_query_prometheus` when `not prometheus_available()`. (Direct `@offers_telemetry_tools` schemas in Wave 3 are attached directly to the LLM's tool list and do not rely on `_PLATFORM_KEYWORDS`.)

### D3 — Envelope Normalization & Multi-Series Inline Chat Tiles
1. **`schema_reads.py` Envelope Normalization (`orchestrator/modules/tools/execution/schema_reads.py`):**
   - For `platform_try_dashboard_feed` and `platform_show_dashboard_tile`, if `"feed"` is omitted and top-level feed keys (`"source"`, `"shape"`, `"every"`, `"thresholds"`, `"alert"`) are supplied, lift them cleanly into `params["feed"]` while keeping tile params (`label`, `kind`, `target`, `currency`, `ring`, `described_as`) at top level.
   - If `"source"` is omitted and datasource-source keys (`"connection_id"`, `"engine"`, `"query"`) appear directly, normalize them into `feed["source"] = {"kind": "datasource", ...}`.
2. **Multi-Series Telemetry Charts (`one_tile.py`, `one_tile_telemetry.py`, `dashboard_tile.py`, `actions_dashboards.py`, `dashboard_guide_telemetry.py`):**
   - Replace the `count > 1` hard refusal (`MORE_THAN_ONE_SERIES`; update `test_prd300_tile_tool.py:372-379` accordingly) for `KIND_DATASOURCE` + `SERIES` shape.
   - After `try_feed()` returns `series_list = trial["data"]["series"]`:
     - Plot `min(len(series_list), SERIES_MAX)` (`SERIES_MAX = 5`) series slots pointing to `/feeds/<key>/data/series/0/points` … `series/<n-1>/points`.
     - **D7 Label Privacy Guard:**
       - When `datasource.allow_agent_read` is `True` AND this is a human turn (`maker_of(caller) is None`): derive clean, deduplicated legend labels truncated to `<= LABEL_MAX` (60 chars) from `series_list[i]["label"]` (fallback `Series 1`, `Series 2`, …).
       - When `datasource.allow_agent_read` is `False` OR `maker_of(caller) is not None`: **always emit neutral labels (`Series 1`, `Series 2`, …)** so zero raw Prometheus/Loki label values are ever persisted into `dashboard_card@1` or saved `PageDocument`s readable back via `platform_read_dashboard`.
     - **Mandatory Re-Validation:** After rebuilding `Chart.series[]`, **re-run BOTH `check_draft()` AND `_fitting_card()` (`card_part`, 16 KiB `CARD_MAX_BYTES`)** so oversized cards fail cleanly instead of being silently dropped by `turn_parts.py`.
     - If `len(series_list) > SERIES_MAX`, append `"Showing first 5 of N series."` to `message`.
     - Update `actions_dashboards.py:260-261` and `dashboard_guide_telemetry.py:39-41` (`charts` part — NOT `feed_rules()`!) to describe multi-series support up to `SERIES_MAX`.

### D4 — Native Read-Only Conversational Telemetry Tools (`@offers_telemetry_tools` & `@runs_telemetry_tools`)
Create `orchestrator/modules/tools/telemetry/` (`offer.py`, `actions.py`, `handlers.py`, `runner.py`) stacked on `tool_router._get_tools_for_agent_core` and `UnifiedToolExecutor.execute_tool` (mirroring `@offers_partner_tools` / `partner/runner.py:387, 409-417`):
1. **Strict Surface, Caller & Policy Gates (enforced at BOTH offer-time AND execution-time):**
   - Refuse fail-closed when:
     - `not config.DASHBOARD_TELEMETRY_ENABLED`,
     - `widget_turn()`, `server_key_turn()`, `in_a_room_turn()`, `asked_by_an_end_user()`, or `lean_turn()`,
     - On interactive turns: `nobodys_authority()` or driving human's workspace role is NOT in `("owner", "admin", "editor")` (blocks `viewer` and unattributed `None` callers; allows `owner`/`admin`/`editor` so SREs/developers in US-3 can investigate live metrics while viewers remain locked out),
     - On unattended specialist agent runs (schedules/missions/tickets via `dashboard_standing.unattended_run`): allowed **only** when the agent explicitly has the datasource granted in `agent.configuration["telemetry_datasources"]` AND `allow_agent_read=True`!
   - Run `executor._widget_gate(...)` and `executor._policy_gate_check(...)` inside `scoped_action_definition(...)` (mirroring `partner/runner.py:409-417`).
   - Offer tools ONLY when `authorized_datasources_for_agent(db, workspace_id, agent)` is non-empty (F078: zero dead tools / zero prompt bloat).
2. **Two Direct-Schema Read-Only Tools:**
   - **`telemetry_list_metrics(connection_id?, search?)`**:
     - Metadata-only (`describe_datasource_metadata_async`, zero values); allowed regardless of `allow_agent_read` for authorized datasources.
     - If `connection_id` is omitted and the agent has exactly 1 authorized datasource, defaults to it; otherwise returns the list of authorized `(id, name, engine, allow_agent_read)` summaries.
     - Filters by case-insensitive `search` substring; caps to 50 metrics and 30 label keys.
   - **`telemetry_query(connection_id?, query, shape="table", range_seconds=900, step_seconds=60, limit=25)`**:
     - Enforces `datasource.allow_agent_read is True` (fails closed `403` with clear guidance to enable `allow_agent_read` or use `platform_show_dashboard_tile` for D7 figure-hidden visualization).
     - Follows the exact non-blocking DB pattern: `load_enabled_datasource_snapshot` → release DB transaction (`db.rollback()`) → `materialize_target_async` → `adapters.query_datasource_async` (reusing AST tenant-label injection, ESO `cluster_proxy` / AWS SM / Azure KV JIT resolution, SSRF-pinned `http_client.py`).
     - Hard bounds: `shape in ("value", "table", "series")`, `max_rows = 25`, `max_series = 5`, `max_points_per_series = 30` (evenly downsampled), `max_output_chars = 8000` (`truncated: true` flag when clipped).
     - **Canonical Prompt-Injection Fence:** Attaches `EXTERNAL_SOURCE_KEY: f"telemetry:{engine}"` (`modules/tools/untrusted_output.py:18, 47-93`) so `ToolResultFormatter.format_for_llm` applies spoof-proof `[BEGIN/END UNTRUSTED EXTERNAL DATA]` framing.
     - **Zero Memory Leakage:** Marks result so `capture_tool_outcome` (`unified_executor.py:1258`) does NOT persist raw telemetry rows/logs into durable agent memory.
     - Structured audit log (`workspace_id`, `agent_id`, `actor_hash`, `connection_id`, `engine`, `shape`, `ok`, `took_ms` — zero credentials/secrets).

### D5 — Deterministic Server-Side Multi-Tile Dashboard Composer (`platform_compose_dashboard`)
Create `orchestrator/services/dashboards/compose_dashboard.py` generalizing `one_tile.py`, exposed as `platform_compose_dashboard`:
- **Parameters:** `title: str`, `tiles: list[{label, feed, kind?, width?, section?, target?, currency?, ring?}]` (`1 <= len(tiles) <= FEEDS_MAX`), `described_as?: str`, `dashboard_id?: str`.
- **Deterministic Server Synthesis:**
  - Collision-free underscore-only component IDs and feed keys (`^[a-z][a-z0-9_]{0,31}$`).
  - Valid `A2UI_VERSION`, `CATALOG_ID`, width layout (`quarter` / `third` / `half` / `two-thirds` / `full`), flat top-level `Section` containers when `section` is specified (never nested `Section`), `TABLE_LIMIT_MAX` clamping, and preserved `thresholds` + `alert` rules on datasource feeds.
  - Multi-series `Chart.series[]` auto-wired up to `SERIES_MAX = 5` from trial runs, respecting the exact same D7 neutral-label guard (`Series 1`..`Series N` whenever `allow_agent_read=False` or `maker_of(caller) is not None`).
  - Validates via `draft_dashboard()` (`checked_page(kind=DASHBOARD)` + `checked_feeds()` + per-agent datasource checks) and returns the standard `frontend_data.dashboard_draft` contract for `/dashboards/new` (or figureless check-only output via `makers_tools.by_a_maker(params)` for server keys / unattended makers).
- **Mandatory 6-Gate Parity Registration:**
  1. `core/security/server_key_route_actions.py` / `server_key_actions.py` (`dashboards:write` scope, `test_prd299_w1_action_list.py` green).
  2. `modules/tools/discovery/room_reads.py` (`KEPT_FOR_LATER_RUNS`, matching `platform_draft_dashboard`, `test_prd289_w1_room_action_classes.py` green).
  3. `modules/tools/discovery/driver_aware_actions.py` (in `DRIVER_AWARE_ACTIONS`).
  4. `modules/tools/discovery/question_turns.py` (in `REFUSED_ON_A_QUESTION`).
  5. `modules/tools/discovery/dashboard_standing.py` (in `MAKER_ACTIONS` + `record_tool_agent`).
  6. `contracts/page-manifest.json` (`dashboards` page actions + `test_prd300_w2_menu.py` & `scripts/check_hierarchy_gate.py` updated).
- **Guide Token Budget Compliance (`<= 1,900` tokens/part):**
  - **Do NOT add text to `dashboard_guide.feed_rules()`** (`1,868 / 1,900` ceiling pinned by `test_prd300_auto_reads_the_whole_guide.py:133-168`).
  - Document `platform_compose_dashboard` in `actions_dashboards.py` tool description and `dashboard_guide_parts.py` (`GUIDE_INDEX`, verified `<= PAGE_TOKENS`).

### D6 — Local-First Verification Before Any AWS Spend
Every wave is verified locally against the Docker Compose stack (`automatos_backend`, `automatos_frontend`, `local_prometheus:9090`, `local_prom_proxy`) via `pytest`, `vitest`, and a live local browser E2E walkthrough before tagging a release or re-provisioning AWS.

---

## 6. Stacked PR Wave Plan (Zero Forward Dependencies) **[I]**

| Wave | Scope | Key Files | Verification Gate |
|---|---|---|---|
| **Wave 1** | `allow_agent_read` migration + API/UI + per-agent `telemetry_datasources` grants + `/agents/<id>/tools` UI + per-agent dashboard/source scoping + clone stripping | Alembic migration, `models/dashboards.py`, `api/dashboard_datasources.py`, `services/dashboards/telemetry/agent_datasources.py`, `api/agents.py`, `api/marketplace_submitted_config.py`, `cascade_installer.py`, `record_tool_agent.py`, `services/dashboards/feeds/{allowed,sources}.py`, `services/dashboards/{checks,trial,draft}.py`, `frontend/.../{tools-tab,agent-telemetry-datasources-section,telemetry-datasource-form,telemetry-datasource-cards}.tsx` | `pytest` (`test_prd300_*`, `test_prd308_*`, `test_prd309_*`, new `test_prd311_w1_*`) + `vitest` + adversarial review → `APPROVE FOR MERGE`, CI green |
| **Wave 2** | Discovery hygiene (`platform_list_datasources` with room/widget/key/RBAC/agent guards + `needs_connecting` hygiene + `_PLATFORM_KEYWORDS`) + `schema_reads.py` envelope normalization + multi-series inline chat tiles (with `card_part` 16 KiB re-check & D7 neutral-label guard) | `handlers_tools_llms.py`, `actions_tools_llms.py`, `driver_aware_actions.py`, `record_tool_agent.py`, `core/composio/workspace_apps.py`, `consumers/chatbot/auto.py`, `modules/tools/execution/schema_reads.py`, `services/dashboards/{one_tile,one_tile_telemetry}.py`, `modules/tools/discovery/{dashboard_tile,actions_dashboards,dashboard_guide_telemetry}.py` | `pytest` (`test_prd299_w3_*`, `test_prd300_tile_tool.py`, `test_prd300_auto_reads_the_whole_guide.py`, new `test_prd311_w2_*`) + adversarial review → `APPROVE FOR MERGE`, CI green |
| **Wave 3** | Native read-only conversational telemetry tools (`@offers_telemetry_tools` + `@runs_telemetry_tools`: `telemetry_list_metrics` & `telemetry_query`) with full surface, RBAC, policy-plane, `untrusted_output.py` fence, no-memory-capture & audit guards | `modules/tools/telemetry/{__init__,offer,actions,handlers,runner}.py`, `modules/tools/tool_router.py`, `modules/tools/execution/unified_executor.py` | `pytest` (least-privilege, `allow_agent_read=False` fail-closed, room/end-user/widget/server-key/viewer refusal, D-147 escape refusal, `untrusted_output` framing, no memory capture, byte/row/series bounds) + adversarial review → `APPROVE FOR MERGE`, CI green |
| **Wave 4** | Deterministic multi-tile dashboard composer (`platform_compose_dashboard`) with all 6 global parity gates + token-budget-safe guide updates + CLI `--agent-read` flag + full local Docker/browser E2E | `services/dashboards/compose_dashboard.py`, `modules/tools/discovery/{actions_dashboards,handlers_dashboards,dashboard_guide_parts,dashboard_standing,driver_aware_actions,question_turns,room_reads}.py`, `core/security/server_key_route_actions.py`, `contracts/page-manifest.json`, `clients/automatos-cli/.../datasources.py` | `pytest` (all parity tests + `test_prd300_auto_reads_the_whole_guide.py` + `test_prd311_w4_*`) + `vitest` + live local browser E2E against `local_prometheus` (Auto Q&A, Auto multi-series chat chart, Auto `/dashboards/new`, `Jef` granted vs unassigned refused, `allow_agent_read=False` refused) + adversarial review → `APPROVE FOR MERGE`, CI green |

---

## 7. Acceptance Criteria
1. Asking Auto in personal `/chat` *"what datasources do you have?"* returns authorized workspace Telemetry Datasources (zero credentials/URLs) and zero bogus `PROMETHEUS needs connecting` nudges on Enterprise; room end-users, widgets, viewers, and `discovery:read` server keys receive zero `telemetry_datasources` leakage.
2. When `allow_agent_read=true`, asking Auto (or `Jef` with the datasource granted) in personal `/chat` *"which pods/targets are up or restarting?"* calls `telemetry_list_metrics` / `telemetry_query` and answers accurately with live Prometheus values framed via `untrusted_output.py` (never persisted into agent memory).
3. Asking Auto in `/chat` *"show me a live line chart of `prometheus_http_requests_total`"* renders an inline multi-series A2UI chart (up to `SERIES_MAX=5` series, `<= 16 KiB` verified, **"Add to dashboard"** button) with zero `SENT_WRONG` or `MORE_THAN_ONE_SERIES` failures, and uses neutral series labels whenever `allow_agent_read=false`.
4. Describing a multi-tile Prometheus dashboard (Stat + Line Chart + Table + thresholds + alert rule) on `/dashboards/new` succeeds on the first turn via `platform_compose_dashboard` while every `dashboard_guide` part remains `<= 1,900` tokens.
5. On `/agents/<id>/tools`, a workspace manager (`workspace:manage`) can tick/untick workspace Telemetry Datasources for specialist agent `Jef` (editors without `workspace:manage` cannot escalate by adding datasources). `Jef` can query and graph only granted datasources across both chat and dashboard tools; an unassigned specialist agent receives zero telemetry tools and is refused fail-closed even if prompted with a datasource UUID.
6. Pre-existing and newly created Enterprise datasources default to `allow_agent_read=false`; toggling `allow_agent_read=false` causes `telemetry_query` to fail closed (`403`) while dashboards, D7 tiles, and threshold alerts keep working normally.
