# PRD-308: Live Telemetry Dashboards, Workspace-Scoped TSDB/Log Feeds, SSE Streaming & Threshold-Driven Agent Alerts

**Status:** Approved, 15 Dec 2026 (Dave). Decisions D1 to D12 (§9) signed off; implementation proceeding in Waves 1–4.
**Owner:** Dave · **Reviewer:** Gerard
**Grounded on:** `automatos-ai` `main @ 045714ec4`, read on 14 Dec 2026. Numbered `PRD-308` (next free number after `PRD-307`).
**Labels:** **[T]** verified in `automatos-ai` code at `045714ec4`; **[S]** verified empirically in local Docker spikes against live `prom/prometheus:v3.2.1`, `grafana/loki:3.3.2`, `pgvector/pgvector:pg16`, `a2ui-core`, and unmocked `@a2ui/react` (`spike/prd300-tsdb-log-datasource-feeds @ 892b202f2`, `spike/prd300-a2ui-sse-live-stream @ d3814e688`, `spike/prd300-feed-thresholds-alert-loop @ 76907cd05`); **[I]** intended, to be built under this PRD; **[?]** open for owner decision.
**Relates to:** `PRD-73` / `PRD-74` (Alert Ingest & Observability Stack), `PRD-180` (Observability SLOs), `PRD-240` / `PRD-282` (Outbound Pinned HTTP & Private Allowlist), `PRD-299` (Automatos over MCP), `PRD-300` (Dashboards You Describe), `PRD-304` (Multi-Player Teams & RBAC), `PRD-305` (Personal `:lite` Profile), `PRD-306` (A2UI-in-Chat), `PRD-307` (FinOps Hard Budgets), `PRD-309` (Unified Credential Sources, `/tools` Datasources UX, Workspace Alerts UI & Human-Auth CLI — Wave 5 successor), and companion Enterprise specs `ENT-020` / `ENT-021` (`automatos-enterprise`).
**Type:** Core observability-to-action PRD extending `PRD-300` Dashboards. **Phase 1 (Waves 1–2)** ships workspace-scoped read-only TSDB/log `datasource` feeds (Prometheus PromQL & Loki LogQL first) and viewer-gated A2UI 1.0 SSE live streaming; **Phase 2 (Waves 3–4)** ships feed-level anti-flap threshold evaluation routed into workspace-scoped `infrastructure_alerts`, closed-loop investigation handoff with FinOps token-budget caps, and the tile-chrome "Investigate spike" action.

---

## 1. Introduction

`PRD-300` shipped declarative A2UI 1.0 Dashboards (`services/dashboards/`, `services/a2ui_pages/`, `@a2ui/react` `PageSurface`) with three feed source kinds (`automatos` named reads, `module` records, and `tool` Composio actions) and a strict privacy boundary (**D7**: Auto never sees raw feed values when composing a dashboard) **[T]**. Meanwhile, Automatos core already ships `infrastructure_alerts` / `POST /api/alerts/ingest` (`core/monitoring/automatos_alerts.py`), `GET /api/logs/query` (Loki proxy), and Prometheus `/metrics` **[T]**.

Today those two worlds are disconnected. Operations and engineering teams watch metrics and logs in Grafana or CloudWatch, get paged in Slack, and then switch into Automatos to re-explain the query, time window, and symptoms before an agent can start investigating. Closing that loop requires four focused extensions on `PRD-300` — **without** turning Automatos into a time-series or log storage engine (the customer's existing Prometheus, Loki, ClickHouse, TimescaleDB, CloudWatch, or Azure Log Analytics remains the system of record):

1. **No TSDB or log workspace feed source.** `services/dashboards/feeds/definition.py` accepts only `KINDS = ("automatos", "module", "tool")` **[T]**. There is no workspace-scoped `datasource` connection, no `"telemetry"` outbound egress purpose (`core/security/outbound_allow.py`), and no fail-closed PromQL/LogQL tenant-label enforcer.
2. **Slow SaaS-tuned polling only.** `config.DASHBOARD_FEEDS_TICK_SECONDS` defaults to `60s`, `config.DASHBOARD_FEED_MIN_SECONDS` defaults to `300s`, `EVERY_DEFAULT_SECONDS` is `3600s`, manual refresh (`POST /api/dashboards/{id}/refresh`) is capped at once per 60s (`REFRESH_EVERY_SECONDS = 60`), and Studio refreshes `/api/dashboards/{id}/data` on a timer **[T]**. Operational views need 10s–60s viewer-gated updates streamed via `fetch` + `ReadableStream` SSE `updateDataModel` frames with zero idle query burn when unviewed.
3. **No feed-level thresholds or workspace-scoped alert-to-agent loop.** `DashboardFeedValue` (`core/models/dashboards.py`) stores shaped data and refresh timestamps, with no threshold bands, no anti-flap `ok -> pending -> firing -> resolved` state machine, and no routing into `infrastructure_alerts` or Board Tasks / War Rooms **[T]**. Furthermore, `infrastructure_alerts` currently lacks a `workspace_id` column (`GET /api/alerts` is super-admin only, `handlers_monitoring.py:365-371` queries it unfiltered, `init_test_db.py` omits it) and deduplicates on `UNIQUE(fingerprint, starts_at)` **[T]**.
4. **No tile-to-investigation handoff.** Dashboards currently have no interactive investigation action on alerting tiles (`Button` is restricted to `MODULE_PAGE` in `services/a2ui_pages/by_kind.py:30, 67-72` and omitted from `frontend/lib/a2ui/dashboard-catalog.ts`) **[T]**.

---

## 2. What exists today

| Capability | Current state (`main @ 045714ec4`) | Where |
|---|---|---|
| Dashboard A2UI 1.0 catalogue & validator | 16 components (`Stat`, `Chart`, `Table`, `List`, `Progress`, `Section`, etc.); `Button` & `RECORD_COMPONENTS` are `MODULE_PAGE`-only; `MODULE_PAGE` forbids `FEEDS_EXTENSION` and `@path` bindings; `checked_page()` validates envelope, catalogue rules, tree, kind, and `a2ui-core` `MessageProcessor` | `orchestrator/services/a2ui_pages/catalogue.py`, `envelope.py`, `by_kind.py`, `document.py` **[T]** |
| Dashboard feeds & scheduler | `KINDS = ("automatos", "module", "tool")`; `DASHBOARD_FEEDS_TICK_SECONDS=60`, `DASHBOARD_FEED_MIN_SECONDS=300`, `EVERY_DEFAULT_SECONDS=3600`; `DashboardFeedsScheduler` (`concurrency=1`, `FEEDS_PER_TICK=20`) claims due rows in `dashboard_feed_values` | `orchestrator/services/dashboards/feeds/definition.py`, `orchestrator/services/dashboards/feed_scheduler.py`, `feed_claims.py`, `config.py:2638-2646`, `core/models/dashboards.py` **[T]** |
| Live read & `/data` delta refresh | `GET /api/dashboards/{id}` returns `createSurface` with `dataModel`; `GET /api/dashboards/{id}/data` returns one A2UI 1.0 `updateDataModel` message for `/feeds`; `@a2ui/react` `PageSurface` applies `data` updates in place | `orchestrator/api/dashboards.py`, `orchestrator/services/dashboards/live.py`, `frontend/components/dashboards/tiles/live-surface.tsx` **[T]** |
| Authenticated browser SSE pattern | `use-board-event-stream.ts` uses `fetch` + `ReadableStream` with `await apiClient.getAuthHeaders()` (`Authorization` + `X-Workspace-Id`) because native `EventSource` cannot send custom auth headers | `frontend/hooks/use-board-event-stream.ts:10-14, 72-84` **[T]** |
| D7 authoring privacy boundary | Auto never sees raw feed values — `GET /api/dashboards/sources`, `platform_list_dashboard_sources`, and `POST /api/dashboards/feeds/try` expose schema/outlines only | `orchestrator/services/dashboards/feeds/sources.py`, `orchestrator/services/dashboards/feed_run.py`, `orchestrator/services/dashboards/trial.py`, `orchestrator/modules/tools/discovery/handlers_dashboard_sources.py` **[T]** |
| AlertManager ingest & `infrastructure_alerts` | `POST /api/alerts/ingest` verifies `ALERT_INGEST_TOKEN` (returns 500 if unset) and upserts by `UNIQUE(fingerprint, starts_at)`; `GET /api/alerts` requires `require_super_admin`; `handlers_monitoring.py:365-371` queries unfiltered; table has no `workspace_id` column and is absent from `init_test_db.py` | `orchestrator/core/monitoring/automatos_alerts.py`, `orchestrator/modules/tools/discovery/handlers_monitoring.py`, `orchestrator/alembic/versions/prd73_infrastructure_alerts.py` **[T]** |
| Workspace RBAC permissions | Canonical role permissions in `ROLE_PERMISSIONS`: `workspace:manage`, `members:read`, `missions:create`, `rooms:create`, `agents:execute` (`tasks:write` is MCP server-key scope only) | `orchestrator/modules/policy/roles.py:128-162`, `orchestrator/api/board_tasks.py:285` **[T]** |
| Credential encryption & Step-Up | Install-wide Fernet/MultiFernet (`CREDENTIAL_ENCRYPTION_KEY` + `CREDENTIAL_ENCRYPTION_KEYS_PREVIOUS`); sensitive credential mutations require `require_step_up` | `orchestrator/core/credentials/encryption.py`, `orchestrator/api/api_keys.py:186` **[T]** |
| Outbound SSRF / private allowlist | `OUTBOUND_PURPOSES` (`partner`, `identity`, `model`, `callback`, `fetch`, `mcp`, `git_proxy`), `ALLOWABLE_PRIVATE_PURPOSES` (`partner`, `model`, `mcp`, `git_proxy`), HTTPS-only & loopback-blocked in `pinned_http.py` / `outbound_allow.py` | `orchestrator/core/security/outbound_allow.py:24-69`, `orchestrator/core/security/pinned_http.py:56-58` **[T]** |

---

## 3. Empirical Evidence from Local Spikes **[S]**

All three core risk assumptions were tested locally (`$0` cloud spend) against live `prom/prometheus:v3.2.1`, `grafana/loki:3.3.2`, `pgvector/pgvector:pg16`, `a2ui-core`, and unmocked `@a2ui/react` `PageSurface`:

| Spike Branch (SHA) | What Was Proven | Measured Evidence & Engineering Catches |
|---|---|---|
| `spike/prd300-tsdb-log-datasource-feeds` (`892b202f2`, closed PR `#1954`) | Fail-closed PromQL & LogQL tenant label enforcer + D7 metadata-only outlines + A2UI 1.0 3-tile ops dashboard | **25/25 tests passed**: 19/19 adversarial cross-workspace bypasses rejected fail-closed (`QueryScopeRefused`), **0 foreign-workspace samples/logs leaked** across 6 live unscoped PromQL/LogQL queries, D7 `values_hidden=True` verified, real `a2ui-core` `checked_page` passed, 60-query live latency **`p50=3.0ms`, `p95=8–14ms`**. **Catches:** PromQL aggregators (`sum by (...)`) and `[2m:10s]` subquery duration brackets require real AST/grammar handling, never regexes. |
| `spike/prd300-a2ui-sse-live-stream` (`d3814e688`, closed PR `#1955`) | Viewer-gated SSE fan-out hub emitting A2UI 1.0 `updateDataModel` + 180-frame `@a2ui/react` live soak | **5 concurrent tabs = 1x upstream TSDB fetch**, **0 upstream queries** after grace shutdown with 0 viewers, `Last-Event-ID` immediate replay on reconnect, `has_alert_rules=True` persistence at 0 viewers. Backend 180-frame soak: `delivery_p95=0.086ms`. Unmocked `@a2ui/react` `PageSurface` 180-frame soak: **`p50=1.87ms`, `p95=2.32ms`, `remounted=false`**, post-GC retained heap **`+1.46MB`** (`+0.42MB` frames 91–180). |
| `spike/prd300-feed-thresholds-alert-loop` (`76907cd05`, closed PR `#1956`) | Anti-flap threshold evaluator (`ok -> pending -> firing -> resolved`) → `infrastructure_alerts` + idempotent `BoardTask` handoff | **0 flap alerts** (`< for_seconds`), **1 deduped alert + 1 `BoardTask`** (`token_budget_cap=25000`) over 12 breaching ticks, single-row auto-resolve (`COUNT(*)=1`), idempotent `investigate_tile` reuse, live Prometheus fault fire in **`3.22s`** / full recovery cycle **`5.31s`**. **Catches:** (1) `"resolved"` upserts **must** carry the exact original `startsAt` or `UNIQUE(fingerprint, starts_at)` inserts a duplicate row; (2) `infrastructure_alerts` needs a `workspace_id` column for tenant isolation. |

---

## 4. Goals and Non-Goals

### Goals
1. **Workspace-scoped read-only Telemetry Datasources:** Add `telemetry_datasources` and `source.kind = "datasource"` supporting Prometheus (PromQL) and Loki (LogQL) in Wave 1, with a pluggable adapter interface for ClickHouse, TimescaleDB, CloudWatch, Azure Log Analytics (KQL), and Datadog in follow-up waves / Enterprise (`ENT-020`).
2. **Fail-closed multi-value tenant isolation, SSRF protection & D7 preservation:** Add a dedicated `"telemetry"` egress purpose in `outbound_allow.py`, enforce mandatory workspace/namespace label selectors (`tenant_values[]`) on every PromQL vector selector, LogQL stream selector, and metadata discovery call via a real parser, and preserve `PRD-300` D7 (Auto sees only scoped metric names, label keys, and shapes — zero sample values or log lines).
3. **Single-owner viewer-gated telemetry ticker & authenticated SSE streaming:** Add a dedicated fast telemetry ticker (`DASHBOARD_TELEMETRY_TICK_SECONDS = 5`) and `GET /api/dashboards/{id}/stream` consumed via `fetch` + `ReadableStream` (`apiClient.getAuthHeaders()`) pushing standard A2UI 1.0 `updateDataModel` frames with 1-to-N fan-out, bounded per-subscriber queues, `Last-Event-ID` replay, and 30s grace-period idle shutdown.
4. **Feed-level thresholds & workspace-scoped closed-loop alerts:** Add authoritative `thresholds` + `alert` rules evaluated atomically alongside feed ticks, routing breaches via an internal DB upsert into workspace-scoped `infrastructure_alerts` (scoping `handlers_monitoring.py` as well) and idempotent `BoardTask` / War Room handoffs bounded by `token_budget_cap` and `PRD-307`'s workspace USD budget gate.
5. **Tile-chrome "Investigate spike" action & compact log-table mode:** Render "Investigate spike" in `TileFrame`/`TileMenu` (zero A2UI `Button`/`BUTTON_EVENTS` boundary breach, keeping `MODULE_PAGE` record-only) and extend existing `Table` with a compact log-row presentation mode.

### Non-Goals
- **Not a TSDB or log storage engine:** Automatos never ingests, retains, or indexes customer metrics or application logs as system of record.
- **Not a free-form Grafana panel editor or arbitrary JS runtime:** Dashboards remain declarative A2UI 1.0 documents with zero client-executed functions (`PRD-300` §5.2).
- **No `FEEDS_EXTENSION` on `MODULE_PAGE`s:** Module pages stay strictly record-only (`by_kind.py` unchanged); Enterprise packs such as `ENT-020`'s `automatos.service-health` instantiate live telemetry views as workspace `PRD-308` dashboards from starter/dashboard templates bound to the workspace's chosen `connection_id`.
- **No write-back to telemetry stores** and **no unbudgeted autonomous alert loops**.

---

## 5. Architecture & Technical Specification

### 5.1 Workspace-Scoped Telemetry Datasources (`telemetry_datasources`) **[I]**

New Alembic migration (single head, expand-only, mirrored in `orchestrator/scripts/init_test_db.py`, and registered in `orchestrator/services/workspace_move/table_map.py`):

| Column | Type | Notes |
|---|---|---|
| `id` | `UUID` PK | Referenced by feed `source.connection_id` |
| `workspace_id` | `UUID` FK → `workspaces.id` (`ON DELETE CASCADE`) | Strict workspace boundary; indexed |
| `name` | `VARCHAR(120)` | Workspace-unique display name |
| `engine` | `VARCHAR(32)` | Closed allowlist: `prometheus`, `loki` (Wave 1); extensible registry for `cloudwatch`, `azure_log_analytics`, `clickhouse`, `datadog` |
| `base_url` | `TEXT` | Validated via `resolve_outbound(..., purpose="telemetry")` using `core/editions.py` capabilities (no raw `AUTH_EDITION` checks per `PRD-277`): `https://` by default; `http://` + loopback permitted only on single-operator local installs (`not editions.current().multi_person`); non-loopback RFC1918/ULA `http://` permitted on non-SaaS installs (`not editions.current().hosts_automatos_cloud`) strictly when matching an exact `telemetry=host:port` entry in `OUTBOUND_PRIVATE_ALLOW` (per `ENT-020` D-151/D-184); SaaS is unconditionally `https://`-only with private/loopback IPs denied |
| `auth_mode` | `VARCHAR(32)` | `none`, `bearer`, `basic`, `header`, `proxy_token` (Enterprise `automatos-telemetry-proxy`), `mtls` (future PKI/mesh), `aws_sigv4` (optional direct self-hosted AWS), `azure_managed_identity` (optional direct) |
| `credential_encrypted` | `TEXT` nullable | Encrypted with install-wide Fernet/MultiFernet (`core/credentials/encryption.py`, supporting `CREDENTIAL_ENCRYPTION_KEYS_PREVIOUS`); never returned in API/MCP responses |
| `tenant_label` | `VARCHAR(64)` | Mandatory label key enforced on every query and discovery call (e.g. `workspace` or `namespace`); required on multi-tenant / SaaS installs |
| `tenant_values` | `JSONB` (array of strings) | Allowed label value(s) locked by workspace admin (`1..20` entries, each `^[A-Za-z0-9._:@/-]{1,128}$`); injects `=` for 1 value and regex-escaped `=~"^(v1|v2)$"` for N values; never overridable by feed authors or Auto |
| `min_interval_seconds` | `INTEGER` nullable | Optional connection-level floor (clamped ≥ tier floor) |
| `is_enabled` | `BOOLEAN` | Default `true`; disabling pauses dependent feeds cleanly |
| `created_by` | `INTEGER` FK → `users.id` (`ON DELETE SET NULL`) | Matches `core/models/dashboards.py:51` |
| `created_at`, `updated_at` | `TIMESTAMPTZ` | Standard audit timestamps |

**API Routes (registered BEFORE `/{dashboard_id}` in `orchestrator/api/dashboards.py`, all enforcing `DASHBOARDS_ENABLED` + `NO_KEY` `refuse_server_key`, added to `orchestrator/reports/route-manifest.json` and `test_p2w2_authz_boundary_sweep.py`):**
- `GET /api/dashboards/datasources` (`members:read`) — list workspace connections (credentials redacted).
- `POST /api/dashboards/datasources` (`workspace:manage` + `require_step_up`) — create & validate egress + optional probe.
- `PATCH /api/dashboards/datasources/{id}` (`workspace:manage` + `require_step_up`) — omitted credential preserves existing secret, `null` clears it; changing `base_url`, `tenant_label`, or `tenant_values` immediately purges cached `dashboard_feed_values` for dependent feeds so stale data from an old endpoint/tenant is never served.
- `DELETE /api/dashboards/datasources/{id}` (`workspace:manage` + `require_step_up`) — returns **`409 Conflict`** listing dependent dashboards unless `?force=true`, which deletes the connection and marks dependent `dashboard_feed_values` rows `not_connected`.
- `POST /api/dashboards/datasources/{id}/test` (`workspace:manage`) — runs pinned read-only metadata probe.
- `GET /api/dashboards/sources` (existing endpoint) & `platform_list_dashboard_sources` (`orchestrator/modules/tools/discovery/handlers_dashboard_sources.py`) — add `"datasources": [{"connection_id", "name", "engine", "name_label"}]`; with `?datasource=<id>` returns **D7 metadata-only outline** (`metric_names`, `label_keys`, `supported_shapes`, `values_hidden: true`), strictly scoped via `match[]={<tenant_label>=...}` (Prometheus `/api/v1/label/__name__/values` and `/api/v1/labels` — never calling unscoped `/api/v1/metadata`) and `query={<tenant_label>=...}` / `X-Scope-OrgID` (Loki; fail-closed refusing unscoped `/loki/api/v1/labels` on multi-tenant Loki when `query` filtering is unsupported).

### 5.2 Outbound Egress (`"telemetry"` Purpose), Feed Schema & Fail-Closed Query Enforcer **[I]**

1. **Outbound SSRF & pinned transport (`orchestrator/core/security/outbound_allow.py`, `pinned_http.py`, `web_access.py`):**
   - Add `"telemetry"` to `OUTBOUND_PURPOSES` and `ALLOWABLE_PRIVATE_PURPOSES` (refused on `editions.current().hosts_automatos_cloud` where only public HTTPS is allowed, preventing conflation with `"partner"` packs/GitHub/OAuth2/sandbox clients).
   - Run `web_access.resolve_outbound_async(base_url, purpose="telemetry")` + `build_pinned_request` (or an async telemetry-scoped extension of `PinnedTransport` at `pinned_http.py:221`, since `PinnedTransport` is synchronous and unconditionally refuses `http://`), with `follow_redirects=False`, on **both** save/test **and every query tick** to defeat DNS rebinding.
   - Enforce a hard `CallLimits` response-size cap (`5 MiB`, configurable via `DASHBOARD_TELEMETRY_MAX_RESPONSE_BYTES`) and timeout (`DASHBOARD_TELEMETRY_TIMEOUT_SECONDS = 10`).
   - Enforce scheme/address policy strictly via `core/editions.py` (`PRD-277`): `https://` by default; `http://` + loopback (`127.0.0.1`/`localhost`) permitted only on single-operator local installs (`not editions.current().multi_person`); non-loopback private `http://` permitted on non-SaaS installs (`not editions.current().hosts_automatos_cloud`) strictly when matching an exact `telemetry=host:port` entry in `OUTBOUND_PRIVATE_ALLOW` (`ENT-020` D-151/D-184); SaaS unconditionally enforces `https://` and blocks all private/loopback IPs.
2. **Feed definition (`orchestrator/services/dashboards/feeds/definition.py`):**
   - Extend `KINDS = ("automatos", "module", "tool", "datasource")` and `DEFINITION_KEYS = frozenset({"source", "shape", "every", "thresholds", "alert"})` (single authoritative location for `thresholds` — components read status/thresholds from `/feeds/<key>/...` in the data model, with optional theme-token rendering on `Stat`/`Chart` without duplicating threshold numbers in two places!).
   - Datasource adapters normalize upstream responses into canonical structures (`{"value": float}` for instant PromQL, `{"series": [{"label", "points": [{"x", "y"}]}]}` for range PromQL, `{"rows": [{"timestamp", "level", "app", "message"}], "total": int}` for Loki) validated through a dedicated datasource shape contract (`value`, `series`, `table`) alongside `checked_shape`.
   - Example feed definition:
     ```json
     {
       "source": {
         "kind": "datasource",
         "connection_id": "<uuid>",
         "engine": "prometheus | loki",
         "query": "http_error_ratio{service=\"api\"}",
         "range_seconds": 300,
         "step_seconds": 15,
         "limit": 50
       },
       "every": 15,
       "shape": { "kind": "value | series | table" },
       "thresholds": { "warn": 0.02, "critical": 0.05 },
       "alert": {
         "op": "gt",
         "value": 0.05,
         "for_seconds": 60,
         "cooldown_seconds": 300,
         "severity": "critical",
         "on_fire": "open_war_room",
         "token_budget_cap": 25000
       }
     }
     ```
3. **Fail-closed PromQL & LogQL tenant label enforcer (`services/dashboards/telemetry/label_enforcer.py`):**
   - Real recursive-descent tokenizer/parser (handling PromQL aggregators before `by`/`without`, bracketed range/subquery durations `[2m:10s]`, binary `and`/`or`/`unless`, and LogQL pipelines), with a pluggable Enterprise sidecar hook (`prom-label-proxy` / Go LogQL AST in `ENT-020`).
   - Injects `<tenant_label>="<v>"` (single) or `<tenant_label>=~"^(v1|v2)$"` (multi, regex-escaped) into **every** vector selector (PromQL) and **every** stream selector (LogQL).
   - Rejects fail-closed (`QueryScopeRefused` → HTTP 422 on save/try, `status="failed"` on tick): any override/negation/regex matcher on `tenant_label`, `#` comments, PromQL `label_replace` / `label_join` / `@ <timestamp>` / `absent` / `absent_over_time`, LogQL `| label_format <tenant_label>=...` / `| drop` / `| keep` / `| unpack` / `| json` / `| logfmt` that could clobber `tenant_label`, unbalanced quotes/delimiters, or zero-selector queries.
   - Hard bounds: `range_seconds <= 604800` (7 days), `step_seconds >= max(5, range_seconds // 300)` (≤300 chart points), `limit <= 200` log rows.

### 5.3 Single-Owner Fast Telemetry Ticker & Authenticated SSE Streaming **[I]**

- **Single execution owner (eliminates dual-scheduler race):**
  - Update `services/dashboards/feed_rows.py:follow_shown` to materialize and retain `datasource` rows alongside `tool` rows in `dashboard_feed_values` (recording `feed_kind` and `has_alert_rule` on each row).
  - Filter `services/dashboards/feed_claims.py:_due_rows` to `feed_kind = 'tool'` so `DashboardFeedsScheduler` (`DASHBOARD_FEEDS_TICK_SECONDS = 60`) runs exclusively Composio `tool` feeds.
  - Add a dedicated **`DashboardTelemetryScheduler`** (`DASHBOARD_TELEMETRY_TICK_SECONDS = 5`, `concurrency = 1`, separate cap `DASHBOARD_LIVE_FEEDS_PER_WORKSPACE = 25`) that claims due rows with `feed_kind = 'datasource'` **only where `(has_alert_rule = true OR dashboard_id IN active_viewer_leases)`** under `FOR UPDATE SKIP LOCKED`.
  - Each claimed feed runs once via pinned outbound HTTP, updates `dashboard_feed_values` **and** evaluates threshold transitions atomically in the same DB transaction, then publishes an A2UI 1.0 `updateDataModel` frame to the broadcast bus.
- **Tier-aware minimum intervals (`config.py`):**
  - `DASHBOARD_TELEMETRY_MIN_SECONDS_LOCAL = 10` (self-hosted / Enterprise / `:lite`)
  - `DASHBOARD_TELEMETRY_MIN_SECONDS_SAAS = 60` (SaaS floor; configurable per tier)
  - `DASHBOARD_STREAM_GRACE_SECONDS = 30` (idle shutdown grace period after last viewer disconnects)
  - `DASHBOARD_SSE_MAX_PER_USER = 10`, `DASHBOARD_SSE_MAX_PER_WORKSPACE = 50`, per-subscriber queue `maxsize = 8` (drop-oldest backpressure).
- **Broadcast transport & `:lite` compatibility:**
  - When `redis_configured` is `True` (`services/capability_report.py`, not raw `REDIS_URL == ""`): viewer leases live in Redis (`dash:viewers:{ws}:{dash}`, TTL = `30s`, refreshed on SSE heartbeat) and frames fan out via Redis Pub/Sub (`dash:stream:{ws}:{dash}`), with automatic resync snapshot on transient Redis reconnect.
  - When `redis_configured` is `False` (local/`:lite`, `PRD-305`): in-process `ViewerGatedDashboardHub` when `WEB_CONCURRENCY == 1`, or Postgres `LISTEN/NOTIFY` (`board_event_stream` pattern) if multi-worker without Redis.
  - *Changed 22 Dec 2026 (the dashboards review, package 4):* the Postgres fallback was not built. With `WEB_CONCURRENCY` above 1 and no Redis the stream answers 503 with a sentence, the page polls `/data` every minute, each read keeps the dashboard counted as open on that worker for 90 seconds, and the server logs it once at start.
- **SSE Endpoint & Frontend Auth (`GET /api/dashboards/{dashboard_id}/stream`):**
  - Enforces `DASHBOARDS_ENABLED`, `NO_KEY`, `members:read`, and dashboard `audience` (returning 404 on unauthorized/foreign dashboard).
  - **Re-checks membership and `audience` every 60s** on open streams (closing with `403` / `event: revoked` if user is removed or demoted from manager on a manager-only dashboard).
  - Supports `Last-Event-ID` replay + 20s `: keepalive` heartbeats (`Cache-Control: no-cache`, `X-Accel-Buffering: no`).
  - *Changed 22 Dec 2026 (the dashboards review, package 4):* the stream no longer reads `Last-Event-ID`, since a frame's number is one worker's own; it starts with a snapshot of every live feed's stored state at `/feeds`, sent with no `id`. A stop signal ends every open stream before the server stops, and each tab reconnects with a snapshot.
  - **Frontend (`frontend/hooks/use-dashboard-stream.ts`):** Uses **`fetch` + `ReadableStream`** with `await apiClient.getAuthHeaders()` (`Authorization` + `X-Workspace-Id`, reusing `use-board-event-stream.ts` and extending `parseSSEFrames` in Wave 2 to extract `id:` lines for `Last-Event-ID`) — **never** native `EventSource` or query-string JWTs. Refreshes auth headers on reconnect, halts backoff on `403`/`404`, falls back to `/api/dashboards/{id}/data` polling if streaming is blocked, and feeds incoming `updateDataModel` frames straight into `<PageSurface data={data} />`.

### 5.4 Threshold Evaluation, Workspace-Scoped `infrastructure_alerts` & Closed-Loop Handoff **[I]**

1. **Schema extensions (single Alembic migration + `orchestrator/scripts/init_test_db.py`):**
   - `dashboard_feed_values`: add `feed_kind` (`VARCHAR(16)`, `NOT NULL`, server default `'tool'`, composite index `(feed_kind, next_run_at)`), `has_alert_rule` (`BOOLEAN`, `NOT NULL`, server default `false`), and nullable alert state columns: `alert_status` (`VARCHAR(16)` — `ok`/`pending`/`firing`/`resolved`), `alert_pending_since` (`TIMESTAMPTZ`), `alert_active_fired_at` (`TIMESTAMPTZ`, cleared on resolve), `alert_cooldown_until` (`TIMESTAMPTZ`, independent of resolve so re-fire after resolve within cooldown does not reuse a resolved `starts_at`), `alert_clean_ticks` (`INTEGER`, default `0`), `alert_active_task_id` (`INTEGER` nullable FK → `board_tasks.id` `ON DELETE SET NULL`), `alert_active_room_id` (`UUID` nullable FK → `chats.id` `ON DELETE SET NULL`).
   - `infrastructure_alerts`: add nullable `workspace_id` (`UUID` FK → `workspaces.id` `ON DELETE CASCADE`) + composite index `(workspace_id, status, created_at DESC)`; add `infrastructure_alerts` table definition to `orchestrator/scripts/init_test_db.py`.
   - `board_tasks`: add partial unique index `uq_board_tasks_open_alert_fingerprint` on `(workspace_id, source_id) WHERE source_type = 'alert' AND source_id IS NOT NULL AND status NOT IN ('done', 'cancelled', 'closed', 'failed')` so concurrent alert ticks and manual `investigate_tile` clicks can never race to create duplicate tasks while allowing fresh tasks once a prior ticket is done, cancelled, closed, or failed.
   - **Cross-tenant alert read fix:** Update `orchestrator/modules/tools/discovery/handlers_monitoring.py:353, 365-371` to filter `WHERE workspace_id = :workspace_id` (platform rows with `workspace_id IS NULL` remain super-admin only via `GET /api/alerts`), fixing the pre-existing `INTERVAL ':hours hours'` parameter binding and missing `agent_response` column selection in the same change. Add `GET /api/workspaces/current/alerts` (`workspace:manage`, `NO_KEY`) scoped strictly to `ctx.workspace_id`.
2. **State machine (`services/dashboards/telemetry/threshold_alerts.py`):**
   - Transitions: `ok -> pending` (on breach) -> `firing` (when `elapsed >= for_seconds` and `now >= alert_cooldown_until`, setting `alert_active_fired_at = now` and `alert_cooldown_until = now + cooldown_seconds`) -> `resolved` (after `resolve_ticks` consecutive clean ticks, default `2`, clearing `alert_active_fired_at`).
   - **Outage safety:** When a feed run returns `failed`, `unavailable`, or `not_connected`, **no** threshold fires and `alert_clean_ticks` is **not** incremented (preserving `ENT-020` D-016).
   - **Rule edit/delete cleanup:** Removing an alert rule or deleting a dashboard/datasource while `alert_status == "firing"` automatically emits a `"resolved"` upsert (carrying `alert_active_fired_at`) so `infrastructure_alerts` never leaks orphaned firing rows.
   - **Internal DB upsert (not HTTP loopback):** Calls `upsert_workspace_alert(db, workspace_id=..., starts_at=alert_active_fired_at, ...)` directly (avoiding `ALERT_INGEST_TOKEN` 500 on local/`:lite` installs), always passing non-null `starts_at` and preserving the exact original `alert_active_fired_at` on `"resolved"` upserts so `UNIQUE(fingerprint, starts_at)` updates the single row (`COUNT(*) == 1`).
   - *Changed 23 Dec 2026 (the dashboards review, package 5):* a good run whose query answered no series at all is a clean tick (it clears `pending` and counts towards `resolve_ticks`); a run whose samples hold no usable number (NaN) changes nothing; `+Inf` and `-Inf` are values compared with the threshold. A breach restarts `pending` after `PENDING_GAP_FAILURES` (2) failed runs in a row, or when its last good run came more than `PENDING_GAP_INTERVALS` (3) of the feed's real cadence before (its interval, or its claim's lease when longer, so a tick that runs late under load is no gap). After `DASHBOARD_ALERT_NO_DATA_AFTER_FAILURES` (3) failed runs in a row a watched feed raises a "no data" alert (`firing`, severity `warning`, label `alert_kind: no_data`), told to the managers once per outage and resolved by the next good run, the rule's removal, a definition or datasource change, or the dashboard's deletion; the threshold state is left as it was (`telemetry/no_data.py`). Deleting a dashboard now resolves every alert row of its feeds, not only those whose state was `firing`.
3. **Closed-loop `on_fire` actions & FinOps guardrails:**
   - `notify`: dispatches via `core/services/notification_dispatcher.py` with registered event type `dashboard_alert_fired` to workspace managers, linking to `/dashboards/{id}`.
   - `create_task`: atomically creates or reuses an open `BoardTask` (`source_type="alert"`, `source_id=fingerprint`, protected by `uq_board_tasks_open_alert_fingerprint`) with structured `planning_data.alert_handoff` (`query`, `observed_value`, `threshold`, `window_start`, `window_end`, `dashboard_url`, `token_budget_cap`).
   - `open_war_room`: when `ROOMS_ENABLED` and `automatos.war-room` are active in the workspace, calls `open_or_reuse_war_room_incident(...)` creating/reusing a room (`user_id` = dashboard `updated_by` verified to still hold `workspace:manage` on multi-person/Enterprise installs — failing closed to `notify` if revoked rather than escalating to workspace owner — with workspace-owner fallback on single-operator local installs, `room_kind = "automatos.war-room/incident"` per `services/module_host/room_kinds.py:53`, initial members = workspace managers, persisted on `alert_active_room_id`); degrades cleanly to `create_task` on non-Enterprise installs when rooms or the War Room module are disabled (or halts cleanly to `notify` on Enterprise per `ENT-020` §4 W3).
   - **D7 + FinOps guardrail:** Handoff metadata carries **only** aggregate breach value, threshold, query definition, and time window — never raw log dumps or dashboard free-text descriptions. Every alert-triggered agent run enforces the rule's `token_budget_cap` (default `25,000` tokens) as a hard per-task ceiling inside `LLMManager` and is additionally gated by `PRD-307`'s per-workspace USD `workspace_budgets` ceiling when enabled.
   - *Changed 23 Dec 2026 (the dashboards review, package 5):* the fire itself marks the incident owed on its `infrastructure_alerts` row (`handoff_owed`, `handoff_attempts` in `annotations`), so a handoff that never ran is still owed; when the task or room cannot be opened, the managers are told through `notify` with a sentence saying so, once for the incident, and the handoff is retried at the next good runs that still breach while the alert fires (never on a clean or unreadable run, and never for an incident that has since resolved), at most `HANDOFF_MAX_ATTEMPTS` (5) tries in all (`telemetry/alert_owed.py`); a retry reuses the task and the room. A handoff that works writes `task_id` and `room_id` into the row's `annotations`, and `upsert_workspace_alert` now merges `annotations` on conflict, so they stay once the alert resolves. An alert that fires again after it resolved posts the new incident's opening message into the room in `alert_active_room_id`, once per incident (`window_start` is the incident's start); an investigation opened by a person (`creator_override`) posts nothing. `GET /api/workspaces/current/alerts` takes `offset` and answers `total` and `firing` beside the page, and the alerts page refreshes every 30 seconds and loads past 100 rows.
4. **Tile-chrome "Investigate spike" & Compact Log Table (zero A2UI schema break):**
   - `TileFrame` / `TileMenu` (`frontend/components/dashboards/tiles/`) renders an **"Investigate spike"** action button whenever a tile's `feed` is a `datasource` feed (highlighted when `alert_status == "firing"`), calling `POST /api/dashboards/{id}/tiles/{feed_key}/investigate` (`NO_KEY`, `missions:create`, plus `rooms:create` when opening a room — allowed for `owner`/`admin`/`editor`, denied for `viewer`). Because this lives in tile chrome rather than inside the A2UI `components` tree, `Button` stays `MODULE_PAGE`-only (`by_kind.py`) and `BUTTON_EVENTS` stays untouched!
   - Visual threshold state (`ok`/`warn`/`critical` badges on `Stat` and horizontal threshold reference lines on `Chart`) is driven from `/feeds/<key>/thresholds` and `/feeds/<key>/alert_status` in the data model using existing theme tokens (`--warn-ink`, `--destructive`).
   - Existing `Table` gains a compact log-row presentation mode (`presentation: "log"` optional literal in `catalogue.py` + `frontend/lib/a2ui/dashboard-catalog.ts`) rendering severity pills + monospace messages without adding a 17th A2UI component.

---

## 6. Phased Delivery Plan

| Wave | Scope | Key Deliverables & Exit Gate |
|---|---|---|
| **Wave 1 — Workspace Datasources & Query Enforcer** | `telemetry_datasources` + `dashboard_feed_values.(feed_kind, has_alert_rule)` migration + `feed_rows.py` / `feed_claims.py` partitioning + `workspace_move/table_map.py` + `require_step_up` CRUD API (registered before `/{dashboard_id}`) + `"telemetry"` purpose in `outbound_allow.py` + pinned outbound HTTP + PromQL/LogQL AST enforcer (`tenant_values[]`) + Prometheus/Loki adapters + D7 scoped metadata in `/api/dashboards/sources` & `handlers_dashboard_sources.py` | ≥20 adversarial cross-workspace & parser bypass tests (`0` leaks), SSRF/DNS-rebinding & `5 MiB` cap tests, `409`/force-delete & cache-purge tests, live Prometheus+Loki integration test, `a2ui-core` `checked_page` passing |
| **Wave 2 — Fast Telemetry Ticker & Authenticated SSE** | Dedicated `DashboardTelemetryScheduler` (`5s` tick, `feed_kind = 'datasource'`), `GET /api/dashboards/{id}/stream` (60s membership/audience re-check, `maxsize=8` backpressure, per-user/workspace caps), Redis Pub/Sub + `:lite` in-process/PG fallback, frontend `useDashboardStream` (`fetch` + `ReadableStream` + `apiClient.getAuthHeaders()`, `parseSSEFrames` `id:` support, polling fallback), `Table` compact log mode | 5-tab fan-out = 1x query test, 0-query post-disconnect test, revoked-viewer stream termination test, 180-frame `@a2ui/react` soak (`p95 < 250ms`, `remounted=false`), proxy polling-fallback test |
| **Wave 3 — Threshold Engine & Workspace Alerts** | `dashboard_feed_values` alert columns + `infrastructure_alerts.workspace_id` + `init_test_db.py` + `uq_board_tasks_open_alert_fingerprint` migration, `handlers_monitoring.py` workspace scoping, internal `upsert_workspace_alert` (`starts_at` non-null & preserved on resolve), outage/delete-cleanup transitions, `GET /api/workspaces/current/alerts`, visual threshold lines/badges on `Stat`/`Chart` | Flap suppression, sustained cooldown dedupe, re-fire after resolve within cooldown, outage non-increment, delete-while-firing auto-resolve, single-row `COUNT(*)=1` resolve, cross-workspace alert isolation tests |
| **Wave 4 — Closed-Loop Agent Handoff & Tile Chrome** | `on_fire` (`notify` via `notification_dispatcher.py`, `create_task`, `open_war_room`), `POST /api/dashboards/{id}/tiles/{feed_key}/investigate` (`missions:create` / `rooms:create`, `NO_KEY`), per-task `token_budget_cap` in `LLMManager` composing with `PRD-307` USD `workspace_budgets`, Studio `TileFrame` "Investigate spike" button | Concurrent tick + click dedupe test (partial unique index), RBAC role matrix (`viewer` 403, `editor`/`admin`/`owner` 200), D7 zero-raw-log handoff test, token budget cap test, end-to-end live Prometheus fault-injection test |

---

## 7. Security, Privacy & Multi-Tenant Invariants

1. **Tenant isolation fails closed:** Every PromQL/LogQL query and every metadata discovery call enforces the connection's locked `tenant_label` / `tenant_values[]`. Any parse ambiguity, forbidden function/modifier (`label_replace`, `label_join`, `@`, `absent*`, LogQL `label_format`/`drop`/`keep`), or override attempt is refused before network egress.
2. **Outbound SSRF & DNS-rebinding safety:** Dedicated `"telemetry"` purpose in `outbound_allow.py` (refused on `editions.current().hosts_automatos_cloud`), pinned outbound HTTP (`resolve_outbound_async` + `build_pinned_request` / telemetry-scoped `PinnedTransport`, `follow_redirects=False`) on every request, `https://` enforced by default with `http://` restricted via `core/editions.py` to single-operator local installs or exact `OUTBOUND_PRIVATE_ALLOW` `telemetry=host:port` entries on non-SaaS (`ENT-020` D-151/D-184), and `5 MiB` response-size cap.
3. **PRD-300 D7 preserved:** Auto never sees raw metric values or log lines during dashboard authoring — only tenant-scoped metric names, label keys, and shapes.
4. **No secret or cross-tenant alert leakage:** Datasource credentials are encrypted via `core/credentials/encryption.py`, mutated only behind `require_step_up`, redacted in all responses; `handlers_monitoring.py` and `GET /api/workspaces/current/alerts` strictly scope to `ctx.workspace_id`.
5. **RBAC & stream revocation (`PRD-304`):** Datasource CRUD and alert authoring require `workspace:manage` (+ `require_step_up` for credentials); live SSE viewing requires `members:read` + dashboard `audience` (re-checked every 60s); `investigate_tile` requires `missions:create` (+ `rooms:create` when opening a room) so viewers cannot trigger agent runs; all routes enforce `NO_KEY`.

---

## 8. Acceptance & Verification Plan

- **Unit & Security Suite:** ≥20 adversarial PromQL/LogQL tenant-escape & parser-bypass cases; SSRF/DNS-rebinding/size-cap tests; `require_step_up` & `NO_KEY` & RBAC role-matrix tests (`viewer`, `editor`, `admin`, `owner`, cross-workspace 404); `handlers_monitoring.py` cross-workspace isolation tests.
- **Live Local Stack Integration (`$0`):** Local `prom/prometheus` + `grafana/loki` + Postgres proving multi-tenant isolation (`ws-alpha` vs `ws-beta`), 5-tab fan-out deduplication, idle shutdown, revoked-viewer stream termination, and synthetic fault injection (`ok -> pending -> firing -> resolved`) with `COUNT(*) == 1` on `infrastructure_alerts`.
- **Frontend Soak & Regression:** Unmocked `@a2ui/react` `PageSurface` 180-frame live soak (`p95 < 250ms`, `remounted=false`, flat post-GC heap), `fetch` + `ReadableStream` auth-header reconnect & polling fallback tests, and threshold visual snapshot tests.
- **Migration & Schema Parity:** Alembic `upgrade head` + `downgrade` + `orchestrator/scripts/init_test_db.py` parity + `Schema-drift check` + `route-manifest.json` + `test_p2w2_authz_boundary_sweep.py` green.

---

## 9. Decisions (Signed Off — 15 Dec 2026)

| ID | Decision | Recommendation | Status |
|---|---|---|---|
| **D1** | Never build an Automatos-owned TSDB/log storage engine; read customer stores only | **Adopt** — preserves low operational overhead and differentiates on the agentic loop rather than storage | `Approved 15 Dec 2026 (Dave)` |
| **D2** | PromQL/LogQL tenant enforcer implementation | **Adopt** — hardened stdlib recursive-descent parser with `tenant_values[]` in Core Wave 1, plus pluggable Go PromQL/LogQL AST sidecar hook for Enterprise (`ENT-020`) | `Approved 15 Dec 2026 (Dave)` |
| **D3** | Dedicated telemetry ticker & minimum refresh floors by tier | **Adopt** — separate `5s` `DashboardTelemetryScheduler` (single execution owner), `10s` floor on local/Enterprise (viewer-active only), `60s` on SaaS, `30s` grace shutdown | `Approved 15 Dec 2026 (Dave)` |
| **D4** | Live push transport & auth | **Adopt** — `GET /api/dashboards/{id}/stream` consumed via `fetch` + `ReadableStream` (`apiClient.getAuthHeaders()`, never native `EventSource`), Redis Pub/Sub when `redis_configured` (in-process/PG fallback on `:lite`), automatic `/data` polling fallback | `Approved 15 Dec 2026 (Dave)` |
| **D5** | Log display component in A2UI catalogue | **Adopt** — extend existing `Table` with optional `presentation: "log"` compact mode in Wave 2 before introducing a separate `LogStream` component | `Approved 15 Dec 2026 (Dave)` |
| **D6** | `infrastructure_alerts` multi-tenancy & `handlers_monitoring.py` scoping | **Adopt** — add nullable `workspace_id`, workspace-scoped fingerprint, internal DB upsert (`upsert_workspace_alert`), `GET /api/workspaces/current/alerts`, and workspace filter in `handlers_monitoring.py` | `Approved 15 Dec 2026 (Dave)` |
| **D7** | Alert resolve & cooldown invariants | **Adopt** — separate `alert_active_fired_at` (preserved as non-null `startsAt` on resolve) from `alert_cooldown_until`, ignore outage ticks for fire/resolve, auto-resolve on rule/dashboard delete | `Approved 15 Dec 2026 (Dave)` |
| **D8** | D7 raw-data boundary on alert handoff | **Adopt** — alert handoff carries aggregate metric, threshold, query, and window only (never raw logs or dashboard description); investigator agents fetch logs only via audited read-only tools | `Approved 15 Dec 2026 (Dave)` |
| **D9** | Alert-triggered FinOps budget guardrail | **Adopt** — mandatory `token_budget_cap` on every alert rule (default `25,000` tokens) enforced per task in `LLMManager` and composed with `PRD-307`'s per-workspace USD `workspace_budgets` gate | `Approved 15 Dec 2026 (Dave)` |
| **D10** | "Investigate spike" UI & permission boundary | **Adopt** — render in `TileFrame`/`TileMenu` chrome (zero A2UI `Button`/`BUTTON_EVENTS` change, keeping `MODULE_PAGE` record-only); require `missions:create` (+ `rooms:create` for rooms) + `NO_KEY` | `Approved 15 Dec 2026 (Dave)` |
| **D11** | Dedicated `"telemetry"` outbound purpose & Wave 1 engines | **Adopt** — add `"telemetry"` to `OUTBOUND_PURPOSES` / `ALLOWABLE_PRIVATE_PURPOSES` (refused on `saas`); ship Prometheus & Loki in Wave 1, CloudWatch/KQL/ClickHouse/Datadog in follow-ups / `ENT-020` | `Approved 15 Dec 2026 (Dave)` |
| **D12** | Feature flag gating | **Adopt** — behind `DASHBOARDS_ENABLED` + `DASHBOARD_TELEMETRY_ENABLED` (default `false` until Waves 1–3 complete) | `Approved 15 Dec 2026 (Dave)` |
