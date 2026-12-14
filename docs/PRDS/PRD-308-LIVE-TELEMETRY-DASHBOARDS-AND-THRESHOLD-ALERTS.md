# PRD-308: Live Telemetry Dashboards, Workspace-Scoped TSDB/Log Feeds, SSE Streaming & Threshold-Driven Agent Alerts

**Status:** Draft for review, 14 Dec 2026. Decisions D1 to D12 (§9) carry recommendations and await owner approval (`[?]`).
**Owner:** Dave · **Reviewer:** Gerard
**Grounded on:** `automatos-ai` `main @ 045714ec4`, read on 14 Dec 2026. Numbered `PRD-308` (next free number after `PRD-307`).
**Labels:** **[T]** verified in `automatos-ai` code at `045714ec4`; **[S]** verified empirically in local Docker spikes against live `prom/prometheus:v3.2.1`, `grafana/loki:3.3.2`, `pgvector/pgvector:pg16`, `a2ui-core`, and unmocked `@a2ui/react` (`spike/prd300-tsdb-log-datasource-feeds @ 892b202f2`, `spike/prd300-a2ui-sse-live-stream @ d3814e688`, `spike/prd300-feed-thresholds-alert-loop @ 76907cd05`); **[I]** intended, to be built under this PRD; **[?]** open for owner decision.
**Relates to:** `PRD-73` / `PRD-74` (Alert Ingest & Observability Stack), `PRD-180` (Observability SLOs), `PRD-240` / `PRD-282` (Outbound Pinned HTTP & Private Allowlist), `PRD-299` (Automatos over MCP), `PRD-300` (Dashboards You Describe), `PRD-304` (Multi-Player Teams & RBAC), `PRD-305` (Personal `:lite` Profile), `PRD-306` (A2UI-in-Chat), `PRD-307` (FinOps Hard Budgets), and companion Enterprise spec `ENT-020` (`automatos-enterprise`, VPC-bound Prometheus/Azure Monitor/Loki adapters, Service Health & SLO module pack, and War Room closed-loop triage).
**Type:** Core observability-to-action PRD extending `PRD-300` Dashboards. **Phase 1 (Waves 1–2)** ships workspace-scoped read-only TSDB/log `datasource` feeds (Prometheus PromQL & Loki LogQL first) and viewer-gated A2UI 1.0 SSE live streaming; **Phase 2 (Waves 3–4)** ships feed-level anti-flap threshold evaluation routed into workspace-scoped `infrastructure_alerts`, closed-loop investigation handoff with FinOps token-budget caps, and the one-click `investigate_tile` action.

---

## 1. Introduction

`PRD-300` shipped declarative A2UI 1.0 Dashboards (`services/dashboards/`, `services/a2ui_pages/`, `@a2ui/react` `PageSurface`) with three feed source kinds (`automatos` named reads, `module` records, and `tool` Composio actions) and a strong privacy boundary (**D7**: Auto never sees raw feed values when composing a dashboard) **[T]**. Meanwhile, Automatos core already exposes `POST /api/alerts/ingest` (`core/monitoring/automatos_alerts.py`), `GET /api/logs/query` (Loki proxy), and Prometheus `/metrics` **[T]**.

Today those two worlds are disconnected. Operations and engineering teams still watch metrics and logs in Grafana or CloudWatch, get paged in Slack, and then manually switch into Automatos to re-explain the query, time window, and symptoms before an agent can investigate. Closing that loop requires four focused extensions on `PRD-300` — **without** turning Automatos into a time-series or log storage engine (the customer's existing Prometheus, Loki, ClickHouse, TimescaleDB, CloudWatch, or Azure Log Analytics remains the system of record):

1. **No TSDB or log workspace feed source.** `services/dashboards/feeds/definition.py` accepts only `KINDS = ("automatos", "module", "tool")` **[T]**. There is no workspace-scoped `datasource` connection or fail-closed PromQL/LogQL tenant-label enforcer.
2. **Slow SaaS-tuned polling only.** `config.DASHBOARD_FEEDS_TICK_SECONDS` defaults to `60s`, `config.DASHBOARD_FEED_MIN_SECONDS` defaults to `300s`, `EVERY_DEFAULT_SECONDS` is `3600s`, manual refresh (`POST /api/dashboards/{id}/refresh`) is capped at once per 60s (`REFRESH_EVERY_SECONDS = 60`), and Studio refreshes `/api/dashboards/{id}/data` on a timer **[T]**. Operational views need 10s–60s viewer-gated updates pushed via SSE `updateDataModel` frames with zero idle query burn when unviewed.
3. **No feed-level thresholds or alert-to-agent loop.** `DashboardFeedValue` (`core/models/dashboards.py`) stores shaped data and refresh timestamps, with no threshold bands, no anti-flap `ok -> pending -> firing -> resolved` state machine, and no routing into `infrastructure_alerts` or Board Tasks / War Rooms **[T]**. Furthermore, `infrastructure_alerts` currently lacks a `workspace_id` column (`GET /api/alerts` is super-admin only) and deduplicates on `UNIQUE(fingerprint, starts_at)` **[T]**.
4. **No tile-to-investigation handoff.** `services/a2ui_pages/actions.py` permits only four module-page button events (`record_action`, `open_page`, `open_room`, `open_ticket`) and dashboards currently have no interactive tile actions **[T]**.

---

## 2. What exists today

| Capability | Current state (`main @ 045714ec4`) | Where |
|---|---|---|
| Dashboard A2UI 1.0 catalogue & validator | 16 components (`Stat`, `Chart`, `Table`, `List`, `Progress`, `Section`, etc.); `checked_page()` validates envelope, catalogue rules, tree, kind, and `a2ui-core` `MessageProcessor` | `orchestrator/services/a2ui_pages/catalogue.py`, `document.py` **[T]** |
| Dashboard feeds & scheduler | `KINDS = ("automatos", "module", "tool")`; `DASHBOARD_FEEDS_TICK_SECONDS=60`, `DASHBOARD_FEED_MIN_SECONDS=300`, `EVERY_DEFAULT_SECONDS=3600`; `DashboardFeedsScheduler` claims due rows in `dashboard_feed_values` | `orchestrator/services/dashboards/feeds/definition.py`, `feed_scheduler.py`, `config.py:2638-2646`, `core/models/dashboards.py` **[T]** |
| Live read & `/data` delta refresh | `GET /api/dashboards/{id}` returns `createSurface` with `dataModel`; `GET /api/dashboards/{id}/data` returns one A2UI 1.0 `updateDataModel` message for `/feeds`; `@a2ui/react` `PageSurface` applies `data` updates in place | `orchestrator/api/dashboards.py`, `services/dashboards/live.py`, `frontend/components/dashboards/tiles/live-surface.tsx` **[T]** |
| D7 authoring privacy boundary | Auto never sees raw feed values — `platform_list_dashboard_sources` and `POST /api/dashboards/feeds/try` expose schema/outlines only | `orchestrator/services/dashboards/feeds/sources.py`, `feed_run.py` **[T]** |
| AlertManager ingest & `infrastructure_alerts` | `POST /api/alerts/ingest` verifies `ALERT_INGEST_TOKEN` and upserts by `UNIQUE(fingerprint, starts_at)`; `GET /api/alerts` requires `require_super_admin`; table has no `workspace_id` column | `orchestrator/core/monitoring/automatos_alerts.py` **[T]** |
| Loki query proxy | `GET /api/logs/query` proxies platform Loki with super-admin guard and input validation | `orchestrator/main.py:1269-1275` **[T]** |
| Outbound SSRF / private allowlist | Pinned HTTP egress + explicit `OUTBOUND_PRIVATE_ALLOW` for operator-approved private endpoints | `PRD-240`, `PRD-282` **[T]** |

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
1. **Workspace-scoped read-only Telemetry Datasources:** Add a `telemetry_datasources` table and `source.kind = "datasource"` feed kind supporting Prometheus (PromQL) and Loki (LogQL) in Wave 1, with pluggable adapter interface for ClickHouse, TimescaleDB, CloudWatch, Azure Log Analytics (KQL), and Datadog in subsequent waves / Enterprise (`ENT-020`).
2. **Fail-closed tenant isolation & D7 preservation:** Enforce mandatory workspace/namespace label selectors on every PromQL vector selector and LogQL stream selector via a real parser (never string regexes), respect `PRD-240`/`PRD-282` outbound egress policy, and preserve `PRD-300` D7 (Auto sees only metric names, label keys, and field schemas — zero sample values or log lines).
3. **Viewer-gated live refresh & SSE A2UI 1.0 streaming:** Add `GET /api/dashboards/{id}/stream` pushing standard A2UI 1.0 `updateDataModel` SSE frames with 1-to-N fan-out, `Last-Event-ID` replay, 30s grace-period idle shutdown (zero idle query cost when unviewed and no alerts attached), and multi-replica Redis Pub/Sub (falling back to in-memory / Postgres `LISTEN/NOTIFY` on `:lite` per `PRD-305`).
4. **Feed-level thresholds & closed-loop alerts:** Add optional `thresholds` (visual bands/lines on `Stat` and `Chart`) and `alert` rules (`op`, `value`, `for_seconds`, `cooldown_seconds`, `severity`, `on_fire`, `token_budget_cap`) evaluated on a persistent `ok -> pending -> firing -> resolved` state machine, routing breaches into workspace-scoped `infrastructure_alerts` and idempotent investigation tasks / War Rooms.
5. **Bounded `LogTable` visual & scoped `investigate_tile` handoff:** Render structured log streams cleanly in Studio (reusing or extending `Table`) and add a single closed-list `investigate_tile` A2UI action that opens or reuses a scoped investigation task/chat/War Room with exact query, time window, and dashboard link.

### Non-Goals
- **Not a TSDB or log storage engine:** Automatos never ingests, retains, or indexes customer metrics or application logs as system of record; customers keep Prometheus/AMP, Loki, Azure Monitor, CloudWatch, Datadog, or ClickHouse.
- **Not a free-form Grafana panel editor or arbitrary JS plugin runtime:** Dashboards remain declarative A2UI 1.0 documents with zero client-executed functions (`PRD-300` §5.2).
- **No write-back to telemetry stores:** Every datasource adapter is strictly read-only (`GET` / read-only query APIs only).
- **No unbudgeted autonomous alert loops:** Alert-triggered agent runs are always bounded by `cooldown_seconds`, incident deduplication, and an explicit per-alert / per-workspace FinOps token budget cap (`PRD-307`).

---

## 5. Architecture & Technical Specification

### 5.1 Workspace-Scoped Telemetry Datasources (`telemetry_datasources`) **[I]**

New Alembic migration (single head, expand-only, mirrored in `init_test_db.py`):

| Column | Type | Notes |
|---|---|---|
| `id` | `UUID` PK | Referenced by feed `source.connection_id` |
| `workspace_id` | `UUID` FK → `workspaces.id` (`ON DELETE CASCADE`) | Strict workspace boundary; indexed |
| `name` | `VARCHAR(120)` | Workspace-unique display name |
| `engine` | `VARCHAR(32)` | Closed allowlist: `prometheus`, `loki` (Wave 1); `cloudwatch`, `azure_log_analytics`, `clickhouse`, `datadog` (extensible adapter registry) |
| `base_url` | `TEXT` | Validated via `PRD-240`/`PRD-282` SSRF + `OUTBOUND_PRIVATE_ALLOW` rules |
| `auth_mode` | `VARCHAR(32)` | `none`, `bearer`, `basic`, `aws_sigv4`, `azure_managed_identity`, `header` |
| `credential_encrypted` | `TEXT` nullable | Encrypted with `core/credentials/` workspace key (never returned in API responses) |
| `tenant_label` | `VARCHAR(64)` | Mandatory label key enforced on every query (e.g. `workspace` or `namespace`); required on multi-tenant / SaaS installs |
| `tenant_value` | `VARCHAR(128)` | Allowed label value(s) locked by workspace admin; never overridable by feed authors or Auto |
| `min_interval_seconds` | `INTEGER` | Optional connection-level floor (clamped above tier floor) |
| `is_enabled` | `BOOLEAN` | Default `true`; disabling pauses feeds without deleting definitions |
| `created_by`, `created_at`, `updated_at` | Standard audit columns | Manager-only (`workspace:manage`) CRUD |

**API Routes (all workspace-scoped, `workspace:manage` for writes/test, `members:read` for redacted list):**
- `GET /api/dashboards/datasources` — list workspace connections (credentials redacted).
- `POST /api/dashboards/datasources` — create & validate URL/egress + optional connectivity test.
- `PATCH /api/dashboards/datasources/{id}` / `DELETE /api/dashboards/datasources/{id}` — update/delete (blocks or marks dependent feeds `not_connected`).
- `POST /api/dashboards/datasources/{id}/test` — runs read-only health/metadata probe.
- `GET /api/dashboards/sources` (existing `PRD-300` endpoint) — adds `"datasources": [{"connection_id", "name", "engine", "label"}]`; with `?datasource=<id>` returns **D7 metadata-only outline** (`metric_names`, `label_keys`, `supported_shapes`, `values_hidden: true`).

### 5.2 Feed Source Kind `"datasource"` & Fail-Closed Query Enforcer **[I]**

Extend `services/dashboards/feeds/definition.py`:
- `KINDS = ("automatos", "module", "tool", "datasource")`.
- Source schema:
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
- **Fail-closed PromQL & LogQL tenant label enforcer (`services/dashboards/telemetry/label_enforcer.py`):**
  - Parses query grammar cleanly (handling PromQL aggregators before `by`/`without`, bracketed range/subquery durations `[2m:10s]`, nested functions, binary `and`/`or`/`unless`, and LogQL pipelines).
  - Injects `<tenant_label>="<tenant_value>"` into **every** vector selector (PromQL) and **every** stream selector (LogQL).
  - Rejects fail-closed (`QueryScopeRefused` → HTTP 422 on save/try, `status="failed"` on tick): any attempt to supply a different/regex/negated matcher on `tenant_label`, comments `#`, `label_replace`/`label_join`, LogQL `| label_format <tenant_label>=...`, unbalanced quotes/delimiters, or zero-selector queries.
  - Hard bounds on `range_seconds` (max 7 days), `step_seconds` (min `max(5, range_seconds // 300)` so charts stay ≤300 points), `limit` (max 200 log rows), and upstream HTTP timeout (`config.DASHBOARD_TELEMETRY_TIMEOUT_SECONDS`, default `10s`).
  - **Production parser upgrade path (D2):** Ship the hardened recursive-descent PromQL/LogQL parser for Wave 1 with an explicit adapter hook to delegate to `prom-label-proxy` / official Go PromQL parser sidecar on Enterprise clusters (`ENT-020`).

### 5.3 Viewer-Gated Fast Intervals & SSE `updateDataModel` Streaming **[I]**

- **Tier-aware minimum intervals (`config.py`):**
  - `DASHBOARD_TELEMETRY_MIN_SECONDS_LOCAL = 10` (self-hosted / Enterprise / `:lite`)
  - `DASHBOARD_TELEMETRY_MIN_SECONDS_SAAS = 60` (SaaS default; configurable per plan tier)
  - `DASHBOARD_STREAM_GRACE_SECONDS = 30` (idle shutdown grace period after last viewer disconnects)
  - `DASHBOARD_LIVE_FEEDS_PER_WORKSPACE = 25` (cap on active fast-interval telemetry feeds per workspace)
- **SSE Endpoint:** `GET /api/dashboards/{dashboard_id}/stream`
  - Enforces the exact same auth, `DASHBOARDS_ENABLED`, `members:read`, and dashboard `audience` gates as `GET /api/dashboards/{id}/data` (returning identical 404 on unauthorized/foreign dashboard).
  - Supports `Last-Event-ID` header for immediate cached snapshot replay on reconnect, heartbeat comment frames every 20s (`: keepalive\n\n`), and `text/event-stream` (`Cache-Control: no-cache`, `X-Accel-Buffering: no`).
  - **1-to-N fan-out & zero idle cost:**
    - Single-node / `:lite` (`REDIS_URL == ""`): in-process `ViewerGatedDashboardHub` (proven in `d3814e688`).
    - Multi-replica / Redis-enabled: Redis lease key `dash:viewers:{ws}:{dash}` (TTL = `grace_seconds`, refreshed on viewer heartbeat) + Redis Pub/Sub channel `dash:stream:{ws}:{dash}` + distributed lock so **N tabs across M backend pods execute exactly 1 upstream TSDB query per tick**, and 0 queries execute once all viewer leases expire (unless `has_alert_rules=True`).
- **Frontend (`frontend/hooks/use-dashboard-stream.ts` + `open-dashboard.tsx`):**
  - Dashboards with `datasource` feeds automatically upgrade from timer polling to `EventSource` against `/api/dashboards/{id}/stream` (with exponential backoff reconnect and automatic fallback to `/data` polling if SSE is blocked by a corporate proxy).
  - Feeds incoming `updateDataModel` payloads directly into the existing `<PageSurface data={data} />` — zero changes needed to `@a2ui/react` (`p95 = 2.32ms`, `remounted = false` proven in **[S]**).

### 5.4 Threshold Evaluation, Workspace-Scoped `infrastructure_alerts` & Closed-Loop Handoff **[I]**

1. **Schema extensions (single Alembic migration):**
   - `dashboard_feed_values`: add nullable `alert_status` (`VARCHAR(16)` — `ok`/`pending`/`firing`/`resolved`), `alert_pending_since` (`TIMESTAMPTZ`), `alert_last_fired_at` (`TIMESTAMPTZ`), `alert_clean_ticks` (`INTEGER`, default `0`), `alert_active_task_id` (`INTEGER` nullable FK → `board_tasks.id` `ON DELETE SET NULL`).
   - `infrastructure_alerts`: add nullable `workspace_id` (`UUID` FK → `workspaces.id` `ON DELETE CASCADE`) + composite index `(workspace_id, status, created_at DESC)`. Update `GET /api/alerts` so super-admins see all alerts and workspace managers (`workspace:manage`) can query `GET /api/workspaces/current/alerts` scoped strictly to `workspace_id = ctx.workspace_id`.
2. **State machine (`services/dashboards/telemetry/threshold_alerts.py`):**
   - Runs at the end of every scheduled telemetry feed evaluation (inside `DashboardFeedsScheduler` / alert tick worker under `FOR UPDATE SKIP LOCKED`, safe across replicas).
   - Transitions: `ok -> pending` (on breach) -> `firing` (once `elapsed >= for_seconds` and outside `cooldown_seconds`) -> `resolved` (once `resolve_ticks` consecutive clean ticks occur; default `2`).
   - **Critical resolve invariant (proven in **[S]**):** Both `"firing"` and `"resolved"` `AlertManagerPayload` upserts **must** carry the exact original `startsAt = alert_last_fired_at` so `ON CONFLICT (fingerprint, starts_at)` updates the single row cleanly without inserting duplicates.
   - Fingerprint hashes `sha256("{workspace_id}:{dashboard_id}:{feed_key}:{op}:{value}")[:16]` so workspaces never collide.
3. **Closed-loop `on_fire` actions & FinOps guardrails:**
   - `notify`: creates workspace in-app notification (linking to `/dashboards/{id}`).
   - `create_task`: idempotently creates or reuses an open `BoardTask` (`source_type="alert"`, `source_id=fingerprint`) carrying structured `planning_data.alert_handoff` (`query`, `observed_value`, `threshold`, `window_start`, `window_end`, `dashboard_url`, `token_budget_cap`).
   - `open_war_room`: opens or reuses a scoped incident room / War Room (when `ROOMS_ENABLED` and War Room module are enabled; degrades cleanly to `create_task` otherwise).
   - **D7 + FinOps guardrail:** The alert handoff carries **only** the aggregate breach figure, threshold, query definition, and time window — never raw log dumps. Any agent dispatched from an alert runs under the rule's `token_budget_cap` (clamped by workspace alert-investigation budget under `PRD-307`) and uses explicitly permissioned read-only tools with full audit logging.
4. **A2UI visual thresholds & `investigate_tile` action:**
   - Extend `Stat` and `Chart` catalogue schemas (`services/a2ui_pages/catalogue.py`) with optional literal `thresholds: {warn?: number, critical?: number}` so tiles draw warning/critical status badges and horizontal threshold reference lines using existing theme tokens (`--warn-ink`, `--destructive`).
   - Add `investigate_tile` (`{"feed": "<feed_key>"}`) to `BUTTON_EVENTS` (`services/a2ui_pages/actions.py`) as the single read-safe dashboard action. Clicking "Investigate spike" calls `POST /api/dashboards/{id}/tiles/{feed_key}/investigate` (`members:write` / `tasks:write`), which calls `open_or_reuse_tile_investigation` (idempotent — reuses any already-open alert incident for that feed).

---

## 6. Phased Delivery Plan

| Wave | Scope | Key Deliverables & Exit Gate |
|---|---|---|
| **Wave 1 — Workspace Datasources & Query Enforcer** | `telemetry_datasources` migration + CRUD API + PromQL/LogQL AST label enforcer + Prometheus/Loki read-only adapters + D7 metadata outlines in `/api/dashboards/sources` | `>=20` adversarial cross-workspace bypass tests passing (`0` leaks), live Prometheus+Loki CI/local integration test, `a2ui-core` `checked_page` passing, SSRF/egress tests green |
| **Wave 2 — Live SSE Streaming & Viewer Gating** | `GET /api/dashboards/{id}/stream`, single-node + Redis multi-replica fan-out hub, 30s grace shutdown, frontend `useDashboardStream` hook with polling fallback, `LogTable` compact formatting | 5-tab fan-out = 1x query test, 0-query post-disconnect test, 180-frame `@a2ui/react` soak (`p95 < 250ms`, `remounted=false`), proxy fallback test |
| **Wave 3 — Threshold Engine & Workspace Alerts** | `dashboard_feed_values` alert state columns + `infrastructure_alerts.workspace_id` migration, anti-flap evaluator in `feed_scheduler.py`, `startsAt`-preserving resolve upserts, `GET /api/workspaces/current/alerts`, visual threshold lines/badges on `Stat`/`Chart` | Flap suppression, sustained cooldown dedupe, single-row `COUNT(*)=1` resolve, cross-workspace alert isolation tests |
| **Wave 4 — Closed-Loop Agent Handoff & `investigate_tile`** | `on_fire` (`notify` / `create_task` / `open_war_room`), `POST /api/dashboards/{id}/tiles/{feed_key}/investigate`, `PRD-307` alert-investigation budget cap enforcement, Studio "Investigate spike" button & alert badge | Idempotent task/room reuse test, D7 zero-raw-log-in-handoff assertion, budget cap enforcement test, full end-to-end local Prometheus fault-injection test |

---

## 7. Security, Privacy & Multi-Tenant Invariants

1. **Tenant isolation fails closed:** Every PromQL/LogQL query must select at least one series/stream and carry the connection's locked `tenant_label="tenant_value"` on every selector. Any parse ambiguity, unsupported function (`label_replace`, `label_join`), or override attempt is refused before network egress.
2. **Outbound SSRF & private-network safety:** Datasource `base_url` validation reuses `PRD-240`/`PRD-282` pinned HTTP + `OUTBOUND_PRIVATE_ALLOW` (preventing metadata-service `169.254.169.254` or unintended internal-host probing).
3. **PRD-300 D7 preserved:** Auto never sees raw metric values or raw log lines during dashboard authoring/editing — only scoped metric names, label keys, and shapes.
4. **No secret leakage:** Datasource credentials are stored encrypted via `core/credentials/`, redacted in all API/MCP responses, and upstream provider error strings are logged server-side only (never echoed to users or models).
5. **RBAC boundaries (`PRD-304`):** Only workspace managers (`workspace:manage`) can create/edit/delete datasources, author alert rules, or manage workspace alerts. Viewers (`members:read`) can view permitted dashboards and receive live SSE updates; `investigate_tile` requires `tasks:write` (editors/admins/owners — viewers cannot trigger agent runs).

---

## 8. Acceptance & Verification Plan

- **Unit & Security Suite:** ≥20 adversarial PromQL/LogQL tenant-escape cases; SSRF & credential redaction tests; RBAC role-matrix tests (`viewer`, `editor`, `admin`, `owner`, cross-workspace 404).
- **Live Local Stack Integration (`$0`):** Local `prom/prometheus` + `grafana/loki` + Postgres proving multi-tenant isolation (`ws-alpha` vs `ws-beta`), 5-tab fan-out deduplication, idle shutdown, and synthetic fault injection (`ok -> pending -> firing -> resolved`) with `COUNT(*) == 1` on `infrastructure_alerts`.
- **Frontend Soak & Regression:** Unmocked `@a2ui/react` `PageSurface` 180-frame live soak (`p95 < 250ms`, `remounted=false`, flat post-GC heap), SSE reconnect & polling fallback tests, and threshold band/line visual snapshot tests.
- **Migration & Schema Parity:** Alembic `upgrade head` + `downgrade` + `init_test_db.py` parity + `Schema-drift check` green.

---

## 9. Decisions Requiring Owner Sign-Off (`[?]`)

| ID | Decision | Recommendation | Status |
|---|---|---|---|
| **D1** | Never build an Automatos-owned TSDB/log storage engine; read customer stores only | **Adopt** — preserves low operational overhead and differentiates on the agentic loop rather than storage | `[?]` |
| **D2** | PromQL/LogQL tenant enforcer implementation | **Adopt** — hardened stdlib recursive-descent parser in Core Wave 1, with pluggable `prom-label-proxy` / AST sidecar hook for Enterprise (`ENT-020`) | `[?]` |
| **D3** | Minimum refresh interval floors by tier | **Adopt** — `10s` on local/self-hosted/Enterprise (viewer-active only), `60s` on SaaS, `30s` grace shutdown | `[?]` |
| **D4** | Live push transport | **Adopt** — SSE (`GET /api/dashboards/{id}/stream`) emitting standard A2UI 1.0 `updateDataModel` frames, backed by Redis Pub/Sub (in-memory on `:lite`), with automatic `/data` polling fallback | `[?]` |
| **D5** | Log display component in A2UI catalogue | **Adopt** — extend existing `Table` with a compact log-row presentation mode (severity badge + monospace message) in Wave 2 before introducing a separate `LogStream` component | `[?]` |
| **D6** | `infrastructure_alerts` multi-tenancy | **Adopt** — add nullable `workspace_id` column + workspace-scoped fingerprint hash and `GET /api/workspaces/current/alerts` (`workspace:manage`) | `[?]` |
| **D7** | Alert resolve deduplication invariant | **Adopt** — persist `alert_last_fired_at` in `dashboard_feed_values` and send exact original `startsAt` on `"resolved"` upserts | `[?]` |
| **D8** | D7 raw-data boundary on alert handoff | **Adopt** — alert handoff carries aggregate metric, threshold, query, and window only; investigator agents fetch logs only via audited read-only tools | `[?]` |
| **D9** | Alert-triggered FinOps budget guardrail | **Adopt** — mandatory `token_budget_cap` on every alert rule (default `25,000` tokens) clamped by workspace monthly alert budget (`PRD-307`) | `[?]` |
| **D10** | `investigate_tile` permission boundary | **Adopt** — require `tasks:write` (editors/admins/owners); viewers see alert state but cannot spawn agent runs; reuse open incident by fingerprint | `[?]` |
| **D11** | Wave 1 engine scope | **Adopt** — Prometheus (PromQL) and Loki (LogQL) in Wave 1; CloudWatch, Azure Log Analytics (KQL), ClickHouse, and Datadog in follow-up adapters / `ENT-020` | `[?]` |
| **D12** | Feature flag gating | **Adopt** — behind `DASHBOARDS_ENABLED` + `DASHBOARD_TELEMETRY_ENABLED` (default `false` until Wave 1–3 complete) | `[?]` |
