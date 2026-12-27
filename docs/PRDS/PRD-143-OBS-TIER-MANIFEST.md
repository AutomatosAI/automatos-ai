# PRD-143 — Observability-Tier Manifest (`super_admin_only`)

> **Status: PENDING SIGN-OFF — Gerard (PRD-143 Open Q1/Q2).**
> This is the human-readable source of truth for the `super_admin_only` tier.
> `orchestrator/tests/test_prd143_manifest_parity.py` enforces exact
> set-equality between this table and the live registry — adding or removing
> an su action without updating this file fails the suite.

The tier is locked to `system_role == 'super_admin'` (fail-closed, independent
of the autonomy dial). Every action NOT listed here is **operator** tier:
reachable by Auto at `autonomy=full` under gates-and-logs (PRD-140 hierarchy
checks, destructive backstop, Wave 4 audit + rollback, the human kill-switch),
not exclusion.

## super_admin_only actions (8)

| Action | Source | Why super-admin |
|---|---|---|
| `platform_query_loki_logs` | `orchestrator/modules/tools/discovery/actions_monitoring.py` | Obs read: centralized cross-service logs (Loki) expose platform internals across all tenants. |
| `platform_query_prometheus` | `orchestrator/modules/tools/discovery/actions_monitoring.py` | Obs read: raw PromQL over platform-wide metrics (uptime, error rates, DB, Redis). |
| `platform_get_logs` | `orchestrator/modules/tools/discovery/actions_monitoring.py` | Obs read: Railway deploy logs expose infrastructure internals. |
| `platform_list_services` | `orchestrator/modules/tools/discovery/actions_monitoring.py` | Obs read: the Railway service inventory is deployment topology. |
| `platform_get_system_health` | `orchestrator/modules/tools/discovery/actions_workspace.py` | Obs read: host-level health (CPU/memory/disk, DB, Redis, RAG) is platform internals. |
| `platform_set_autonomy_level` | `orchestrator/modules/tools/discovery/actions_autonomy.py` | Oversight control: the kill-switch dial stays HUMAN — Auto must never raise its own autonomy. |
| `platform_list_system_settings` | `orchestrator/modules/tools/discovery/actions_workspace.py` | Oversight read: the install's own settings are not a workspace's, so only the platform operator lists them, as only the operator changes them. |
| `platform_update_system_setting` | `orchestrator/modules/tools/discovery/actions_workspace.py` | Oversight control: system settings are platform-wide (every tenant's), so only the platform operator changes them (F147, 25 Sep). |

`platform_get_alerts` moved to workspace `admin_only` (Issue #2199): `handlers_monitoring.py:get_alerts`
strictly scopes by `workspace_id`, matching `GET /api/workspaces/current/alerts`, and remains excluded
from server keys in `core/security/server_key_excluded.py`.

`platform_get_autonomy_level` (read-only) stays **operator** — Auto may read
its own dial, never set it.

---

## Locked obs/analytics HTTP routers (11)

Router-wide `require_super_admin` (`orchestrator/core/auth/super_admin.py`) —
every endpoint on these routers returns **403 "Super admin only"** for any
principal that is not literally `system_role == 'super_admin'`, including
workspace admins/owners and API keys (`system_role='admin'`). The dashboards
backed by these routers 403 for non-super-admins — the ACCEPTED Rev 2
consequence (PRD-143 Open Q4).

### Batch 1 (S6)

| Router | Prefix |
|---|---|
| `orchestrator/api/analytics.py` | `/analytics` |
| `orchestrator/api/analytics_api.py` | `/api/analytics` |
| `orchestrator/api/analytics_real.py` | `/api/analytics` |
| `orchestrator/api/analytics_charts.py` | `/api/analytics/charts` |

### Unlocked on 2026-09-16 — `orchestrator/api/heartbeat.py` carries two tiers per route

Not in the table above: the router no longer carries the lock. Its observability
routes — `GET /api/heartbeat/status` (every scheduler job across all workspaces),
`GET /analytics`, `POST /orchestrator/run`, `GET /orchestrator/history` — keep
`require_super_admin`, declared per route. The per-agent heartbeat routes
(`/agents/{id}/config|last|run|history`, `/workspace`, `/{id}/toggle`,
`/{id}/executions`) are an ordinary agent setting, gated on the workspace matrix
(`agents:read` / `agents:update` / `agents:execute`) exactly like editing the
agent. `tests/test_heartbeat_routes_workspace_gate.py` pins that router's full
route table (every route carries exactly one of the two gates);
`tests/test_prd143_boundary_sweep.py` parses only the table rows above, so this
note does not re-lock it.

### Batch 2 (S7)

| Router | Prefix |
|---|---|
| `orchestrator/api/llm_analytics.py` (`router` + `admin_router`) | `/api/analytics/llm`, `/api/admin/analytics` |
| `orchestrator/api/memory_stats.py` | `/api/v1/memory` |
| `orchestrator/api/statistics.py` | `/api/system` |
| `orchestrator/api/composio_analytics.py` | `/api/analytics/composio` |
| `orchestrator/api/database_analytics.py` | `/api/database/analytics` |
| `orchestrator/api/execution_history.py` | `/api/execution-history` |
| `orchestrator/api/reports.py` | `/api/reports` |

### Relaxed to own-workspace admin — `orchestrator/api/kpi_api.py`

Not in the table above: every endpoint in `kpi_api.py` (`/api/kpi/cost-tracker`,
`/api/kpi/agent-performance`, `/api/kpi/playbook-metrics`, `/api/kpi/approval-gates`,
`/api/kpi/decisions-needed`, `/api/kpi/roi-summary`) is a read-only GET strictly filtered by
`ctx.workspace_id` backing Command Centre dashboard widgets (including the
default-visible Cost Tracker) and the Costs page. Like `analytics_real.py` (`ws_router`) and
`llm_analytics.py` (`router`), it carries router-wide `require_workspace_admin`
so workspace owners/admins across Clerk, Enterprise OIDC sessions, and paired
devices can read their own workspace's KPIs while plain members and API-key
principals remain 403 (`test_prd143_obs_routers_batch2.py`).

Prefix-collision notes for sign-off (Open Q1):

- `/api/v1/memory` is shared with `api/memory.py` (NOT locked). `memory_stats`
  is mounted first (`main.py:975`), so its routes — including `GET /health`,
  `POST /consolidate`, `DELETE /{memory_id}`, which shadow identical
  `api/memory.py` routes — are now su-locked. The shadowing itself predates
  this PRD; the lock changes who can reach the winning handler.
- `/api/system` is shared with `api/system.py` (NOT locked, mounted first at
  `main.py:974`). `api/system.py`'s routes (incl. `GET /metrics`) keep serving
  all authenticated users; only `statistics.py`'s route set is locked.
- `llm_analytics.py`'s scattered per-route admin checks (`_is_admin` /
  `_assert_admin` + bootstrap bypass) were deleted — superseded by the
  router-wide lock (they would otherwise 403 the super admin himself, since
  they tested `system_role == 'admin'`).
