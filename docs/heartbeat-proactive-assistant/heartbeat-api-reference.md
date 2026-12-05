# Heartbeat API Reference

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [frontend/app/sign-in/[[...rest]]/page.tsx](frontend/app/sign-in/[[...rest]]/page.tsx)
- [frontend/app/sign-up/[[...rest]]/page.tsx](frontend/app/sign-up/[[...rest]]/page.tsx)
- [frontend/app/tools/callback/page.tsx](frontend/app/tools/callback/page.tsx)
- [frontend/components/__tests__/prd175-auth-edition.test.tsx](frontend/components/__tests__/prd175-auth-edition.test.tsx)
- [frontend/components/activity/board/board-card.tsx](frontend/components/activity/board/board-card.tsx)
- [frontend/components/activity/board/board-column.tsx](frontend/components/activity/board/board-column.tsx)
- [frontend/components/activity/board/board-task-viewer.tsx](frontend/components/activity/board/board-task-viewer.tsx)
- [frontend/components/activity/board/board-view.tsx](frontend/components/activity/board/board-view.tsx)
- [frontend/components/activity/board/index.ts](frontend/components/activity/board/index.ts)
- [frontend/components/auth/sign-up-form.tsx](frontend/components/auth/sign-up-form.tsx)
- [frontend/components/command-center/__tests__/calendar-actions.test.ts](frontend/components/command-center/__tests__/calendar-actions.test.ts)
- [frontend/components/command-center/__tests__/calendar-tab-feed.test.tsx](frontend/components/command-center/__tests__/calendar-tab-feed.test.tsx)
- [frontend/components/command-center/__tests__/calendar-tab-scope.test.tsx](frontend/components/command-center/__tests__/calendar-tab-scope.test.tsx)
- [frontend/components/command-center/board-tab.tsx](frontend/components/command-center/board-tab.tsx)
- [frontend/components/command-center/calendar-actions.ts](frontend/components/command-center/calendar-actions.ts)
- [frontend/components/local-auth-provider.tsx](frontend/components/local-auth-provider.tsx)
- [frontend/hooks/use-board-tasks.ts](frontend/hooks/use-board-tasks.ts)
- [frontend/hooks/use-heartbeats-api.ts](frontend/hooks/use-heartbeats-api.ts)
- [frontend/lib/auth-edition.ts](frontend/lib/auth-edition.ts)
- [frontend/types/board.ts](frontend/types/board.ts)
- [orchestrator/api/board_tasks.py](orchestrator/api/board_tasks.py)
- [orchestrator/api/heartbeat.py](orchestrator/api/heartbeat.py)
- [orchestrator/channels/discord_adapter.py](orchestrator/channels/discord_adapter.py)
- [orchestrator/channels/slack_adapter.py](orchestrator/channels/slack_adapter.py)
- [orchestrator/core/composio/entity_manager.py](orchestrator/core/composio/entity_manager.py)
- [orchestrator/services/orchestration_board_bridge.py](orchestrator/services/orchestration_board_bridge.py)
- [orchestrator/tests/test_prd175_auth_edition.py](orchestrator/tests/test_prd175_auth_edition.py)

</details>



This page documents the API endpoints, schemas, and client-side React Query integration for the Heartbeat subsystem (`/api/heartbeat`), which manages scheduled proactive checks for agents and the orchestrator.

For architectural details on how heartbeats are scheduled via APScheduler, see [Heartbeat Architecture]() (Section 11.1). For orchestrator and agent background execution loops, see [Orchestrator Heartbeat]() (Section 11.2) and [Agent Heartbeat]() (Section 11.3).

---

## 1. Overview & Authentication

The Heartbeat REST API exposes endpoints under the `/api/heartbeat` prefix [orchestrator/api/heartbeat.py:28-32](). Every route is authenticated via `get_request_context_hybrid`, and since 2026-09-16 the router carries two gate tiers, declared per route: the per-agent routes (`/agents/{id}/config|last|run|history`, `/workspace`, `/{id}/toggle`, `/{id}/executions`) are an ordinary agent setting, gated on the workspace permission matrix like editing the agent (`require_workspace_permission`: `agents:read` to see, `agents:update` to change, `agents:execute` to fire); the orchestrator heartbeat's `POST /orchestrator/run` and `GET /orchestrator/history` are a workspace setting, gated like saving it (`workspace:manage`: owners and admins, PRD-293 D28); and the observability routes (`GET /status`, `GET /analytics`) keep the PRD-143 super-admin lock (`require_super_admin`). A `webhook_url` is refused at save time when it points into a private, loopback, link-local or metadata range or a denylisted host, and the delivery re-checks and pins the address at send time.

Sources: [orchestrator/api/heartbeat.py:20-32]()

---

## 2. Agent Heartbeat Configuration & Results

Agents maintain individual heartbeat configurations embedded within their `configuration` JSON column (`configuration['heartbeat']`) [orchestrator/api/heartbeat.py:73-91]().

### Endpoints
- **`GET /api/heartbeat/agents/{agent_id}/config`** (`get_agent_heartbeat_config`): Retrieves the active heartbeat configuration (enabled state, interval, active hours, prompt, auto-act flags, and reporting targets) for a specific agent after verifying workspace ownership [orchestrator/api/heartbeat.py:64-91]().
- **`PUT /api/heartbeat/agents/{agent_id}/config`** (`save_agent_heartbeat_config`): Validates against `HeartbeatConfigPayload`, updates `agent.configuration.heartbeat`, and calls `HeartbeatService.schedule_agent_heartbeat()` or `unschedule_heartbeat()` depending on the `enabled` boolean [orchestrator/api/heartbeat.py:37-48, 94-132]().
- **`GET /api/heartbeat/agents/{agent_id}/last`** (`get_agent_last_heartbeat`): Queries the `heartbeat_results` table for the most recent execution record where `source_type = 'agent'` and `source_id = :agent_id` [orchestrator/api/heartbeat.py:135-166]().

### API to Code Entity Map
```mermaid
graph TB
    subgraph "Agent_Heartbeat_Routes"
        GET_CFG["GET /agents/{agent_id}/config<br/>get_agent_heartbeat_config"]
        PUT_CFG["PUT /agents/{agent_id}/config<br/>save_agent_heartbeat_config"]
        GET_LAST["GET /agents/{agent_id}/last<br/>get_agent_last_heartbeat"]
    end

    subgraph "Services_and_Models"
        HBS["HeartbeatService<br/>schedule_agent_heartbeat()<br/>unschedule_heartbeat"]
        AgentModel[("Agent Table<br/>configuration['heartbeat']")]
        HBResults[("heartbeat_results Table<br/>source_type='agent'")]
    end

    GET_CFG --> AgentModel
    PUT_CFG --> AgentModel
    PUT_CFG --> HBS
    GET_LAST --> HBResults
```
Sources: [orchestrator/api/heartbeat.py:64-166](), [orchestrator/services/heartbeat_service.py:120-131]()

---

## 3. Orchestrator Heartbeat Endpoints

The orchestrator heartbeat manages system-wide checks and proactive orchestration sweeps.

### Endpoints
- **`POST /api/heartbeat/orchestrator/run`** (`run_orchestrator_heartbeat`): Triggers an immediate orchestrator heartbeat tick in the caller's workspace via `HeartbeatService.run_orchestrator_heartbeat()`, which reads the saved heartbeat block. Workspace owners and admins (`workspace:manage`) may call it. It is held to its own rate limit of the workspace, `heartbeat_run_now` (3 runs every 300 seconds by default, `core/security/rate_limiter.py`; overridable by `RATE_LIMIT_HEARTBEAT_RUN_NOW_MAX` and `RATE_LIMIT_HEARTBEAT_RUN_NOW_WINDOW_SECONDS`); a run past it answers 429 with a message that names the limit and a `Retry-After` header. The count is kept in Redis; when Redis cannot be reached the run goes through and the server logs an error.
- **`GET /api/heartbeat/orchestrator/history`** (`get_orchestrator_heartbeat_history`): The caller's workspace's recent orchestrator heartbeat results, newest first, as `{results, total}`, up to `limit` (1 to 100). Gated like Run now (`workspace:manage`).

### Schedule

The orchestrator heartbeat's settings live in `workspaces.settings.orchestrator.heartbeat` and are saved through `PUT /api/workspaces/current/orchestrator`. Each enabled block has one `orch_hb_<workspace id>` job on the process that runs the scheduler. The leader's reconcile tick (`services/schedule_reconcile.py`, every minute) adds, re-adds and removes those jobs from the saved blocks, so a saved change, a switch-off included, applies within about a minute; the save also applies it at once when the process that served it runs the scheduler. A job carries only its workspace id: each fire reads the block as saved at that moment (`services/heartbeats/orchestrator_schedule.py`).

Reports go where Notifications sends "Heartbeat complete". The block has no channel field of its own; a `notification_channel` an older client sends is stored as sent and read by nothing.

Sources: [orchestrator/api/heartbeat.py:171-192]()

---

## 4. Frontend Hooks & React Query Integration

The frontend interacts with the heartbeat API through typed React Query hooks defined in `frontend/hooks/use-heartbeats-api.ts`.

### Key Hooks
- **`useHeartbeats()`**: Fetches all heartbeat configurations for the current workspace from `/api/heartbeat/workspace` [frontend/hooks/use-heartbeats-api.ts:81-88]().
- **`useHeartbeatExecutions(heartbeatId)`**: Retrieves execution history for a specific agent heartbeat from `/api/heartbeat/{heartbeatId}/executions` [frontend/hooks/use-heartbeats-api.ts:94-107]().
- **`useToggleHeartbeat()`**: Issues a `PATCH` request to `/api/heartbeat/{heartbeatId}/toggle` to pause or resume routine schedules [frontend/hooks/use-heartbeats-api.ts:115-136]().
- **`useOrchestratorHeartbeatHistory(limit)`**: Fetches orchestrator history entries (`{results, total}`) via `/api/heartbeat/orchestrator/history` [frontend/hooks/use-heartbeats-api.ts:161-171](). Settings > Orchestrator reads the same route in `useOrchestratorHeartbeatRun` (`frontend/components/settings/use-orchestrator-settings.ts`) and shows its first result.
- **`useRunOrchestratorHeartbeat()`**: Sends a `POST` request to `/api/heartbeat/orchestrator/run` to execute an on-demand orchestrator tick [frontend/hooks/use-heartbeats-api.ts:176-193]().

### Frontend-to-Backend Execution Flow
```mermaid
sequenceDiagram
    participant UI as "React Component<br/>use-heartbeats-api.ts"
    participant API as "FastAPI Router<br/>orchestrator/api/heartbeat.py"
    participant HBS as "HeartbeatService"
    participant DB as "PostgreSQL Database"

    UI->>API: POST /api/heartbeat/orchestrator/run
    API->>HBS: run_orchestrator_heartbeat(workspace_id)
    HBS->>DB: Query state & record heartbeat run
    DB-->>HBS: Commit results
    HBS-->>API: Return execution findings
    API-->>UI: JSON Result Response
```
Sources: [frontend/hooks/use-heartbeats-api.ts:176-193](), [orchestrator/api/heartbeat.py:171-184]()

---