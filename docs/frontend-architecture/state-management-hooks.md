# State Management & Hooks

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [frontend/components/agents/page/README.md](frontend/components/agents/page/README.md)
- [frontend/components/agents/page/draft/settings-draft.tsx](frontend/components/agents/page/draft/settings-draft.tsx)
- [frontend/components/agents/page/draft/draft-registry.tsx](frontend/components/agents/page/draft/draft-registry.tsx)
- [frontend/components/agents/agent-management.tsx](frontend/components/agents/agent-management.tsx)
- [frontend/components/agents/agent-roster.tsx](frontend/components/agents/agent-roster.tsx)
- [frontend/components/agents/roster/use-roster-data.ts](frontend/components/agents/roster/use-roster-data.ts)
- [frontend/components/agents/agent-skills.tsx](frontend/components/agents/agent-skills.tsx)
- [frontend/components/agents/create-skill-modal.tsx](frontend/components/agents/create-skill-modal.tsx)
- [frontend/components/agents/skill-configuration-modal.tsx](frontend/components/agents/skill-configuration-modal.tsx)
- [frontend/components/documents/document-management.tsx](frontend/components/documents/document-management.tsx)
- [frontend/components/tools/tools-dashboard.tsx](frontend/components/tools/tools-dashboard.tsx)
- [frontend/components/workflows/active-workflows-panel.tsx](frontend/components/workflows/active-workflows-panel.tsx)
- [frontend/components/workflows/workflow-management.tsx](frontend/components/workflows/workflow-management.tsx)
- [frontend/hooks/use-agent-api.ts](frontend/hooks/use-agent-api.ts)
- [frontend/lib/agent-constants.ts](frontend/lib/agent-constants.ts)
- [orchestrator/alembic/versions/add_job_title_to_agents.py](orchestrator/alembic/versions/add_job_title_to_agents.py)
- [orchestrator/api/agents.py](orchestrator/api/agents.py)

</details>



## Purpose and Scope

This page describes frontend state management in Automatos AI: React Query server-state hooks and query keys, workspace scoping with `wsScope()`, component-local state, cache invalidation, and optimistic updates. It also catalogs the visible agent-data hooks and shows how UI components consume them. [frontend/hooks/use-unified-analytics.ts:34-64](), [frontend/hooks/use-board-tasks.ts:50-181](), [frontend/hooks/use-agent-api.ts:63-175]()

Sources: [frontend/hooks/use-unified-analytics.ts:34-64](), [frontend/hooks/use-board-tasks.ts:50-181](), [frontend/hooks/use-agent-api.ts:63-175]()

---

## State Management Architecture

State is divided between server data managed by React Query and transient UI state managed in components. Domain hooks wrap API calls and define query-cache behavior; components combine these hooks with local state for selections, forms, filters, and modal visibility. Analytics and board-task query keys include workspace scope, while the agent query keys shown here are defined without an explicit `wsScope()` segment. [frontend/hooks/use-agent-api.ts:9-20](), [frontend/hooks/use-agent-api.ts:63-87](), [frontend/hooks/use-unified-analytics.ts:34-64](), [frontend/hooks/use-board-tasks.ts:50-54]()

### Diagram: State Layers and Code Entities

```mermaid
graph TB
    subgraph "ServerState"
        AnalyticsHook["useAnalyticsOverview"]
        BoardTaskHook["useBoardTasks"]
        AgentHook["useAgents"]
        AgentDetailHook["useAgent"]
    end

    subgraph "QueryKeyDefinitions"
        AnalyticsKeys["unifiedAnalyticsKeys"]
        BoardKeys["boardQueryKeys"]
        AgentKeys["agentQueryKeys"]
    end

    subgraph "UIComponents"
        AnalyticsPage["AnalyticsPage"]
        BoardView["BoardView"]
        AgentManagement["AgentManagement"]
        AgentPage["Agent page (/agents/id)"]
    end

    QueryClient["QueryClient"]
    ApiClient["apiClient"]

    AnalyticsPage --> AnalyticsHook
    BoardView --> BoardTaskHook
    AgentManagement --> AgentHook
    AgentPage --> AgentDetailHook

    AnalyticsHook --> AnalyticsKeys
    BoardTaskHook --> BoardKeys
    AgentHook --> AgentKeys
    AgentDetailHook --> AgentKeys

    AnalyticsKeys --> QueryClient
    BoardKeys --> QueryClient
    AgentKeys --> QueryClient

    AnalyticsHook --> ApiClient
    BoardTaskHook --> ApiClient
    AgentHook --> ApiClient
    AgentDetailHook --> ApiClient
```

Sources: [frontend/hooks/use-unified-analytics.ts:34-125](), [frontend/hooks/use-board-tasks.ts:50-181](), [frontend/hooks/use-agent-api.ts](), [frontend/components/agents/agent-management.tsx](), [frontend/components/agents/page/use-agent-page-data.ts]()

### Server State and UI State

| State category | Examples | Ownership |
|---|---|---|
| Server state | Agents, agent configuration, analytics metrics, and board tasks | React Query hooks and its query cache [frontend/hooks/use-agent-api.ts:89-175](), [frontend/hooks/use-board-tasks.ts:50-134]() |
| Component-local state | Filters, search, open dialogs, and the agent page's unsaved form values | React `useState`, the Roster's filter hook and the agent page's draft (`useSettingsDraft`, `useDraftPart`) [frontend/components/agents/roster/use-roster-filters.ts](), [frontend/components/agents/page/draft/settings-draft.tsx]() |
| Persistent UI preference | View mode per page | `useViewMode`, consumed by agent-management [frontend/components/agents/agent-management.tsx]() |

Sources: [frontend/hooks/use-agent-api.ts](), [frontend/hooks/use-board-tasks.ts:50-134](), [frontend/components/agents/agent-management.tsx](), [frontend/components/agents/page/draft/settings-draft.tsx]()

---

## React Query Hooks Catalog & Query Keys with `wsScope`

Domain hooks use query keys to identify cached results and associate them with query functions. For the analytics and board-task domains, workspace-aware key construction uses `wsScope()`; the available agent-hook excerpt defines `agentQueryKeys` without that helper. Do not assume all domains share identical workspace-key conventions. [frontend/hooks/use-unified-analytics.ts:34-64](), [frontend/hooks/use-board-tasks.ts:50-54](), [frontend/hooks/use-agent-api.ts:63-87]()

Sources: [frontend/hooks/use-unified-analytics.ts:34-64](), [frontend/hooks/use-board-tasks.ts:50-54](), [frontend/hooks/use-agent-api.ts:63-87]()

### Analytics Hooks

The analytics hook family defines `unifiedAnalyticsKeys`; its overview key includes the scope returned by `wsScope()` and a day-window parameter. `useAnalyticsOverview(days)` fetches several analytics datasets and uses a 60-second stale time. [frontend/hooks/use-unified-analytics.ts:34-43](), [frontend/hooks/use-unified-analytics.ts:68-125]()

| Hook or key | Role |
|---|---|
| `wsScope()` | Resolves the admin workspace override or returns `'own'` for the current workspace scope. [frontend/hooks/use-unified-analytics.ts:34-38]() |
| `unifiedAnalyticsKeys.overview(days)` | Builds an overview key containing the workspace scope and requested day window. [frontend/hooks/use-unified-analytics.ts:42-43]() |
| `useAnalyticsOverview(days)` | Loads overview metrics through parallel requests and applies a 60-second `staleTime`. [frontend/hooks/use-unified-analytics.ts:68-125]() |
| `useWorkflowAnalytics(days)` | Used by the workflow analytics UI to retrieve workflow metrics. [frontend/components/analytics/analytics-workflows.tsx:37]() |
| `useCostAnalyticsUnified(days)` | Used by the costs analytics UI to retrieve cost data. [frontend/components/analytics/analytics-costs.tsx:164]() |

Sources: [frontend/hooks/use-unified-analytics.ts:34-43](), [frontend/hooks/use-unified-analytics.ts:68-125](), [frontend/components/analytics/analytics-workflows.tsx:37](), [frontend/components/analytics/analytics-costs.tsx:164]()

### Board Task Hooks

Board-task hooks define shared query-key constructors and fetch task data for board views. `useBoardTasks(filters)` loads tasks and groups them into board columns; `useBoardTask(taskId)` supports retrieval of one task. `useUpdateTaskStatus()` implements optimistic status updates and rollback behavior. [frontend/hooks/use-board-tasks.ts:50-181]()

| Hook or key | Role |
|---|---|
| `boardQueryKeys` | Defines the board query-key family, including all tasks, filtered task lists, and an individual task. [frontend/hooks/use-board-tasks.ts:50-54]() |
| `useBoardTask(taskId)` | Fetches one task by ID. [frontend/hooks/use-board-tasks.ts:63-70]() |
| `useBoardTasks(filters)` | Fetches task data and groups the result into `BOARD_COLUMNS`. [frontend/hooks/use-board-tasks.ts:75-134]() |
| `useUpdateTaskStatus()` | Applies an optimistic task-status mutation, restores prior data on error, then invalidates board queries. [frontend/hooks/use-board-tasks.ts:139-181]() |

Sources: [frontend/hooks/use-board-tasks.ts:50-181]()

### Agent Hooks

`frontend/hooks/use-agent-api.ts` centralizes agent endpoint calls through `apiClient` and defines `agentQueryKeys`. The shown hook implementations also incorporate system-icon mappings into agent-list and single-agent query keys and returned data. [frontend/hooks/use-agent-api.ts:23-87](), [frontend/hooks/use-agent-api.ts:91-175]()

| Hook or key | Role and behavior |
|---|---|
| `agentQueryKeys.agents` | Base key for agent lists. [frontend/hooks/use-agent-api.ts:63-68]() |
| `agentQueryKeys.agent(id)` | Key for one agent; other keys cover stats, types, metrics, performance and the fleet. [frontend/hooks/use-agent-api.ts]() |
| `agentQueryKeys.agentSkills(agentId)` | Key for an agent’s skills. [frontend/hooks/use-agent-api.ts:78-80]() |
| `useAgents(options)` | Fetches up to 100 agents, incorporates sorted system-icon keys and the system-agent inclusion option into its query key, and maps icon data onto the returned agents. Automatic refetching is disabled; the result has a 30-second stale time. [frontend/hooks/use-agent-api.ts:94-125]() |
| `useAssignableAgents()` | Calls `useAgents()` with `includeWorkspaceSystem: true`, making it suitable for assignment pickers that should include workspace system agents. [frontend/hooks/use-agent-api.ts:128-136]() |
| `useAgent(agentId)` | Fetches a single agent when an ID is present, includes icon keys in the query key, and polls every 10 seconds. [frontend/hooks/use-agent-api.ts:138-156]() |
| `useAgentStats()` | Fetches agent statistics, polls every 30 seconds, and uses a 15-second stale time. No core screen reads it; the theme SDK's `useAgentStats` does. [frontend/hooks/use-agent-api.ts]() |
| `useAgentTypes()` | Fetches agent types with a five-minute stale time. [frontend/hooks/use-agent-api.ts]() |

The Roster (both styles) reads its agents through `useRosterData`: `useAgents`, the agents that cannot run (`useAgentsCannotRun`) and the pinned agents. It shows no number cards. The agent page reads one agent with `useAgent` and its model with `useAgentModelConfig`; its status control saves through `useUpdateAgentConfig`. [frontend/components/agents/roster/use-roster-data.ts](), [frontend/components/agents/page/use-agent-page-data.ts]()

### Diagram: Workspace Scope and Query-Key Resolution

```mermaid
graph TD
    Trigger["useAnalyticsOverview(days)"]
    ScopeFn["wsScope()"]
    Override["getAdminWorkspaceOverride()"]
    Fallback["own"]
    KeyGen["unifiedAnalyticsKeys.overview(days)"]
    Cache["QueryClient cache lookup"]
    Request["Analytics API requests"]

    Trigger --> ScopeFn
    ScopeFn --> Override
    Override --> KeyGen
    ScopeFn --> Fallback
    Fallback --> KeyGen
    KeyGen --> Cache
    Cache --> Request
```

Sources: [frontend/hooks/use-unified-analytics.ts:34-43](), [frontend/hooks/use-unified-analytics.ts:68-82]()

### Natural-Language Concepts Mapped to Code Entities

This diagram connects user-facing concepts—workspace-specific analytics and task boards—to the named hook and key implementations that realize them. [frontend/hooks/use-unified-analytics.ts:34-43](), [frontend/hooks/use-board-tasks.ts:50-97]()

```mermaid
flowchart LR
    WorkspaceAnalytics["Workspace analytics"]
    AnalyticsHook["useAnalyticsOverview"]
    ScopeFunction["wsScope"]
    AnalyticsKey["unifiedAnalyticsKeys.overview"]

    KanbanBoard["Board task list"]
    BoardHook["useBoardTasks"]
    BoardKeys["boardQueryKeys"]
    TaskMutation["useUpdateTaskStatus"]

    WorkspaceAnalytics --> AnalyticsHook
    AnalyticsHook --> ScopeFunction
    AnalyticsHook --> AnalyticsKey

    KanbanBoard --> BoardHook
    BoardHook --> BoardKeys
    KanbanBoard --> TaskMutation
    TaskMutation --> BoardKeys
```

Sources: [frontend/hooks/use-unified-analytics.ts:34-43](), [frontend/hooks/use-board-tasks.ts:50-54](), [frontend/hooks/use-board-tasks.ts:75-181]()

---

## Cache Invalidation & Optimistic Updates

Mutations can update the query cache immediately for responsive UI behavior, then reconcile it with the server. In the board-task flow, `useUpdateTaskStatus()` cancels relevant queries, snapshots prior data, patches the task, restores the snapshot on error, and invalidates board queries after settlement. [frontend/hooks/use-board-tasks.ts:139-181]()

### Optimistic Status Updates in Board Tasks

The board view calls the status-update mutation when a task changes status. The mutation’s optimistic-update lifecycle is: [frontend/components/activity/board/board-view.tsx:42-52](), [frontend/hooks/use-board-tasks.ts:139-181]()

1. **`onMutate`:** Cancels outgoing board queries, snapshots previous data, and patches the affected task in cache. [frontend/hooks/use-board-tasks.ts:149-166]()
2. **`onError`:** Restores the snapshot and reports the failure to the user. [frontend/hooks/use-board-tasks.ts:168-176]()
3. **`onSettled`:** Invalidates board queries so later reads reflect backend state. [frontend/hooks/use-board-tasks.ts:177-179]()

The Tools & Integrations page illustrates invalidation without an optimistic patch: after the Sync button refreshes the tools cache, `useSyncToolsCache` invalidates the `['tools']`, `['tools', 'stats']` and `['tools', 'categories']` query families. [frontend/hooks/use-tools-api.ts]()

### Diagram: Optimistic Mutation Flow

```mermaid
graph LR
    UserAction["User changes task status"]
    Mutation["useUpdateTaskStatus.mutate"]
    Before["onMutate: cancel queries and snapshot"]
    Patch["Patch board task cache"]
    Request["PATCH task status request"]
    Result{"Request succeeds"}
    Rollback["onError: restore snapshot"]
    Refresh["onSettled: invalidate board queries"]

    UserAction --> Mutation
    Mutation --> Before
    Before --> Patch
    Patch --> Request
    Request --> Result
    Result --> Rollback
    Result --> Refresh
```

Sources: [frontend/hooks/use-board-tasks.ts:139-181](), [frontend/components/activity/board/board-view.tsx:42-52]()

Sources: [frontend/hooks/use-board-tasks.ts:139-181](), [frontend/components/activity/board/board-view.tsx:42-52]()

### Diagram: Tools Cache Refresh

```mermaid
sequenceDiagram
    participant User as "User"
    participant Dashboard as "ToolsSyncControls"
    participant Mutation as "useSyncToolsCache"
    participant Client as "QueryClient"
    participant API as "apiClient.syncToolsCache"

    User->>Dashboard: "Trigger cache sync"
    Dashboard->>Mutation: "Run mutationFn"
    Mutation->>API: "syncToolsCache('full')"
    API-->>Mutation: "Sync completed"
    Mutation->>Client: "Invalidate ['tools']"
    Mutation->>Client: "Invalidate ['tools', 'stats']"
    Mutation->>Client: "Invalidate ['tools', 'categories']"
```

Sources: [frontend/components/tools/tools-header.tsx](), [frontend/hooks/use-tools-api.ts]()

---

## Client-Side Stores & Local Storage

The components below hold transient UI state in React component state, and a shared `useViewMode` hook keeps remembered display preferences. There is no global Zustand store for these screens. [frontend/components/agents/agent-management.tsx](), [frontend/components/agents/page/draft/settings-draft.tsx]()

| Component or hook | Local state examples |
|---|---|
| `AgentManagement` (the Classic Roster) | Search term and status filter (`useRosterFilters`), and the view mode. [frontend/components/agents/agent-management.tsx]() |
| The agent page's draft | General, Model and Tools share one settings form (`useSettingsDraft`: the form as edited and as last saved, the changed fields and tabs). Persona and Heartbeat each register a part (`useDraftPart`). The page's one Save runs every changed part. [frontend/components/agents/page/draft/settings-draft.tsx](), [frontend/components/agents/page/draft/draft-registry.tsx]() |
| `NewAgentForm` | Category, name, description, tags and, where session mode is on, the runtime. [frontend/components/agents/page/new-agent/use-new-agent.ts]() |
| `useViewMode` | Shared view-mode preference consumed by agent-management. [frontend/components/agents/agent-management.tsx]() |
| `ToolsDashboard` | Assembles the page; its state is held by `useToolsPage`: search, sort, category and view, plus which app's details or Disconnect dialog is open. The search box is debounced for the catalogue query (`useToolsCatalogue`, an infinite query that loads more apps as the person scrolls) and filters Your apps and Needs connecting in the browser. [frontend/components/tools/use-tools-page.ts]() |

The agent page uses React Query hooks for agent and model data while keeping editable values in its draft. The form waits for the stored model before it is built, and a save sends only what changed. [frontend/components/agents/page/draft/settings-draft.tsx]()

### Diagram: Agent Page Data Flow

```mermaid
flowchart LR
    AgentPage["Agent page (/agents/id)"]
    UseAgent["useAgent"]
    UseAgentModelConfig["useAgentModelConfig"]
    QueryCache["React Query cache"]
    FormState["useSettingsDraft and useDraftPart"]
    UpdateConfig["useUpdateAgentConfig"]
    UpdateModel["useUpdateAgentModelConfig"]
    ApiClient["apiClient"]

    AgentPage --> UseAgent
    AgentPage --> UseAgentModelConfig
    UseAgent --> QueryCache
    UseAgentModelConfig --> QueryCache
    QueryCache --> AgentPage
    AgentPage --> FormState
    FormState --> UpdateConfig
    FormState --> UpdateModel
    FormState --> ApiClient
    UpdateConfig --> ApiClient
    UpdateModel --> ApiClient
```

Sources: [frontend/components/agents/page/README.md](), [frontend/components/agents/page/draft/settings-draft.tsx]()

---

## State Entities & Hook Summary

| Hook / component | Source file and location | Responsibility |
|---|---|---|
| `wsScope()` | [frontend/hooks/use-unified-analytics.ts:34-38]() | Resolves the workspace scope used in analytics query keys. |
| `unifiedAnalyticsKeys` | [frontend/hooks/use-unified-analytics.ts:42-65]() | Defines analytics query-key constructors. |
| `useAnalyticsOverview` | [frontend/hooks/use-unified-analytics.ts:68-125]() | Loads analytics overview data and configures freshness behavior. |
| `boardQueryKeys` | [frontend/hooks/use-board-tasks.ts:50-54]() | Defines board-task query keys. |
| `useBoardTasks` | [frontend/hooks/use-board-tasks.ts:75-134]() | Fetches and groups tasks for the board. |
| `useBoardTask` | [frontend/hooks/use-board-tasks.ts:63-70]() | Fetches a single task by ID. |
| `useUpdateTaskStatus` | [frontend/hooks/use-board-tasks.ts:139-181]() | Performs optimistic status changes, rollback, and invalidation. |
| `agentQueryKeys` | [frontend/hooks/use-agent-api.ts:63-87]() | Defines agent, skills, configuration, and coordination query-key families. |
| `useAgents` | [frontend/hooks/use-agent-api.ts:94-125]() | Fetches and decorates agent lists; supports optional system-agent inclusion. |
| `useAssignableAgents` | [frontend/hooks/use-agent-api.ts:128-136]() | Provides the agent-list variant that includes workspace system agents. |
| `useAgent` | [frontend/hooks/use-agent-api.ts:138-156]() | Fetches one agent and polls for updates. |
| `AgentManagement` | [frontend/components/agents/agent-management.tsx]() | The Classic Roster: the Roster's data and filters with the view mode. |
| `useSettingsDraft` | [frontend/components/agents/page/draft/settings-draft.tsx]() | The agent page's shared form for General, Model and Tools, saved as one part by Save. |
| `ToolsDashboard` | [frontend/components/tools/tools-dashboard.tsx]() | Puts the page together from `useToolsPage` (catalogue, connected apps and Needs connecting queries, plus local UI state) and `useToolsConnect` (the connect flow, built on `useConnectApp`); `useSyncToolsCache` invalidates the tools queries after Sync. |

Sources: [frontend/hooks/use-unified-analytics.ts:34-125](), [frontend/hooks/use-board-tasks.ts:50-181](), [frontend/hooks/use-agent-api.ts:63-175](), [frontend/components/agents/agent-management.tsx](), [frontend/components/agents/page/draft/settings-draft.tsx](), [frontend/components/tools/tools-dashboard.tsx]()

---