# Agent Configuration

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [frontend/components/agents/agent-configuration-modal.tsx](frontend/components/agents/agent-configuration-modal.tsx)
- [frontend/components/agents/agent-configuration.tsx](frontend/components/agents/agent-configuration.tsx)
- [frontend/components/agents/agent-details-modal.tsx](frontend/components/agents/agent-details-modal.tsx)
- [frontend/components/agents/agent-management.tsx](frontend/components/agents/agent-management.tsx)
- [frontend/components/agents/agent-performance.tsx](frontend/components/agents/agent-performance.tsx)
- [frontend/components/agents/agent-roster.tsx](frontend/components/agents/agent-roster.tsx)
- [frontend/components/agents/agent-skills.tsx](frontend/components/agents/agent-skills.tsx)
- [frontend/components/agents/agent-status-control-modal.tsx](frontend/components/agents/agent-status-control-modal.tsx)
- [frontend/components/agents/create-agent-modal.tsx](frontend/components/agents/create-agent-modal.tsx)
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
Agent configuration in Automatos AI encompasses the operational settings, resource allocations, and behavioral parameters that define how an AI agent functions within a workspace. This includes model selection via the **Model Configuration** system, capability management through **Skills** and **Plugins**, runtime validation (such as PRD-234 session mode checks), and autonomous behavior settings like **Heartbeat** intervals. Configuration is primarily managed via `AgentConfigurationModal` in the frontend and persisted in the `agents` table's `configuration` and `model_config` columns in the backend `[orchestrator/alembic/versions/add_job_title_to_agents.py:20-21]`, `[frontend/components/agents/agent-configuration-modal.tsx:98-115]`.

Sources: `[orchestrator/alembic/versions/add_job_title_to_agents.py:20-21]`, `[frontend/components/agents/agent-configuration-modal.tsx:98-115]`

---

## Configuration Architecture & Runtime Validation

Agent configuration bridges high-level user intent with low-level LLM parameters and system resource limits. Before configuration updates are committed to the database via the API router (`/api/agents/{id}`), the backend executes strict runtime validation `[orchestrator/api/agents.py:38-55]`.

### Runtime Validation (`_reject_invalid_runtime`)
When configuration payloads include runtime parameters (such as `runtime: cli` for session mode), `_reject_invalid_runtime` validates the configuration against the server environment (`CLI_RUNTIME_ENABLED`), ensuring session-scoped agents conform to expected provider and model shapes before dispatch `[orchestrator/api/agents.py:38-55]`. Additionally, background re-indexing via `_reindex_agent_embedding` triggers semantic updates asynchronously `[orchestrator/api/agents.py:61-89]`.

### Data Flow and Entity Mapping

The following diagram maps natural language configuration requests to code entities across the stack:

Title: "Agent Configuration Data Flow"
```mermaid
graph TD
    subgraph "Frontend_Components"
        AgentConfigurationModal["AgentConfigurationModal"]
        AgentModelField["AgentModelField (closed model field)"]
        useUpdateAgentConfig["useUpdateAgentConfig"]
    end

    subgraph "Backend_Services"
        AgentsRouter["orchestrator/api/agents.py"]
        RejectRuntime["_reject_invalid_runtime()"]
        AgentModel["Agent (DB Model)"]
        AgentSkills["agent_skills (DB Table)"]
    end

    AgentConfigurationModal --> useUpdateAgentConfig
    useUpdateAgentConfig -->|"PATCH /api/agents/{id}"| AgentsRouter
    AgentsRouter --> RejectRuntime
    RejectRuntime -->|"Valid Config"| AgentModel
    AgentConfigurationModal -->|"Skill Assignment"| AgentSkills
    AgentModelField -->|"PUT /api/agents/{id}/model-config"| AgentsRouter
```
Sources: `[frontend/components/agents/agent-configuration-modal.tsx:111-120]`, `[frontend/hooks/use-agent-api.ts:42-43]`, `[orchestrator/alembic/versions/add_job_title_to_agents.py:20-21]`, `[orchestrator/api/agents.py:38-55]`

---

## Configuration Modal Tabs

`AgentConfigurationModal` is the central hub for modifying an existing agent, organizing settings into logical tabs `[frontend/components/agents/agent-configuration-modal.tsx:105-175]`:

### 1. General Settings
This tab handles basic identity and lifecycle metadata:
- **Name & Description**: Basic identification strings `[orchestrator/alembic/versions/add_job_title_to_agents.py:20-21]`.
- **Agent Type/Category**: Mapped via `CATEGORY_TO_DB_MAP` to internal types like `code_architect` or `data_analyst` `[frontend/lib/agent-constants.ts:48-65]`.
- **Status**: Controls whether the agent is `active`, `idle`, or `maintenance` `[frontend/components/agents/agent-roster.tsx:164-168]`.

### 2. Model Configuration (PRD-15, PRD-287)
This section defines the agent's model profile:
- **AI Model**: the closed model field (`AgentModelField`, `[frontend/components/agents/agent-model-field.tsx]`), the same on the create wizard, this popup and the configuration page. It shows the model's name, the provider that serves it when that is not its maker, and who pays; pressing it opens the model popup (`frontend/components/models/`), where models are searched and grouped by provider and a provider with no working key says what a key would add. A pick stores the pair `{ model_id, provider }`, where `provider` is the provider that serves the call (`openrouter`, `nvidia`, `openai`, …), saved with `PUT /api/agents/{id}/model-config`. The save refuses a change to a model the workspace cannot call, or one outside the owner's limit while the limit is on, with the reason (PRD-287 US-301, US-401). A save that keeps the agent's current model is never refused for want of a key.
- **When the agent cannot run**: the field shows the server's reason (no key, no credits, a quarantine…), and names three states before it: "Key refused.", "Retired." and "Outside the limit." When OpenRouter serves the model because its own provider has no key, the field says so ("Running through OpenRouter (no OpenAI key)."). Settings → Models lists every agent that cannot run, with a one-press fix where a provider is callable (`GET /api/models/agents/cannot-run`, `POST /api/models/agents/move`).
- **Allowed models (lean agent)**: while the runtime profile is Lean, the Model tab shows the list of models a turn may answer on (`configuration.model_allow_list`), chosen with the several-at-once form and saved with the agent (`PUT /api/agents/{agent_id}`). A system agent has none.
- **Session agents**: an agent whose runtime is a CLI session (local edition) has no model field. One line stands in its place: "This agent runs as a session on your machine. Its model is set there." Its model is the session's own, set in the Runtime section.
- **Hyperparameters**: Temperature, max output tokens, and the advanced sampling settings `[frontend/components/agents/create-agent-modal.tsx:82-83]`.
- There is no fallback model control (PRD-287 D17), and nothing reads a `fallback_model_id` stored in an agent's model configuration.

### 3. Resources & Priority
Defines execution constraints within the orchestrator:
- **Priority Level**: Options include `low`, `medium`, `high`, and `critical` `[frontend/components/workflows/workflow-management.tsx:108-112]`.
- **Max Concurrent Tasks**: Limits simultaneous operations `[frontend/components/agents/agent-configuration-modal.tsx:81]`.
- **Resource Limits**: Configures `memory_mb`, `cpu_percent`, and `network_bandwidth` constraints `[frontend/components/agents/agent-configuration-modal.tsx:85-89]`.

### 4. Skills & Plugins (PRD-42/PRD-71)
Agents gain capabilities through:
- **Skills**: Granular technical abilities linked via the `agent_skills` join table containing a per-attachment `priority` field `[orchestrator/core/models/core.py:37-42]()`.
- **Plugins**: Workspace-enabled integrations assigned via `AgentAssignedPlugin` `[frontend/components/agents/agent-configuration-modal.tsx:129-133]`.

Sources: `[frontend/components/agents/agent-configuration-modal.tsx:73-94]`, `[frontend/lib/agent-constants.ts:48-65]`, `[frontend/components/agents/agent-roster.tsx:156-188]`, `[frontend/components/workflows/workflow-management.tsx:108-112]`, `[frontend/components/agents/create-agent-modal.tsx:82-83]`, `[orchestrator/core/models/core.py:37-42]()`

---

## Tools and Integrations

Tools are assigned to agents by linking them to workspace apps. An **app** is a third-party service such as Gmail or GitHub; a **tool** is one action an app gives an agent. Apps are found and connected on the Tools & Integrations page, and only a workspace owner or admin can connect or disconnect one. An app the agent has been given but the workspace has not connected shows under **Needs connecting** on that page, and the agent cannot use it until it is connected.

The agent's **Tools** tab, when creating or editing an agent, is one shared picker (`AgentToolsPicker`). In it you can:

- tick the connected apps the agent may use;
- see the agent's own apps that are not connected, marked "Not connected" (for example after installing an agent from the Marketplace), and connect them or untick them;
- search the app catalogue from the tab (from two letters) and press **Connect** on an app without leaving the agent form. When the sign-in finishes, the app is ticked for this agent and is connected for the whole workspace, not only for this agent.

An app of the agent's whose sign-in has expired is marked "Sign-in expired", and its button reads **Reconnect**. Only a workspace owner or admin gets **Connect** in the picker; anyone else is told to ask one. The connected apps are read through `useWorkspaceApps` (`GET /api/tools/connected`), the same data the Tools & Integrations page uses. If an app is disconnected, the agent keeps it assigned and can use it again once it is connected. The backend resolves incoming tool IDs into app names using `_resolve_tool_ids_to_app_names` `[orchestrator/api/agents.py:142-176]`.

### Tool Resolution Logic (`_resolve_tool_ids_to_app_names`)
When an agent configuration is saved with `tool_ids`, the backend executes `_resolve_tool_ids_to_app_names`:
1. **Connection Validation**: `active_app_names` reads the workspace's connected apps and `agent_assigned_apps` reads the apps this agent already has. An app is accepted when the workspace has it connected, or when the agent already has it assigned, so an agent installed from the Marketplace keeps its apps when it is saved before they are connected `[orchestrator/api/agents.py:152-162]`.
2. **ID Mapping**: Incoming frontend stable hashes (negative integers computed by `_stable_tool_id`) and database IDs (`ComposioAppCache.id`) are mapped to `app_name` strings `[orchestrator/api/agents.py:91-102]`, `[orchestrator/api/agents.py:171-176]`.
3. **Persistence**: Resolved app assignments are stored for the agent execution loop.

Title: "Tool Assignment Sequence"
```mermaid
sequenceDiagram
    participant UI as "AgentConfigurationModal"
    participant Hook as "useUpdateAgentConfig"
    participant API as "orchestrator/api/agents.py"
    participant EM as "active_app_names"

    UI->>Hook: "Update tool selection"
    Hook->>API: "PATCH /api/agents/{id} with tool_ids"
    API->>EM: "active_app_names(workspace_id)"
    EM-->>API: "Connected app_names"
    API->>API: "_resolve_tool_ids_to_app_names()"
    API-->>UI: "Success Response"
```
Sources: `[orchestrator/api/agents.py:91-176]`, `[frontend/hooks/use-agent-api.ts:42-43]`

---

## Heartbeat Configuration (PRD-55)

The Heartbeat system permits agents to perform proactive background checks and autonomous routines, configured via `AgentConfigurationModal` `[frontend/components/agents/agent-configuration-modal.tsx:155-171]`:

| Setting | Type | Description |
|---------|------|-------------|
| `enabled` | boolean | Activates the proactive background execution loop. |
| `interval_minutes` | integer | Frequency of heartbeat execution ticks. |
| `inherit_active_hours` | boolean | Respects workspace-wide operating hours if true. |
| `active_hours_start/end` | string | Defines active scheduling window (e.g., `08:00` - `20:00`). |
| `auto_act` | boolean | Enables autonomous tool execution during heartbeats. |
| `report_to` | string | Destination routing target for results (e.g., `orchestrator`). |

Sources: `[frontend/components/agents/agent-configuration-modal.tsx:155-171]`

---

## Persona, Voice, and Persistence

Agents can be assigned personas and voice profiles to customize behavior and output style:
- **Predefined Personas**: System-seeded templates providing role prompts and suggested temperatures `[frontend/components/agents/create-agent-modal.tsx:44-54]`.
- **Custom Personas**: User-authored system prompts `[frontend/components/agents/agent-configuration-modal.tsx:142-145]`.
- **Voice Profiles**: Text-to-speech parameter bindings `[frontend/components/agents/create-agent-modal.tsx:51-52]`.

### React Query Integration
The frontend relies on TanStack React Query hooks for state synchronization:
- **`useAgentConfig(agentId)`**: Fetched via query key `agentConfig` `[frontend/hooks/use-agent-api.ts:82]`.
- **`useUpdateAgentConfig()`**: Mutation hook triggering cache invalidation `[frontend/hooks/use-agent-api.ts:45]`.
- **`formInitializedRef`**: A `useRef` guard inside `AgentConfigurationModal` preventing background polling intervals from overwriting active user edits `[frontend/components/agents/agent-configuration-modal.tsx:178-182]`.

Sources: `[frontend/hooks/use-agent-api.ts:45-82]`, `[frontend/components/agents/agent-configuration-modal.tsx:140-192]`, `[frontend/components/agents/create-agent-modal.tsx:44-54]`

---