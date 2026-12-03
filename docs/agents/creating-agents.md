# Creating Agents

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



This page details the technical architecture and implementation of the agent creation subsystem in Automatos AI. It covers the multi-step frontend wizard (`CreateAgentModal`), state persistence across backend tables via FastAPI routers, persona integration, LLM configuration, capability assignments (plugins and tools), and the programmatic `AgentFactory` lifecycle.

---

## Overview

Agent creation is implemented as a progressive wizard component (`CreateAgentModal`) that coordinates asynchronous calls to persist metadata, personas, model parameters, and integrations across multiple database tables.

The wizard collects configuration across progressive steps controlled by the `step` state variable:

| Step | Tab ID | Purpose | Primary State Variable |
|------|--------|---------|------------------------|
| 1 | `step-1` | Basic metadata (category, name, description, tags) | `agentData.category`, `agentData.name` [frontend/components/agents/create-agent-modal.tsx:69-79]() |
| 2 | `step-2` | Persona assignment (predefined/custom/none) | `personaMode`, `selectedPersonaId` [frontend/components/agents/create-agent-modal.tsx:87-94]() |
| 3 | `step-3` | LLM configuration (provider, model_id, parameters) | `modelConfig` object [frontend/components/agents/create-agent-modal.tsx:82-82]() |
| 4 | `step-4` | Composio tool assignments (e.g., Slack, GitHub) | `agentData.tools` array [frontend/components/agents/create-agent-modal.tsx:75-75]() |
| 5 | `step-5` | Marketplace plugin and runtime assignments | `agentData.plugins` array, `runtimeFields` [frontend/components/agents/create-agent-modal.tsx:74-85]() |

Sources: [frontend/components/agents/create-agent-modal.tsx:67-85]()

---

## Agent Creation Flow & Architecture

The following sequence details the end-to-end transaction when an operator creates a new agent through the UI wizard, invoking FastAPI endpoints and persisting records to PostgreSQL.

Title: "Agent Creation Sequence Diagram"
```mermaid
sequenceDiagram
    participant Operator as "User Operator"
    participant CreateAgentModal as "CreateAgentModal"
    participant useCreateAgent as "useCreateAgent hook"
    participant AgentsRouter as "orchestrator/api/agents.py"
    participant Agent as "core/models/Agent"
    participant AgentModelConfig as "core/models/AgentModelConfig"
    participant AgentAssignedPlugin as "core/models/marketplace_plugins/AgentAssignedPlugin"
    participant AgentAppAssignment as "core/models/composio_cache/AgentAppAssignment"

    Operator->>CreateAgentModal: "Submit wizard form"
    CreateAgentModal->>CreateAgentModal: "Validate name & category"
    CreateAgentModal->>useCreateAgent: "mutateAsync(agentPayload)"
    useCreateAgent->>AgentsRouter: "POST /api/agents"
    AgentsRouter->>Agent: "Create Agent record"
    AgentsRouter->>AgentModelConfig: "Create AgentModelConfig record"
    AgentsRouter->>AgentAssignedPlugin: "Create AgentAssignedPlugin records"
    AgentsRouter->>AgentAppAssignment: "Create AgentAppAssignment records"
    Agent-->>AgentsRouter: "Agent created"
    AgentModelConfig-->>AgentsRouter: "Model config created"
    AgentAssignedPlugin-->>AgentsRouter: "Plugins assigned"
    AgentAppAssignment-->>AgentsRouter: "Tools assigned"
    AgentsRouter-->>useCreateAgent: "201 Created"
    useCreateAgent-->>CreateAgentModal: "Success response"
    CreateAgentModal->>Operator: "Toast notification & close"
```

Sources: [frontend/components/agents/create-agent-modal.tsx:180-190](), [frontend/hooks/use-agent-api.ts:29-29](), [orchestrator/api/agents.py:280-300]()

### Natural Language to Code Entity Space: Creation Pipeline

The following diagram bridges natural language configuration concepts to their underlying code symbols and entities across the agent creation stack.

Title: "Natural Language to Code Entity Mapping: Agent Creation"
```mermaid
graph TD
    subgraph NaturalLanguage["Natural Language Space"]
        NL_UI["Wizard UI & Forms"]
        NL_CAT["Category & Persona Selection"]
        NL_LLM["Model Parameters"]
        NL_TOOLS["Connected Integrations"]
    end

    subgraph CodeSpace["Code Entity Space"]
        CF[CreateAgentModal]:::code
        AC[AGENT_CATEGORIES]:::code
        MS[AgentModelField]:::code
        UT[AgentToolsPicker]:::code
        AR[AgentsRouter]:::code
        EM[EntityManager]:::code
    end

    NL_UI -->|"Renders steps"| CF
    NL_CAT -->|"Maps categories"| AC
    NL_LLM -->|"Configures generation"| MS
    NL_TOOLS -->|"Lists and connects apps"| UT
    CF -->|"POST /api/agents"| AR
    AR -->|"Resolves workspace apps"| EM

    classDef code font-family:monospace,stroke:#333,fill:#f4f4f4;
```

Sources: [frontend/components/agents/create-agent-modal.tsx:67-130](), [frontend/lib/agent-constants.ts:25-42](), [orchestrator/api/agents.py:142-176]()

---

## Component-to-Code Mapping

Title: "Component to Code Mapping"
```mermaid
graph TD
    AgentRoster["AgentRoster (frontend/components/agents/agent-roster.tsx)"]
    CreateAgentModal["CreateAgentModal (frontend/components/agents/create-agent-modal.tsx)"]
    AgentConstants["AGENT_CATEGORIES (frontend/lib/agent-constants.ts)"]
    AgentModelField["AgentModelField (frontend/components/agents/agent-model-field.tsx)"]
    AgentToolsPicker["AgentToolsPicker (frontend/components/agents/tools-picker/agent-tools-picker.tsx)"]
    useCreateAgent["useCreateAgent Hook (frontend/hooks/use-agent-api.ts)"]
    apiClient["apiClient (frontend/lib/api-client.ts)"]
    AgentsRouter["AgentsRouter (orchestrator/api/agents.py)"]
    AgentModel["Agent (core/models/agent.py)"]
    AgentModelConfig["AgentModelConfig (core/models/agent_model_config.py)"]
    AgentAssignedPlugin["AgentAssignedPlugin (core/models/marketplace_plugins.py)"]
    AgentAppAssignment["AgentAppAssignment (core/models/composio_cache.py)"]
    EntityManager["EntityManager (core/composio/entity_manager.py)"]

    AgentRoster -->|"Triggers creation"| CreateAgentModal
    CreateAgentModal -->|"Maps categories"| AgentConstants
    CreateAgentModal -->|"Configures model"| AgentModelField
    CreateAgentModal -->|"Renders the Tools tab"| AgentToolsPicker
    CreateAgentModal -->|"Calls mutateAsync"| useCreateAgent
    useCreateAgent -->|"POST /api/agents"| apiClient
    apiClient -->|"Handles HTTP request"| AgentsRouter
    AgentsRouter -->|"Creates Agent record"| AgentModel
    AgentsRouter -->|"Creates AgentModelConfig record"| AgentModelConfig
    AgentsRouter -->|"Creates AgentAssignedPlugin records"| AgentAssignedPlugin
    AgentsRouter -->|"Creates AgentAppAssignment records via EntityManager"| EntityManager
    EntityManager --> AgentAppAssignment
```

Sources: [frontend/components/agents/create-agent-modal.tsx:35-43](), [frontend/hooks/use-agent-api.ts:29-29](), [frontend/hooks/use-tools-api.ts:1-10](), [orchestrator/api/agents.py:15-19](), [orchestrator/api/agents.py:21-26]()

---

## The 5-Step Wizard

### Step 1: Basic Information

The initial step captures core identification and categorization parameters:

```typescript
const [agentData, setAgentData] = useState({
  name: '',
  category: '',  // Changed from 'type' to 'category'
  description: '',
  tags: '',
  plugins: [] as string[],
  tools: [] as number[],
  specializations: [] as string[],
  // Marketplace field - just the toggle
  shareToMarketplace: false
})
```
[frontend/components/agents/create-agent-modal.tsx:69-79]()

UI categories map to database `agent_type` values via mapping constants defined in `agent-constants.ts`:

```typescript
const dbAgentType = CATEGORY_TO_DB_MAP[agentData.category] || 'custom'
```
[frontend/components/agents/create-agent-modal.tsx:190-190]()

Sources: [frontend/components/agents/create-agent-modal.tsx:68-80](), [frontend/lib/agent-constants.ts:48-65]()

### Step 2: Persona Selection (US-021)

Operators select or define an agent persona via three distinct operational modes:
- **None**: Applies standard default system prompts.
- **Predefined**: Selects from an indexed catalog fetched via `GET /api/personas` [frontend/components/agents/create-agent-modal.tsx:136-136](). The `personas` state variable stores these fetched personas [frontend/components/agents/create-agent-modal.tsx:91-91]().
- **Custom**: Allows direct prompt authoring stored in `customPersonaPrompt` state [frontend/components/agents/create-agent-modal.tsx:90-90](). If a predefined persona was previously selected, its `system_prompt` is pre-filled into the custom prompt field when switching to custom mode [frontend/components/agents/create-agent-modal.tsx:149-156]().

Sources: [frontend/components/agents/create-agent-modal.tsx:87-95](), [frontend/components/agents/create-agent-modal.tsx:136-136](), [frontend/components/agents/create-agent-modal.tsx:149-156]()

### Step 3: Model Configuration (PRD-15)

The model is chosen with the closed model field, `AgentModelField` [frontend/components/agents/agent-model-field.tsx](), the same one the configuration popup and page draw (PRD-287 US-303). It starts on the workspace's default model: the model Auto runs on in this workspace, which is the install's default while Auto follows it (`useWorkspaceModelConfig`, [frontend/components/agents/use-workspace-model-config.ts]()). Pressing it opens the model popup (`frontend/components/models/`): the catalogue read `GET /api/marketplace/llm/catalog`, searched on the server, grouped by provider, with the providers that have no working key last, each saying what a key would add. An owner or admin can add a key there without leaving the wizard. A pick stores the pair `{ model_id, provider }` (the provider that serves the call) in the `modelConfig` state through `handleModelConfigChange`; after the agent is created, the wizard saves it with `PUT /api/agents/{id}/model-config`, which refuses a model the workspace cannot call, or one outside the owner's limit while the limit is on, with the reason. The sampling parameters (`temperature`, max output tokens, top P and the penalties) sit below the field. There is no fallback model (PRD-287 D17).

An agent set to run as a CLI session (local edition, Runtime section) has no model field: one line says "This agent runs as a session on your machine. Its model is set there."

Sources: [frontend/components/agents/create-agent-modal.tsx:81-83](), [frontend/components/agents/agent-model-field.tsx](), [frontend/components/models/README.md]()

### Step 4: Tools (Composio Integration)

The Tools step is one shared picker, `AgentToolsPicker`, also used when editing an agent. It lists the workspace's connected apps with tick boxes, read through `useWorkspaceApps` from `GET /api/tools/connected`. Tick the apps the agent may use. An app the agent has been given that the workspace has not connected (for example after installing an agent from the Marketplace) is listed ticked and marked "Not connected", with **Connect**, and can be unticked.

"Search apps to connect" searches the app catalogue once two letters are typed and lists matching apps that are not connected, each with **Connect**. Connecting opens the sign-in window without leaving the agent form, so unsaved changes are kept. When it finishes, the app is ticked for this agent and is connected for the whole workspace, not only for this agent. Only a workspace owner or admin gets **Connect**; anyone else is told to ask one. If the browser blocks the sign-in window, the picker asks the person to allow pop-ups and press **Connect** again.

Selected tool IDs populate the `agentData.tools` array through the picker's `onChange` and are resolved into app names by `_resolve_tool_ids_to_app_names` in `orchestrator/api/agents.py` [orchestrator/api/agents.py:142-176]().

Sources: [frontend/components/agents/tools-picker/agent-tools-picker.tsx](), [frontend/components/agents/tools-picker/use-picker-lists.ts](), [orchestrator/api/agents.py:142-176]()

### Step 5: Capabilities & Plugins

Workspace-enabled plugins are fetched via `GET /api/workspaces/{workspaceId}/plugins` on modal mount [frontend/components/agents/create-agent-modal.tsx:119-125](). The `workspacePlugins` state stores these plugins [frontend/components/agents/create-agent-modal.tsx:97-97](). Assigned plugin IDs are managed by `handlePluginToggle` [frontend/components/agents/create-agent-modal.tsx:158-164]() and map to `AgentAssignedPlugin` association records in the database.

Sources: [frontend/components/agents/create-agent-modal.tsx:108-130]()

---

## Backend API & Runtime Validation

### Agent Factory & Endpoints

Server-side agent creation is handled by the `/api/agents` endpoint (`orchestrator/api/agents.py`); the model the wizard picked is then saved with `PUT /api/agents/{id}/model-config` (`orchestrator/api/agent_endpoints.py`). These layers validate incoming fields, associate skills through `_fetch_attachable_skills` [orchestrator/api/agents.py:104-123](), and trigger semantic indexing via `_reindex_agent_embedding` [orchestrator/api/agents.py:61-89]().

Sources: [orchestrator/api/agents.py:38-123](), [orchestrator/api/agent_endpoints.py:41-88]()

### Runtime Configuration Guards

Before persisting updates, runtime parameters are validated against platform constraints via `_reject_invalid_runtime` [orchestrator/api/agents.py:38-55](). If an agent is configured with a `runtime: cli` (session-mode agent), the system checks for the `CLI_RUNTIME_ENABLED` flag and a valid local CLI model shape [orchestrator/api/agents.py:46-52](). If these conditions are not met, an `HTTPException(400)` is raised, preventing the creation of an invalid agent configuration [orchestrator/api/agents.py:53-54]().

Sources: [orchestrator/api/agents.py:38-55]()

---