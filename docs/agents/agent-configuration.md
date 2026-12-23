# The Agent Page

<details>
<summary>Relevant source files</summary>

The following files were used as context for this page:

- [frontend/components/agents/page/README.md](frontend/components/agents/page/README.md)
- [frontend/components/agents/page/agent-page.tsx](frontend/components/agents/page/agent-page.tsx)
- [frontend/components/agents/page/agent-head.tsx](frontend/components/agents/page/agent-head.tsx)
- [frontend/components/agents/page/agent-head-actions.tsx](frontend/components/agents/page/agent-head-actions.tsx)
- [frontend/components/agents/page/cannot-run-model.ts](frontend/components/agents/page/cannot-run-model.ts)
- [frontend/components/agents/page/draft/settings-draft.tsx](frontend/components/agents/page/draft/settings-draft.tsx)
- [frontend/components/shared/page/draft/draft-registry.tsx](frontend/components/shared/page/draft/draft-registry.tsx)
- [frontend/components/agents/page/tabs/tab-registry.ts](frontend/components/agents/page/tabs/tab-registry.ts)
- [frontend/components/agents/page/tabs/heartbeat/heartbeat-model.ts](frontend/components/agents/page/tabs/heartbeat/heartbeat-model.ts)
- [frontend/components/agents/tools-picker/agent-tools-picker.tsx](frontend/components/agents/tools-picker/agent-tools-picker.tsx)
- [frontend/components/agents/agent-model-field.tsx](frontend/components/agents/agent-model-field.tsx)
- [frontend/components/agents/runtime-section.tsx](frontend/components/agents/runtime-section.tsx)
- [frontend/lib/agents/agent-address.ts](frontend/lib/agents/agent-address.ts)
- [frontend/hooks/use-agent-api.ts](frontend/hooks/use-agent-api.ts)
- [orchestrator/api/agents.py](orchestrator/api/agents.py)
- [orchestrator/api/heartbeat.py](orchestrator/api/heartbeat.py)

</details>



## Purpose and Scope

An agent's settings are shown, edited and saved on one page: `/agents/<id>`. The same page creates an agent at `/agents/new`. It has seven tabs (General, Persona, Capabilities, Model, Tools, Heartbeat, Activity) and one **Save**. It works in both styles (Studio and Classic) and at every width (PRD-291).

The settings are stored in the `agents` table: identity fields in their own columns, runtime settings in the `configuration` JSON column and the model in `model_config`. The contract for code that adds to the page is [frontend/components/agents/page/README.md](../../frontend/components/agents/page/README.md).

---

## Addresses

| Address | Shows |
|---|---|
| `/agents` | The Roster. |
| `/agents/new` | The New agent form. |
| `/agents/<id>` | The agent, on General. |
| `/agents/<id>/<tab>` | The agent on `general`, `persona`, `capabilities`, `model`, `tools`, `heartbeat` or `activity`. An unknown tab shows General. |

`<id>` is the agent's number. An old link of the form `/agents?agent=<id>` is redirected to the agent's page (with `panel=reports`, to Activity; with `tab=heartbeat`, to Heartbeat). The helpers are in `frontend/lib/agents/agent-address.ts` (`agentHref`, `parseAgentTab`, `legacyAgentHref`).

The page is drawn by `app/agents/[agentId]/layout.tsx`, so a tab that was opened stays mounted while another tab is open and keeps its unsaved changes.

---

## The Head

The head shows the agent's icon, name, job title, category and model. It holds:

- **The status control.** It offers **Active** and **Paused**. Paused is stored as `inactive`. Pausing asks first when the board says the agent has tasks in progress.
- **Error.** An agent that cannot run reads **Error** in the head, the agent list and the Roster. A band under the head, on every tab, gives the reason and, where there is one, the fix. The reasons come from the agent list's `unavailable` answer (the AI credit is out, no CLI host is online) and from `GET /api/models/agents/cannot-run` (no key, a refused key, a retired model, a model outside the owner's limit).
- **Chat**, which opens `/chat?agent=<id>`.
- **Pin to Chat** or **Unpin from Chat**. At most six agents can be pinned.
- **Save**.

A workspace viewer sees the same page and tabs read-only: there is no Save, status control, Pin, Share or Delete.

---

## The Tabs

| Tab | Holds | Saved by |
|---|---|---|
| General | Agent name (required), Job title, Description, Category, Tags. Read-only facts: Type, Created, Last updated, the agent id. The rooms the agent is a member of, where rooms are on. Share to Marketplace. Delete agent, with a confirm. | Save (`PUT /api/agents/{id}`). Share and Delete act at once. |
| Persona | No persona, Predefined (a seeded persona) or Custom (your own system prompt). | Save (`PUT /api/agents/{id}/persona`) |
| Capabilities | Two lists of switches: Plugins and Skills. | Save (`PUT /api/agents/{id}/plugins`, then `POST` and `DELETE /api/agents/{id}/skills`) |
| Model | Runtime (an API model, or a session on your own machine, where the install has session mode), the model, its settings, the runtime profile (Full or Lean), a Lean agent's allowed models and the memory profile. | Save (`PUT /api/agents/{id}/model-config` for the model; `PUT /api/agents/{id}` for the rest) |
| Tools | The apps the agent may use (the shared tools picker), its modules and its telemetry datasources. | Save (`tool_ids` and `configuration` on `PUT /api/agents/{id}`) |
| Heartbeat | Enable, Interval, Active hours, Heartbeat prompt, Auto-act on findings, Report to, Run now and the last result. | Save (`PUT /api/heartbeat/agents/{id}/config`) |
| Activity | Summary, tasks, usage, Recent activity, Reports and, where rooms are on, Asks. Recent activity is the run feed for this agent: the chats it answered in (your own chats and the workspace's visitor conversations; only your own open), its routines, the Playbook runs it ran a step of and the tasks assigned to it, from the last 30 days. A chat is listed once it records the agent (from PRD-291 Wave 3); older chats and rooms are not. Read-only. | — |

### What a tab shows first

Persona, Capabilities and Tools show what the agent has first. The rest is in cards that start closed, each with a count, such as "105 not on" beside "12 on of 117". On **Model**, the model and Thinking stay open, and every other choice is in a closed card that says its value in one line, such as "Default: 2,000 tokens". **Open all** and **Close all** open and close a tab's cards, and the browser remembers how they were left. A filter searches every row, the ones in closed cards included. A long list shows its first rows and **Show more**.

### Saving

General, Model and Tools share one form (`useSettingsDraft`, `draft/settings-draft.tsx`). Persona, Capabilities and Heartbeat register their own parts (`useDraftPart`). A switch on Capabilities changes the agent when Save is pressed; until then its row says "Unsaved". One press of **Save** saves every changed part, each through its own call, and names any part that failed. A save sends only the fields that changed. A tab with unsaved changes carries a mark, and a bar at the foot says "Unsaved changes" with **Discard** and **Save**. Leaving the agent with unsaved changes asks once: **Save**, **Discard** or **Stay**.

### Model

- **The model field** (`AgentModelField`, `frontend/components/agents/agent-model-field.tsx`) shows the model's name, the provider that serves it when that is not its maker, and who pays. Pressing it opens the model popup (`frontend/components/models/`), where models are searched and grouped by provider, and a provider with no working key says what a key would add. A pick stores `{ model_id, provider }`, saved with `PUT /api/agents/{id}/model-config`. The save refuses a change to a model the workspace cannot call, or one outside the owner's limit while the limit is on, with the reason (PRD-287 US-301, US-401). A save that keeps the agent's current model is never refused for want of a key.
- **When the agent cannot run**, the field shows the server's reason and names three states before it: "Key refused.", "Retired." and "Outside the limit." When OpenRouter serves the model because its own provider has no key, the field says so. Settings → Models lists every agent that cannot run, with a one-press fix where a provider is callable (`GET /api/models/agents/cannot-run`, `POST /api/models/agents/move`).
- **Thinking** (API agents): Off, Low, Medium or High, stored as `configuration.thinking_level` and sent to the model each time the agent runs (chat, tickets, Missions, Playbook steps), as Auto's level is. It is open only when the agent's model takes a level; otherwise it is locked at Off and says why. Off is the default and sends nothing; a higher level costs more per answer. Auto, and a server key's call (MCP, the CLI), set it with `platform_update_agent`'s `thinking_level`.
- **API settings**: Temperature and Max output tokens, a card each, and the **Advanced** card with Top P, Frequency penalty and Presence penalty. A session agent does not show them; the stored values are kept and come back if the agent returns to an API model.
- **Session agents** (local edition, where `GET /health` answers `cli_runtime_enabled`): the model field is replaced by one line, "This agent runs as a session on your machine. Its model is set there.", then the CLI and its model. The **Workspace folder** card holds the folder, "Run each ticket in its own git worktree" and the permission mode; closed, it still says when the host refuses the folder. The **What a session can use** card holds the session tools, and starts open when a session cannot use something this agent needs (`frontend/components/agents/runtime-section.tsx`). The backend checks these with `_reject_invalid_runtime` in `orchestrator/api/agents.py` before it saves.
- **Allowed models (Lean agent)**: while the runtime profile is Lean, the tab lists the models a turn may answer on (`configuration.model_allow_list`). A system agent has none.
- There is no fallback model (PRD-287 D17).

### Heartbeat

| Setting | Type | Description |
|---------|------|-------------|
| `enabled` | boolean | Turns the agent's heartbeat on. |
| `interval_minutes` | integer | How often it runs: 5 minutes to one day. |
| `inherit_active_hours` | boolean | Uses the workspace's active hours when true. |
| `active_hours_start/end` | string | The agent's own window (for example `08:00` to `20:00`). |
| `prompt` | string | What the agent checks on each run. |
| `auto_act` | boolean | Lets the agent act on what it finds. |
| `report_to` | string | Where results go. The tab offers three choices: the workspace's notifications (`orchestrator`), Auto (`auto`, which files a board task for Auto) and a webhook (`webhook`, with `webhook_url`). |

**Run now** runs the saved settings, not unsaved changes. When the settings did not load, the tab says so and saves nothing.

---

## Tools and Integrations

Tools are assigned to agents by linking them to workspace apps. An **app** is a third-party service such as Gmail or GitHub; a **tool** is one action an app gives an agent. Apps are found and connected on the Tools & Integrations page, and only a workspace owner or admin can connect or disconnect one. An app the agent has been given but the workspace has not connected shows under **Needs connecting** on that page, and the agent cannot use it until it is connected.

The agent's **Tools** tab starts with one shared picker (`AgentToolsPicker`): the apps the agent has, then **Other connected apps**, a closed card with the ones it does not have. Below it, **Modules** and **Telemetry Datasources** are closed cards that say which are on. In the picker you can:

- tick the connected apps the agent may use;
- see the agent's own apps that are not connected, marked "Not connected" (for example after installing an agent from the Marketplace), and connect them or untick them;
- search the app catalogue from the tab (from two letters, **Search apps to connect**) and press **Connect** on an app without leaving the agent's page. When the sign-in finishes, the app is ticked for this agent and is connected for the whole workspace, not only for this agent.

An app of the agent's whose sign-in has expired is marked "Sign-in expired", and its button reads **Reconnect**. Only a workspace owner or admin gets **Connect** in the picker; anyone else is told to ask one. The connected apps are read through `useWorkspaceApps` (`GET /api/tools/connected`), the same data the Tools & Integrations page uses. If an app is disconnected, the agent keeps it assigned and can use it again once it is connected.

### Tool Resolution Logic (`_resolve_tool_ids_to_app_names`)

When the agent is saved with `tool_ids`, the backend runs `_resolve_tool_ids_to_app_names` (`orchestrator/api/agents.py`):
1. **Connection check**: `active_app_names` reads the workspace's connected apps and `agent_assigned_apps` reads the apps this agent already has. An app is accepted when the workspace has it connected, or when the agent already has it assigned, so an agent installed from the Marketplace keeps its apps when it is saved before they are connected.
2. **ID mapping**: the frontend's stable hashes (negative integers, `_stable_tool_id`) and database ids (`ComposioAppCache.id`) are mapped to `app_name` strings.
3. **Persistence**: the resolved app assignments are stored for the agent's runs.

Title: "Tool Assignment Sequence"
```mermaid
sequenceDiagram
    participant UI as "Agent page (Tools tab, Save)"
    participant Hook as "useUpdateAgentConfig"
    participant API as "orchestrator/api/agents.py"
    participant EM as "active_app_names"

    UI->>Hook: "Save with changed tool_ids"
    Hook->>API: "PUT /api/agents/{id} with tool_ids"
    API->>EM: "active_app_names(workspace_id)"
    EM-->>API: "Connected app_names"
    API->>API: "_resolve_tool_ids_to_app_names()"
    API-->>UI: "Success Response"
```

---

## What the Page Does Not Have

Removed in PRD-291, because nothing read them: the Details, Configure and Create popups, the Roster's Configuration tab, the Resources tab, Priority Level, Max Concurrent Tasks, Auto Start, resource limits, logging level, uptime and the heartbeat's Slack channel id. Stored values of these keys may remain in older agents' `configuration`; nothing reads them, and the page never sends them.

Sources: `[frontend/components/agents/page/README.md]`, `[docs/PRDS/PRD-291-AGENT-PAGE.md]`
