# Settings UI

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [docs/PRDS/136-LLM-CONTEXT-BUDGET-SETTINGS.md](docs/PRDS/136-LLM-CONTEXT-BUDGET-SETTINGS.md)
- [frontend/components/settings/LLMModelsSettingsTab.tsx](frontend/components/settings/LLMModelsSettingsTab.tsx)
- [frontend/components/settings/SettingsPanel.tsx](frontend/components/settings/SettingsPanel.tsx)
- [frontend/components/settings/SystemLLMSettingsTab.tsx](frontend/components/settings/SystemLLMSettingsTab.tsx)
- [frontend/components/settings/orchestrator-llm-section.tsx](frontend/components/settings/orchestrator-llm-section.tsx)
- [frontend/components/settings/auto-model-field.tsx](frontend/components/settings/auto-model-field.tsx)
- [frontend/components/settings/tier-model-field.tsx](frontend/components/settings/tier-model-field.tsx)
- [frontend/components/settings/orchestrator-settings-config.ts](frontend/components/settings/orchestrator-settings-config.ts)
- [frontend/components/settings/models/models-tab.tsx](frontend/components/settings/models/models-tab.tsx)
- [frontend/components/settings/SystemSettingsTab.tsx](frontend/components/settings/SystemSettingsTab.tsx)
- [orchestrator/alembic/versions/prd136_collapse_llm_tiers.py](orchestrator/alembic/versions/prd136_collapse_llm_tiers.py)
- [orchestrator/api/workspaces.py](orchestrator/api/workspaces.py)
- [orchestrator/core/seeds/platform-management-skill.md](orchestrator/core/seeds/platform-management-skill.md)
- [orchestrator/core/seeds/seed_auto_agent.py](orchestrator/core/seeds/seed_auto_agent.py)
- [orchestrator/tests/test_prd226_doctrine.py](orchestrator/tests/test_prd226_doctrine.py)
- [scripts/sync-skills.py](scripts/sync-skills.py)

</details>



This page details the implementation and functionality of the `SettingsPanel` component in the Automatos AI frontend. The `SettingsPanel` serves as a central hub for managing various system-wide and workspace-specific configurations, organized into several distinct tabs. It allows users to configure aspects such as LLM models, system behavior, credentials, communication channels, webhooks, notifications, API keys, session mode, and widget SDK settings.

The settings UI is designed to replace environment variables for many configurations, providing a database-backed management interface [frontend/components/settings/SystemSettingsTab.tsx:5-7](). It also distinguishes between settings available in the local edition versus the SaaS (hosted) edition, with certain features like Webhooks, Channels, and Widget SDK being exclusive to the hosted environment due to their reliance on public URLs and hosted infrastructure [frontend/components/settings/SettingsPanel.tsx:21-26]().

## SettingsPanel Overview

The `SettingsPanel` component is the main entry point for all settings management in the frontend. It uses a tabbed interface to categorize different settings, making them easier to navigate and manage. The tabs displayed can vary based on the deployment edition (local vs. SaaS) and the user's role (admin vs. regular user) [frontend/components/settings/SettingsPanel.tsx:38-55]().

### Key Components

*   `SettingsPanel`: The top-level component that orchestrates the display of various setting tabs [frontend/components/settings/SettingsPanel.tsx:38-146]().
*   `FilterTabs`: A shared UI component used for rendering the tab navigation [frontend/components/settings/SettingsPanel.tsx:67-70]().
*   `TabsContent`: Renders the content for the currently active tab [frontend/components/settings/SettingsPanel.tsx:73-142]().

### Tab Structure and Conditional Rendering

The `allTabs` array defines the complete set of available tabs, each with a `value`, `label`, and `icon` [frontend/components/settings/SettingsPanel.tsx:43-53](). The `tabs` array is then dynamically filtered based on `isLocal` (whether the application is running in local edition) and `isAdmin` (whether the current user has administrative privileges) [frontend/components/settings/SettingsPanel.tsx:54]().

For instance, the "Profile" and "Session mode" tabs are only visible in the local edition [frontend/components/settings/SettingsPanel.tsx:73-92, frontend/components/settings/SettingsPanel.tsx:104-108](), while the "System Settings" tab is exclusively for administrators [frontend/components/settings/SettingsPanel.tsx:96-100]().

```mermaid
graph TD
    A[SettingsPanel] --> B{isLocal?}
    B -- Yes --> C[Profile Tab]
    B -- Yes --> D[Session Mode Tab]
    A --> E{isAdmin?}
    E -- Yes --> F[System Settings Tab]
    A --> G[Orchestrator Tab]
    A --> H[Webhooks Tab]
    A --> I[API keys Tab]
    A --> I2[Models Tab]
    A --> J[Credentials Tab]
    A --> K[Channels Tab]
    A --> L[Notifications Tab]
    A --> M[Widget SDK Tab]

    C --> ProfilePage["/settings/profile"]
    F --> SystemSettingsTab
    G --> SystemLLMSettingsTab
    H --> WebhooksSettingsTab
    I --> ApiKeyManager
    I2 --> ModelsTab
    J --> CredentialsTab
    K --> ChannelsSettingsTab
    L --> NotificationsSettingsTab
    M --> WidgetSdkTab
```
**SettingsPanel Tab Flow**

Sources:
* [frontend/components/settings/SettingsPanel.tsx:21-26]()
* [frontend/components/settings/SettingsPanel.tsx:38-55]()
* [frontend/components/settings/SettingsPanel.tsx:38-146]()
* [frontend/components/settings/SettingsPanel.tsx:43-53]()
* [frontend/components/settings/SettingsPanel.tsx:54]()
* [frontend/components/settings/SettingsPanel.tsx:73-92]()
* [frontend/components/settings/SettingsPanel.tsx:96-100]()
* [frontend/components/settings/SettingsPanel.tsx:104-108]()

## System Settings Tab

The `SystemSettingsTab` component provides an interface for managing system-wide configuration settings. These settings are database-backed and replace traditional environment variables for many configurations [frontend/components/settings/SystemSettingsTab.tsx:5-7]().

### Functionality

*   **Loading Settings**: Fetches settings categorized by `getSettingsByCategory()` [frontend/components/settings/SystemSettingsTab.tsx:56-60]().
*   **Saving Settings**: Allows bulk updates to settings within a specific category using `bulkUpdateSettings()` [frontend/components/settings/SystemSettingsTab.tsx:73-107]().
*   **Resetting to Defaults**: Provides an option to reset a category's settings to their default values using `resetSettingsToDefaults()` [frontend/components/settings/SystemSettingsTab.tsx:110-125]().
*   **Tabbed Navigation**: Contains sub-tabs for different system setting categories like System & Embeddings (the install's model defaults), Logging, Rate Limiting, API Keys (the install's own provider keys), Credential Audit, System Prompts, System Icons, and Voice Live Arming [frontend/components/settings/SystemSettingsTab.tsx:28-37, frontend/components/settings/SystemSettingsTab.tsx:193-196]().

### Data Flow

```mermaid
graph TD
    A[SystemSettingsTab] --> B{loadSettings}
    B --> C[getSettingsByCategory()]
    C --> E[settingsByCategory State]
    A --> G{saveCategorySettings(category, updates)}
    G --> H[bulkUpdateSettings(bulkUpdates)]
    H --> B
    A --> I{resetToDefaults(category?)}
    I --> J[resetSettingsToDefaults(category?)]
    J --> B
```
**System Settings Data Flow**

Sources:
* [frontend/components/settings/SystemSettingsTab.tsx:5-7]()
* [frontend/components/settings/SystemSettingsTab.tsx:28-37]()
* [frontend/components/settings/SystemSettingsTab.tsx:56-60]()
* [frontend/components/settings/SystemSettingsTab.tsx:73-107]()
* [frontend/components/settings/SystemSettingsTab.tsx:110-125]()
* [frontend/components/settings/SystemSettingsTab.tsx:193-196]()

## LLM Models Settings Tab

The `LLMModelsSettingsTab` (System Settings → System & Embeddings, for a system admin) holds the install's model defaults, in three tiers: the platform default for Auto, System, and Embeddings [frontend/components/settings/LLMModelsSettingsTab.tsx:1-8]().

### LLM Tiers

This tab implements the PRD-136 specification, which consolidates 12 LLM configuration silos into three canonical tiers:

1.  **Auto (`orchestrator_llm`)**: The "brain" for chat, user-facing reasoning, and planning. This tab sets the install's default; a workspace that picks its own model for Auto does so in the Orchestrator tab or in Settings → Models [frontend/components/settings/LLMModelsSettingsTab.tsx:1-10]().
2.  **System (`system_llm`)**: Used for all internal background workers, including codegraph, coordination, complexity routing, memory, document processing, RAG synthesis, NL2SQL, knowledge graph extraction, and chatbot scaffolding [frontend/components/settings/LLMModelsSettingsTab.tsx:39-40]().
3.  **Embeddings (`embeddings`)**: Dedicated to vectorization for RAG, memory, and semantic search [frontend/components/settings/LLMModelsSettingsTab.tsx:41]().

The two chat tiers share one schema: `provider`, `model`, `temperature` and `max_tokens` [orchestrator/core/seeds/llm_tier_settings.py](). A tier has no top P or penalty setting: its requests use each provider's own defaults for them (PRD-293 D18). The Embeddings tier has additional specific parameters like `dimensions`, `batch_size`, `cache_dir`, and `max_seq_length` [docs/PRDS/136-LLM-CONTEXT-BUDGET-SETTINGS.md:99]().

### Implementation Details

The `LLMModelsSettingsTab` renders three `LLMTierCard` components: "Platform default for Auto", "System LLM" and "Embeddings" [frontend/components/settings/LLMModelsSettingsTab.tsx](). On the first two the model is the closed model field (`TierModelField`), which opens the model popup, so only a model the catalogue lists can be saved; a pick writes the card's `provider` and `model` rows together. The Embeddings card keeps its own controls [frontend/components/settings/tier-model-field.tsx]().

The backend migration `prd136_collapse_llm_tiers.py` handles the consolidation of legacy LLM settings into these three tiers, preserving user-customized values and deleting orphaned rows [orchestrator/alembic/versions/prd136_collapse_llm_tiers.py:1-27]().

Sources:
* [frontend/components/settings/LLMModelsSettingsTab.tsx:1-8]()
* [frontend/components/settings/LLMModelsSettingsTab.tsx]()
* [frontend/components/settings/tier-model-field.tsx]()
* [docs/PRDS/136-LLM-CONTEXT-BUDGET-SETTINGS.md:86-97]()
* [docs/PRDS/136-LLM-CONTEXT-BUDGET-SETTINGS.md:99]()
* [orchestrator/alembic/versions/prd136_collapse_llm_tiers.py:1-27]()

## Orchestrator Tab

The Orchestrator tab is `SystemLLMSettingsTab.tsx`, a shell that composes four section components; the state lives in `use-orchestrator-settings.ts` [frontend/components/settings/SystemLLMSettingsTab.tsx:1-14](). The tab configures the "Auto" agent, which is the default chat agent for each workspace and the single source of truth for the workspace's orchestrator LLM config, persona, and configuration [orchestrator/core/seeds/seed_auto_agent.py:5-8]().

### Sections

1.  **LLM Configuration** (`orchestrator-llm-section.tsx`): Auto's model, its thinking level, temperature and max tokens. There is no top P or penalty field: Auto's requests use the provider's own defaults for them. Auto's model is the closed model field (`AutoModelField`), which opens the model popup; a pick sets the pair `{ provider, model }` that the tab saves with `PUT /api/workspaces/current/orchestrator`. While Auto follows the install's default the field says so, and "Reset to this install's default" goes back to it [frontend/components/settings/orchestrator-llm-section.tsx:1-9](), [frontend/components/settings/auto-model-field.tsx:1-10]().
    *   **Thinking level** (PRD-293 US-205): Off, Low, Medium or High, Off by default for every workspace. The dial asks the model catalogue about Auto's model; the answer carries `takes_thinking_level`, decided on the server by the rule the call itself follows (`reasoning_request.level_reaches`): OpenRouter, OpenAI, Azure and your own model server for a model the catalogue marks as reasoning, Anthropic and Bedrock for such a Claude model, no other provider. The dial is open only once that answer says yes. While the answer is read it is locked; when the read fails it is locked, says so, and offers Retry; when the model's provider takes no level it is locked with "This model's provider does not take a thinking level."; with no model chosen it is locked with "Choose a model first. The thinking level depends on the model." A locked dial shows Off. Both saves send Off only when the answer says the model takes no level, so a stored level never switches itself on with a later model; while the answer is unknown (being read, its read failed, or no model chosen) they send no level and the stored one stays as it is.
    *   The level applies to Auto only: activation puts it on Auto's model call (off the event loop), and `core/llm/reasoning_request.py` sends it in each provider's request shape. Setting a level enlarges Auto's output budget only where the level is sent: on Anthropic and Bedrock a fixed thinking budget is added on top (it is taken from inside `max_tokens`), elsewhere the reasoning allowance; on Anthropic it never exceeds what the SDK accepts for a call that is not streamed. A provider that refuses the level is asked once more as the request would be with the level off (the saved budget), and the refusal is remembered for a few minutes. Spoken turns (the quick ask, Auto Live) answer with the level Off, always, on the spoken model's own budget; a failover model, or a model a request names, has its budget derived again for that model [frontend/components/settings/orchestrator-settings-config.ts](), [orchestrator/core/llm/reasoning_request.py](), [orchestrator/consumers/chatbot/spoken_model.py]().
2.  **Soul & Personality** (`orchestrator-soul-section.tsx`): Defines the orchestrator's persona, including `personality_mode`, `custom_soul`, and `communication_style`.
    *   `PERSONALITY_PRESETS`: Predefined personality modes like "Friendly," "Professional," "Technical," and "Custom" [frontend/components/settings/orchestrator-settings-config.ts]().
    *   `COMMUNICATION_STYLES`: Options like "Concise," "Balanced," and "Detailed" [frontend/components/settings/orchestrator-settings-config.ts]().
    *   The persona includes the "Manager's Doctrine," a compact set of principles for agent management, which is composed with the base personality voice [orchestrator/core/seeds/seed_auto_agent.py:63-80, orchestrator/core/seeds/seed_auto_agent.py:83-96](). This doctrine is tested to ensure it remains consistent across different parts of the codebase [orchestrator/tests/test_prd226_doctrine.py:106-125]().
3.  **Heartbeat** (`orchestrator-heartbeat-section.tsx`): Configures the orchestrator's proactive monitoring, including `enabled` status, `interval_minutes`, `active_hours`, `timezone` and `checklist`. A saved change applies within about a minute. Its reports go where Notifications sends "Heartbeat complete": the section has no channel field, and one line links to `/settings/notifications`. Run Now and the last result are served to workspace owners and admins (`workspace:manage`).
    *   `PROACTIVE_LEVELS`: Defines how proactive the heartbeat is, from "Silent" to "Fully Autonomous" [frontend/components/settings/orchestrator-settings-config.ts]().
4.  **HARNESS — Self-Optimizing Organization Loop** (`harness-settings-section.tsx`): Configures the HARNESS system, including `enabled` status, `schedule`, and `mode`.

### Orchestrator Configuration Data Flow

The orchestrator's configuration (`orchConfig`) is loaded from `workspace.settings.orchestrator` and the "Auto" agent's settings, and saved back there (`useOrchestratorConfig`, `useOrchestratorSave`) [frontend/components/settings/use-orchestrator-settings.ts](). The `_PERSONALITY_BASE_VOICES` are defined in `seed_auto_agent.py` to avoid import cycles and ensure a single source of truth for personality presets [orchestrator/core/seeds/seed_auto_agent.py:117-128]().

```mermaid
graph TD
    A[SystemLLMSettingsTab (Orchestrator)] --> B[LLM Configuration]
    A --> C[Soul & Personality]
    A --> D[Heartbeat]
    A --> E[HARNESS]

    B --> F[AutoModelField]
    F --> G[Model popup: GET /api/marketplace/llm/catalog]
    C --> H[PERSONALITY_PRESETS]
    C --> I[COMMUNICATION_STYLES]
    C --> J[compose_persona_with_doctrine]
    D --> K[PROACTIVE_LEVELS]

    subgraph Backend
        J --> L[seed_auto_agent.py]
        L --> M[Auto Agent (DB)]
        M --> N[workspace.settings.orchestrator]
    end

    A -- Loads --> N
    A -- Saves --> N
```
**Orchestrator Settings Data Flow**

Sources:
* [frontend/components/settings/SystemLLMSettingsTab.tsx:1-14]()
* [frontend/components/settings/orchestrator-llm-section.tsx:1-7]()
* [frontend/components/settings/auto-model-field.tsx:1-10]()
* [frontend/components/settings/orchestrator-settings-config.ts]()
* [frontend/components/settings/use-orchestrator-settings.ts]()
* [orchestrator/core/seeds/seed_auto_agent.py:5-8]()
* [orchestrator/core/seeds/seed_auto_agent.py:63-80]()
* [orchestrator/core/seeds/seed_auto_agent.py:83-96]()
* [orchestrator/core/seeds/seed_auto_agent.py:117-128]()

## Credentials Tab

The `CredentialsTab` (implemented by `CredentialsTab` component) provides an interface for managing various credentials required by the platform. This includes API keys for external services, database connection strings, and other sensitive information.

### Implementation Details

The `CredentialsTab` component is responsible for displaying, adding, editing, and deleting credentials. It interacts with backend APIs to securely store and retrieve these sensitive values. A model call finds its key in this order: the workspace's own key from Settings → Models while that provider's "use my key" switch is on, then the install's keys (the operator workspace's key, the credential store, the environment, the pod's cloud role) [5.6. LLM Provider Management]().

Sources:
* [frontend/components/settings/SettingsPanel.tsx:49]()

## Channels Tab

The `ChannelsSettingsTab` component allows users to configure and manage various communication channels through which the Automatos AI platform can interact. It draws one card per platform the server serves from its channel drivers (`GET /api/channels/platforms`): today Discord, Slack, Telegram, Webhook URL and WhatsApp.

### Functionality

*   **Channel Management**: Users can add, edit, and remove channel connections.
*   **Configuration**: Each channel requires specific configuration details (e.g., bot tokens, default chat IDs, trigger modes).
*   **Trust Mode**: For legacy bots, `_TRIGGER_MODE_INTEGRATION_KEYS` define integration keys whose values are trust trigger modes, validated upon saving [orchestrator/api/workspaces.py:53-54](). These modes (`telegram_trigger_mode`, `slack_trigger_mode`) allow operators to opt-out to `allow_all` or `communication_only` for ingress trust [orchestrator/api/workspaces.py:46-50]().

### Implementation Details

The `ChannelsSettingsTab` interacts with the backend's channel management APIs. The `integrations` field within `workspace.settings` stores channel-specific configurations. Sensitive tokens are masked when retrieved via the `GET /api/workspaces/current` endpoint for security [orchestrator/api/workspaces.py:86-94]().

Sources:
* [frontend/components/settings/SettingsPanel.tsx:50]()
* [orchestrator/api/workspaces.py:46-50]()
* [orchestrator/api/workspaces.py:53-54]()
* [orchestrator/api/workspaces.py:86-94]()

## Webhooks Tab

The `WebhooksSettingsTab` component allows users to configure webhooks for their workspace. Webhooks enable external systems to receive real-time notifications or trigger actions within the Automatos AI platform.

### Functionality

*   **Webhook URL Display**: Displays the unique webhook URL for the workspace to its owners and admins; every other role reads a line that says who can see it. This URL is constructed using the `BACKEND_URL` and the workspace's `webhook_key` [orchestrator/services/workspace_view.py]().
*   **Webhook Key Management**: The `webhook_key` is automatically generated if missing for older workspaces [orchestrator/services/workspace_view.py]().
*   **Integration Settings**: The `_ALLOWED_INTEGRATION_KEYS` set defines which keys are permitted within `workspace.settings.integrations`, including various channel-related tokens and trigger modes [orchestrator/api/workspaces.py:38-51]().

### Implementation Details

The `WebhooksSettingsTab` interacts with the `/api/workspaces/current` endpoint to retrieve and potentially update webhook-related settings. The `webhook_key` is a crucial identifier for secure webhook communication [orchestrator/api/workspaces.py:82-83]().

Sources:
* [frontend/components/settings/SettingsPanel.tsx:48]()
* [orchestrator/api/workspaces.py:38-51]()
* [orchestrator/api/workspaces.py:77-79]()
* [orchestrator/api/workspaces.py:82-83]()

## Notifications Tab

The `NotificationsSettingsTab` component sets where each event notifies the signed-in person, and holds their own **Pause suggestions** switch.

### Functionality

*   **Events**: drawn from the server's list, in its groups (`GET /api/notification-preferences/events`): every event the dispatcher sends, except the phone-only digest and room-mention switches. "Heartbeat complete" is where heartbeat reports go.
*   **Destinations**: In-app, Telegram, Slack, Webhook or Silent, with an on/off switch. An event nobody has set says it goes to the bell. A Telegram, Slack or webhook destination with no connected channel says it is not delivering (the dispatcher posts such a notice in the bell instead), and cannot be picked for another event until a channel is connected.
*   **Who changes which**: an event raised for the whole workspace (tasks, questions, reviews, heartbeats, reports, Playbooks, social posts, billing) says "For the whole workspace." and is set by an owner or admin, for everyone; for anyone else its controls are read-only and say "An owner or admin can change it." Every other event (approvals, Auto's messages and suggestions, Missions, the watcher) is each person's own.
*   **Pause suggestions**: the person's own (`GET`/`PUT /api/proactive/me`).

### Implementation Details

A change sends `PUT /api/notification-preferences` for that one event, with the event's phone push rows kept. The server writes a workspace event's row as the workspace's and refuses it (403) for anyone who is not an owner or admin. The read and its types live in `frontend/components/settings/notifications/`.

Sources:
* [frontend/components/settings/NotificationsSettingsTab.tsx]()
* [frontend/components/settings/notifications/]()

## API keys Tab

`ApiKeyManager` lists, creates and revokes the workspace's own API keys (`/api/api-keys`, the `sdk_api_keys` table). It is in the hosted edition only.

*   **Public keys** are for the widget in a web page, limited to the allowed domains.
*   **Server keys** are for a product's own backend. They can chat with a lean agent, manage each end user's memory, manage the workspace's documents and report an agent's reply, each under its own scope.

The full key is shown once, when it is created, and creating one needs step-up.

A server key can be given the models a request through it may ask a lean agent for (PRD-287 US-408): "Models a request may ask for" in the create form opens the several-at-once model form and sends `model_allow_list`. The keys table shows each server key's count ("None" when it names none), and an owner or admin can change the list afterwards with "Edit allowed models", which saves through `PATCH /api/api-keys/{key_id}` under the same step-up as creating a key. A lean agent's own list is on its Model tab, under the runtime profile.

Sources:
* [frontend/components/settings/ApiKeyManager.tsx]()
* [frontend/components/settings/api-keys/]()

## Models Tab

`ModelsTab` (PRD-287 §4.5) is at `/settings?tab=models` in both editions; an old `/settings?tab=model-keys` link lands there and the address is rewritten (`MOVED_SETTINGS_TABS` in `use-settings-tab.ts`). Top to bottom:

1. **Header**: how many models this workspace can use, from how many providers (the catalogue's `provider_groups`). A system admin also sees when the list was last updated and **Update list**, which refreshes each provider's list in turn (`POST /api/marketplace/llm/sync/{provider}`).
2. **Agents that cannot run** (US-405, §4.7), drawn only when `GET /api/models/agents/cannot-run` lists at least one. Each row gives the agent's name (Auto as "Auto"), its model and provider, the server's sentence for why (no key, key refused, retired, outside the limit), and the fix: **Move to <model>** when the read offers one, which posts that one agent to `POST /api/models/agents/move` with `"to": "fix"`; otherwise the sentence's own way out. A row whose key is missing or refused links to that provider's block under Providers (`#model-provider-<provider>`). Someone who may not change agents (`agents:update`: owner, admin, editor) reads the rows with no buttons; Auto's fix is offered only to an owner or admin. A move the server refused shows its reason on the row. Below the rows, quietly, the agents running through a fallback, each with the server's sentence ("running through OpenRouter (no OpenAI key)"). A failed read is one plain line.
3. **Default model**: the model Auto runs on, in the closed model field, with "Reset to this install's default". It reads and saves the same setting as Auto's settings (`PUT /api/workspaces/current/orchestrator`); an editor or member sees it and cannot change it.
4. **Providers** (`ApiKeysSettingsTab`): one block per provider with how many of its models the workspace can use, who pays, the state of the workspace's own key and its saved endpoint or address (for key managers), then the key row (masked key, "use my key", Test, Delete, your own model server's Models). Bedrock's block says which region the install's Bedrock calls go to. An owner or admin gets **Add key** and **Replace**: Replace saves the new key, and deletes the old one only after the new one passes; a new key that fails is removed and the old one kept. Azure OpenAI adds "Your deployments" (on the workspace's own Azure key) and, for a system admin, "This install's deployments". Where the install keeps keys to itself, nobody is offered a key and the card says so. The platform's own provider keys stay under System Settings → API Keys, for admins.
5. **Limit this workspace to chosen models** (US-401, D2): a switch, one sentence on what it does, and while it is on, the list (each model's name, the provider that serves it and who pays). It reads `GET /api/models/limit/models`. An owner or admin switches it and changes the list; anyone else sees whether it is on and the list, with no switch and no buttons.
   - Switching it on asks `PUT /api/models/limit/switch` without `confirm` first, and shows the answer's preview in a dialog: the agents that would stop, by name and model, and a tick box to move them to the workspace's default (or the route's sentence when no move can be offered), then how the list starts (the models the workspace had already added). Only **Switch the limit on** sends `confirm`, with `move_agents` as ticked. Switching it off is one plain confirm.
   - **Remove** on a model previews and confirms the same way (`POST /api/models/limit/models/remove`).
   - **Add models** opens the several-at-once form over every model the workspace can see, leaving out those already on the list; a model outside the limit can be ticked there. It sends `POST /api/models/limit/models`.
   - Every change reads the limit and the model catalogue again, so the popup and All models follow. A route's refusal is shown in its own sentence. The popup's footer links here (`/settings?tab=models#model-limit`).
6. **All models**: the model popup's list and details, to read and search; `?model=<provider>:<model id>` (or a bare model id) opens that model.

**After a key is saved or tested** (US-402, US-403, R16): the same result wherever a key passes: Add key and Replace here, Test (in a dialog), the key form inside the model popup, and the shared key card (onboarding, the trial-ended banner and Auto's card in chat). When the answer's `auto_move` says Auto moved, one line reads "Auto now runs on <model> (<provider>)."; when Auto still cannot run and was not moved (`no_suggested_model`, `refused`, `failed`), the answer's own reason. When `agents_to_move` lists agents, they are named with their models, with how many more when the answer counts more, and one button, **Move them too**, posts their ids with `"to": "default"` and then shows who moved and who did not, each with why. Nothing moves before the press. The form or dialog stays open on the result until **Done**; with nothing to say it closes as before. Every key save, test and move reads the catalogue, the agents that cannot run, the agents' own queries and Auto's model again.

**The key card** (PRD-287 D12, US-502): one component, `components/models/key-card/key-card.tsx` (`KeyCard`), in every edition. Told a provider, it is the masked key entry for that provider with one line of context; not told one, it is the power-up (OpenRouter recommended, the other providers beneath it, Settings, "Maybe later"). It is built from the key form's fields (`api-key-fields.tsx`: a password field with autocomplete off, the address where the provider's key carries one, an Anthropic workspace) and saves through `use-add-api-key.ts`, so a passing key shows the provider's check and the follow-up above in place of the form, and a refused key keeps the form with the provider's own words. The key lives only in the form's state and the one `POST /api/keys` body: the field is cleared when the save answers, and the save is dropped from react-query's mutation cache. Three callers draw it:

- **Onboarding** (`onboarding/power-up-card.tsx`, `PowerUpCard`) at the `powerup` stage, and the **trial-ended banner** (`onboarding/trial-exhausted-banner.tsx`), which embeds `PowerUpCard`. Both are hosted-only, so `PowerUpCard` keeps the `isSaaS` gate; a key that passed reads the workspace again.
- **Auto in chat**: a reply's `model_key@1` parts (`{provider, label, needs_address, reason}`; never a key), read with the other turn parts in `lib/chat/turn-parts.ts` (`modelKeysOfMessage`: live from the `turn_parts` frame, else the saved parts; a part with no provider slug is not drawn, each provider once), go through `MessageWithReceipts` to `ThreadCards`, which draws `components/proactive/thread-model-keys.tsx` right after the connect cards: one card per provider, in order, fixed to it, with the part's reason. An owner or admin gets the form; anyone else reads "Ask an owner or admin to add a key for <label>."; where the install keeps keys to itself (D14) the card says its administrator sets the keys. A provider whose key works (the catalogue's `provider_groups`, read through the Models tab's `useModelsSummary`) reads "<label> has a key that works." with no form. None on a read-only chat. A theme's `cards.ReplyExtras` draws the same cards; no `ReplyExtraKind` names them yet.

Sources:
* [frontend/components/settings/models/models-tab.tsx]()
* [frontend/components/settings/models/limit/]()
* [frontend/components/settings/models/agents/]()
* [frontend/components/settings/ApiKeysSettingsTab.tsx]()

## Session Mode Tab

The `SessionModeTab` is a local-edition-only feature that provides status and pairing information for the CLI host lane [frontend/components/settings/SettingsPanel.tsx:36, frontend/components/settings/SettingsPanel.tsx:104-108]().

### Functionality

*   **Status Display**: Shows the current status of the CLI host service.
*   **Pairing Information**: Guides users through the process of pairing their local CLI with the Automatos AI platform.

### Implementation Details

This tab is specifically designed for local deployments where users might interact with the platform via a command-line interface. It provides necessary information for establishing and maintaining that connection.

Sources:
* [frontend/components/settings/SettingsPanel.tsx:36]()
* [frontend/components/settings/SettingsPanel.tsx:104-108]()

## Widget SDK Tab

The `WidgetSdkTab` component provides tools and information for embedding Automatos AI widgets into external websites or applications.

### Functionality

*   **Embedding Instructions**: Provides code snippets and guidelines for integrating the widget SDK.
*   **Configuration**: Allows customization of widget behavior, appearance, and data sources.
*   **Keys**: the widget's public key is created under the API keys tab, which the Widget SDK tab links to.

### Implementation Details

The `WidgetSdkTab` interacts with the backend's widget API (`api/widgets` router) which handles chat, authentication, session management, configuration resolution, document access, and data schemas. It also enforces CORS and rate limiting for widget interactions [28.1. Widget API & Session Model]().

Sources:
* [frontend/components/settings/SettingsPanel.tsx:52]()

## Icons

The `SystemIconsSettingsTab` (accessed via the System Settings tab) allows for the management of system icons. This likely involves uploading, selecting, or configuring icons used throughout the application UI.

### Implementation Details

This tab would interact with backend services responsible for storing and serving icon assets, potentially allowing for custom branding or visual adjustments.

Sources:
* [frontend/components/settings/SystemSettingsTab.tsx:35]()

---