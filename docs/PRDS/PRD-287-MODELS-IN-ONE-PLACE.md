# PRD-287: Models in one place — a key is all it takes, and one popup wherever a model is chosen

**Status:** Reviewed by the owner on 1 Dec 2026. Decisions D1 to D25 are settled (§7). D26 to D31 were found while building Waves 1 to 3, and the owner answered them on 2 Dec 2026 (§7). Waves 1 and 2 are merged (#1725, #1728). Waves 3 to 5 are built in one pull request (#1736). Still open: the boxes that need a browser or a phone (US-302, US-304, US-405, US-407), and the column drop (US-505), which this PRD puts in a later release.
**Owner:** Gerard
**Grounded on:** `automatos-ai` `main @ 7258b2e1a`, read on 1 Dec 2026, and checked again on 2 Dec 2026 at `22d01d5c7`, after `PRD-285` and `PRD-286` merged. What those two changed for this PRD is in §2.1.
**Labels:** **[T]** read in code; **[I]** intended, to be confirmed during build. Line numbers in §2 are those of `7258b2e1a`; the two merges moved code in most of those files.
**Relates to:** `PRD-15` (model registry), `PRD-54` (LLM Marketplace and a workspace's own keys), `PRD-223` (model governance), `PRD-230` (packages; its rule that every Marketplace pick is registered to the workspace), `PRD-234` (session mode), `PRD-236` (provider registry, one catalogue row per provider and model), `PRD-265` (credits), `PRD-270` (public Marketplace), `PRD-284` (install-wide model lock), `PRD-285` (your own model server), `PRD-286` (tools in one place: the same change, for apps).
**Type:** Consolidation. One rule and one picker replace six. The "add to workspace" step, the Marketplace's LLMs tab and three routers' unused routes are deleted.
**Build order:** after `PRD-285` Wave 1 and `PRD-286` Wave 3, which edit the same files (D16). Both PRDs merged in full by 2 Dec 2026.

Paths are under `orchestrator/` unless they start with `frontend/` or `docs/`. `docker-compose.yml`, the three guides named in §4.9 and `scripts/sync-skills.py` are at the repository root.

---

## 1. Introduction

Four words are used the same way throughout:

- A **provider** is a service that runs models: Anthropic, OpenAI, OpenRouter, a server you host.
- A **model** is one model as one provider serves it. Claude Sonnet served by Anthropic and by OpenRouter is two entries, each with its own price. The code calls an entry a route.
- A **key** is what lets a workspace call a provider. It is the workspace's own, or the install's: Automatos's on the hosted edition, the operator's on an install someone runs themselves.
- **Callable** means a key for the model's provider works for this workspace now, by the same rule the call itself uses.

Today a person finds a model on Marketplace → LLMs, presses **Add to Workspace**, then goes to an agent or to Settings and picks it from a dropdown. That flow has five problems:

1. **The step protects nothing.** Nothing that runs or saves a model reads the workspace's list **[T]**. It only decides what the dropdowns show.
2. **A key does not do what the product says it does.** Onboarding tells people a saved key "unlocks the full model catalogue" **[T]**. The dropdowns still list only what was added.
3. **Most providers have no model list.** Three providers can refresh their list. The rest hold a hand-written starting list, and nothing refreshes any list on a schedule **[T]**.
4. **Six places choose a model, in six ways.** One is a pair of dropdowns, one is a box to type an id into, one offers two fixed models **[T]**.
5. **The details view shows ratings that only hand-written rows have,** and draws any word it does not know as "Moderate" **[T]**.

This PRD replaces the flow with one rule: **a model can be chosen when it is callable.** One popup shows the models, wherever a model is chosen. Settings holds the keys and the full list. Auto gets actions and skill text that match.

---

## 2. What exists today

| Area | Today | Where |
|---|---|---|
| Provider registry | One list of 11 providers; a provider is code. | `core/llm/providers.py:124-190` **[T]** |
| A workspace's keys | Table `user_api_keys`. A key is checked when saved. A key that passes is stored active and switches the provider's "use my key" setting on (`workspaces.settings.byok_overrides`). A key that fails is stored inactive, and the Test button does not switch it back on. | `api/user_api_keys.py:256-273, 297-355, 398-426` **[T]** |
| Which key a call uses | One resolver: the workspace's own key when its switch is on, then the operator workspace's key, the credential store, the environment key, the pod's cloud role. | `core/llm/key_resolver.py:56-82, 159-182` **[T]** |
| Who pays | A call on the workspace's own key is never charged. On the hosted edition a call on Automatos's keys needs credits; a workspace without them runs on its own keys only. | `services/credits/routing.py:1-21`, `modules/agents/factory/agent_factory.py:479-500` **[T]** |
| The catalogue | Table `llm_models`, one row per provider and model, shared by the install. | `core/models/core.py:57-126` **[T]** |
| Refreshing the catalogue | `openrouter`, `nvidia` and `anthropic` only. The only callers are two routes; no job runs them. The button is drawn for system admins. | `core/services/provider_catalog_sync.py:46`, `api/llm_marketplace.py:700`, `api/openrouter_marketplace.py:310`, `frontend/components/marketplace/marketplace-llms-tab.tsx:336` **[T]** |
| The workspace's list | Table `workspace_models`. Written by the Marketplace's install route, Auto's `platform_install_model`, the install cascade, the package installer, a new workspace's seeding (up to four models) and the lock's Bedrock seeding. | `api/llm_marketplace.py:567-606`, `modules/tools/discovery/handlers_marketplace.py:559`, `modules/tools/discovery/cascade_installer.py:239`, `services/package_installer.py:382`, `services/workspace_model_seeding.py:70`, `core/llm/bedrock_catalog.py:507-540` **[T]** |
| Who reads that list | The two "installed" routes, Auto's `platform_list_workspace_models`, and the policy check, which reads only a row's approval columns and passes when there is no row. | `api/llm_marketplace.py:503-549`, `modules/tools/discovery/handlers_marketplace.py:282`, `core/llm/model_policy.py:96-136` **[T]** |
| "Can this workspace call it?" | Worked out per model as `key_available`, by a second copy of the key rule. It counts a saved key whose switch is off. It counts the environment's AWS credentials as a Bedrock key, and the default compose file sets those to the file store's user. | `api/llm_marketplace.py:286-341`, `core/llm/providers.py:171-173`, `docker-compose.yml:389` **[T]** |
| Running a call | The agent's saved provider and model. With no key for that provider, the call goes through OpenRouter when that key resolves. | `modules/agents/factory/agent_factory.py:547-596` **[T]** |
| Saving a model | The agent save, Auto's settings save and Auto's two agent tools accept any catalogue model and run the policy check. None asks whether the model was added, or whether a key exists. | `api/agent_model_config.py:47-70`, `api/workspaces.py:905-932`, `modules/tools/discovery/handlers_agents.py:212-249, 352-379` **[T]** |
| Policy | The install-wide lock, a workspace's approval row, and the list of models allowed in Auto's seat. | `core/llm/model_policy_install.py`, `core/llm/model_policy.py:65-186` **[T]** |
| The agent picker | One component in three screens, listing the "installed" route's answer. Its files: 558, 1,071, 1,916 and 995 lines. | `frontend/components/agents/model-selector.tsx:145`, `create-agent-modal.tsx:759`, `agent-configuration-modal.tsx:1548`, `agent-configuration.tsx:867` **[T]** |
| Auto's settings | Two dropdowns, provider then model. The provider list carries a hard-coded "Local Model" entry that names no provider in the registry. | `frontend/components/settings/orchestrator-llm-section.tsx:68, 254` **[T]** |
| The install's defaults | For a system admin: a provider dropdown and a box to type a model id into. The save checks the id against the install lock only. | `frontend/components/settings/LLMTierCard.tsx:194-240`, `api/system_settings.py:73-84` **[T]** |
| Fallback model | Two controls that disagree: one lists the whole catalogue, one offers two fixed models. The value is read in one place, when an agent is first created through the factory, and never when an agent runs. | `frontend/components/agents/create-agent-modal.tsx:104, 848`, `agent-configuration-modal.tsx:1679-1680`, `modules/agents/factory/agent_factory.py:673` **[T]** |
| Allowed-model lists | A lean agent and a server key each carry a list of models a turn may answer on. They are set through the API; no screen edits them. | `consumers/chatbot/lean_request.py:26`, `api/api_keys.py:90-98` **[T]** |
| Marketplace LLMs tab | A member tab, a card, a details popup, a visitor's tab, deep links and a public read. | `frontend/components/marketplace/marketplace-llms-tab.tsx` (720), `llm-model-card.tsx` (573), `llm-model-detail-modal.tsx` (452), `public/public-llms-tab.tsx`, `deep-link/`, `services/marketplace_public/llms.py` **[T]** |
| Details | Ratings from the row's `capabilities`, drawn as bars; a word the screen does not know is drawn as "Moderate". The refreshes write no ratings. | `frontend/components/marketplace/llm-model-detail-modal.tsx:272`, `core/services/provider_catalog_sync.py:160` **[T]** |
| Facts the catalogue drops | OpenRouter's cache stores what a model accepts (images, audio, files) and whether it does JSON output and reasoning. The catalogue row keeps tools, vision and streaming only. | `core/models/openrouter_cache.py:59-70`, `core/services/provider_catalog_sync.py:143-164` **[T]** |
| Key screens | Settings → Model keys, for a workspace's own keys; a card for the install's keys, in System Settings; a key card in chat on the hosted edition only. | `frontend/components/settings/SettingsPanel.tsx:92`, `frontend/components/settings/PlatformApiKeysCard.tsx`, `frontend/components/onboarding/power-up-card.tsx:69` **[T]** |
| Installing an agent | The copy keeps the template's model and the model is added to the workspace. Nothing checks a key. A template marked as a session agent is copied as one on any edition. | `modules/tools/discovery/cascade_installer.py:78-92, 151, 217-272` **[T]** |
| A new agent's model | The install's default, from system settings. | `core/llm/new_agent_model.py:32-49` **[T]** |
| Session agents | Local edition only. The agent's API model is not used; the session's own model word is. The model picker is still drawn under one, with a line saying it does not apply. | `core/editions.py:207, 239, 275`, `core/cli_presets.py:28-41`, `frontend/components/agents/runtime-section.tsx:546, 598` **[T]** |
| A model its provider retired | The catalogue row is marked `deprecated`; an agent on it is refused a task, and a save of it is refused. | `core/llm/model_refusals.py:89-121`, `api/agent_model_config.py:18-30` **[T]** |
| Auto | `platform_list_llms` reads OpenRouter's cache only. `platform_list_workspace_models` and `platform_install_model` serve the add step. The agent tools tell Auto to use "a model that platform_list_workspace_models lists". Auto has no action that takes a key, on purpose. | `modules/tools/discovery/handlers_tools_llms.py:91`, `actions_marketplace.py:176`, `actions_model_install.py:19`, `handlers_agents.py:370`, `handlers_api_keys.py:11-12` **[T]** |
| Auto's skill | Authored in the `automatos-skills` repo: the charter (v2.4.7) and the cookbook (v1.1.3), where the model passages are. The seed here is v2.3.7. | `core/seeds/platform-management-skill.md:4`, `scripts/sync-skills.py` **[T]** |
| Unused code | In the web app: nine hooks in `use-model-api.ts` with no caller; `use-openrouter-api.ts` with no importer, so no `/api/openrouter` route is called; six `/api/models` routes with no caller, and a seventh (`/api/models/`) called only by a fallback control; `lib/ai/models.ts`. Three agent routes with no caller (`create-specialized`, `batch-create`, `switch-model`); the first two pass the factory arguments it does not take. | `frontend/hooks/`, `api/openrouter_marketplace.py`, `api/models_endpoints.py`, `api/agent_endpoints.py:83-89, 350-356`, `modules/agents/factory/agent_factory.py:619-623` **[T]** |

### 2.1 What changed on main after §2 was read

Read at `22d01d5c7` on 2 Dec 2026. Each row is a fact the build starts from.

| From | What is on main now | Where |
|---|---|---|
| `PRD-285` | A twelfth provider, `own_server` ("Your own model server"). Its model names are the customer's own, its key is optional, and its calls are never sent to another provider. Azure shares the first of those. | `core/llm/providers.py` (`names_as_given`, `key_optional`, `no_fallback`) **[T]** |
| `PRD-285` | The key rule gained helpers this PRD reuses: `own_key_row` (a workspace's own key, read without decrypting it), `install_can_call` (can the install itself call a provider) and one key per install lock. | `core/llm/key_resolver.py`, `core/llm/providers.py` **[T]** |
| `PRD-285` Wave 4 | A catalogue row can belong to a workspace. `llm_models` is unique on provider, model and workspace, and `listed_clause` keeps one workspace's rows out of another's list. | `core/models/core.py:63-66`, `core/llm/own_server_models.py:173` **[T]** |
| `PRD-285` | Routes that name the models on a model server, and their screens. | `api/own_server_models.py`, `frontend/components/settings/own-server/` **[T]** |
| `PRD-285` | Three more writers of `workspace_models`: adding a model on a server, the install's seed for every workspace, and a new workspace's seeding. | `core/llm/own_server_models.py:412, 430`, `core/llm/own_server_catalog.py:139`, `services/workspace_model_seeding.py:88` **[T]** |
| `PRD-285` | `GET /api/models/where-calls-go` lists where each caller other than an agent sends its calls. It stays. | `api/models_endpoints.py:125`, `core/llm/call_map.py` **[T]** |
| `PRD-285` | A refusal from a model server is not remembered, so it never retires a row. | `core/llm/model_refusals.py:49-56` **[T]** |
| `PRD-286` | The Marketplace has no Applications tab. Its tabs are Themes, Packages, Agents, Playbooks, LLMs and Capabilities. | `frontend/components/marketplace/category-tabs.ts` **[T]** |
| `PRD-286` | An expired app sign-in notifies through the dispatcher as `app_sign_in_expired`, in the `needs_answer` push type. D11 follows that pattern. | `core/services/notification_dispatcher.py:131`, `core/composio/expiry_notice.py` **[T]** |
| `PRD-286` | Auto shows a connect card under its reply. D12's key card follows that pattern. | `modules/tools/discovery/card_question_apps.py` **[T]** |
| `PRD-286` | The three agent screens share one Tools picker and are shorter: 1,018, 1,869 and 945 lines. | `frontend/components/agents/` **[T]** |
| Both | The skill seed is v2.3.9. The migration head is `prd285_w4_models_per_workspace_20261202`. | `core/seeds/platform-management-skill.md:4`, `tests/test_prd209_alembic_single_head.py:211` **[T]** |

---

## 3. Goals and non-goals

### Goals

- **A key is all it takes.** Saving a key for a provider makes that provider's models choosable everywhere. Nothing is added to a workspace.
- **One popup.** Every place that chooses a chat model opens the same popup and shows the same closed field.
- **Callable means callable.** One function answers "can this workspace call this provider, and who pays". The popup, the saves and Auto read it, and it agrees with the call.
- **Who pays is always said.** Every model shows it in words: your key, paid with credits, the install's key, free, your server.
- **Every provider has a model list.** A list read with a key, a list the person names, or a built-in list.
- **An owner can still limit.** One switch narrows a workspace to chosen models. It is off unless someone turns it on.
- **A first key gets Auto running.** No visit to a model setting is needed.
- **An agent that cannot run says so,** with the reason and the fix, and its owner is told once.
- **Auto matches.** Its actions and skill describe this flow.
- **Every edition.** Local, hosted and enterprise behave the same; what differs is who holds the keys.

### Non-goals

- **Session agents.** Unchanged (`PRD-234`). The popup is not drawn for one.
- **The embeddings model and media models.** Embeddings keep their own control, because a change means re-embedding. Media models are untouched.
- **How a call is routed.** The order the resolver tries keys in and the OpenRouter fallback stay as they are (K1). Two settings can close one lane each: D14 and D22.
- **Credits, plans and the trial** (`PRD-265`), **the install lock's rules** (`PRD-284`) and **Auto's seat policy** (`PRD-223`).
- **Running a model server** (`PRD-285`). This PRD lists that server's models.
- **Ratings, comparisons and cost estimates.** The details show facts (D7).
- **Failover for an agent.** The unused control is deleted, not built (D17).
- **A workspace's private models,** such as fine-tunes a key can see (D25). They wait for catalogue rows that belong to a workspace, which `PRD-285` brings.
- **The product website.** Saying which models Automatos supports there is separate, later work.

---

## 4. Design

### 4.1 One rule: callable (Wave 1)

One function answers, for a workspace and a provider: is it callable, who pays, and when it is not callable, why. As built in Wave 1 it is `workspace_provider_access` in `services/provider_access.py`. It sits in `services/`, not `core/llm/`, because it asks the credits rules, which live there.

- **R1. One answer.** The popup's read, the model saves, Auto's actions, the readiness check and the list of providers a workspace's data goes to all read this function. `_get_available_providers` is deleted. It reads key presence only and never decrypts a key. A test holds it to the resolver: for every lane, it says "callable" exactly when `resolve_provider_key` returns a key.
  - The presence reads that `services/ai_providers.py` held moved into it, so there is one copy of each. The resolver and the presence read share `key_resolver.own_keys_readable`, `switched_on_providers` and `usable_own_key_clauses`.
  - The resolver looks a workspace's key up under the provider's registry name first, whatever name the caller used, so an agent saved as `aws_bedrock` finds a key saved as `bedrock`. Before Wave 1 it missed that key while the access answer said "callable".
  - Its answers are stable words. Who pays: `own_key`, `credits`, `install_key`, `free`, `own_server`. Why not: `no_key`, `no_credits`, `own_key_only`, `locked`.
- **R2. The switch counts.** A workspace's own key counts only while that provider's "use my key" switch is on, as in the resolver. The switch stays (D5).
- **R3. Credits count.** On the hosted edition the install's keys count only while the workspace can pay for them, by the factory's own check (`_platform_unfunded`). When it cannot, those providers are shown closed, with "Top up, or add your own key".
- **R4. A key has a state.** `works`, `refused` or `not_checked`, with when it was checked and, for `refused`, the provider's own words.
  - It is written when a key is saved, when Test is pressed, by the daily check (§4.2), and when a call is refused for the key itself. In the last case the key is checked once more before anything is written, so one odd error never marks a working key.
  - A check nobody is watching (the daily check, and the second check after a refused call) has 60 seconds. One that runs longer writes nothing, as an unreachable provider writes nothing.
  - The Azure key check is held to the limits the check of a model server has (30 seconds, 4 MiB). Reaching one says so in a plain sentence and leaves the key's state as it was.
  - A key that was inactive and passes Test is made active, and its "use my key" switch goes on as a passing Save's does, unless the install refuses switching on (a lock, or keys kept to the install). Before Wave 1 it stayed inactive. A key that was already active keeps its switch as the person set it: Test never turns on a switch somebody turned off.
  - As built: `user_api_keys` gains `check_status`, `checked_at` and `check_message`. The message is the provider's own words with the key cut out, and only a person who manages keys reads it. The key is cut whole, in part and in any letter case, in the same step that shortens the words, and that step reads only as much of the provider's text as it keeps.
  - A key that was inactive before this wave starts as `not_checked`, not `refused`: it may have been saved while its provider could not be reached.
  - A call counts as "refused for the key" only on a typed 401 or 403 from the provider. Google, Bedrock and HuggingFace give no such signal on a call, so for them the state changes only at Save, at Test and in the daily check.
  - **What a `refused` key does to calls is decided in Wave 4 (D26).** In Wave 1 the state is recorded and nothing else changes: a key refused at Save is stored inactive and not used, as before, and a key refused later stays in use and its calls fail in the provider's words, as before.
  - **[I]** An install key's state is its provider's last refresh, which the sync job table already records.
- **R5. Who pays** follows from the lane the resolver would use:

| Lane | Label |
|---|---|
| The workspace's own key | "Your key" |
| The install's key, on an edition that bills | "Paid with credits" |
| The install's key, on an edition that does not bill | "Install's key" |
| A provider that does not charge (NVIDIA's trial) | "Free", with the provider's terms note |
| Your own model server (`PRD-285`) | "Your server" |

- **R6. A fallback is named.** The fallback is unchanged: a model whose provider has no key runs through OpenRouter when OpenRouter is callable and serves it. The popup lists a model under the provider that will serve it, so a new choice never relies on the fallback. An agent that is running by fallback shows it: "running through OpenRouter (no Anthropic key)".
- **R7. Bedrock is not callable from the file store's credentials (D22).** The environment's AWS credentials count for Bedrock chat only when the install says so, with one setting, `BEDROCK_USES_ENVIRONMENT_CREDENTIALS`, off by default.
  - The pod's cloud role, a lock that names Bedrock, and a Bedrock key a workspace saved all count as today.
  - The call follows the same setting, so the popup and the call agree: the resolver's environment lane, a settings tier set to Bedrock, and the fit that moves a model to a provider with a key (`providers.env_chat_key`).
  - With the setting off and the pod's cloud role off, a Bedrock chat client that has no key of its own, or a key ID without its secret, is refused with a configuration message. It never falls through to the server's own AWS credentials.
  - Bedrock embeddings and file storage read the environment's credentials exactly as before.
  - An install that runs Bedrock on environment credentials today switches the setting on. The release note says so, and the setting's name goes in `orchestrator/reports/config-surface.json`.

**Who may do what.**

| Action | Who |
|---|---|
| Choose a model for an agent | Anyone who can edit agents (`agents:update`), as today |
| Add, test, replace or delete a workspace's key; use the switch | Owner and admin (`workspace:manage`), as today |
| Set the limit and its list (§4.5) | Owner and admin (`workspace:manage`) |
| Start a catalogue refresh | System admin (`require_system_admin`), as the tools refresh since #1705 |
| Set the install's defaults and the suggested models | System admin, as today |

**Keys kept to the install (D14).** One install setting, `WORKSPACE_KEYS_ALLOWED`, on by default, decides whether a workspace may use a key of its own.

- On, nothing changes.
- Off, the routes that save or test a key refuse with the reason (422), and so does turning a switch on, whether a person or Auto asks. The resolver skips the workspace's own lane. A key saved earlier is kept and is not used. Turning a switch off is still allowed.
- Every other reader of a workspace's own key follows the same rule (`key_resolver.own_keys_readable`): the Analytics card that reads OpenRouter's balance, the web search and onboarding checks, and the credits rule "this workspace has keys of its own".
- The reasons a provider is not callable keep their codes and change their words: they say the install's administrator sets the keys, and never ask the workspace to add one.
- The provider registry the screens read says so (`workspace_keys`), so a later wave's screens offer no "Add a key".
- The setting's name goes in `orchestrator/reports/config-surface.json`.

### 4.2 Every provider has a list (Wave 1 and Wave 2)

- **R8. Where each list comes from.**

| Provider | Its list | Change |
|---|---|---|
| OpenRouter, NVIDIA | The provider's public list | None |
| Anthropic | Its models list, read with a key | None |
| OpenAI, Google, DeepSeek, Grok / xAI | The provider's models list, read with a key **[I]** | New. Size, price and abilities are borrowed from OpenRouter's entry for the same model, as the NVIDIA and Anthropic refreshes already do. A model with no such entry is listed with "size not published" and "price not published". Ids that are not chat models are left out. |
| Azure OpenAI | Named by the workspace: each deployment's name, and which model it is (D13) | New. Facts are borrowed from that model's entry. |
| Your own model server | Named by the workspace or the install (`PRD-285` §5.4) | From `PRD-285` |
| AWS Bedrock | Bedrock's own list, read with the install's own AWS credentials, for the install's region (D13, D27) | New, on an install with no lock. Facts come from the built-in table in `core/llm/bedrock_catalog.py` where it matches the id. A locked install keeps its own seeding. |
| HuggingFace | The hand-written list | None |

  As built in Wave 2:
  - **OpenAI, Google, DeepSeek, Grok / xAI** (`core/services/keyed_model_lists.py` reads, `keyed_catalog_sync.py` writes). Each list is read with the key the workspace's calls use, sent as that provider's key check sends it: a bearer token, and for Google the `x-goog-api-key` header the Gen AI SDK sends; never in a URL. DeepSeek's address is the registry's (`DEEPSEEK_BASE_URL`). OpenAI and Google have no address in the registry, so theirs are named constants; xAI's is built on the Grok client's own base. xAI is read from its language-models list, Google page by page, keeping only what answers `generateContent`.
  - **Each read is bounded:** 30 seconds a step, 60 seconds for the whole read, 4 MiB a page, 10 pages, 2,000 models, asked uncompressed. A read past any of them, a refusal, an error or an answer not in the form expected writes nothing and records a failed job. The words never carry the key.
  - **Borrowing** goes through the Anthropic sync's own lookup (`openrouter_twin`). It tries the id with the provider's OpenRouter prefix, then each alias the list names, and matches only exactly. The twin brings size, price, tools, vision and the facts, refreshed on every sync.
  - **With no twin:** size is the provider's stated one (Google's limits), else 0 ("not published"); price stays NULL ("not published"); tools and vision stay NULL (not known).
  - **Where the edition bills, a model with no price to store is not added until its price is known** (`core/services/priced_routes.py`, for every list read with a key, Anthropic's included, and Bedrock's). An existing row of it keeps its state, and its id still keeps a route from being retired. A price is an input and an output price, both finite and not negative, at least one above zero; anything else is no price on every edition: it never replaces a stored price, and a new row without one starts with its price empty, not 0.
  - **Retiring never touches a route that belongs to a workspace,** for every list.
  - **What is left out:** ids carrying a non-chat marker (`NON_CHAT_ID_MARKERS`, and for OpenAI `OPENAI_COMPLETION_ONLY_MARKERS`) and fine-tunes (`ft:`, D25).
  - **R9** is Wave 1's, shared with Anthropic (`keep_existing_state`). With the install's key, an id the list names as an alias of a listed model is not retired.
  - **Bedrock** (`core/services/bedrock_model_list.py` reads, `bedrock_list_sync.py` writes; D27) reads Bedrock's own list on an install with no lock, for the install's region (`AWS_REGION`). Two operations of Bedrock's control plane (service `bedrock`, API version 2023-04-20):
    - `ListFoundationModels` with `byOutputModality=TEXT`: one answer, no paging;
    - `ListInferenceProfiles` with `typeEquals=SYSTEM_DEFINED` and `maxResults=1000`, page by page on `nextToken`.
  - **What is listed:** what the install's account can call for chat. First each system-defined inference profile (`eu.…`, `global.…`) that is active and whose every model (`models[].modelArn`) is a text model listed here; then each foundation model that supports on-demand inference (`inferenceTypesSupported` has `ON_DEMAND`). A text model is active (`modelLifecycle.status` `ACTIVE`), outputs text and nothing else (`outputModalities`), and is not a reranker or an embeddings model by its id. Image, embeddings and legacy models, application profiles, and models served only through a profile or provisioned throughput are left out. The name is Bedrock's (`inferenceProfileName`, `modelName`).
  - **The image carries the service's description.** The API image keeps botocore's models only for the services the code names (`PRD-262` US-021); `bedrock`, the control plane these two operations belong to, is added to that list (`orchestrator/Dockerfile`, `scripts/ci/image_botocore.py`), which is now seven.
  - **Listing is not calling.** The list says what Bedrock offers in the region, not what the install's role may call. A geographic profile routes to other regions of its geography, so a role or an organisation policy that allows `bedrock:InvokeModel` in one region only will list a profile it cannot use; the call then fails in Bedrock's words. An operator who restricts regions checks the profile's destination regions too.
  - **Credentials: the install's own, never a key.** The client (`bedrock_client.list_client`) applies the rule a chat call on the install's credentials follows: the pod's role with `AWS_USE_WORKLOAD_IDENTITY` on, else the default chain only while `BEDROCK_USES_ENVIRONMENT_CREDENTIALS` is on; otherwise refused. A workspace's Bedrock key is never used: a Save of one still starts the refresh, which reads with the install's credentials where the install may use them and is skipped otherwise. The install's role or AWS user needs `bedrock:ListFoundationModels` and `bedrock:ListInferenceProfiles` beside the `bedrock:InvokeModel*` it already has.
  - **Each read is bounded:** 10 seconds to connect, 30 seconds a read, 3 attempts in all, 60 seconds for the whole read, 10 pages of profiles, 2,000 models and profiles together. A read past any of them, missing credentials, a refusal or an answer not in the form expected writes nothing and records a failed job, worded plainly with nothing AWS said; a refusal of access names the two permissions. The SDK reads each answer whole, so there is no cap on a page's bytes beyond what AWS sends for 1,000 profiles.
  - **Facts.** For an id the built-in table matches (`bedrock_catalog.table_metadata`: after the profile prefix, the id is a key, or a key followed by only a date, a version or a revision, as `-20250929-v1:0`; a key that is only the start of a longer model's name does not match it): the table's name, size, price, tools, vision and streaming. For any other id: Bedrock's name, size 0 ("not published"), price NULL, tools and vision NULL. The table's defaults for an unlisted id (`_fallback_metadata`) are never stored by the refresh; the locked path still uses them, unchanged.
  - **R9 and R10.** The list is the install's, so a listed route is set active, and the install's Bedrock routes it no longer names are retired. A route that belongs to a workspace is never touched. An empty list retires nothing. Under any install lock nothing is read.

- **R9. A workspace's key adds; it never takes away.** The catalogue is shared by the install. A refresh made with a workspace's own key may add models and update facts. Only a refresh from a public list, or one made with the install's own key, may mark a model `deprecated`. The same holds the other way: a refresh made with a workspace's own key adds missing models and updates facts, and never changes the state of a model the catalogue already holds, so it cannot bring back one the install retired.
- **R10. When a list refreshes.**
  - When a workspace's key is saved and passes its check: that provider, at most once in ten minutes for each provider.
  - Once a day: every provider the install itself can call, in a daily job beside the Composio one (job `models.catalog_refresh`; settings `MODEL_CATALOG_REFRESH_ENABLED` and `MODEL_CATALOG_REFRESH_HOUR_UTC`). The same job checks each workspace's active keys that are due (`MODEL_KEY_RECHECK_AFTER_HOURS`) and records their state. It checks only keys whose "use my key" switch is on, the longest unchecked first, at most 200 in a run and for at most 20 minutes; the rest wait for the next day.
  - When a system admin presses **Update list** on the Models tab.
  - A refresh that fails, or comes back empty, changes no model's state.
- **R11. The facts the popup filters on are kept.** `llm_models` gains what a model accepts (`input_modalities`) and whether it does JSON output and reasoning (`supports_json_mode`, `supports_reasoning`). The projection copies them from OpenRouter's cache, and a borrowed entry brings them along. A row with no source keeps them empty, never guessed. One migration for the wave, `prd287_w1_key_state_and_facts_20261202`; the next refresh fills the facts, and nothing is backfilled.
- **R12. One suggested model for each provider (D18).** Automatos names it in each release, and a system admin can change it. It is the one editorial mark the popup carries, and the model Auto moves to in §4.6. A refresh never overwrites it: it never moves or removes a mark on an active row.
  - As built in Wave 2: a new column, `llm_models.is_suggested` (not null, false by default), in the migration `prd287_w2_suggested_model_20261202`. `is_default` is not renamed and keeps every reader it has. Two reasons:
    - The entrypoint migrates the shared database before the new release serves, while the release before it still serves (Railway's new container on its own boot; the Helm migration Job before the new pods start). That release's `LLMModel` maps `is_default` and selects it in every model read, so a rename would break it for the length of the rollout.
    - `services/workspace_model_seeding.py` picks a new workspace's models by `is_default`. It is deleted in Wave 4 (US-404); until then it reads `is_default` as before.
  - At most one per provider is a database rule: the partial unique index `uq_llm_models_one_suggested_per_provider` on `serving_provider` over the marked rows. "Provider" is the serving provider, so a model served by Anthropic and by OpenRouter counts once in each. Every writer unmarks the provider's other row and flushes before it marks the new one, and a change that still meets the index (two at the same moment) is rolled back whole.
  - Only an active row of the install (no workspace) can be suggested. `core/llm/suggested_models.py` holds the rule; a system admin sets it with `PUT /api/models/suggested/{provider}` (body `{"model_id": ...}`) and clears it with `DELETE` on the same path. A clear puts the provider back on this release's suggestion, in the same transaction: the admin's choice is unmarked and the release's name is marked when its row is active, else the provider has none; the answer says which model is suggested now. Both need the system role. The path sits beside `/api/models/platform-default` and `/api/models/policy`, which stay when the Marketplace routes go (§4.5). The model rows the Marketplace read returns carry `is_suggested` until then.
  - This release's names are the owner's (D18, §7). A mark still on a name an earlier release carried was set by a release, not chosen by an admin, so a later release's name replaces it once its own row is in the catalogue (`EARLIER_RELEASE_NAMES`, empty in this first release). An admin's choice is never moved.
  - Under an install lock the lock's default model is its provider's suggested model, and the lock's sync (`bedrock_catalog.py`, `own_server_lock.py`) keeps it so; the two routes refuse a change while a lock is on (409).
  - Each release names one for a provider that has none, or whose suggested model is no longer active; an admin's choice that is still active is kept. One rule applies the name (`seed_one`), at two moments:
    - the release's seed, `core/seeds/seed_suggested_models.py`, once per release in the leader's seed stage;
    - after every catalogue refresh of that provider that brought models, in `ProviderCatalogSync.sync`, the one door the sync route, a key's Save and the daily job all come through. So a name lands when its row first arrives, also on a fresh install whose lists had not refreshed when the seed ran. A refresh that fails, is skipped or brings nothing applies nothing, and nothing is applied under an install lock. It holds for a refresh made with a workspace's own key too: marking a row is not a change of its state, and R9 is about `status`. The mark is written in a savepoint after the refresh has committed, so a failure while applying it is logged and never fails or undoes the refresh.
    - A clear is not undone by a later refresh: what the refresh would apply is what the clear already applied.
  - The names live beside the rule in `core/llm/suggested_models.py` (`RELEASE_SUGGESTED_MODELS`), which the seed fingerprint hashes, so a release that changes a name runs the seed again. The names come from the repo's own data: Anthropic `claude-haiku-5-5` (`core/llm/defaults.py`), OpenAI `gpt-4o-mini` and Google `gemini-2.0-flash` (the starting list's defaults, migration `20260214_seed_llm_models`), OpenRouter `openai/gpt-4o-mini` (the verifier's fallback in `core/llm/defaults.py`, also the web search default). A name not in the install's catalogue yet is skipped, and the seed says so; the provider's next refresh that brings the row marks it. NVIDIA, DeepSeek, Grok / xAI, HuggingFace and Azure have no suggested model from the release; Bedrock and a model server have one only under a lock.
- **Named models for Azure** use the routes `PRD-285` added for a model server, widened to every provider whose model names are the customer's own (`names_as_given`). `PRD-285` Wave 4 merged on 2 Dec 2026, so the wait D24 asked for is over: a named deployment belongs to the workspace that named it, and two workspaces may use the same name. This PRD adds no migration for it.

  As built in Wave 2 (US-204):
  - **Routes** (`api/azure_deployments.py`), under `/api/marketplace/llm/azure`, beside the model server's, which keep their paths: `GET /deployments`, `POST /deployments`, `PATCH /deployments/{id}`, `DELETE /deployments/{id}`. All need `workspace:manage` and act on the caller's workspace only. The `/api/marketplace/llm` prefix stays when the Marketplace's LLM routes go (§4.5 deletes routes under it, not the prefix), and the Models tab's "Your deployments" (§4.5) reads and writes here.
  - **The rules are the model server's** (`core/llm/own_server_models.py`, now taking the provider): one name per workspace (a name the workspace already named is a `409`), the add installs the row for the workspace so today's pickers list it, the name never changes, a deployment an agent uses is not removed and the answer names the agents (an alias of Azure counts), and another workspace's row is a `404`.
  - **A named deployment needs the workspace's own Azure key**, with "use my key" on: it is named, changed and removed only on that key (`own_key_slugs`, otherwise `409`), and a call to it runs only on that key, never on the install's (`refuse_a_model_not_added`). Under an install lock the lock refuses the add (`422`), as for a model on your own server under a lock on another provider. Azure's own list of deployments is not read (§9).
  - **Which model it runs** is kept in `model_family`, so the answer the screens read shows it. Its size, price, tools, vision and facts are borrowed from OpenRouter's entry for that model through `openrouter_twin`: a name with a vendor prefix is looked up as written, a bare name as OpenAI's (`openai/<name>`) and then as written, matched exactly. A change of the model borrows again and keeps nothing of the last model.
  - **With no entry** price, abilities and facts stay empty (not known). The size is what the person typed, judged by the model server's size rule (`size_refusal`), the most it may write defaulting as there; with nothing typed it is 0 ("not published"). Where the entry states a size, a typed size is not used.
  - **One workspace never sees, changes, removes, calls, or is sized or priced by another's deployment.** Every reader that found a row by provider and name now asks for the caller's row on a `names_as_given` provider (`named_row`): the agent and Auto model saves (`route_for_workspace`), the marketplace's detail, compare, install and uninstall, Auto's install, the registry, the sizes a call is built with (`model_size`) and the context guard's window (read from the deployment's row when it states one, else by name as before), and the price a call is booked at (`usage_tracker`, which now takes the calling workspace). The sizes, the window and the price read a deployment's row only for a call on the workspace's own key (`deployment_row`: the call's `is_byok` where the reader has it, else the resolver's first tier). The lists show the install's rows and the caller's own (`workspace_rows_clause`), a reader with no workspace only rows nobody named, and a read by name alone never returns a row a workspace named. A save of a name the workspace has not named is refused with where to name it.
  - **A refusal from Azure is not remembered** (`remembers_refusals`), as a model server's is not: a "deployment not found" is about one workspace's resource, and recording it would have retired every workspace's deployment of that name. The call still fails in Azure's words; the agent is not marked as unable to run by it. This holds for every Azure call, on the install's key or a workspace's own.
  - **Not changed:** PRD-285 Wave 4's downgrade, which refuses while two rows share a name, now also refuses while two workspaces name the same Azure deployment. No migration and no setting were added. Nothing was run: the tests are traced by hand and run in CI.

  As built in Wave 3 (US-307, D29): **deployments on the install's own Azure.**
  - **Routes** (`api/install_azure_deployments.py`), under `/api/models/azure`, beside the install's other model settings (`/api/models/suggested`, `/api/models/platform-default`, `/api/models/policy`), which stay when the Marketplace's LLM routes go: `GET /deployments`, `POST /deployments`, `PATCH /deployments/{id}`, `DELETE /deployments/{id}`. All four need a system admin (`require_system_admin`, beside `workspace:manage`, as the suggested model's routes); anyone else gets a `403` and nothing is written.
  - **A deployment of the install is a row with no workspace** (`core/llm/install_azure_deployments.py`), installed for nobody. The unique rule on (`serving_provider`, `model_id`, `workspace_id`), NULLs not distinct, holds a name once for the install; a name the install already named is a `409`, and a workspace's deployment of the same name is no clash. At most 200 (`MAX_INSTALL_DEPLOYMENTS`, the workspace's bound). No migration and no setting were added.
  - **The request rules are the workspace routes' own** (`api/azure_deployments.py`: the name, the shown name, the size, which model it runs, the name that never changes), and so is the borrowing: it is priced and sized from the catalogue's entry for the model the admin says it is.
  - **Only while the install can call Azure itself:** its endpoint (`AZURE_OPENAI_ENDPOINT`) and a key one of its install lanes holds (the operator workspace, the credential store, the environment; `provider_access.install_lanes`). Otherwise every write is a `409` with a plain sentence, and the list shows the rows as not callable. Under an install lock the lock refuses every write (`422`, the lock's words): no lock allows Azure.
  - **Every workspace can choose it.** `named_row` now answers a workspace's own deployment of a name first, then the install's, so the agent and Auto saves, the registry, the marketplace's detail and install, and Auto's install find it for every workspace; the lists already showed the install's rows (`listed_clause`). A reader with no workspace finds the install's.
  - **A deployment is chosen only on the key it belongs to.** A workspace whose Azure calls go out on its own key ("use my key" on) cannot choose the install's deployment, and one whose calls do not cannot choose its own; the popup's read shows the row as not choosable and the two saves refuse a change to it, each with a sentence that gives the way out (§4.3).
  - **A workspace's own deployment of the same name stays its own.** It is listed, saved, sized and priced in that workspace in place of the install's (the install's of that name is not listed beside it: `not_shadowed_clause`), and a call to it off that workspace's own key is refused as before, never served by the install's row. Every other workspace, and every call off a workspace's own key, is served, sized and priced by the install's row (`deployment_row`; the sizes, the context guard's window and the price already read it there, unchanged).
  - **Removal** is refused while an agent of any workspace is saved on it and served by it (a workspace that named its own deployment of the name is not counted: off its key that call is refused, on it its own row serves). The answer gives the number of agents and of workspaces and names none: a system admin of a hosted install is not a member of those workspaces.
  - **What a process keeps.** A deployment's window is kept per workspace (300 seconds, the context guard's cache); naming, changing or removing an install's deployment drops every window kept for its name, for every workspace, and the read by name's (`forget_every_deployment_window`). "This workspace has not named this deployment" depends only on the workspace's own rows, so it is kept as before. The price and the sizes are read each call. Another process keeps its windows until they expire, as for a workspace's deployment.
  - **Not changed:** the workspace's "Your deployments" routes and rules; `/installed` and Auto's list of the workspace's models list installed models, and the install's deployment is installed for no workspace, so it shows there only once a workspace installs it. Nothing was run: the tests are traced by hand and run in CI.

### 4.3 The read the popup uses (Wave 3)

`GET /api/marketplace/llm/catalog` keeps its path, its filters and its paging. A rename would break API callers and change no behaviour.

- **Each model gains** `callable`, `who_pays`, the new facts, and `not_choosable_reason` for the purpose asked.
- **The answer gains a `providers` block:** every chat provider in the registry with its label, key state, who pays, whether it is callable, how many models it has, and what a key would add. A closed group is drawn from this.
- **New parameters:** `purpose` (`auto`, `agent`, `list`), `callable_only`, `accepts`, `can`, `who_pays`, and `include_no_tools`.
- **Tool calling (D6).** For `auto` and `agent`, models without tool calling are left out unless `include_no_tools` is set. When shown they stay choosable and carry the reason.
- **Policy is shown, not discovered.** A model the install lock, a quarantine, Auto's seat list or the limit (§4.5) bars is returned with the reason and cannot be chosen. Today the reason appears only when a save is refused.
- **Under the install lock** the answer is the lock's models and nothing else, with no `providers` block to add keys to.
- **`is_installed` and `install_count` go** from the answer.

  As built in Wave 3 (US-301, with US-306's changes to the answer):
  - **Where it lives.** The route stays thin; the parameters, the lock's filter and the providers block are in `services/model_catalog_read.py`, the reasons in `services/model_choice.py`, which the two model saves share.
  - **With none of the new parameters** the answer lists the same models as before. `is_installed` and `install_count` are gone from it (US-306). **The order**, with no `sort_by`, is the same for every purpose: the providers this workspace can call first (from the access answer the read already holds), then each provider's suggested model, then the display name, then the row id, so paging neither repeats nor skips a model. The catalogue records no release date (`llm_models.release_date` has no writer), so the order has no "newest" key. A `sort_by` asked for (`cost`, `context`, `name`, `newest`) also ends on the row id; `popularity` is gone.
  - **Parameters**, each a closed set (an unknown value is a 422): `purpose` (`auto`, `agent`, `list`; default `list`), `callable_only`, `accepts` (`text`, `image`, `file`, `audio`, `video`, from `input_modalities`), `can` (`tools`, `vision`, `json`, `reasoning`; a fact not known is not "yes"), `who_pays` (R5's words), `include_no_tools`.
  - **Each model** gains `callable`, `who_pays` (empty while not callable), `choosable`, `not_choosable_reason` (`{code, message}`) and `note`. The facts and `is_suggested` were already there.
  - **Tool calling (D6)** does not bar a model, so it is a `note` (`no_tool_calling`, or `tool_calling_not_known` for NULL), not a `not_choosable_reason`: for `auto` and `agent` such a model is left out unless `include_no_tools` is set, and shown it stays choosable.
  - **Reasons**, the first that bars a model, each the rule a save enforces, called through its own function so the sentence is the save's: the lock (`locked`, `check_install_chat_model`); the workspace's row (`quarantined` for every purpose, `not_approved_for_auto` for Auto's seat; `model_policy.workspace_row_refusal`); for `auto` the platform's orchestrator lists (`quarantined_for_auto`, `not_on_auto_allowlist`; `model_policy.orchestrator_list_refusal`); then the callable rule (`no_key`, `no_credits`, `own_key_only`, `locked`, with `provider_access`'s sentence). The rules are a tuple (`model_choice.BARS`), so the limit (Wave 4) is one more entry. Under the lock its filter means the lock's own reason is never reached in the answer; the rule is still in the chain, as the saves have it.
  - **The providers block is `provider_groups`**, not `providers`: the answer already carries `providers` (serving provider → count), which the Marketplace tab reads, so the name stays with its meaning. Each chat provider in the registry, callable ones first: `provider`, `label`, `callable`, `who_pays`, `reason`, `key_state` (the caller's own key; never `check_message`), `model_count`, `models_a_key_would_add`. Empty under the lock.
  - **Under the lock** the lock's models only, in the list and in the counts.
  - **Reads, each once a request:** the access answer, the workspace's rows of the models on the page (one query, for the quarantine only: a model with no row is not quarantined), the workspace's key states, and for `auto` the two orchestrator lists. Nothing per model.
  - **The two saves** (§4.5) refuse a change to a model the workspace cannot call with 422: the no-key sentence (`core/llm/no_key.py`) where a key of the workspace's own would open it, else the access answer's sentence for its reason (no credits, keys kept to the install). A save that names the model the agent, or Auto, holds now is never refused for want of a key; for a workspace whose Auto row is not seeded yet, "now" is the model seeding would give it. The orchestrator save's model checks moved to `api/orchestrator_model_check.py`, since `api/workspaces.py` is over the size limit.
  - **A named deployment is chosen only on the key it belongs to** (`model_choice.deployment_lane_reason`, a bar before the callable rule, for a provider whose model names are the customer's own and that is not a model server: today Azure). The install's deployment cannot be chosen while the workspace calls Azure on its own key (`install_deployment_on_own_key`: "This deployment is on this install's Azure. This workspace calls Azure with its own key: name the deployment under your own Azure, or switch off 'use my key' for Azure."), and the workspace's own while it does not (`own_deployment_off_own_key`: "This deployment is on your own Azure. Switch 'use my key' on for Azure, with a key that works."). The lane is the access answer's, read once a request. Such a row is not `callable`, `who_pays` is empty, `callable_only` and `who_pays` leave it out, and `provider_groups` is unchanged; the two saves refuse a change to it with the same sentence, and a save that keeps the current model passes.
  - No migration, no setting, no route added or removed.

### 4.4 The popup and the closed field (Wave 3)

One component, in `frontend/components/models/`, built from the app's own components (D31); this section fixes what it does.

- **The closed field** is what a page shows: the model's name, the provider that serves it when that differs from its maker, and who pays. It also shows these states: Auto following the install's default; cannot run (no key, key refused, retired, outside the limit); running through another provider; set by the install.
- **The popup** opens from the field. Top to bottom: search, filters, a count, the models grouped by provider, a footer.
  - Search and filters run on the server. Sixty models load at a time.
  - Callable providers come first. Providers with no working key come last, closed, each saying what a key would add.
  - An owner or admin gets **Add a key** on a closed group. It opens the key form inside the popup; after a save that works, the group opens and the person carries on. Anyone else reads "Ask an owner or admin to add a key".
  - A model's details open inside the popup and show facts only (D7).
  - The footer holds "Show models without tool calling", and says when the workspace is limited or the install is locked.
  - When the model in use cannot run, a band at the top says why.
  - A several-at-once form, with tick boxes, serves the limit's list (§4.5) and the two lists in the table below.
- **Where it replaces a picker:**

| Place | Today | After |
|---|---|---|
| Agent: create, configure (popup and page) | `ModelSelector`, reading the added list | The closed field. Each of the three files gets shorter. |
| Auto's settings | Provider and model dropdowns | The closed field. The "Local Model" entry goes. |
| The install's defaults for Auto and for system calls | A provider dropdown and a box to type an id into | The closed field, so an id that is not in the catalogue cannot be saved. The embeddings card is unchanged. |
| A lean agent's and a server key's allowed models | API only | The several-at-once form (D15). |
| Cost comparison in Analytics | A dropdown of the added list | The several-at-once form, up to four. |

- **A session agent** has no field. One line stands in its place: "This agent runs as a session on your machine. Its model is set there."
- **The fallback controls are deleted (D17),** with the stored value's one reader.

### 4.5 Settings → Models (Wave 3 and Wave 4)

The "Model keys" tab becomes "Models". Top to bottom:

1. **Header.** How many models from how many providers. For a system admin: when the list was last updated, and **Update list**.
2. **Agents that cannot run** (§4.7), drawn only when there are any.
3. **Default model.** The workspace's default is the model Auto runs on (D23). A new agent starts on it, and so does an installed one (D10). It is the same setting as the field in Auto's settings, shown here as well, with "Reset to this install's default". There is no separate setting. **[I]** `new_agent_model_config` reads the workspace's Auto row, and the install's default while Auto still follows it.
4. **Providers.** One block for each: key state, who pays, how many models, the saved key masked, the "use my key" switch, and Add key, Test, Replace and Delete.
   - **Replace** saves the new key and deletes the old one only after the new one passes.
   - Azure OpenAI carries its endpoint and "Your deployments". Your own model server carries its address and "Models on your server". Bedrock says which region it uses.
5. **Limit (D2).** A switch, "Limit this workspace to chosen models", and the list.
   - Off, which is the default, the table `workspace_models` is not read for choosing.
   - On, a model can be chosen only when it has an active row. The model saves refuse anything else, and the popup lists only those.
   - The first time it is switched on, the list starts as the models the workspace had added. No row is migrated.
   - The install lock still applies first, and a row's quarantine still blocks (`PRD-223`).
   - **The limit stops calls too (D21).** An agent on a model outside the list cannot run: its call is refused with the reason. **[I]** The check runs before a client is built, beside the install lock's (`core/llm/manager.py:641-645`), for the manager's workspace.
   - Switching the limit on, or taking a model off the list, first names the agents that would stop and offers to move them to the default. Nothing stops without that confirmation.

   As built in Wave 4 (US-401):
   - **Where the switch is kept.** `workspaces.settings["models_limited"]`, beside `byok_overrides`: no column, no migration, no install setting. Absent or anything but `true` is off. The list is the workspace's active `workspace_models` rows; switching on writes no row, so the list starts as what the workspace had added. The rule, the switch and the list are `services/model_limit.py`.
   - **Choosing.** One more rule in `model_choice.BARS`, after the quarantine and Auto's seat lists and before the deployment lane and the callable rule: `outside_limit`, "This workspace is limited to chosen models, and {model} on {provider} is not on its list. An owner or admin can add it in Settings → Models." The two saves reach it through `model_choice.change_refusal` (a save that keeps the current model passes); Auto's `platform_update_agent` through `model_choice.limit_change_refusal`, and `platform_create_agent` through `model_limit.refusal` on the model the new agent gets, named or the default. With the limit off the rule reads the switch alone; the catalogue's only read of `workspace_models` stays the page's rows Wave 3 reads.
   - **The catalogue** reads the switch once a request. For `auto` and `agent` the list narrows the page's own queries as a subquery (models, total, counts, `provider_groups`); for `list` every model is shown and those off the list are not choosable, with the reason. The answer gains `limited`.
   - **Calls (D21).** `services/model_limit_call.refuse_outside_the_limit(config, workspace, from_settings)`, raising `ModelOutsideLimit` (a `ValueError`, the sentence above). A call passes on a listed model's own route or on the OpenRouter route an agent on it falls back to (R6). A call the manager built from the install's settings is the install's choice and is not judged. Each API process remembers a workspace's switch and list for 30 seconds, so a change is seen at once by the process that served it (the limit's routes clear its entry on commit) and within 30 seconds by the others. When the read fails, the last answer the process has for the workspace is served while it is no more than two minutes old (`STALE_SECONDS`), and the read is tried again after 5 seconds (`RETRY_SECONDS`); an older answer, or none, means the call is refused. A turn that a power mode sends to the install's own tier model (Light, Max) is judged on the route it goes out on, like any other call of the workspace's agents, so the model must be on the list. One rule says which model an agent runs on, `workspace_default_model.agent_runs_on`: its own only when `model_config` names both `model_id` and `provider`, as the agent factory reads it, else the install's default, read once a request; the cannot-run read and the preview both ask it. `POST /api/agents` and `POST /api/agents/bulk` start a new agent on the workspace's default through `services/new_agent_start.py`, which refuses with the limit's sentence (422) when the limit is on and that default is off the list, as Auto's create tool does. It runs in `LLMManager._credit_gate`, after `refuse_a_model_not_added`.
   - **The workspace's default (D23)** is `services/workspace_default_model.workspace_default_route`: the route on the workspace's Auto row, else the install's default while no Auto row is seeded. The Auto save reads it for "the model Auto holds now".
   - **Preview and confirm.** `services/model_limit_changes.py`. An agent "would stop" when it is not a session agent and its route (its own model, else the install's default, as the factory gives it) is outside the limit after the change, judged as a call is. The move is offered only when the default is itself on the list after the change. The confirm makes the change in the session, moves each agent through `checked_model_config` (so the new limit and every other rule a save obeys hold), and commits once; a refused move rolls everything back and answers 409 with the agent and the reason.
   - **Routes** (owners and admins change, `workspace:manage`; any member reads, `agents:read`): `GET /api/models/limit/models`, `PUT /api/models/limit/switch`, `POST /api/models/limit/models` (add), `POST /api/models/limit/models/remove`. Two path segments under `/api/models/limit/`, so `GET /api/models/{model_id}`, mounted first, never takes them.
6. **All models.** The same rows as the popup, for reading and searching.

**Links.** `/settings?tab=model-keys` goes to `/settings?tab=models`. `/marketplace?tab=llms` goes there too, carrying `item` as `model` (D4). Every message that says "Settings → Model keys" says "Settings → Models" (`core/llm/no_key.py:49`, `modules/agents/factory/agent_factory.py:45`, `core/services/anthropic_catalog_sync.py:70-72`, `api/llm_analytics.py:916-918`, `services/web_search.py:44`, `core/llm/clients/openai_compatible_client.py:308`, `modules/context/sections/product_facts.py:68`).

**The Marketplace loses LLMs (D4),** for members and for signed-out visitors, in the same pull request as the Models tab.

- **Frontend, deleted:** the `llms` entries in `category-tabs.ts` and `marketplace-tab-set.ts`, the tab's mount in `marketplace-homepage.tsx`, `marketplace-llms-tab.tsx`, `llm-model-card.tsx`, `llm-model-detail-modal.tsx`, `public/public-llms-tab.tsx`, the LLM opener and loader in `deep-link/`, `llms` in `lib/marketplace/public-items.ts` and `llmOf` in `access/public-capability-shapes.ts`.
- **Backend, deleted:** the public read `llms` (`services/marketplace_public/llms.py` and its entries in `reads.py` and `fields.py`).
- **A package that lists a model** (`PRD-230`) installs nothing for it; the install says the model needs a key for its provider.

**Routes.**

| Route | Change |
|---|---|
| `GET /api/marketplace/llm/catalog` | §4.3 |
| `POST /api/marketplace/llm/sync/{provider}`, `GET …/sync/status` | For system admins, as the tools refresh; more providers (R8) |
| `POST /api/keys`, `POST /api/keys/{id}/test` | R4; the save's answer carries §4.6's result; both obey D14's setting |
| `PUT /api/agents/{id}/model-config`, `PUT /api/workspaces/current/orchestrator` | Refuse a model outside the limit. Refuse a change to a model that is not callable, with the no-key sentence. A save that keeps the agent's model is never refused for want of a key, so its other settings can still be saved. |
| `POST …/models/{id}/install`, `…/uninstall`, `GET …/installed`, `…/installed-ids`, `…/compare`, `…/models`, `…/models/{id}`, `…/categories`, `…/providers` (all under `/api/marketplace/llm`) | Deleted |
| `/api/openrouter/*` (five routes) | Deleted; the refresh lives on the route above |
| `/api/models/`, `/{model_id}`, `/providers/`, `/recommend`, `/estimate-cost`, `/by-task/{task}`, `/stats/` | Deleted: no caller once the fallback control goes. `/platform-default` and `/policy` stay. |
| `POST /api/agents/create-specialized`, `/batch-create`, `/{id}/switch-model` | Deleted: no caller in the web app, and the first two cannot run as written. |

The route manifest (`orchestrator/reports/route-manifest.json`) is regenerated in the same pull request as each change.

### 4.6 A first key gets Auto running (Wave 4)

- **R13. Auto moves only when it cannot run (D8).** When a workspace's key is saved and passes, and Auto's model is not callable, Auto's row moves to that provider's suggested model (R12). The row is marked as the workspace's choice, so a later change of the install's default does not move it again. An Auto that can run is never moved.
- **R14. The move obeys every rule a save obeys.** The suggested model must pass Auto's seat policy, support tool calling, and be inside the limit when one is on. When it does not, Auto is not moved and the answer says Auto still needs a model.
- **R15. Other agents are offered, not moved (D9).** The save's answer lists the agents whose model is not callable. The dialog shows them by name with one button, "Move them too", which moves each through the ordinary checked save to the workspace's default.
- **R16. The same result everywhere a key is saved:** the Models tab, the popup, and the key card in chat (§4.8).

### 4.7 Agents that cannot run (Wave 4)

This is worked out, not stored, as "Needs connecting" is in `PRD-286`.

> An agent **cannot run** when it is not a session agent and one of these holds: its model's provider is not callable and no fallback serves it; the key that would serve it is `refused`; its model is retired; or the limit is on and its model is outside it.

- **Read.** One read **[I]** lists each such agent with its model, the reason and the fix. `model_refusals.unavailable_reason` and `no_key_sentence` already word two of the four.
- **The fix is one press where it can be.** When some provider is callable, the fix offered is that provider's suggested model. This covers an install whose only keys are its own, where no key is ever saved in Settings and §4.6 never runs.
- **Shown** in the Models tab's section, in the agent's closed field, and in what Auto is told about an agent.
- **Installing an agent (D10).** The copy takes the template's model on a provider the workspace can call: the template's own, else another that serves the same model. Otherwise it takes the workspace's default, and the install says so. The cascade no longer adds a model to the workspace.
- **A template marked as a session agent,** installed where session mode is off, is installed as an ordinary agent on the workspace's default, and the install says so.
- **Telling the owner (D11).** One notification for each event, in the web app and on Automatos Go, to owners and admins.
  - The events: a key in use changes from `works` to `refused`, and a model in use is retired.
  - One for each change, not one for each failed call.
  - It goes through `NotificationDispatcher` as a new event type, and joins the existing "needs you" push type (`services/push/payload.py:53`), so each person's existing switch governs it.
  - It is sent after the state is saved. A failure to notify is logged and undoes nothing.
  - As built in Wave 4 (US-406): the event type is `model_stopped_working`, written in one place, `core/llm/model_notice.py`.
    - **A key.** Each writer of a key's state (Test, the daily check, the second check after a refused call) writes a refusal with one compare-and-set that changes the row only while it holds `works`. The writer whose statement changed the row tells; any other detection finds `refused` and tells nobody. A Save writes a new row, so it never makes the change. A key counts as in use when it is active, its workspace's "use my key" switch for its provider is on, and the install reads a workspace's keys.
    - **A model.** A refresh locks the routes it is about to retire and retires only those (`ProviderCatalogSync._deprecate_unlisted`, which Anthropic's refresh now uses too). `sync` then tells about exactly those routes. A refused model retires its row only while the row is not yet retired. Each workspace with an agent saved on the model (session agents excluded) gets its own notice, with how many of its agents are on it. A workspace with none gets nothing.
    - **The words.** A key notice gives the provider's label and the key's name. A model notice gives the model's name, the provider and the agent count. Never the key and never the provider's words. Both link to Settings → Models (`link_type` `model_key` or `model`, `link_id` the provider).
    - **Who and when.** Each owner and admin gets a dispatch with their own `user_id`. The push is in the `needs_answer` type, and until the event has a switch of its own it follows each person's `approval_pending` switch. The notice is sent on the writer's session after its commit. A failure is logged, and the next workspace is still told.
- **On the phone (D19).** A tap opens Auto's chat. Auto says what failed and shows the key card as a native card. This is a change in the Automatos Go repo (`src/push/schemas/payload.ts`, `src/push/links/targets.ts`, `src/chat/cards/`), kept in step with this one.

### 4.8 Auto (Wave 5)

| Action | Change |
|---|---|
| `platform_list_llms` | Lists the models this workspace can use, with who pays and the facts, from the popup's read. It can also list what a key would add. It no longer reads OpenRouter's cache. |
| `platform_list_workspace_models` | Deleted. |
| `platform_install_model` | Deleted, with its entries in the routing phrases, the utterance seeds, `question_turns.py:41` and `scripts/check_hierarchy_gate.py:69`. |
| `platform_create_agent`, `platform_update_agent` | The model text points at `platform_list_llms`. A model that is not callable is refused with the no-key sentence, and Auto offers the key card. The refusal wording a test pins is updated with the test. |
| `platform_get_agent`, `platform_list_agents` | Say when an agent cannot run, and why. |
| `platform_show_key_card` (new) **[I]** | Asks the chat to draw the masked key card for a provider. Refused with a plain message when the person is not an owner or admin. Auto never receives the key (D12). |

**The key card in chat (D12).** The hosted edition's card (`frontend/components/onboarding/power-up-card.tsx`) becomes one shared card, used by onboarding, by the trial-ended banner and by Auto, in every edition.

**Skill and seeds.** The skill text is authored in `automatos-skills` and reaches this repo the way #1411 brought the seed up; the doctrine checks in `scripts/sync-skills.py` must still pass. Where timing allows, one release carries this and `PRD-286` Wave 4. The parts that change:

- the tool list in the charter's frontmatter;
- in the cookbook: the Marketplace and Workspace layers, "which LLM models to install", the install step and its row in the three-step table, "Cascading installs", the model decision framework, and the setup pattern's "install a model for each";
- new text the skill lacks today: keys, who pays, a model server, Azure and Bedrock, the limit, and "cannot run";
- Auto's persona seed (`core/seeds/seed_auto_agent.py:53, 56`) and the mission template that names the tool (`modules/coordination/templates.py:1167`).

### 4.9 Docs (ride with the wave that changes the behaviour)

`README.md`, `QUICKSTART.md`, `SETUP.md`, `docs/getting-started/self-hosting.md`, `docs/community-marketplace/` (`marketplace-backend-llm-catalog.md`, `marketplace-backend-api.md`, `marketplace-api-reference.md`, `browsing-installing-items.md`, `open-marketplace.md`), `docs/agents/` (`llm-provider-management.md`, `agent-configuration.md`, `agent-api-reference.md`, `creating-agents.md`), `docs/frontend-architecture/` (`settings-ui.md`, `settings-panels.md`), `docs/billing/README.md`, `docs/overview/key-concepts.md` and `docs/README.md`.

---

## 5. User stories and waves

Every story ships with the test that fails without it. CI is the gate.

### Wave 1 — Callable means callable (backend, safe on its own)

Merged as #1725 on 2 Dec 2026. Each box below was checked against the code and its test on 3 Dec 2026 (the tests are `orchestrator/tests/test_prd287_w1_*.py`).

- **US-101: One answer.** As anyone choosing a model, I want "callable" to mean the call will find a key, so that I am never offered a model that then fails for want of one.
  - [x] One function answers callable, who pays and key state; `_get_available_providers` is gone (R1).
  - [x] A test holds it to `resolve_provider_key` for every lane, with the switch on and off (R2).
  - [x] On the hosted edition, a workspace that cannot pay for the install's keys gets "not callable" for a provider it has no key of its own for (R3).
- **US-102: A key has a state.**
  - [x] Save, Test, the daily refresh and a refused call write the state; a refused call checks once more before writing (R4).
  - [x] An inactive key that passes Test is switched back on. Test never turns on a switch a person turned off.
  - [x] The provider's words about a key never carry the key, and only a person who manages keys reads them.
  - What a `refused` key does to calls moved to US-405 in Wave 4, with D26.
- **US-103: The list refreshes itself.**
  - [x] A saved key that passes refreshes its provider's list; a daily job refreshes every provider with a callable key (R10).
  - [x] A refresh made with a workspace's own key marks nothing `deprecated` (R9). It is built here, because the refresh on a key save is the first one made with a workspace's key.
  - [x] When a provider cannot be reached, no model changes state.
  - [x] Starting a refresh needs the system role; a workspace owner who is not a system admin is refused.
- **US-104: Facts kept.**
  - [x] The migration adds what a model accepts, JSON output and reasoning; the single-head tests pass with the new head (R11).
  - [x] An OpenRouter refresh fills them, and a borrowed entry brings them along.
- **US-105: Bedrock and the file store's credentials** (D22, R7).
  - [x] A default local install does not report Bedrock as callable, and a call to Bedrock finds no environment key.
  - [x] With the setting on, the environment's credentials count, for the popup and for the call.
  - [x] The pod's cloud role, a lock that names Bedrock and a saved Bedrock key behave as before, whatever the setting.
- **US-106: Keys kept to the install** (D14).
  - [x] With the setting on, which is the default, nothing changes.
  - [x] With it off, saving a key and turning a switch on are refused with the reason, and a call does not use a workspace's own key.
  - [x] The setting's name is in `orchestrator/reports/config-surface.json`.

### Wave 2 — Every provider has a list (backend)

- **US-201: Lists read with a key.** As a workspace with an OpenAI key, I want OpenAI's current models, not six from a starting list.
  - [x] OpenAI, Google, DeepSeek and Grok / xAI each refresh from the provider's own list (R8).
  - [x] A model with an OpenRouter entry takes its size, price and abilities; one without is listed with both "not published", where the edition does not bill. Where the provider's list states a size (Google), that size is kept.
  - [x] Ids that are not chat models are left out, and so are fine-tunes (D25).
- **US-202: A workspace's key adds, never takes away.** Built in Wave 1 with US-103.
  - [x] The four new refreshes in US-201 keep the same rule (R9).
- **US-203: Bedrock's list** is seeded on an install with no lock, for its region.
  - [x] As built (D27): Bedrock's own list, read with the install's own credentials, with facts from the built-in table where it matches; under a lock it does nothing (R8's as-built note).
- **US-204: Named models for Azure** (D13).
  - [x] An owner or admin adds, edits and removes a deployment; a deployment in use by an agent cannot be removed, and the answer names the agents.
  - [x] An agent saved on a named deployment calls Azure with that name.
  - [x] As built: a deployment belongs to the workspace that named it; no other workspace sees, changes, removes, calls, or is sized or priced by it (R8's as-built note on Azure).
- **US-205: One suggested model for each provider** (R12).
  - [x] At most one per provider; a refresh never changes it; a system admin can.
  - Built in Wave 2 as R12 describes: a new column beside `is_default`, not a rename. The release's name is applied by the seed and again after each refresh that brings models, so on a fresh install it lands with the provider's first refresh; a clear goes back to it.

### Wave 3 — The popup and the Models tab (the swap lands together)

- **US-301: The read** (§4.3).
  - [x] Each model carries callable, who pays and its reason when it cannot be chosen; the `providers` block lists closed providers (as built, `provider_groups`).
  - [x] Under the install lock the answer is the lock's models only.
  - [x] The two model saves refuse a change to a model that is not callable; a save that keeps the agent's model passes, whatever its key's state.
  - Built additively (§4.3's as-built note): removing `is_installed` and `install_count` is left for the screens' pull request.
- **US-302: The popup and the closed field** (§4.4), built from the design handoff.
  - [x] Search and filters run on the server; a model outside the first sixty is found by name.
  - [x] An owner or admin adds a key inside the popup and carries on; an editor sees the ask line and no button.
  - [ ] Seen in a browser on a local install, with screenshots in the pull request.
  - As built (no design round, owner's decision of 2 Dec 2026: the app's own components): `frontend/components/models/` (its README says how a screen uses the field). The key form moved out of Settings' Add API Key dialog into `components/settings/api-key-form.tsx`, which both draw. The registry type reads `workspace_keys` (D14): where the install keeps keys to itself nobody is offered a key or told to ask. Not yet drawn: "the workspace is limited" (the read says so from Wave 4), and a fallback is named only when the screen passes its provider (Wave 4's read). Nothing was run: the tests run in CI.
- **US-303: In place everywhere.**
  - [x] The three agent screens, Auto's settings and the two install-default cards draw the closed field; each of the three agent files is shorter than before.
  - [x] An id that is not in the catalogue can no longer be saved as an install default.
  - [x] A session agent shows the one line and no field.
  - [x] The cost comparison in Analytics uses the several-at-once form.
  - [x] Both fallback controls and the value's reader are gone (D17).
  - As built: the three agent screens share `components/agents/agent-model-field.tsx` (create 1,018 → 984 lines,
    the configure popup 1,869 → 1,838, the configure page 945 → 932), saving the same pair through the same
    `PUT /api/agents/{id}/model-config`; a session agent is one whose runtime is `cli`. Auto's settings draw
    `components/settings/auto-model-field.tsx` (purpose `auto`) and keep `PUT /api/workspaces/current/orchestrator`;
    "follows the install's default" is the Auto row's own marker (`auto_model_sync.is_inheriting`), which the LLM
    block now carries as `follows_install_default` (read only; a save writes only `LLM_KEYS`), and the save takes
    the block from its answer. "Reset to this install's default" is the old Reset (it saves the default's pair, so
    the row follows it again), moved beside the field. The install-default cards draw
    `components/settings/tier-model-field.tsx` in place of the `provider` and `model` rows (purpose `auto` for
    Auto's, `list` for system calls); the embeddings card is unchanged. The cost comparison draws
    `components/analytics/model-comparison-picker.tsx` and asks for each route as `model@provider`, so a model with
    no usage on the chosen route compares as no usage. The fallback's one reader was the agent factory's create
    path (a second connection check on create; nothing read it when an agent runs); it is deleted with
    `ModelConfiguration.fallback_model_id`. The stored key stays where older rows hold it: the model-config save
    stores the whole body it is sent, the switch-model route and Auto's save (`LLM_KEYS`) carry it over, and the
    defaults and seeds write it as null. `ModelSelector`, its test, the ten hooks and three types of
    `use-model-api.ts` nothing called, `use-openrouter-api.ts` and `lib/ai/models.ts` are deleted (US-505's first
    box). The routes the web app no longer calls: `GET /api/models/` (the fallback control's list) and
    `GET /api/marketplace/llm/installed` from these screens (Settings' own-server dialog still reads it).
    Nothing was run: the tests run in CI.
- **US-304: Settings → Models** (§4.5, sections 1, 3, 4 and 6).
  - [x] Replace deletes the old key only after the new one passes.
  - [ ] Seen in a browser on a local install.
  - As built (no design round: the app's own components): `frontend/components/settings/models/`. The tab is
    `models`; an old `?tab=model-keys` link lands there and the address is rewritten (`MOVED_SETTINGS_TABS`).
    Header: usable models and providers from `provider_groups`; a system admin sees when the list was last
    updated and Update list (the existing per-provider sync, in turn). Default model: Auto's model through the
    closed field and `PUT /api/workspaces/current/orchestrator`, with "Reset to this install's default" (it saves
    `/api/models/platform-default`'s pair); "follows" is the read's `follows_install_default`, as in Auto's
    settings. Your own server's added models are the catalogue's rows on `own_server`. Providers: the Model keys
    card restructured into one block per provider (key state, who pays, count, saved endpoint for key
    managers through a new `base_url` on the key read). Replace is the screen's: `POST /api/keys` with the new
    key; if its check does not pass the new row is deleted and the old key kept; if it passes the old keys are
    deleted (the backend allows several keys for one provider). A passing key switches "use my key" on, as a
    first key does. Azure: "Your deployments" (workspace routes, writable on the workspace's own Azure key)
    and, for a system admin, "This install's deployments" (US-307). All models: the popup's list and details
    read only (`READ_ONLY` pick mode, the one change in `components/models/`); `?model=` opens one. Bedrock's
    block says the region the install's Bedrock calls go to (`region` on its `provider_groups` entry, from
    `bedrock_list_sync.install_region`; null for other providers). Sections 2 and 5 are Wave 4's. Nothing was run: the tests run in CI.
- **US-305: The Marketplace loses LLMs** (D4).
  - [x] No LLMs tab for a member or a signed-out visitor; the files and the public read in §4.5 are deleted.
  - [x] Old `/marketplace?tab=llms` and `?tab=model-keys` links land on the Models tab.
  - [x] The Marketplace's remaining tabs, deep links and share cards pass their existing tests (the frontend lane and the browser lane on this pull request).
  - As built: the tab, its four files, the LLM deep-link opener and loader, `llmOf`, `llms` in the public types
    and the backend read `services/marketplace_public/llms.py` (with `LLM_FIELDS` and `LLM_CAPABILITY_FIELDS`)
    are deleted; `GET /api/public/marketplace/llms` is now a 404 like any type with no reader, and the route
    manifest is unchanged (`/{type}` stays). `/marketplace?tab=llms` goes to `/settings?tab=models`, `&item=<key>`
    carried as `&model=<key>`, through the retired-tab redirect the Applications links use (`retiredTabTarget`,
    `lib/settings/models-links.ts`); a signed-out visitor signs in first, as for any page but `/marketplace`
    (`retired-llms-link.test.ts`). `?tab=model-keys` lands on `?tab=models` with its other parameters (US-304, `settings-panel-tab-param.test.tsx`). A package's model member
    is still listed, with "Needs a key for its provider. This package does not install it."; since US-404 the
    installer adds nothing for it and answers whether it needs a key. The tests that named the LLMs tab were changed with it; CI has not run them yet.
- **US-307: Deployments on the install's own Azure** (D29).
  - [x] A system admin names, changes and removes a deployment on the install's Azure key. It belongs to no workspace, every workspace of the install can choose it, and it is priced and sized from the model the admin says it is.
  - [x] A workspace's own deployment of the same name stays that workspace's, on its own key; the install's serves the others.
  - As built: R8's note on Azure ("As built in Wave 3"). Routes under `/api/models/azure/deployments`, for a system admin, only while the install can call Azure itself.
- **US-306: Routes deleted.**
  - [x] The routes in §4.5 are gone and the route manifest is regenerated.
  - [x] `PRD-285`'s model-server routes no longer add a row to `workspace_models`.
  - As built: all 24 routes in §4.5's table are deleted (nine under `/api/marketplace/llm`, five under `/api/openrouter`, seven under `/api/models`, and the agents router's `create-specialized`, `batch-create` and `switch-model`), with the helpers and tests only they used; the route manifest goes from 1,099 routes to 1,075. Auto's `platform_install_model` and `platform_list_workspace_models`, the cascade, the package installer and workspace seeding stay for Waves 4 and 5. The catalogue answer drops `is_installed` and `install_count`, and its order is §4.3's (callable providers first, then the suggested model, the name and the row id). Adding a model on your own server, or naming an Azure deployment, writes only the workspace's own `llm_models` row, which is the model added; Auto's `platform_list_workspace_models` lists such rows, and removing one also removes a `workspace_models` row an earlier release wrote.

### Wave 4 — The limit, the first key, agents that cannot run

- **US-401: The owner's limit** (D2).
  - [x] Off by default; with it off, no save reads `workspace_models` for choosing.
  - [x] With it on, the model saves and Auto's tools refuse a model outside the list, and the popup lists only the list.
  - [x] With it on, a call by an agent on a model outside the list is refused with the reason (D21). The check is `model_limit_call.refuse_outside_the_limit`, which `LLMManager._credit_gate` asks through `core/llm/call_checks.py`, beside the check for a model with no row.
  - [x] Switching it on, and taking a model off the list, name the agents that would stop and offer to move them first.
  - [x] An editor cannot change the switch or the list.
  - As built (screens): Settings → Models, section 5, between Providers and All models (`frontend/components/settings/models/limit/`). The switch, one sentence, and while on, the list: each model's name, its serving provider and who pays (the provider's, from the tab's own catalogue read: the limit's read names no payer). Switching on and Remove ask the route without `confirm`, show the preview in a dialog (the agents that would stop, by name and model; a tick box to move them to the default, or the route's `no_move_reason`; for switching on, how the list starts), and send `confirm` with `move_agents` as ticked. Switching off is one confirm. "Add models" is `ModelMultiPicker` over `purpose=list`, hiding what is on the list and letting `outside_limit` be ticked (`components/models/pick-scope.ts`). Controls show only when the tab's role check and the read's `can_change` both say yes; an editor reads the state and the list. Every confirmed change invalidates the limit read and `MODEL_CATALOG_KEY`. A refusal shows the route's `detail`. Tests: `settings/models/__tests__/limit-section.test.tsx`, `models/__tests__/model-multi-picker.test.tsx`.
  - As built (the popup and the closed field): the catalogue's `limited` reaches the popup (`useModelCatalog().limited`); its footer says "This workspace is limited to chosen models." and, for an owner or admin, links to the section (`/settings?tab=models#model-limit`); nothing is filtered on the client. The closed field reads its model for Auto or an agent, where the server lists only the list, so a stored model off the list is absent there: when that answer says `limited`, the field reads it once more as `purpose=list` sees it and shows "Outside the limit." with the server's `outside_limit` sentence, never "retired" (`components/models/use-current-model.ts`, `field-view.ts`). Tests: `models/__tests__/model-popup.test.tsx`, `model-field.test.tsx`.
- **US-402: A first key moves Auto** (D8, R13, R14).
  - [x] Auto moves to the provider's suggested model only when its own is not callable; an Auto that can run is unchanged.
  - [x] A suggested model that Auto's seat policy or the limit bars moves nothing, and the answer says so.
  - As built: `services/auto_model_move.py`, called by `services/key_follow_up.after_a_passing_key` once a Save (`POST /api/keys`) or a Test (`POST /api/keys/{id}/test`) passed and the key is committed. "Cannot run" for Auto is `services/model_fallback.call_state`: its provider is not callable and the OpenRouter fallback does not serve it, or its key was refused (D26); an Auto the fallback serves can run. The target is the provider's active suggested row (`suggested_models.suggested_row`). The check is Auto's own save's (`api/orchestrator_model_check.validate_orchestrator_model`: the catalogue, the lock, the seat policy, the limit, a deployment's key, the callable rule), then tool calling (`model_choice.tool_calling_note`). The row is written with `auto_model_sync.workspace_choice_model_config` (marked `workspace_choice`, even on the install's default pair). Both answers carry `auto_move`: `{moved, code, provider, model_id, reason}`, `code` one of `moved`, `auto_can_run`, `no_suggested_model`, `refused`, `no_auto`, `failed`; `reason` is "Auto still needs a model: …" with the save's sentence. A failure is logged, rolled back and answered `failed`; the key stays saved. Where the install keeps keys to itself (D14) nothing runs and the fields are null. Nothing was run: the tests run in CI.
  - As built (screens): one shared result, `frontend/components/settings/models/agents/key-follow-up.tsx` (with `key-follow-up-view.ts` and `use-key-follow-up.ts`), shown wherever a key is saved or tested (R16): the key form (`settings/api-key-form.tsx`), which Settings → Models' Add key (`AddApiKeyDialog`) and the model popup's "Add a key" (`models/popup-key-form.tsx`) both draw; Replace (`settings/models/replace-key-dialog.tsx`); Test (`ApiKeysSettingsTab`, in `agents/key-follow-up-dialog.tsx`); and the onboarding key card (`onboarding/power-up-card.tsx`). `auto_move.moved` reads "Auto now runs on <model id> (<provider>)." (the provider's label from the provider registry: the answer names the model by its id); `no_suggested_model`, `refused` and `failed` show the answer's `reason`; `auto_can_run`, `no_auto` and null show nothing. The form or dialog stays open on the result until "Done"; with nothing to say it closes at once, as before. Every key save and test now also reads again the agents that cannot run, the agents' own queries and Auto's model (`agents/use-move-agents.ts`, `refreshAgentReads`). Tests: `settings/models/__tests__/key-follow-up.test.tsx`. Not seen in a browser.
- **US-403: "Move them too"** (D9, R15).
  - [x] The answer names the agents; one press moves each through the checked save.
  - As built: the key answers' `agents_to_move` (`{agents, total, more, listed_max, error}`, at most 50, `key_follow_up.AGENTS_LISTED_MAX`) lists the agents whose model is not callable (`not_callable` or `key_refused`, §4.7's read), never Auto (it is `auto_move`) and never a session agent. The press is `POST /api/models/agents/move` with `{"agent_ids": [...], "to": "default"}` (`api/agent_model_moves.py`, `agents:update`, as the agent model save): each agent of the caller's workspace goes to the workspace's default (D23) through `model_limit_changes.move_agent`, the mover the limit's confirm already used (`checked_model_config`); each move is committed as it succeeds, and the session is rolled back after an agent the save refuses, so `moved` is exactly what was committed and a catalogue row a refused lookup made is not kept. An agent the save refuses is left and named with the save's reason; an id of another workspace is "not found"; Auto and a session agent are not moved, each with a sentence. Nothing was run: the tests run in CI.
  - As built (screens): in the same shared result (US-402's note), the agents of `agents_to_move` by name with their models (`<model id> on <provider>`), "And N more…" when `more` is above 0, the list's `error` when it could not be read, and one button, "Move them too", which posts their ids with `"to": "default"` and then shows who moved (and to what) and who did not, each with the server's reason (`agents/move-outcome.tsx`). Nothing is posted before the press. A move reads again the catalogue, the agents that cannot run, the agents' queries (`['agents', …]`, `['agent-model-config', …]`) and Auto's model. Tests: `settings/models/__tests__/key-follow-up.test.tsx`. Not seen in a browser.
- **US-404: Defaults and installs** (D10, D23).
  - [x] A new agent starts on the model Auto runs on in that workspace, and on the install's default while Auto still follows it.
  - [x] An installed agent takes its template's model when the workspace can call it, else the default, and the install says which.
  - [x] A template marked as a session agent, installed where session mode is off, becomes an ordinary agent on the default, and the install says so.
  - [x] The cascade and the package installer add no row to `workspace_models`; new-workspace seeding and the lock's workspace seeding are deleted.
  - As built:
    - **A new agent.** Every create path reads `services.workspace_default_model.workspace_new_agent_model_config`: Auto's `platform_create_agent`, `POST /api/agents` and `POST /api/agents/bulk`. It is the defaults' sampling settings on `workspace_default_route` (Auto's model; the install's default while Auto follows it or has no row yet).
    - **An installed agent.** One rule, `services/agent_install_model.py`, gives every copy of a template its model: an agent install, a playbook's cascade, a package's agent member (all through `cascade_installer.clone_agent_to_workspace`) and a vertical's roster (`integrations/provisioning.py`). The template's model when this workspace can choose it for an agent by every rule a save obeys (`model_choice`); else, when its provider is closed (no key, no credits, own key only, a refused key) and the one fallback rule serves it (`model_fallback.fallback_serves`: never after a refused key where the edition bills, D26; then the copy takes the workspace's default and the answer says why), the same model on OpenRouter, the factory's fallback (`providers.stays_put`, `openrouter_model_id`), when OpenRouter lists it and it can be chosen; else the workspace's default. A re-install keeps the copy's model. The template's model is read from its `model_config`, else its configuration's `model_id`; the old `marketplace_items` lookup is gone (no code writes that table).
    - **The answer.** A stable `code` (`template_model`, `template_model_elsewhere`, `workspace_default`, `session_agent_made_ordinary`, `session_agent`), a `reason` when the template's model was not used (`no_key` and the other access codes, `locked`, `quarantined`, `outside_limit`, `not_in_catalogue`, `retired`, `no_template_model`, `session_mode_off`) and a sentence, e.g. "Installed on OpenRouter vendor/x, this workspace's default model: this workspace has no key for OpenAI." The agent install's `message` ends with it; it is the `installed_dependencies` entry of type `model`, and a package's registration of type `llm` carries it as `message`, shown under the registration in the package screen.
    - **Session mode** is the switch the agents API checks a `cli` runtime against, `CLI_RUNTIME_ENABLED` (start-up refuses it on an edition without session mode).
    - **No rows.** A package's model member installs nothing; its status is `no_install_needed`, `needs_key` (the no-key sentence) or `not_in_catalogue`. `services/workspace_model_seeding.py` is deleted, with its step in `seed_new_workspace`. The two lock syncs give no workspace a row and no longer approve installs; they still set inactive a workspace's rows of models the lock does not allow. The install's own-server list is installed for no workspace. A model is usable with no row: the catalogue, the saves and a call each read a missing row as no restriction.
    - Nothing was run: the tests run in CI.
- **US-405: Agents that cannot run** (§4.7).
  - [x] A key marked `refused` is treated as D26 decided, by the resolver and by the callable rule alike: where the edition bills, the workspace's calls to that provider stop, with a message that names the key; elsewhere the install's key takes over.
    - As built: the rule and the sentence are in `core/llm/refused_key.py`. The state is a column of the row the resolver and the presence read already pick (`key_resolver.own_key_row`, `provider_access.own_key_states`), so no read is added. Where the edition does not bill, a refused row is not a usable row (`key_resolver.usable_own_key_clauses`), so every reader of a workspace's own key falls to the install's, as for a key that failed when saved. Where it bills, the row a call uses is the first not refused, and when every switched-on row of the provider is refused the resolver raises `OwnKeyRefusedError`: a credit stop of its own code, `key_refused`, so the factory hands it to the caller, the chat turn shows its sentence, and no later lane or OpenRouter fallback is tried. The access answer gives the same code and sentence (`ProviderAccess.refused_key`, `message`), and no lane, so the list of providers a workspace's data goes to leaves it out.
    - The sentence: "<Provider> refused your key "<saved name>". Replace it in Settings, or switch off 'use my key' for <Provider> to run on credits." The saved name, never the key, cut at 80 characters.
    - A Test or a Save that passes writes `works`, and the next call reads it: nothing on this path is cached.
  - [x] The read gives each agent, its model, the reason and the fix, for all four reasons.
  - [x] Where a provider is callable, the fix moves the agent to that provider's suggested model in one press.
  - [x] An agent running by fallback says which provider serves it (R6).
  - As built: `GET /api/models/agents/cannot-run` (`api/agent_model_moves.py`, `agents:read`) answers `{agents, total, more, listed_max, running_by_fallback, limited}`, worked out by `services/agents_cannot_run.py`. Codes, first that holds: `not_callable` (no fallback serves it; the saves' `model_choice.refusal_sentence`), `key_refused` (the access answer's `refused_key_sentence`), `retired` (a retired row, or the provider's refusal stamp; `model_refusals.unavailable_sentence`, the chat routing's words), `outside_limit` (judged as a call is, `model_limit.allowed_routes`; the limit's sentence). An agent with no model is judged on the install's default; session agents are left out. Reads, once each: the agents, the access answer, the limit, the retired rows in one query, and for the fix the suggested rows and the workspace's rows of them. The fix (`services/agent_model_fix.py`) is a suggested model the save would take (`model_choice.BARS` for the agent's purpose, Auto's seat for Auto) and that does tool calling, the agent's own provider's first, else the first in the registry's order; none is offered otherwise. One press is the same move route with `"to": "fix"`: the fix is worked out again on the server; Auto's goes through Auto's own save's check and only for `workspace:manage`. R6: `services/model_fallback.py` follows the factory (`_creation_key`): OpenRouter serves a model whose provider is closed when OpenRouter is callable and has a `vendor/model` name for it, never after a refused key or for a provider never rerouted; the read's `running_by_fallback` says "running through OpenRouter (no OpenAI key)", and the catalogue's models carry `served_by`. Nothing was run: the tests run in CI.
  - [x] The Models tab and the closed field show it.
  - [ ] Seen in a browser, by deleting a key an agent depends on. Open: nothing was run or looked at in a browser; the screens are proven by their tests only.
  - As built (screens): Settings → Models, section 2, between the header and Default model (`frontend/components/settings/models/agents/cannot-run-section.tsx`, `cannot-run-rows.tsx`, `use-agents-cannot-run.ts`), drawn only when the read lists at least one. Each row: the agent's name (Auto as "Auto"), `<model id> on <provider>`, the reason's sentence, and "Move to <fix>" when the read offers a fix, which posts that one id with `"to": "fix"`; with no fix the sentence's own way out stands. `not_callable` and `key_refused` rows link to the provider's block under Providers (`#model-provider-<provider>`, `lib/settings/models-links.ts`). The buttons follow the tab's role check: `agents:update` (owner, admin, editor; `agents/agent-permission.ts`) for an agent, and `workspace:manage` too for Auto; anyone else reads the rows with no buttons. A refused move shows its reason on its row; a moved one is announced and the read refreshed. Below the rows, the agents of `running_by_fallback`, each with the server's `message`. A failed read is one plain line. The section is drawn only when at least one agent cannot run, so an agent running through the fallback is listed there only beside a stopped one; its own screens show it in the closed field.
  - As built (the closed field): `models/field-view.ts` names each state before the sentence: "Key refused." (the catalogue's `key_refused` reason, or the provider group's key refused on the workspace's own key), "Retired." (a model the catalogue no longer lists), "Outside the limit." (US-401). The catalogue's `served_by` gives "Running through OpenRouter (no OpenAI key)." with the labels from the same answer, in the read's words, and no problem or popup band, but only when the model's own provider is all that bars it. The page-supplied `runningThroughLabel` prop it replaces is deleted. The agent screens (`components/agents/agent-model-field.tsx`) read the agent's model with `purpose=agent`, so the agent's own state already showed through the catalogue's `not_choosable_reason`; that file is unchanged. Tests: `models/__tests__/model-field.test.tsx`, `settings/models/__tests__/cannot-run-section.test.tsx`, `models-tab.test.tsx`.
- **US-409: A model with no known price is not run on the install's key** (D28).
  - [x] Where the edition bills, a call on the install's key for a model with no known price is refused before it is made, with the reason and the way out (a key of your own).
  - [x] A call on the workspace's own key, and any call where the edition does not bill, is not checked.
  - As built: `core/llm/unpriced_call.py`, one call in `LLMManager._credit_gate` before the credit check, on the gate's thread. "No known price" is the meter's own answer (`usage_tracker.resolve_price`, `source` `none`), read for the install's key and no workspace, which on the install's key is the same answer for every workspace: the route's row, another row of the id, OpenRouter's cache and the static maps all count; a row whose price is NULL does not. A provider that reports each call's cost (OpenRouter) or charges nothing (NVIDIA, your own model server) is never refused and nothing is read for it. The credit check's own exemptions are reused (`gate.exempt_from_credits`): the workspace's own key, no workspace, an edition that does not bill, overhead.
  - The refusal is a credit stop of its own code, `model_unpriced`: "<model> has no published price, so it cannot be paid with credits. Use a key of your own for <Provider>." (where the install keeps keys to itself: "This install's administrator sets the keys.").
  - The answer, priced or not, is kept for 30 seconds in each process (`PRICE_ANSWER_TTL_SECONDS`), so a refresh that brings a price lets the model run within 30 seconds. A failed read refuses the call ("could not be checked just now") and is not kept.
- **US-410: The daily key check reaches every key** (D30).
  - [x] A key the check could not reach records when it was tried, and the next run takes the longest untried first.
  - As built: `user_api_keys.check_tried_at` (nullable, naive UTC), added by `prd287_w4_key_tried_at_20261203` on `prd289_w1_rooms_20261202`. The daily run (`core/llm/key_daily_check.py`) marks each key it reaches tried, in a write committed before its check starts, whatever the check concludes; it takes the keys never tried first, then the longest untried, then the longest unchecked, and a key tried since the cut-off (`MODEL_KEY_RECHECK_AFTER_HOURS`) is not due. A check that concludes still writes `check_status` and `checked_at` as before.
- **US-406: The owner is told once** (D11).
  - [x] A key that goes from `works` to `refused`, and a model in use that is retired, each send one notification; a second detection sends none.
  - [x] A failure to notify leaves the state as saved and is logged.
  - [x] As built: `model_stopped_working`, to owners and admins, in the "needs you" push; see §4.7's as-built note.
- **US-407: On the phone** (D19).
  - [ ] Automatos Go accepts the event and the link, and shows the key card as a native card in Auto's chat (a change in the Go repo, merged in step with this one).
- **US-408: Allowed-model lists get a screen** (D15), for a lean agent and for a server key.
  - As built: one field for both, `frontend/components/models/allowed-models-field.tsx`: the list as `<model id> on <provider>`, and "Choose models", which opens `ModelMultiPicker` (`purpose=agent`) in place; the form's module loads only then (`lazy`), so the screens around it read no catalogue until asked.
    - **A lean agent's list** (`configuration.model_allow_list`): under the runtime profile on the agent's Model tab, drawn while the profile shown is Lean and never for a system agent (`components/agents/lean-model-allow-list.tsx`). It reads the saved agent (`GET /api/agents/{id}`), rides the form as `model_allow_list` (undefined until changed), and the modal's existing save sends it in `configuration` with `PUT /api/agents/{agent_id}`, which merges it and checks its shape (`allow_list_errors`). Read and set.
    - **A server key's list** (`sdk_api_keys.model_allow_list`): in the create-key form, for a server key only (`components/settings/api-keys/create-key-fields.tsx`, `ModelAllowListField`); Create Key sends it as `model_allow_list` with `POST /api/api-keys`, and a public key or an empty list sends none. Read and set afterwards too: Either list takes at most 200 entries, each exactly `provider` (up to 50 characters) and `model_id` (up to 255), one check for both (`lean_request.allow_list_errors`; the picker stops at 200); a key a module owns keeps its list (409, as its revoke is refused). `GET /api/api-keys` answers each key's `model_allow_list` (`ApiKeyListItem`; never the key itself), and `PATCH /api/api-keys/{key_id}` replaces it (a list, or null to clear it). The route's gate is the create route's, declared the same way: `require_workspace_permission("workspace:manage")`, then step-up (`STEP_UP`). It is scoped to the caller's workspace (another workspace's key, a revoked key and an unknown id are the same 404), only a server key takes a list (422 with a sentence otherwise), the body shares the create body's validator (`checked_model_allow_list`) and refuses any other field (`extra="forbid"`), and it logs who, which key and how many models. The keys table shows each server key's count ("None" when it names none: the agent answers on its own model) and, for an owner or admin, "Edit allowed models", which opens the same field and saves through the route under the create form's step-up flow (`components/settings/api-keys/edit-key-models-dialog.tsx`, `use-edit-key-models.ts`).
    - Tests: `components/agents/__tests__/lean-model-allow-list.test.tsx`, `components/settings/__tests__/api-key-model-allow-list.test.tsx`, `components/settings/__tests__/api-key-allowed-models-edit.test.tsx`, `orchestrator/tests/test_prd287_w4_server_key_allowed_models.py`.

### Wave 5 — Auto, the key card, docs and clean-up

- **US-501: Auto's actions** (§4.8).
  - [x] `platform_list_llms` answers from the popup's read; the two install actions are gone from the registry, the phrases, the seeds and the two gate lists.
  - [x] The agent tools refuse a model that is not callable, with the no-key sentence.
  - As built: `platform_list_llms` is `modules/tools/discovery/llm_listing.py` over `model_catalog_read` and the catalogue route's own filters and sort, callable only, for `purpose` `agent` or `auto`. Each model carries who pays (code and words), price per 1K tokens, context, abilities and `served_by`. It answers at most `LISTED_MAX` (50, default 20) with `total` and `more_words`, and refuses a value outside a closed set with a sentence. `what_a_key_would_add` (or nothing callable) adds `providers_a_key_would_open`: provider, label, `models_a_key_would_add`, `why_closed`, `key_card`; never under the lock. It never reads OpenRouter's cache. `platform_install_model` and `platform_list_workspace_models` are gone from the registry, the executor, `room_reads`, `question_turns`, `scripts/check_hierarchy_gate.py`, the phrases, the utterance seeds and the mission template. `handlers_marketplace.install_model` stays: the marketplace cascade (`cascade_installer.cascade_agent_dependencies`) and the package installer (`package_installer._install_leaf`, type `llm`) still call it, so an installed agent or package still writes a `workspace_models` row (D10 not yet built there). Create and update refuse through `model_choice.change_refusal` (`agent_model_checks.model_change_refusal`); where a key of the workspace's own would open the model the answer adds `key_card_provider` and a `next_step` naming `platform_show_key_card`. `platform_list_agents` and `platform_get_agent` carry `model_cannot_run` `{code, reason, fix, key_card}` or `served_by`/`running_through`, from `agents_cannot_run.judge_agents` and `agent_model_fix.fixes`, once per answer (`agent_model_state.py`); `can_run` is false for such an agent. `platform_show_key_card` (`actions_model_keys.py`, `handlers_model_keys.py`) is admin-only and read-level, kept out of a room's turn, and re-checks the person on an install several people share. Nothing was run: the tests run in CI.
- **US-502: The key card in chat, in every edition** (D12).
  - [x] One card serves onboarding, the trial-ended banner and Auto; Auto's action is refused for someone who is not an owner or admin.
  - [x] No key value reaches a message, a log or the model.
  - As built (backend): a successful `platform_show_key_card` puts one `model_key@1` part on the reply (`consumers/chatbot/turn_parts.py`), after the connect cards, once per provider per turn: `{type, provider, label, needs_address, reason}` and nothing else, rebuilt from the answer and checked again (`modules/tools/execution/key_card.py`). A call with a key-shaped parameter is refused (`key_in_chat`) and nothing of it is echoed or logged; the action has no key parameter and no free text: its only parameters are `provider` and an optional integer `agent_id`, and the part's `reason` is written by the server ("So <agent name> can run on <model id>.", from that agent's row in the caller's workspace; null with no `agent_id` or an id that is not this workspace's agent). Refusals: `not_allowed` (the admin gate's own words), `keys_kept_to_install` (D14), `not_a_key_provider`, `key_not_taken` (the key route's own refusal, e.g. an install lock). The card saves through `POST /api/keys`, unchanged. The web card is the frontend half, not built here. Nothing was run: the tests run in CI.
  - As built (web): one card, `frontend/components/models/key-card/key-card.tsx` (`KeyCard`), with no edition gate of its own. Its props: `provider` (left out, the person picks one, OpenRouter first, as onboarding did), `label`, `reason`, `needsAddress`, `hasWorkingKey`, `onSaved`, `dismissible`. It is drawn from the key form's fields (`settings/api-key-fields.tsx`) and saves through `settings/use-add-api-key.ts`, told to stay quiet (`{ quiet: true }`: the card shows its result in place, so no toast says it again; every other caller keeps its toasts exactly); the card's own `apiClient.post` is deleted. A passing key shows the provider's check and `KeyFollowUp` in place of the form; a refused key keeps the form with the provider's words, and so does a failed request. An answer with no `validation` is not a pass. The key lives in the form's state only: the field is cleared after a save that passed, and stays in the field after a refusal or a failed request so the person can correct it; the observer is reset after every answer, and `useAddApiKey` now drops each save from react-query's mutation cache (`forgetKeySave`). The callers: onboarding's `onboarding/power-up-card.tsx` (`PowerUpCard`, at the `powerup` stage) and the trial-ended banner, which embeds `PowerUpCard`; both hosted-only, so `PowerUpCard` keeps the `isSaaS` gate and reads the workspace again after a pass. Auto's `model_key@1` part is read in `lib/chat/turn-parts.ts` beside `connect_app@1` (`TurnModelKey` in `types/chat.ts`, live from the `turn_parts` frame or saved; a part with no provider slug is not drawn; each provider once, in order) and drawn by `components/proactive/thread-model-keys.tsx` under the reply (`ThreadCards`, and a theme's `ReplyExtras`): the form for an owner or admin, "Ask an owner or admin to add a key for <label>." for anyone else, the administrator line under D14, and "<label> has a key that works." once the catalogue's `provider_groups` (the Models tab's `useModelsSummary`) says so; while that read is loading the card says it is checking and draws no form, and a failed read draws the form. The part's reason is cut to 160 characters, the server's bound. None on a read-only chat. What changed for onboarding's card and the trial-ended banner, which draw this card: Enter in the key field saves; after a key that passed the form gives way to the result and what the key changed (`KeyFollowUp`: Auto's move, the agents that still cannot run), as in chat; the key field's hint comes from the provider's entry in the registry (`useProviderRegistry`); an answer with no check is not a pass, a refused key or a failed request leaves the typed key in the field, and the card shows its result once, with no toast. Not built here: no `ReplyExtraKind` names the key card, so a theme cannot skip it (a theme SDK change); the action's refusal for someone who is not an owner or admin is the backend's (`platform_show_key_card`). Tests: `components/models/key-card/__tests__/key-card.test.tsx`, `components/chatbot/__tests__/model-key-reply.test.tsx`, `lib/chat/__tests__/turn-parts-model-key.test.ts`, the onboarding and banner tests, and `lib/theme-sdk/__tests__/sdk-1.6.0.test.tsx`. Nothing was run: the tests run in CI.
- **US-503: Auto's skill.**
  - [x] The charter, the cookbook and the seed describe §4; none mentions adding a model to a workspace or the Marketplace's LLMs tab.
  - [x] The doctrine checks pass.
  - As built (core): the seed `platform-management-skill.md` is v2.3.10: the two install tools leave its tool list and `platform_show_key_card` joins it; the cookbook's Marketplace and Workspace layers, the setup list, the three-step install table, the cascade, the agent-wiring example and the setup pattern no longer install a model; a new §2d (Models, Keys and Who Pays) describes keys, who pays, Settings → Models, no add step and no LLMs tab, `platform_list_llms`, the key card, a first key moving Auto, agents that cannot run with their fix, choosing a model for an agent, and the owner's limit. The doctrine anchors and the contract opener are unchanged. The persona default offers "adding model keys" and no longer "choosing models" or installing models; the default as it shipped (pinned by its hash) is lifted at boot, doctrine-free or with either block. `product_facts` names the Settings tab "Models". The same text must go into `automatos-skills` (team/auto/SKILL.md), or the next sync takes it back. Nothing was run: the tests run in CI.
- **US-504: Docs.** The pages in §4.9 describe one rule, the popup and the Models tab.
  - [x] Every page in §4.9 is read in full and is true of the code in this branch.
  - As built: changed `README.md`, `QUICKSTART.md`, `SETUP.md`, `docs/getting-started/self-hosting.md`, the five `docs/community-marketplace/` pages, the four `docs/agents/` pages, both `docs/frontend-architecture/` pages, `docs/billing/README.md` and `docs/overview/key-concepts.md`; `docs/README.md` makes no claim about models and is unchanged. Outside §4.9, the grep for the retired words also corrected `docs/agents/_index.md`, `docs/analytics-monitoring-observability/analytics-architecture.md` and the two `docs/backend-architecture/` model tables, and deleted the screenshot of the LLMs tab (`docs/assets/07-LLM-Routes.png`).
- **US-505: Clean-up.**
  - [x] The unused hooks, `use-openrouter-api.ts` and `lib/ai/models.ts` are deleted (with US-303).
  - [ ] The catalogue columns this PRD leaves with no reader (`capabilities`, `recommended_for`, `install_count`, `is_featured`) are dropped in one migration, one release after nothing reads them.
  - As built (the readers): no code reads the four columns. The catalogue answer (`LLMModelOut`) no longer carries `capabilities`, `recommended_for` or `is_featured`, and its route no longer takes `capability` (`can` does that job: tools, vision, json, reasoning); `route_capabilities` is deleted. The registry's `ModelInfo` no longer carries `capabilities` or `recommended_for`, and the analytics comparison no longer carries `capabilities`, so its ratings row and chart are gone. `install_count` lost its last reader with US-306. `test_prd287_w5_catalog_columns_unread.py` pins the answer's field names. The box stays unticked: this PRD's own rule puts the drop one release after nothing reads the columns, because the migration runs while the release before it still serves (R12's note).
  - What is left, in order. The ORM still maps the four columns, so this release still selects them on every model read and the writers still write them:
    - **The next release** removes the four columns from `LLMModel` (`core/models/core.py`) and stops every writer: `api/llm_marketplace.py` (`_get_or_create_from_cache`), `core/llm/bedrock_catalog.py` (the table's `recommended_for` and the row's `capabilities`, `recommended_for`), `core/llm/own_server_models.py`, `core/llm/azure_deployments.py`, `core/seeds/seed_models.py` (five inserts), `core/services/anthropic_catalog_sync.py`, `bedrock_list_sync.py`, `keyed_catalog_sync.py` and `provider_catalog_sync.py` (`capabilities`, `recommended_for`, and on insert `install_count`, `is_featured`), with the test fixtures that build rows with them. The four columns are nullable, so an insert without them still succeeds while they exist.
    - **The release after that** drops the four columns in one migration, with `IF EXISTS`, when the release before it no longer maps them.

---

## 6. Changes that need the maintainer's yes

Approving this PRD is that yes; each pull request links here.

1. **Migrations.** New columns on `llm_models` (R11) and on `user_api_keys` (R4); a new column `is_suggested` on `llm_models` with a one-per-provider index, beside `is_default`, which is not renamed because the release before still reads it while the next one migrates (R12); four columns dropped in Wave 5. No row of `workspace_models` is changed or deleted.
2. **Public API routes removed:** the nine routes under `/api/marketplace/llm`, the five under `/api/openrouter`, seven under `/api/models`, and three under `/api/agents`, all listed in §4.5; and the public read `llms`.
3. **Permissions:** a catalogue refresh needs the system role, as the tools refresh does. The limit is new and needs `workspace:manage`. Nothing is loosened.
4. **Auto's tools removed:** `platform_list_workspace_models` and `platform_install_model`.
5. **Spending.** On the hosted edition a workspace with no key can choose any model Automatos's keys can run (D1), paid in credits as today. The daily refresh calls each provider's list, which providers do not charge for.
6. **Other repos:** `automatos-go` (the event, the link, a native key card) and `automatos-skills`.

What people will notice:

- Any model with a working key can be chosen. The Marketplace has no LLMs tab.
- When a first key is saved and Auto could not run, Auto moves to that provider's suggested model, and says so.
- A provider's models no longer show as choosable without a key that works.
- Bedrock is no longer offered, or called, from the environment's AWS credentials unless the install's setting says so (D22).
- With the limit on, an agent on a model outside the list stops until it is moved (D21).

---

## 7. Decisions

All answered by the owner on 1 Dec 2026.

| # | Decision | Outcome |
|---|---|---|
| D1 | A hosted workspace with no key of its own: what does the popup list? | Every model Automatos's keys can run, marked "Paid with credits". |
| D2 | What replaces the add step as an owner's control? | One optional switch, "Limit this workspace to chosen models". Off by default. |
| D3 | Where do keys, the default and the full list live? | Settings: "Model keys" becomes "Models". "Add a key" is also inside the popup. |
| D4 | The public Marketplace's LLMs tab | Removed, as Applications was. Old links land on the Models tab. |
| D5 | The "use my key" switch for each provider | Kept. The callable rule respects it. |
| D6 | Models with no tool calling, when choosing for Auto or an agent | Left out unless "show all" is on; then shown with the reason. |
| D7 | The details view | Facts only. Ratings, "recommended for" and the monthly calculator go. |
| D8 | A first key is saved and Auto's model has no working key | Auto moves automatically to that provider's suggested model, and says so. An Auto that can run is never moved. |
| D9 | The other agents in that position | Offered one button, "Move them too". Never moved silently. |
| D10 | An installed agent whose template model the workspace cannot call | It takes the workspace's default, and the install says so. |
| D11 | A model that stops working | One notification for each event, web app and Automatos Go; the agents show as unable to run. |
| D12 | A key card in chat | Auto may show the masked card in every edition. Auto never accepts a key as text. |
| D13 | Azure and Bedrock | Azure: the person names each deployment. Bedrock: the built-in list, for the install's region. |
| D14 | An enterprise install with no lock: may a workspace add its own keys? | One install setting **[I: `WORKSPACE_KEYS_ALLOWED`]**, allowed by default. Off, the key routes refuse and no screen offers "Add a key". |
| D15 | Which places move to the popup? | All of them (§4.4). The fallback controls are deleted instead (D17). Embeddings keep their own control; media models are untouched. |
| D16 | Build order | After `PRD-285` Wave 1 and `PRD-286` Wave 3. |
| D17 | The agent's "Fallback Model" control | Deleted. Nothing reads it when an agent runs. |
| D18 | Where the suggested model comes from | Automatos names one for each provider in each release; a system admin can change it. **This release's names** (approved 2 Dec 2026: each provider's current mid-priced model that does tool calling, read from OpenRouter's and NVIDIA's public lists that day): Anthropic `claude-sonnet-5-5`, OpenAI `gpt-6.2-sol`, Google `gemini-4-hydrogen`, DeepSeek `deepseek-v4.1-flash`, Grok / xAI `grok-4.7`, OpenRouter `anthropic/claude-sonnet-5.5`, NVIDIA `nvidia/nemotron-3-ultra-550b-a55b`. None for HuggingFace, Bedrock, Azure and a model server. |
| D19 | On Automatos Go, where does a tap on the alert land? | Auto's chat, with the key card as a native card. |
| D20 | The look of the popup and the Models tab | A design round; the build follows the handoff. (reversed by D31) |
| D21 | The limit is switched on while an agent is on a model outside the list. Does that agent stop? | **Yes.** A limit that stops only new choices is not a limit. The switch first names those agents and offers to move them to the default. |
| D22 | Bedrock is offered today wherever the environment holds AWS credentials, and the default compose file sets those to the file store's user. Should they count for Bedrock only when the install says so? | **Yes,** with one setting, off by default. An install that runs Bedrock on environment credentials today switches it on. The call follows the same setting. |
| D23 | What is "the workspace's default model"? | **The model Auto runs on in that workspace.** No new setting. |
| D24 | A named Azure deployment is unique for the install until `PRD-285` Wave 4 lets a row belong to a workspace. Wait for that wave, or carry its migration here? | **Wait.** Little is built on Azure yet, and AWS is already in the enterprise edition. That wave merged on 2 Dec 2026, before this PRD's first code, so a deployment's name belongs to its workspace from the start. |
| D25 | A key can see a workspace's private models, such as fine-tunes. List them? | **Not in this PRD.** There are none yet. They wait for rows that belong to a workspace, which `PRD-285` brings with its work on models you host. |

Kept without a decision, because the rule already exists:

| # | Rule |
|---|---|
| K1 | The OpenRouter fallback stays. The screens name the provider that will serve the call (R6). |
| K2 | The catalogue refreshes when a key is saved and once a day (R10). |
| K3 | The refresh button moves to the Models tab, for system admins, as the tools one moved in `PRD-286`. |

Found while building, and answered by the owner on 2 Dec 2026:

| # | Question | Outcome |
|---|---|---|
| D26 | A provider refuses a workspace's own key on a call, and again on a second check. On the hosted edition, what happens to that workspace's calls to that provider? | **They stop,** with a message that names the refused key and says to replace it, or to switch it off to run on credits. Carrying on with Automatos's key would spend credits the owner chose not to spend, without their say. On an edition that does not bill, the install's own key takes over, as it does today for a key that failed when saved. Wave 4 (US-405); Wave 1 only records the state. |
| D27 | D13 says Bedrock's list is the built-in one. The built-in table is not a list of ids Bedrock serves: it was written as facts for ids an operator names, and 13 of its 23 keys are prefixes (a Claude entry without its date and version) that Bedrock does not serve as written. Listing them offers models that fail at the call. Where should Bedrock's list come from? | **Bedrock's own list, read with the install's own AWS credentials, and the table for facts only** (R8's as-built note). Built in Wave 2. D13's "built-in list" no longer holds for Bedrock. |
| D28 | Where the edition bills, a model with no known price is called on the install's key. Wave 2 keeps its lists from adding such a model, but a call for one that is in the catalogue by another road is metered at nothing. Refuse it? | **Yes.** Such a call is refused before it is made, with a message that says the model has no published price and can be used with a key of your own. The answer is kept for a short time, so a call does not read the database for it. Wave 4 (US-409), beside D26's check. |
| D29 | Wave 2 lets a workspace name deployments on its own Azure key. An install that runs on its own Azure key has no Azure model to offer in the popup. May the install name its deployments too? | **Yes, a system admin names them:** rows that belong to no workspace, offered to every workspace of the install, each priced from the model the admin says it is. Wave 3 (US-307), before the popup needs them. |
| D30 | The daily check takes the 200 keys unchecked longest. A key whose provider cannot be reached records nothing, so the same 200 are taken every day and the others are never checked. | **Record when a key was last tried,** in one nullable column, and take the longest untried first. Wave 4 (US-410), where a refused key starts to stop calls. |
| D31 | D20 asked for a design round before the popup and the Models tab were built. | **Built now, from the app's own components, with no design round** (owner, 2 Dec 2026). D20 no longer holds. A later restyle changes the look only: what §4.4 and §4.5 say the screens do stays. |

---

## 8. How we will know it worked

- Saving one key makes that provider's models choosable in every picker, with no visit to the Marketplace.
- No screen offers "Add to Workspace" for a model, and nothing but the limit writes `workspace_models`.
- The popup never offers a model that the call then refuses for want of a key.
- A workspace that adds an OpenAI key sees OpenAI's current models.
- A fresh local install with one key has Auto answering before anyone opens a model setting.
- An agent whose key was revoked shows as unable to run within a day, or at its first refused call, and its owner gets one alert.
- Under the install lock, the popup shows the operator's models and nothing else.

## 9. Not checked

- What each provider's models list returns for OpenAI, Google, DeepSeek and Grok / xAI, and which of their ids are chat models. Wave 2 was built from those providers' docs, read on 2 Dec 2026; none of the four lists was called. Not known:
  - whether OpenAI lists its dated snapshots;
  - which header form Google takes (the build sends the Gen AI SDK's);
  - which size fields DeepSeek sends;
  - whether xAI's aliases cover every id it answers;
  - whether the non-chat markers, taken from those docs, miss an id or catch a chat one; models that answer only OpenAI's Responses API are not told apart;
  - whether a provider still answers a model it no longer lists and does not name as an alias: with the install's key such a model is retired, as Anthropic's and NVIDIA's syncs already do;
  - how many listed ids have an OpenRouter entry of the same name: a model with none has no price.
- What Bedrock's own list returns. Wave 2 read the operations, their parameters, paging and fields from the AWS SDK's service description for `bedrock` (API version 2023-04-20); nothing was called against AWS. Not known:
  - whether every model a system-defined profile routes to is listed by `ListFoundationModels` in the install's region (a profile whose model is not listed there is left out);
  - whether a model served only through a profile reports that in `inferenceTypesSupported` (the service description names only `ON_DEMAND` and `PROVISIONED`); either way such a model is listed only through its profile;
  - whether every text model listed answers Bedrock's Converse API, which chat uses; one that does not fails at the call, in Bedrock's words;
  - whether a reranker or another non-chat model outputs text under an id the markers (`rerank`, `embed`) miss.
- Whether Azure's own list of deployments could spare the person naming them. D13 does not depend on it.
- Whether Anthropic's list differs from one key to another. R9 does not depend on it.
- The size of the native key card in Automatos Go.
- Nothing was run. No screen in this PRD has been seen in a browser.
