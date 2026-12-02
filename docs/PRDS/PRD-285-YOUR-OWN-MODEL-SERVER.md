# PRD-285: Your own model server — run agents on a model you host, in every edition, and let an enterprise install lock to it

**Status:** Approved 1 Dec 2026. Waves 1 to 3 are merged (pull requests #1706, #1708 and #1711) and Wave 4 is built; what each build found is written in below. Not run against a real model server.
**Owner:** Gerard · **Reviewer:** Dave
**Grounded on:** `automatos-ai` `main @ 0d1eab968`, read on 1 Dec 2026. 285 is the next free number (`PRD-284` is the highest on `main`).
**Labels:** **[T]** read in code at that commit; **[I]** inferred, to be confirmed during the build; **[?]** not known, or open for decision.
**Relates to:** PRD-236 (the provider registry), PRD-223 (model policy and the orchestrator seat), PRD-277 (editions), PRD-278 (managed cloud services), PRD-282 (private addresses an operator may name, and its `model` purpose), PRD-284 (the install-wide model lock).
**Type:** Extension. One new entry on the existing provider registry, served by the existing client. No new client class and no new table. Wave 4 changes one unique rule on `llm_models`; the maintainer said yes to that on 2 Dec 2026.

Paths are under `orchestrator/` unless they start with `frontend/`, `charts/` or `docs/`.

---

## 1. Introduction

Many organisations run an open model on hardware they control. A model server such as vLLM, Ollama, LM Studio, llama.cpp's server or Text Generation Inference answers the OpenAI chat-completions protocol at an address the organisation chooses. That address is often inside a private network, often plain `http`, and often needs no key.

Automatos cannot be pointed at such a server today. Most of the parts exist: one client already serves every provider that speaks that protocol, a key can already carry its own address (for Azure), and a self-hosted install already lets that address be private. What is missing is a provider entry for it, a way to tell Automatos which models the server holds and how much each can read, and a set of rules that today assume every model is a large, named, paid model from a known vendor.

This PRD adds one provider, **Your own model server**, and makes the rest of the platform treat its models correctly. It serves three readers:

1. **A person running Automatos on their own machine** (the `local` edition) adds the server in Settings and picks its models for their agents.
2. **The operator of an `enterprise` install** names the server in the chart, and can lock the whole install to it, so no model call leaves the network (PRD-284's lock, which accepts Bedrock only today).
3. **A workspace on a shared install** (`saas`, or an unlocked `enterprise` install) saves a public `https` address of its own, under the guard that already protects an Azure address.

---

## 2. What exists today

| Area | Today | Where |
|---|---|---|
| Provider registry | One `ProviderSpec` per provider. A provider is code: it needs an adapter and a validator. Entries: openai, anthropic, google, openrouter, nvidia, deepseek, azure, bedrock, grok, cohere, huggingface. | `core/llm/providers.py:52-195` **[T]** |
| One client for the protocol | `OpenAICompatibleProvider` serves openrouter, nvidia and deepseek. Its address is the key's own, else a setting (`OPENROUTER_BASE_URL`, `NVIDIA_BASE_URL`, `DEEPSEEK_BASE_URL`). | `core/llm/clients/openai_compatible_client.py:283-304`, `config.py:694-697` **[T]** |
| A key with its own address | Only Azure: `endpoint_placeholder` on its spec, stored in `user_api_keys.base_url`, handed to the client by `with_key_endpoint`. That path reads the spec, so it is not tied to Azure. | `core/llm/byok_endpoint.py:41-115`, `core/llm/manager.py:545-546` **[T]** |
| The address guard | Where `guards_user_endpoints` is true, a saved address must be `https` and must not resolve to a private, loopback, link-local or metadata range. `local` is false; `saas` and `enterprise` are true. | `core/llm/byok_endpoint.py:83-92`, `core/editions.py:215, 247, 283` **[T]** |
| A free provider | nvidia: `byok_only=True, free=True, price_multiplier=0.0`. The credit meter returns 0 for a multiplier of 0, and a catalogue row with an explicit price of 0 is booked at 0. | `core/llm/providers.py:152-158`, `services/credits/meter.py:68-86`, `core/llm/usage_tracker.py:128` **[T]** |
| The model catalogue | Table `llm_models`, one row per route, unique on (`serving_provider`, `model_id`). `context_window` and `max_output_tokens` are required. It has a `workspace_id` column that no query reads. | `core/models/core.py:57-123` **[T]** |
| A model name is the server's own | Azure only: `model_is_deployment_name` stops the name being read as another vendor's. | `core/llm/providers.py:358-383` **[T]** |
| Reasoning text | `<think>` blocks and `reasoning_content` fields are split from the answer, in both the plain and the streamed path. | `core/llm/clients/openai_compatible_client.py`, `core/llm/reasoning.py` **[T]** |
| Embeddings client with an address | `OpenAIEmbeddingProvider` passes `config.base_url` to its client when one is set. | `core/llm/clients/openai_embedding.py:42-43` **[T]** |
| Install-wide lock | `ENTERPRISE_LLM_PROVIDER` holds an `enterprise` install to one provider and a list of models, checked at start-up, on every settings write and before every client is built. `LOCKED_PROVIDERS` is `{"bedrock"}`. | `core/llm/model_policy_install.py:45`, `core/llm/manager.py:641-645` **[T]** |
| Chart | `edition.enterprise.models.provider` must be `bedrock` or empty. The free-form `config` map passes any setting `config.py` reads. | `charts/automatos/templates/_enterprise_api.tpl:354-356`, `charts/automatos/values.yaml:140, 164` **[T]** |

---

## 3. What stops it today

Each row is a fact the build has to change. The order is the order of harm.

| # | What happens | Where |
|---|---|---|
| B1 | There is no way to add a model. An agent's model must be a catalogue row, or the save returns `400 Invalid model_id`. No route creates a row for anything but OpenRouter's catalogue, and catalogue sync accepts `openrouter`, `nvidia` and `anthropic` only. | `api/agent_model_config.py:47-65`, `api/llm_marketplace.py:230-256`, `core/services/provider_catalog_sync.py:46` **[T]** |
| B2 | A model with no row is treated as reading 128,000 tokens. Compaction would start long after a 32,000-token server has refused the request. | `core/context_guard.py:223-290` **[T]** |
| B3 | Even with a row, the numbers do not fit a small model. Compaction for a 32,767-token model starts at 80%, about 26,200 tokens. The default output budget is 8,000. Together that is more than the model reads. | `core/context_guard.py:323-354`, `modules/agents/factory/agent_factory.py:373` **[T]** |
| B4 | Calls can leave silently. A provider with no usable key falls back to OpenRouter. A model name starting `gpt-`, `o1`, `o3`, `o4`, `gemini`, `claude` or `grok` is re-pointed at that vendor. A name with a slash is sent to OpenRouter unless the provider hosts vendor models. | `modules/agents/factory/agent_factory.py:448-464, 985-996`, `core/llm/providers.py:365-383` **[T]** |
| B5 | A key is required in three places: the API (`min_length=8`), the dialog, and the client, which builds nothing when the key is empty. | `api/user_api_keys.py:45`, `frontend/components/settings/AddApiKeyDialog.tsx:94-95`, `core/llm/clients/openai_compatible_client.py:306-311` **[T]** |
| B6 | A saved address is rewritten for Azure: `clean_endpoint` appends `/openai/v1/`. `http://server:8000/v1` would become `http://server:8000/v1/openai/v1/`. | `core/llm/byok_endpoint.py:74`, `core/llm/clients/azure_v1.py:51-67` **[T]** |
| B7 | The check made when a key is saved ignores the saved address and calls the provider's fixed one. | `api/user_api_keys.py:174-185` **[T]** |
| B8 | On `enterprise`, a workspace cannot save a private or `http` address: the guard is on. PRD-282's list of private addresses an operator may name (`OUTBOUND_PRIVATE_ALLOW`, purpose `model`) is not built. | `core/editions.py:283`; no match for `OUTBOUND_PRIVATE_ALLOW` in code **[T]** |
| B9 | On a guarded edition the address would be checked when saved but not when called: only the Azure client uses the pinned transport. | `core/llm/byok_endpoint.py:95-101`, `core/llm/clients/azure_client.py:71-73` **[T]** |
| B10 | Tools are sent to every model. When tools alone are more than 60% of what the model reads, they are dropped and only a log line says so. The one retry without tools matches OpenRouter's error wording. | `core/context_guard.py:411-418`, `core/llm/clients/openai_compatible_client.py:386, 444-446` **[T]** |
| B11 | A "model not found" answer from a server marks the catalogue row `deprecated` and stamps the agent's model unavailable. A mistyped name would retire the row. | `core/llm/model_refusals.py:56-80` **[T]** |
| B12 | The lock and the chart refuse any provider but Bedrock, and the lock's embedding model must be a Bedrock one. | `core/llm/model_policy_install.py:45, 517-537`, `charts/automatos/templates/_enterprise_api.tpl:354-356` **[T]** |
| B13 | The in-process embedder (`huggingface_local`) cannot load in the shipped image: `sentence-transformers` is in neither `requirements.in` nor `requirements.lock`. | `core/llm/clients/huggingface_embedding.py:10-27` **[T]** |
| B14 | Other model calls choose their provider on their own: the orchestrator and system tiers, the decision engine, memory distilling (a model name only), the spoken model (`SPOKEN_MODE_PROVIDER`, default `anthropic`), the blog cover image, and one caller that names OpenRouter directly. Rerank calls Cohere. | `core/llm/manager.py:46-69`, `config.py`, `modules/tools/discovery/handlers_blog.py:373`, `core/llm/rerank_manager.py` **[T]** |
| B15 | Frontend types are closed: `ProviderKind` has three values and the registry's `edition` is `'local' \| 'saas' \| null`. | `frontend/hooks/use-provider-registry.ts:20, 49` **[T]** |
| B16 | The prompt builder reserves nothing for the tool definitions. On a window under 128,000 it scales its reservations down, and the room it keeps for the answer can be less than the answer's real budget. So the prompt, the tools and the answer can together be more than the model reads. The context guard cannot shrink a system prompt, and nothing compacts and tries again when a server answers that a request is too long. | `modules/context/budget.py:24-38`, `modules/context/service.py:666-683`, `core/llm/clients/openai_client.py:89-97` **[T]** |

---

## 4. Goals and non-goals

### Goals

- A person on the `local` edition adds a model server in **Settings → Model keys**, with an address and an optional key, sees the models it serves, adds them with their size, and gives one to an agent. No setting file is edited.
- An operator sets the same thing for a whole install through settings (`OWN_MODEL_*`) and the chart.
- A model on your own server costs 0 in every ledger, and its token counts are still recorded.
- A call meant for your own server is never sent anywhere else. A wrong name, a missing key or an unreachable server gives a plain error that names the server.
- A model that reads 32,000 tokens runs a normal chat turn and a normal board run without the server refusing the request for size. A model too small to do that is refused when it is added, with the reason.
- An `enterprise` install can be locked to its own model server, with embeddings on that server too, so that the lock means what PRD-284 says it means.
- A workspace on a shared install can save a public `https` address of its own, guarded when saved and when called.

### Non-goals

- **Running the model.** Automatos does not start, load, scale or monitor the model server. It calls an address.
- **Choosing or judging open models.** The platform says what a model cannot do (too small, no tools). It does not rank models. PRD-223's promotion gate still decides which model may take the orchestrator seat.
- **More than one model server for one install or one workspace.** An organisation with several puts a gateway in front of them and names the gateway (see D-9).
- **Protocols other than OpenAI chat completions and OpenAI embeddings.**

---

## 5. Design

### 5.1 The provider entry

One new `ProviderSpec` and one new `LLMProvider` member, both with the value `own_server`. The label is "Your own model server".

| Field | Value | Why |
|---|---|---|
| `adapter` | `openai_compatible` | The existing client. No new client class. |
| `kind` | `own` (new) | A label only. The frontend type gains the value (B15). |
| `env_key`, `base_url_key` | `OWN_MODEL_API_KEY`, `OWN_MODEL_BASE_URL` | The install's own server (§5.2). Both empty by default. |
| `endpoint_placeholder` | `http://model-server:8000/v1` | A workspace key carries its own address, as Azure's does. |
| `byok_only`, `free`, `price_multiplier` | `True`, `True`, `0.0` | As nvidia. Where Automatos bills, the platform has no server of its own to offer. |
| `validation` | `models_list` | The saved address is asked for its model list (§5.3). |
| `hosts_vendor_models`, `reports_cost`, `prompt_cache_control`, `attribution_headers`, `web_search_tool` | unset | Each sends something a plain server may refuse, or means something this provider does not. |

Two new spec fields, each replacing a rule that is hard-wired today:

- **`names_as_given`**: the model field is whatever the server calls the model. It is never read as a vendor's name and never rewritten. `model_is_deployment_name` returns this field (true for `azure` and `own_server`), and the slash rule at `agent_factory.py:448` skips a provider that has it. So `gpt-oss-20b` and `meta-llama/Llama-3.3-70B` both stay on your server.
- **`key_optional`**: a key may be left empty (§5.3).

### 5.2 Where the address comes from

| Edition | The install's server (`OWN_MODEL_BASE_URL`, set by the operator) | A workspace's own server (Settings → Model keys) |
|---|---|---|
| `local` | Yes. Any address, `http` or `https`. | Yes. Any address: the person using the app runs the server (`guards_user_endpoints` is false). |
| `enterprise` | Yes. Any address: the operator named it. This is PRD-282's `model` purpose, with the address named in the install's settings. | Yes since Wave 4: a public `https` address only, under the existing guard and the pin (§5.12). A private one becomes possible when PRD-282's list exists. Refused under a lock (§5.9). |
| `saas` | No. `byok_only` keeps a platform key out where Automatos bills. | Yes since Wave 4: a public `https` address only, under the existing guard and the pin (§5.12). |

- **Why a guarded edition waited for Wave 4.** An address that is checked only when it is saved can resolve somewhere else by the time it is called (B9). And until rows belonged to a workspace, one workspace's model name would have blocked another's (§5.4). So in Waves 1 to 3 a guarded edition took no `own_server` address from a workspace: `POST /api/keys` refused it, and the provider registry did not offer the provider for a workspace key. Wave 4 took both refusals out, in the change that added the pin.
- A workspace that has saved its own server uses it in place of the install's. This is the existing order in `key_resolver.py`: the workspace's key first, then the install's.
- The address is stored as typed, after trimming. `clean_endpoint` calls a normaliser the spec names; Azure keeps `v1_base_url`, and `own_server` keeps the address as given (B6). An address with a credential in it is still refused. The dialog's hint says to include `/v1` where the server needs it.
- `endpoint_required` reads the spec in place of `config.AZURE_OPENAI_ENDPOINT`: for `own_server` an address is required from a workspace unless the install has one.
- **The install's key stays with the install's server.** A call to an address a workspace saved carries that workspace's key, or the placeholder (§5.3) when it saved none. `OWN_MODEL_API_KEY` is sent to `OWN_MODEL_BASE_URL` and nowhere else. An embedding server at another address has a key of its own (§5.10). The install's key is read from that setting only: a stored credential and the platform-key route are not read for this provider.
- Since Wave 4, on a guarded edition the client is built with `endpoint_http_client`, so the address is pinned and redirects are off at call time as well as at save time (B9). This is the Azure client's rule, moved into `OpenAICompatibleProvider` for a key that carries an address.

### 5.3 The key is optional, and the check asks the right server

- `ApiKeyCreate.api_key` keeps `min_length=8` for every provider whose spec does not set `key_optional`. For `own_server` an empty key is accepted.
- With no key, the row stores a fixed placeholder, and the client sends it as the bearer. The OpenAI client library needs a non-empty string, and servers that take no key ignore it **[I]**. The placeholder is never shown as a key in the UI.
- `carries_calls` is true for an `own_server` credential that has an address, with or without a key, so the OpenRouter fallback at `agent_factory.py:985` is never taken for it.
- `_check_openai_compatible` uses the saved address when the key carries one (B7), through the pinned client on a guarded edition. For `own_server` the check is `GET {address}/models`. A failure names the address and the reason: could not connect, refused the key, or answered with something that is not a model list.

### 5.4 Models on the server

A model on your own server is a catalogue row with `serving_provider="own_server"`, both prices `0` (explicit, never null), and `sourcing="own"`, the registry kind, as on every row. It carries what the platform cannot know for itself:

| Field | Required | Default |
|---|---|---|
| `model_id` | Yes | The server's own name for the model. |
| `context_window` | Yes | From the server when it reports one (vLLM's model list carries `max_model_len` **[I]**), else typed by the person adding it. Never guessed. |
| `max_output_tokens` | No | A quarter of `context_window`, at most 4,096 **[I]**. Whatever its source, it must leave room to read (§5.5, rule 4). |
| `supports_functions` | No | True. |
| `supports_vision` | No | False. |

- **Routes** **[I]**: under `/api/marketplace/llm/own-server/`, guarded by `workspace:manage` like install and uninstall, and acting on the workspace's own server: `GET models/available` (asks that server), `POST models` (adds a row and installs it for the workspace), `PATCH models/{id}`, `DELETE models/{id}`. A model in use by an agent cannot be removed; the answer names the agents.
- **The install's models** are named in a setting, `OWN_MODEL_MODELS`, a JSON list of the same fields, and seeded at the leader seed stage the way PRD-284 seeds Bedrock rows. The setting's name goes in `core/seeds/fingerprint.py` `CONFIG_NAMES`, so a change re-runs the seed. A row no longer named is set inactive, not deleted.
- **Whose row, and which server it describes.** A row added through the routes carries the workspace's id and describes that workspace's own server. A row seeded from the install's setting carries no workspace and describes the install's server. The routes act on a workspace's own server only: the install's models come from `OWN_MODEL_MODELS` and nowhere else.
- **A call uses the row for the server that receives it.** When a workspace's own address serves the call, only that workspace's row counts. When the install's address serves it, only a row with no workspace counts. A row for the other server is treated as no row (§5.5, rule 1), so the size used for a call is never another server's. Everything that sizes a call (the context guard, the output budget, the context and search budgets) asks one lookup, by provider, model and workspace. None of them finds an `own_server` model by its name alone.
- **One name per server, since Wave 4.** Waves 1 to 3 allowed one row per (`serving_provider`, `model_id`), so a model name on `own_server` was unique for the install. Wave 4's migration (§5.12) ended that: the install's list may hold a name, and each workspace may hold the same name for a model on its own server, each row with its own sizes. The one clash left is a workspace adding a name it already has, refused with `409`.
- The agent model picker needs no change: it lists installed catalogue rows (`frontend/components/agents/model-selector.tsx`), and these are rows.
- `own_server` is not added to `SYNCABLE_PROVIDERS`. There is no outside catalogue to sync from.

### 5.5 Fitting a small model

These rules apply to a model on your own server that reads fewer than 128,000 tokens. Every other model, at any size, is sized as it was before: see "Why only your own server" at the end of this section.

1. **No row, no run.** A call to `own_server` for a model with no active row is refused before the client is built, with "this model has not been added". The 128,000-token default (B2) can then never apply to it.
2. **What goes in and what comes out must fit together.** `ContextGuard`'s threshold becomes the smaller of today's tier threshold and `context_window − output budget − a margin`. The margin is a share of the window, 5% by default **[I]**, held in a setting (`CONTEXT_FIT_MARGIN`): the platform counts tokens with its own tokenizer, and an open model's own count differs. For 32,767 tokens with an output budget of 4,096 the threshold is about 26,200 today and stays 26,200; with today's default of 8,000 it would drop to about 23,100. The output budget is already capped by the row's `max_output_tokens`. The prompt builder follows the same rule (B16): on a window under 128,000 it first sets aside the tool definitions, the call's real output budget and the margin, then gives what is left to the sections, and drops lower-priority sections to fit, as it already does when it is over budget. A window of 128,000 or more is budgeted as today. Of what is left after those, the conversation keeps at most half, so the optional sections keep the rest.
3. **A request that cannot fit is never sent, and tools left out are said out loud.** Before the first call of a turn the request is measured against `context_window − output budget − the margin`. Older turns are summarised first. If the request then fits only without the tool definitions, they are left out: a chat reply is still written and ends with a line that says so with both numbers, and an agent run is stopped before it starts, with the same numbers on its ticket (D-5). If it does not fit even without them, it is not sent, and the person sees why. A chat turn is measured again after it has added passages and directives. Tool definitions that alone are more than the limit are left out without a summary call. A model whose "can use tools" is off is sent none and is not stopped for it. Two limits remain: later rounds of a tool loop are measured again only after the server refuses one, and a summary call can happen before a "does not fit" stop.
4. **A smallest size, measured as room to read.** US-104 measures what a turn needs before any conversation: the system prompt and the tool definitions of a standard agent, in chat mode (filtered tools) and in task mode (full tools). The result is recorded in this PRD, and `OWN_MODEL_MIN_INPUT_TOKENS` is set from it. A model is accepted only when `context_window − max_output_tokens − the margin` is at least that number. That refuses a model that is too small. It also refuses a `max_output_tokens` that leaves the model no room to read, such as one equal to the whole window. The refusal gives both numbers: the room this model leaves and the room a turn needs. The check runs when a model is added, when it is changed, and when the install's list is seeded; a seeded model that fails gets no active row, and start-up logs the reason. A size over 10,000,000 tokens is refused too.

**What was measured (1 Dec 2026, in CI, pull request #1706).** A plain agent, on a model that reads 32,767 tokens, with the full tool surface (40 tool definitions, 198 actions). In tokens:

| Mode | Guaranteed sections, at their caps | Prompt as built | Tool definitions |
|---|---|---|---|
| Chat | 4,783 | 3,066 | 15,193 |
| Task | 1,660 | 4,298 | 15,201 |

- With an answer of 4,096 and a margin of 1,638, a turn takes about 24,000 tokens in chat mode and about 25,200 in task mode. So a 32,767-token model fits a turn, with about 7,500 to 8,800 tokens left for the conversation or the task.
- The fixed part of a turn is at most 19,976 tokens. `OWN_MODEL_MIN_INPUT_TOKENS` is **24,000**: that number plus a fifth, for a first message and for growth. With the default output budget the smallest window accepted is about 29,600 tokens.
- The tool definitions are most of it. This is the full surface; a chat turn narrows its tools by the question, so it usually sends fewer.
- The test stays (`test_prd285_w1_what_a_turn_needs.py`) and fails if the fixed part of a turn grows past the setting.
- This is a plain agent. An agent with skills, memory or a long identity has more to fit, and on a small model the lower-priority parts are left out first.

**Why only your own server.** As first written, these rules applied to every model. Built that way, a hosted model with a small window would have been refused where today it is sent and its provider decides, and a large model with a large output budget would have started compacting earlier. Neither can be shown safe without a run against those models, so every other provider is sized exactly as before. One gate holds the rule (`request_fit.checks_the_fit`). For other providers the old rule still drops tools over 60% of the window without saying so (B10).

### 5.6 Calls stay where they were sent

- `names_as_given` (§5.1) ends the two rewrites in B4.
- The "no credential, try OpenRouter" branch skips `own_server`, as it already skips a provider on workload identity.
- A server's "no such model" answer does not mark the row `deprecated` for `own_server` (B11). The person sees: "The model server at `<host>` has no model called `<name>`." The **Test** button on the key runs the same check.
- An unreachable server, a refused key and a timeout each give their own plain sentence naming the host. None is retried against another provider.
- A server's answer that a request is larger than the model reads gives its own sentence too, with the size the platform holds for the model. Nothing compacts and tries again after that answer (B16), so the rules of §5.5 are what keep a request inside the window.
- The build added two more sentences: a `404` that names no model says the address was not found and where to check it, and a connection that drops after a reply has started says the server closed it. That makes eight. Wave 4 added five for a workspace's own server on a guarded edition (§5.12): the address was not called, the answer took too long, the answer was too large, too many requests are in progress, and the key could not be read.
- `LLM_FAILOVER_MODEL` already stays on the same provider (`core/llm/failover.py`) **[T]**. No change.

### 5.7 Tools and other abilities

- A row with `supports_functions` false: tools are not sent, and the agent editor says the model cannot use tools. Only `own_server` rows are read for this: many other rows carry the flag unset without meaning it.
- A server that refuses a request because it carries tools gets no silent retry without them for `own_server`. The error says what to check: the server's tool-calling option, or the model's "can use tools" switch. The retry for OpenRouter's wording stays as it is for OpenRouter.
- Streaming, the `stream_options` retry and reasoning text need no change **[T]**.
- Vision follows `supports_vision`. The attachment resolver read it by model name alone, so it now reads the row for the call's server.

### 5.8 Cost

Nothing new is built. A row with explicit zero prices and a provider with a multiplier of 0 give 0 in the usage record, the credit meter and the audit estimate (§2). A test pins all three for `own_server`, so a later change to any one of them is caught. Token counts are recorded as for any model.

### 5.9 The enterprise lock accepts it

`LOCKED_PROVIDERS` gains `own_server`. With `ENTERPRISE_LLM_PROVIDER=own_server`:

- **Start-up** (`core/edition_start_up.py`, `EditionNotReady` on failure): `OWN_MODEL_BASE_URL` is set; every id in `ENTERPRISE_ALLOWED_MODELS` is in `OWN_MODEL_MODELS`; the default and system model rules are PRD-284's; `ENTERPRISE_EMBEDDING_MODEL` is set and served by your own server (§5.10) with a declared size that agrees with the vector store settings. The AWS checks apply to Bedrock only.
- **Refusals**: a workspace cannot save an `own_server` key of its own, because that would move its calls off the install's server. Every other provider's key is already refused under a lock.
- **Callers outside `LLMManager`**: PRD-284 §4.2's table decides each one by the active policy. A test runs that table once per member of `LOCKED_PROVIDERS`, so each row is proved for `own_server` as well as for Bedrock.
- **The orchestrator seat**: the lock's default model is seeded into the orchestrator tier. The seat uses PRD-284's path unchanged: the lock's check runs first, then a workspace's approval row, then the platform's policy. An allowed model takes the seat with no approval row, unless a workspace row or the platform's list refuses it.
- `GET /api/models/policy` already returns the provider and the list. Settings in locked mode shows "Your own model server" and its host.

One provider for one lock stays the rule (D-8).

**Built (Wave 3):**

- **Start-up also refuses** an allowed model whose entry in `OWN_MODEL_MODELS` fails the size rule (§5.5), an embedding provider other than `own_server`, and an embedding size that is not declared. Each message names the setting.
- **The install's list is the only list.** Under this lock the own-server model routes are closed, saving a model key is a 422 for every provider, and only the listed models are active in the catalogue. A model the lock does not list is refused when it is saved on an agent or a setting, and again when it is called.
- **An allowed model whose name a workspace already holds.** Wave 3 made the row the install's, because one name could have one row. Since Wave 4 the install's row is created beside the workspace's, and under the lock the workspace's row is set inactive: it keeps its sizes, and the workspace can add the name again when the lock is lifted.
- **No workspace key is read under any lock,** for any provider (`key_resolver.own_key_row`). Wave 4 states this where the key is read: in Waves 1 to 3 the refusal of a workspace's own server on a guarded edition had covered it.
- **The callers.** Memory distilling, the decision engine and spoken turns run on the locked server. The blog cover image is refused, because a chat server makes no images. Rerank is off, as under any lock.
- **Stored settings are reconciled at start-up, under either lock:** the memory distilling and blog cover provider and model settings, as the tier settings already were. Before, a value stored before the lock was only refused at each call.
- **A workspace's own-key override** cannot be switched on under either lock, through the route or through Auto's settings tool. Switching one off is always allowed.
- **A settings tier on `own_server`** takes its key and address from the install's settings only, locked or not.
- `GET /api/models/policy` keeps PRD-284's shape and adds `provider_label` and `host`. The host goes to a system admin, and to everyone on the `local` edition.
- **What the lock covers:** the calls the API makes to a chat model or an embedding model. A service that holds a provider key of its own is set up apart from it, and the page says so.

### 5.10 Embeddings on your own server

A lock that leaves embeddings on an outside service is not a lock, and a person running everything on their own machine needs an embedder too.

- A new embedding provider value, `own_server`, built on the OpenAI embeddings client with an address (§2). Settings: `EMBEDDING_PROVIDER=own_server`, `EMBEDDING_MODEL`, `OWN_MODEL_EMBEDDING_BASE_URL` (the chat address when empty; a chat model and an embedding model are often served at two addresses), `OWN_MODEL_EMBEDDING_API_KEY`, and `OWN_MODEL_EMBEDDING_DIMENSION`.
- **Each address has its own key.** When embeddings go to the chat address, they carry the chat key (`OWN_MODEL_API_KEY`). When they go to a different address, they carry `OWN_MODEL_EMBEDDING_API_KEY`, or the placeholder (§5.3) when that is empty. The chat key is never sent to a different address (§5.2).
- The size is declared, never guessed. Start-up refuses a size that disagrees with a vector index in use, as PRD-278 and PRD-284 do for Bedrock, and the message names the settings and both numbers.
- Changing embedder means embedding again. The existing runbook (`docs/deployment-infrastructure/bedrock-embeddings.md`) is the pattern; this PRD adds a short section for your own server.
- **Built (Wave 2):** the start-up check compares the declared size with S3 Vectors and with the memory store. Documents kept in Postgres on the `local` edition have no size setting, so a mismatch there shows when a search runs. The page says to embed everything again after a change of embedder.
- **Built (Wave 2): a choice made in Settings never stops the install from starting.** Saving `embeddings.provider=own_server` is refused until an address and a size are set. A stored choice with no size logs an error at start-up and embeddings are refused when used. `EMBEDDING_PROVIDER=own_server` in the environment with no size still stops the start.
- **Built (Wave 2):** `huggingface_local` is left out of the provider choices where its library cannot be imported (D-10).
- Rerank is unchanged: it calls Cohere, does nothing without a key, and is off under a lock **[T]**.

### 5.11 Every other model call

- The orchestrator and system tiers take any registered provider, so they take `own_server` once it exists **[T]**.
- Memory distilling names a model only (`memory.distill_model`), and `vendor_fit.fitted` works out the provider from the name. A name can exist under two providers, so a name alone never selects `own_server`. Memory distilling gains a provider setting beside its model setting (`memory.distill_provider` **[I]**): when it is set, that provider is used as given, and when it is empty, today's rule applies unchanged.
- The decision engine, the spoken model and the blog cover image each read a provider setting. Each must accept `own_server`, or be left on its own provider on purpose. The caller at `modules/tools/discovery/handlers_blog.py:373` names OpenRouter in code and moves to a setting.
- **Where model calls go.** One read-only list in Settings → Models: each of these callers, the provider it uses now, and whether that is this install's own server. Outside a lock it is the only way a person can see what still leaves (D-11).

**Built (Wave 2):**

- Memory distilling reads `memory.distill_provider` (`MEMORY_DISTILL_PROVIDER`). The blog cover image reads `content_creation.blog_cover_provider` (`BLOG_COVER_PROVIDER`).
- The spoken model and the decision engine accept `own_server`. The decision engine sends a plain prompt and reads JSON out of the reply text, so any chat server can answer it.
- The blog cover image refuses `own_server`, because a chat server makes no images.
- With nothing set, every caller uses the provider and model it used before. A test pins each default.
- The list is `GET /api/models/where-calls-go`, shown as a card at the bottom of Settings → Model keys. It has eight lines: the orchestrator, the system model, memory distilling, the decision engine, spoken turns, the blog cover image, embeddings and rerank. Each line gives the provider, the model, and one of on, off, not set, refused or unreadable.
- **The list is for the operator.** It names the install's model server, so the route answers on the `local` edition and to a system admin, and the card appears for no one else.
- The list shows where a call would go. A line can read "on" for a caller whose call would fail for want of a key.

### 5.12 A workspace's own public address on a shared install (Wave 4)

- The guard at save (`endpoint_refusal`) and the pin at call (§5.2) are the whole network rule. Nothing new is designed. The refusal that Waves 1 to 3 put in front of a guarded edition (§5.2) comes out in the change that adds the pin, and not before it.
- Two workspaces may each have a model called `llama3` with different sizes. The table's unique rule becomes: one row per (`serving_provider`, `model_id`) where `workspace_id` is null, and one per (`serving_provider`, `model_id`, `workspace_id`) where it is not. That is one migration, and it ends the one-name-one-row limit of §5.4.
- Every reader of `llm_models` that looks a model up by name must return the row for the server that receives the call (§5.4): the calling workspace's own row when its own address serves the call, the install's row when the install's address does, and never another workspace's. A workspace on its own server never falls back to the install's row. The build lists those readers first. A test holds two workspaces with the same name and different sizes and proves each gets its own.

**Built (Wave 4):**

- **The unique rule is one constraint, not two indexes.** `uq_llm_models_provider_model` keeps its name and becomes `UNIQUE NULLS NOT DISTINCT (serving_provider, model_id, workspace_id)`. That is the rule above: one row with no workspace, and one per workspace. The catalogue seeds and the provider sync upsert against that constraint by name, so they needed no change. It needs Postgres 15 or later, as the `jobs` table already does.
- **The migration changes no row.** It waits at most 10 seconds for its lock, so a deploy that cannot get it fails and is tried again at the next start. It refuses, changing nothing, when a row of another provider carries a workspace: under the new rule the catalogue would add a second row beside it. No code has ever written such a row. The downgrade refuses, deleting nothing, while two rows share a name.
- **The readers.** Three could have returned the wrong row or failed once a name had several rows, and were changed: the marketplace's detail, compare, install and uninstall routes; Auto's list of a workspace's models; and the check for a retired route. Every other reader already asked for the row of the server that receives the call, or left `own_server` rows out.
- **One workspace never sees another's row,** by name or by row id: another workspace's row and a row that does not exist both answer `404`, and the name clash no longer says who holds a name.
- **A row a lock set inactive comes back when its name is added again,** with the sizes given then. Only an active row counts as added.
- **The pin also refuses plain `http`** at call time, so an address saved before the guard applied is never called on a guarded edition. The person reads one sentence that says the address was not called and where to change it. At save, this provider's refusal is one general sentence; the reason goes to the server log.
- **A key that cannot be read stops the call.** It is never sent to the install's server in place of the workspace's.
- **Limits on a call to a workspace's server on a guarded edition.** The PRD said nothing new is designed. The build found that a server a workspace chose could hold the threads and memory every workspace shares, so these were added, for this provider's workspace addresses only:
  - a total time for the whole exchange, from connecting to the last byte (`OWN_MODEL_WORKSPACE_CALL_MAX_SECONDS`, 1,800);
  - a size for one answer (`OWN_MODEL_WORKSPACE_CALL_MAX_BYTES`, 32 MiB), and an answer that arrives compressed is not read;
  - the calls one workspace may have in progress on an API process (`OWN_MODEL_WORKSPACE_CALLS_IN_FLIGHT`, 4, never more than a quarter of the threads);
  - threads of their own, apart from the threads other model calls use (`OWN_MODEL_WORKSPACE_CALL_THREADS`, 16);
  - a call is tried once: the client's own retries are off there, because each retry would start the limits again.
- The limits do not apply on `local`, to the install's own address, or to another provider's keys. The name lookup before a call is outside the time limit: it is held by the resolver's own timeouts.
- **The screens.** Settings offers the provider on every edition. On a guarded edition the address field shows an `https` example and a note that only a public `https` address is called.

### 5.13 The chart

```yaml
edition:
  enterprise:
    models:
      provider: ""          # "bedrock" or "own_server"; empty is unlocked
      ownServer:
        address: ""         # http://model-server.models.svc:8000/v1
        models: []          # - id: gemma-4-26b-it
                            #   contextWindow: 32767
                            #   maxOutputTokens: 4096
                            #   tools: true
        embedding:
          address: ""       # the chat address when empty
          model: ""
          dimension: 0
```

- Rendered into `OWN_MODEL_BASE_URL`, `OWN_MODEL_MODELS`, `OWN_MODEL_EMBEDDING_*`, and PRD-284's `ENTERPRISE_*` names. `chat`, `default` and `system` keep their PRD-284 meaning.
- Render-time refusals in `_enterprise_api.tpl`: `own_server` with no address or no models; a `default` or `system` model not in `models`; an embedding model with no dimension; `ownServer` values set while the provider is `bedrock`.
- An optional key is read from the Secret that `existingSecret` names, under `OWN_MODEL_API_KEY`, and an embedding server's own key under `OWN_MODEL_EMBEDDING_API_KEY`. The chart passes a fixed list of keys from that Secret today (`_helpers.tpl`), so this wave adds both names to that list. Until then a model server that needs a key is not covered on a chart install.
- Where the chart limits what the API pod may call, the model server's address must be allowed. The chart adds no NetworkPolicy today, so there is nothing to allow.
- An unlocked install needs none of this: `OWN_MODEL_BASE_URL` and `OWN_MODEL_MODELS` go in the free-form `config` map.

**Built (Wave 3):**

- A model's entry also takes `vision`. `embedding` and the two Bedrock chat lists must be empty under this lock: the embedding model is `ownServer.embedding.model`.
- **The chart requires an embedding model and its size under this lock,** as §5.9 does at start-up. It sets the three vector-store size settings to the declared size, as it does for Bedrock, because those names are refused in `config` under any lock.
- **Rendering refuses what the API would refuse at start:** an address that is not `http` or `https` with a host, or that holds a user name, a `?` part or a `#` part; a model with no `contextWindow`; a `maxOutputTokens` that is not less than its `contextWindow`; a name listed twice or with whitespace; a key the block does not know.
- **The two Secret keys are optional on every install,** locked or not, and both names are refused in `config`.
- The chart cannot judge "room to read" (§5.5), because the two settings it depends on can be changed in `config`. The API refuses to start, and the message names the model.

### 5.14 Docs

One page, `docs/deployment-infrastructure/your-own-model-server.md`: the address form for vLLM and for Ollama, the server options tool calling needs, how to find a model's size, the smallest size supported, what Automatos records, and the list of calls that still leave an install that is not locked.

---

## 6. User stories and waves

Sizes: S is under a day, M is one to three days. CI is the gate for every story. No story needs a real model in CI: the server is a stub that answers the protocol.

### Wave 1 — the provider, on your own machine and by install setting

- **US-101 (M) The provider.** The spec, the enum member, `names_as_given`, `key_optional`, and no fallback to another provider (§5.1, §5.6).
  - [x] An agent on `own_server` with model `gpt-oss-20b`, and one with `meta-llama/Llama-3.3-70B`, each resolve to `own_server` with the name unchanged.
  - [x] With no usable credential, the agent's error names your own server; no OpenRouter client is built, with or without an OpenRouter key present.
- **US-102 (M) The address and the key.** `OWN_MODEL_BASE_URL` and `OWN_MODEL_API_KEY`; saving a key with an address on an unguarded edition; the address kept as typed; the save-time check against the saved address; an empty key (§5.2, §5.3).
  - [x] `http://10.0.0.5:8000/v1` is stored exactly so on `local`.
  - [x] On `saas` and `enterprise` a workspace's `own_server` key is refused whatever its address, and the provider registry does not offer the provider for a workspace key (§5.2, until Wave 4).
  - [x] A call to an address a workspace saved never carries `OWN_MODEL_API_KEY`, proved by a stub at that address.
  - [x] A save with an empty key succeeds for `own_server` and still fails with 422 for `openrouter`.
  - [x] The check calls the saved address, proved by a stub at that address and none at the fixed one.
- **US-103 (M) Models.** The four routes, the seeded install list, zero prices, and a row's workspace (§5.4, §5.8).
  - [x] A model cannot be added without `context_window`.
  - [x] An added model appears in the agent model picker and can be saved on an agent.
  - [x] A turn on it books 0 in the usage record, the credit meter and the audit estimate, with its token counts recorded.
  - [x] Removing a model an agent uses is refused, and the answer names the agent.
  - [x] Adding a name the install's list already holds is refused with `409` and the reason.
  - [x] A workspace on its own server cannot run a model that only the install's list names: the call is refused as not added, and the install's size is never used for it.
- **US-104 (M) Size.** The measurement, `OWN_MODEL_MIN_INPUT_TOKENS`, the threshold rule, and the tools notice (§5.5).
  - [x] The measured overhead for chat mode and task mode is written into §5.5 of this PRD.
  - [x] For a 32,767-token row, threshold plus output budget is never more than 32,767, for any agent setting.
  - [x] For a 32,767-token row, the prompt's sections, the tool definitions, the output budget and the margin are together never more than 32,767, in chat mode and in task mode.
  - [x] A call for a model with no active row is refused before a client is built.
  - [x] A model whose `max_output_tokens` equals its `context_window` is refused when it is added, with both numbers.
  - [x] When tools are dropped, the reply and the run's ticket say so with both numbers.
- **US-105 (S) Plain errors.** No such model, cannot connect, key refused, tools refused, timeout, request too large, address not found, connection dropped (§5.6, §5.7).
  - [x] A "model not found" answer leaves the row's status unchanged.
  - [x] Each of the eight gives its own sentence naming the host.
- **US-106 (S) The screens.** The dialog (address field, key marked optional), the add-model form, and the two frontend types (B15).
  - [ ] Seen in a browser on the `local` edition: add a server, add a model, give it to an agent. (Built and tested in CI; not yet seen in a browser.)
- **US-107 (S) The page** (§5.14).

### Wave 2 — every other model call

- **US-201 (M) Embeddings on your own server** (§5.10).
  - [x] Start-up refuses a declared size that disagrees with an index in use, naming the settings and both numbers.
  - [x] Embeddings sent to an address other than the chat address never carry `OWN_MODEL_API_KEY`.
- **US-202 (S) The other callers** (§5.11).
  - [x] Memory distilling with its provider set to `own_server` calls `own_server`. With the provider empty and a name that two providers hold, it does not.
  - [x] No caller outside `core/llm/` names a provider in code. Built as a new test beside PRD-284's guard, which is unchanged.
- **US-203 (S) Where model calls go** (§5.11).
  - [ ] Seen in a browser. (Built and tested in CI; the card has not been seen in a browser.)

### Wave 3 — the enterprise lock and the chart

- **US-301 (M) The lock** (§5.9).
  - [x] Each start-up rule in §5.9 has a test that fails without it.
  - [x] PRD-284 §4.2's caller table passes for `own_server`.
  - [x] Under the lock, a workspace saving any model key gets 422.
- **US-302 (S) The chart** (§5.13), with `helm unittest` and `kubeconform`.
  - [x] Both run in CI on the new values and on each refusal.
  - [ ] Installed on a cluster. (Rendered and checked in CI; never installed.)
- **US-303 (S) Locked-mode Settings** names your own server and its host.
  - [ ] Seen in a browser. (Built and tested in CI; not yet seen in a browser.)

### Wave 4 — a workspace's own public address on a shared install

- **US-401 (M) The guard and the pin** for an address on the OpenAI-compatible client (§5.2). The refusal of a workspace's own server on a guarded edition is removed in this change.
  - [x] An address that resolves to a private range is refused at save, and a public name that later resolves to a private range is refused at call.
  - [x] Under a lock on Bedrock and under a lock on `own_server`, a workspace can neither save nor use a server of its own.
  - [ ] Seen in a browser on a guarded edition. (Built and tested in CI; not yet seen in a browser.)
- **US-402 (M) Rows that belong to a workspace** (§5.12). The one-name-one-row limit ends here.
  - [x] Two workspaces, one model name, two sizes: each workspace's turns use its own size.
  - [x] The migration's rule holds on Postgres: one row with no workspace per name, one per workspace, and the catalogue upserts still find their row.

### Proof outside CI

One person, once, on a self-hosted install: a chat turn, a board run that uses a tool, and a document search, each against a real model server with no outside key set. The result goes in this PRD. Until then the PRD says "not run against a real model server".

---

## 7. Open decisions

| # | Question | Recommendation |
|---|---|---|
| D-1 | Core, for every edition, or the `enterprise` edition only? | **Core, every edition.** The registry and the client are in core, and the lock in PRD-284 is the part that is `enterprise` only. |
| D-2 | The name: slug `own_server`, label "Your own model server". | **Yes.** It says what it is without naming one server product. |
| D-3 | May a server have no key? | **Yes.** Most servers inside a network have none, and a made-up key teaches the wrong habit. |
| D-4 | The smallest model the platform accepts. | **Set it from US-104's measurement**, as the room to read that a model must leave after its output budget. Refuse a model that leaves less when it is added. **Built: 24,000 tokens of room to read (§5.5).** |
| D-5 | A board run whose tools do not fit the model: stop, or run without tools? | **Stop the run** with the notice. A run without its tools gives an answer that looks finished and is wrong. A chat turn continues and carries the notice. **Built for every agent run:** a mission step, a heartbeat and a channel reply are stopped too. |
| D-6 | A workspace's own public address on `saas` and unlocked `enterprise` (Wave 4): in this PRD? | **Yes, as the last wave.** It is the only wave that changes the catalogue table. **Built in Wave 4.** |
| D-7 | Embeddings on your own server: in this PRD? | **Yes.** The lock in Wave 3 cannot be honest without it. |
| D-8 | One provider for one lock, and the lock stays `enterprise` only? | **Yes to both.** That is PRD-284's rule. An unlocked install gets §5.11's list. **Built in Wave 3.** |
| D-9 | Several model servers for one install or workspace? | **No.** One address. A gateway in front of several servers is one address. |
| D-10 | The `huggingface_local` embedder that cannot load in the shipped image (B13): fix it, hide it, or leave it? | **Hide it in Settings where the library is missing.** Your own server replaces what it was for. **Built in Wave 2.** |
| D-11 | The "where model calls go" list (US-203). | **Keep it.** It is small, and it is how a person on an unlocked install knows the answer. **Built in Wave 2, for the operator (§5.11).** |

---

## 8. Not checked

- Before Wave 1 nothing was run: every **[T]** is a read of the code at the commit named above. The tests of Waves 1 to 4 run in CI. Nothing has been run against a real model server.
- How vLLM, Ollama and the other servers answer in practice: which fields their model list returns, what they say when they refuse tools, whether they accept `stream_options`. These are **[I]** from their published APIs and are confirmed in "Proof outside CI".
- What a turn needs for an agent with skills, memory and a long identity. §5.5's measurement is a plain agent.
- How far the platform's token count is from an open model's own count. The margin in §5.5 is **[I]** until "Proof outside CI" measures it against a real model server.
- Other writers of an agent's model were read in the build. Saving a model on an agent, Auto's create and update tools, the orchestrator setting and switching a model with a provider all ask for the row. `POST /api/agents` and bulk create cannot set a model. Batch create does not check it: the refusal at the call is its guard.
- The credential store's provider map (`core/llm/manager.py:222-233`) has no entry for `own_server`, as for nvidia and deepseek. None is needed: the install's key is the setting only (§5.2).
- How well an open model of a given size uses tools over several steps. This PRD makes the platform call it correctly and say what it cannot do. It does not promise the answers are good.
