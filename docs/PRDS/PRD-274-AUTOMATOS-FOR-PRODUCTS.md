# PRD-274: Automatos for products — the platform layer other products run on

**Status:** Approved, 9 Nov 2026 (Gerard): numbered PRD-274, with every §8 recommendation decided as recommended.
Written by Dave, 8 Nov 2026. Waves 0–5 are built (§6); Wave 5 is behind `PRODUCTS_ENABLED`, off.

**Why now:** external tools built to run *on* Automatos have independently hit the same missing layer.
- **One uses Automatos through its API as a machine customer.** Its platform requirements include a server key that
  can start a Playbook, file a task and write documents, and a "machine turn": no retrieval prefetch, a system and
  schema field, honoured model choice.
- **Another was rebuilt as a spike on a local Automatos:** its agent as an Automatos agent in its own workspace, and
  its memory in Automatos memory. Its measurements are in §4.6.

**The general need:** Automatos today is built around one owner talking to Auto. Every gap below appears when
someone else's product sits between Automatos and that product's own users: a shop, a support desk, a tutor, a
monitoring service, an incident room, a client's own app. Shopify is already one such product (the vertical setup flow, PRD-183 S5).
This PRD makes that the general case.

**Scope:** automatos-ai (core, API, memory, the chat pipeline). The web app only for key and workspace management.
Automatos Go and the Design Kit need nothing.

**Depends on:** the vertical setup flow (PRD-183 S5, `integrations/provisioning.py`, `api/verticals.py`), SDK keys
(`core/services/api_key_service.py`, PRD-195), the memory plane (PRD-187, `modules/memory/`), fact distillation
(PRD-159, `consumers/chatbot/smart_memory.py`), the widget memory rules (F154, F155), the page-context allow-list
(`services/page_context.py`).

**Touches what AGENTS.md says to ask a maintainer about first:** authentication and permissions (keys on new routes),
tenancy (workspaces created by a product, end-user scopes), and the removal of user data (end-user erasure). This PRD
is that ask.

## 1. Introduction

A **product** (a vertical: a shop app, a monitoring service, a client's own app, any external tool) runs on Automatos through a
server key. It creates a workspace for each of its own customers, projects or cases, and drives agents in them from
its backend. Its agents run lean, on the model it chose, with the product's live state handed in each turn and never
stored as memory. Automatos remembers the people the product serves, keeps facts in the shape the product's domain
needs, can say "where were we" after a break, and shows each agent only the facts it is allowed to know.

None of this is specific to one product. Each capability below names the other users it serves.

## 2. Goals

- A product, with its own key, creates, lists and purges workspaces for its customers (sub-tenants), each seeded with
  its agent roster, without code changes in automatos-ai for each new product.
- A product's server key, with scopes, reaches the agent runtime: chat turns, memory, Playbooks, tasks and documents,
  not only the widget and the board.
- A product's agent can run a **lean turn**: only the tools and context it was given, on the model it was given, with
  a time to first token close to the model's own.
- A product hands in per-turn **app context** (its live state) that the agent sees and memory never stores.
- Automatos remembers **the people a product serves** (end users), per end user, with consent, retention and erasure.
- What counts as a durable fact follows the product's domain (**memory profiles**). A product's per-turn framing and
  app context are never stored as facts; the owner's own standing instructions are kept, as today (PRD-256). A
  restated fact may sit beside the original until the hourly consolidation folds it.
- "Catch me up" or "where were we" after a break recalls from the stored facts.
- In a workspace with several agents, a fact can be limited to the agents allowed to know it (**need-to-know**).
- Auto, for the owner, behaves exactly as today unless a wave says otherwise.

## 3. Non-goals

- **A second chat stack.** Lean turns and machine turns are profiles of the existing pipeline
  (`consumers/chatbot/service.py`), not a parallel one.
- **A new third-party integration path.** Integrations still go through Composio; nothing here weakens the deny list.
- **Product-specific logic in core.** A product's rules (its domain logic, a monitoring service's matching, a shop's catalogue)
  stay in the product. Automatos proposes; the product disposes, and stays the authority over its own state.
- **Billing design.** Who pays for a product's sub-tenant workspaces is decided (§8-2: the product's owner workspace); the metering design is Wave 5's.

## 4. What exists today

### 4.1 Workspaces and verticals

- There is no route that creates a workspace. Workspaces are created on sign-up (hosted) or are the one default
  workspace (local); `scripts/create_test_workspace.py` and `scripts/purge_test_workspace.py` create and purge
  isolated ones from the console (the nightly suite and the PRD-247 simulation harness use them).
- **Verticals** already do find-or-create: `POST /api/verticals/{v}/provision` (`api/verticals.py`) runs
  `provision_vertical` (`integrations/provisioning.py`): find or create the workspace for an external id, seed the
  agent roster, mint a key. Each vertical registers a `VerticalProvisioner` in code and has its own internal key in
  config (`SHOPIFY_INTERNAL_API_KEY`). Two are registered: Shopify, and BudStacks (`integrations/budstacks/`), whose
  re-provision keeps the existing key (`reuse_existing_key`) because its app stores the key it was given.

### 4.2 Keys

- SDK keys (`ak_pub_*`, `ak_srv_*`) authenticate on the widget routes and on a narrow board path
  (`core/auth/hybrid.py` from line 625, which says why: changing the shared dependency "would make every endpoint
  accept SDK keys"). A server key cannot call `POST /api/chat`, the memory routes, Playbooks or documents.
- The `X-API-Key` lane is the instance's own `ORCHESTRATOR_API_KEY` only (admin-equivalent, `_api_key_context`).

### 4.3 The chat turn

- `POST /api/chat` takes no model: PRD-180 S3 removed the per-message selector, so the model comes from the agent's
  `model_config` or Auto's tier. `POST /api/widgets/chat` declares `model_id` (`api/widgets/chat.py:61`) but nothing
  reads it.
- There is no per-turn system or context field. `context` is a page context: allow-listed keys, strings capped at
  128 characters (`services/page_context.py`). It says where the user is, not what the app knows.
- Every turn assembles the platform's sections and offers the platform tools. In the spike (§4.6) an agent created
  with no tools and a 3,900-token context (`GET /api/agents/{id}/assembled-context`) was sent 34,000–45,000 prompt
  tokens and 26 platform tools per turn.

### 4.4 Memory

- `POST /api/memory` stores text as given into the **workspace** namespace. `GET /api/memory/search` searches by
  meaning, with no filter by tag or metadata (`api/widget_memory.py`). A failed store still returns 201 (the store's
  error dict is not checked).
- After an owner chat turn, an LLM pass distils durable facts (`_distill_durable_facts`) and stores them in the
  workspace tier by default; the agent tier only on phrases such as "for this agent" (`_classify_memory_tier`,
  PRD-159 S5). `platform_store_memory` files to the workspace even when the model names an agent (F189).
- Widget turns store nothing (F154, the early return in `consumers/chatbot/service.py`) and recall only the agent's
  own memories (F155). That was right for anonymous shop visitors; it also means no product can remember its users.
- Recall goes through the Context Router (`modules/memory/context_router.py`): a query it reads as temporal is routed
  to time-based layers.

### 4.5 What the external tools needed, side by side

| Capability (§5) | The machine-customer tool | The spike (§4.6) |
|---|---|---|
| 5.1 Sub-tenants | One workspace, with higher concurrency | A workspace per customer project |
| 5.2 Headless access | Playbooks, tasks and documents with a key; empty permissions deny; idempotency; per-key limits and ceiling | Chat and memory with a server key |
| 5.3 Lean turns | A machine turn: no prefetch, honoured model | 34–45k tokens and 26 tools per turn, 9.9 s to first word |
| 5.4 App context | A system and schema field | The tool's live state and its own results each turn |
| 5.5 End-user memory | — (no accounts at launch) | Each end user's history |
| 5.6 Memory profiles | Results tied to runs | Domain facts (people, places, commitments) |
| 5.7 Continuity | — | "Catch me up" at a new session |
| 5.8 Need-to-know | — | What one agent may know that another may not |

Other users of each capability are listed in §5.

### 4.6 The spike's measurements

A local install on the `edge` image of 1 Nov 2026, measured on 8 Nov 2026. Main has moved since 1 Nov; Wave 0
re-measures on main.

**Recall quality**, 24 user turns, right fact in the top 4 (in brackets: right fact first):

| Facts in memory | Keyword match | Keyword + Postgres full-text | Automatos memory |
|---|---|---|---|
| 40 | 13 (10) | 21 (12) | 22 (18) |
| 400 (half of them look-alikes) | 13 (10) | 16 (10) | 20 (15) |

At 400 facts, turns that describe a person rather than name them: Automatos 7/10, full-text 3/10. Search took a
median of 0.7–1.7 s, almost all of it the embedding call. Memory search is already the strongest part.

**The tool's agent as an Automatos agent**, 16 scripted turns, the tool's own code applying every structured command
the agent emitted:
- **The model followed the host app's contract:** 6 structured commands, all valid, none of the app's own results
  invented.
- **Turn cost:** 34,000–45,000 prompt tokens per turn; 9.9 s median to the first word; about $0.004 per turn by
  Automatos's own per-agent accounting (176 model calls for 20 chats).
- **Memory stored 46 facts:** about 30 repeat the per-turn app context; four turned the harness's per-turn framing
  ("The AI assistant should end each reply by asking…") into standing instructions, which is what distillation is
  meant to do with an owner's instructions (PRD-256), so a product's framing needs the app-context block (§5.4);
  about eight are the domain facts that mattered. Restated facts had not been folded yet: consolidation
  (`run_sleep_time_consolidation`) runs hourly and the run lasted about 20 minutes.
- **A new-session "catch me up" recalled nothing:** the memory section injected ~0 tokens and the agent recapped a
  different, earlier chat. The cause (found in Wave 0, #1434): a chat turn's long-term recall read only the turn's
  agent namespace, while distillation files facts in the workspace's by default (PRD-159 S5). Every chat turn has an
  agent, Auto included, so no chat turn's router recall reached a workspace-tier fact; the few distilled to the
  agent's own tier were reachable.

## 5. Design

Each capability names its other users. None needs a new third-party dependency.

### 5.1 Sub-tenants: a product creates workspaces for its customers

**Who else:** shop apps (per shop, today's Shopify path), agencies and MSPs (per client), incident rooms (per
incident), client PoCs (per environment), tutoring (per class).

Generalise `provision_vertical` from "registered in code" to "registered as data": a **product** record (name,
owner workspace, its internal key's hash, the agent roster template, key scopes to mint, retention) created by an
admin. The product's key calls find-or-create by external id, lists its workspaces, and purges one (reusing
`purge_test_workspace.py`'s guarded purge as a service). Sub-tenant workspaces carry `settings.product_id` and are
invisible to other products. Shopify becomes the first product record; its provisioner keeps its hooks.

The product's own routes (`orchestrator/api/products.py`), each called with the product's key
(`Authorization: Bearer ak_prod_…`), never a workspace's key or a person's session:

- `POST /api/products/{product_id}/workspaces` finds or creates a customer's workspace by `external_id`: 201
  when created, 200 when found. Both answers carry `workspace_id`, `name`, `external_id`, `api_key` (once),
  `key_minted`, `agents_installed`, `is_new`, and `agents`: the roster's agents as they are in that workspace,
  each as `{"id": "<public id>", "name": "…", "slug": "…"}`, oldest first: the workspace's agents that carry one of
  the product's roster slugs (a slug is unique in a workspace). The id is the agent's public id (`agents.public_id`);
  the slug is the roster's own name for the agent, the same in every workspace the product makes. A row without a
  public id is left out of the answer and logged. Both routes a key starts an agent on take that public id:
  `POST /api/agents/{id}/execute` (which takes the integer id as well) and the chat turn's `agentId`.
- `GET /api/products/{product_id}/workspaces` lists the product's workspaces; `DELETE …/{workspace_id}` closes
  one, and `POST …/{workspace_id}/restore` opens it again within its grace (decision 25).
- `GET /api/products/{product_id}/workspaces/{workspace_id}/callback-signing-secret` answers
  `{"secret": "whsec_…"}`: the secret that workspace's run callbacks are signed with (§8-8), made on first use and
  the same on every read until it is rotated. The secret is shared by design (decision 36): a workspace has one
  signing secret, and the product that made the workspace reads it here with its own key. A member of that
  workspace with `workspace:manage` (owner or admin) reads the same secret at `GET /api/v1/callbacks/signing-secret`
  and can rotate it (`POST …/signing-secret/rotate`); a rotation leaves the product's stored copy stale until the
  product reads it again. A product-made workspace is created with no member and no owner, but nothing stops one
  being added later (decision 36 lists how). Since the product holds the secret, it can sign a callback as the
  workspace: a callback receiver the product must not be able to sign for should not rely on a product-made
  workspace's secret. A workspace
  that is another product's, or closed, answers 404 with the body of an unknown one. Each read is written to the
  owner workspace's audit log (`product.workspace_signing_secret_read`, with the caller's address and user agent),
  never the secret itself, and that row is committed before the secret is answered: when it can't be written the
  answer is 503 and carries no secret. The answer is sent with `Cache-Control: no-store`.

Only the product's own key reaches these routes: it is checked against the product's stored hash
(`services/products.product_for_key`), which no workspace key, public key or session token can match, and none of
them rides the shared auth dependency (held by `tests/test_p2w2_authz_boundary_sweep.py`). The app-wide per-address
request limit applies to them, as to any route outside the server-key lane. 404 while `PRODUCTS_ENABLED` is off.

### 5.2 Headless access: scoped server keys on named routes

**Who else:** any SaaS embedding Automatos, partner backends, machine customers, client integrations.

Add the server-key lane to a named set of routes, never the shared dependency (the reason in `hybrid.py` stands):
chat turns (§5.3), memory read and write (§5.5–5.8), starting a Playbook, filing a task, writing a Deliverable. Each
route declares the scope it needs. Empty permissions deny; an `Idempotency-Key` makes a retry safe; per-key spend
and rate limits are enforced; server keys get a per-key ceiling instead of the per-IP one.

### 5.3 Lean turns: a runtime profile for product agents

**Who else:** voice and Auto Live (time to first word), the Go app, widgets, anything real-time, and machine work.

An agent's `runtime_profile`: `full` (today, the default for Auto) or `lean`. A lean turn assembles only the agent's
own context, the memory recall it asks for (§5.5–5.8) and the app context (§5.4); offers only the tools granted to the
agent; and uses the agent's `model_config` or a per-request model from an allow-list the product's key carries.
Machine turns are a lean turn with no retrieval prefetch and a response schema.

**Target:** time to first token within 1.5 s of the model's own, and prompt overhead within 2,000 tokens of the
agent's assembled context.

### 5.4 App context: what the host app knows, this turn only

**Who else:** shop carts, support-ticket metadata, the document being edited, a dashboard's filters, an incident's
live state.

A `context` block on lean turns, separate from `page_context`: structured JSON and/or text, size-capped by config,
placed in the system prompt for this turn only. It is never written to the transcript that distillation reads, never
stored as memory, and not returned in history.

### 5.5 End-user memory: remembering the people a product serves

**Who else:** support that remembers a customer across visits, tutors that remember a student, coaches, companion
apps, a returning shopper.

A memory **subject** for end users: `MemoryNamespace` gains `end_user(workspace, end_user_id)` (§8-17), written only
when a server key asserts the end user (a widget visitor without that assertion stays as F154 has it). Consent is the
product's responsibility and recorded per subject; retention is set per product; one call erases an end user's
memories (GDPR). Recall for an end user's turn reads that subject plus the workspace tier, never another end user's.

### 5.6 Memory profiles: what counts as a fact here

**Who else:** incident timelines (on-call and operations), case facts (legal), patient history (health), project decisions,
customer accounts, a machine customer's per-run results.

A workspace or agent picks a **memory profile**: the distillation prompt's fact types and examples. `general` is
today's. The others are named by domain (`customer`, `incident`, `case`, `wellbeing`, …) and are data, seeded like personas. For every
profile, distillation:
- ignores the app context block (§5.4), so a product's per-turn framing never becomes a standing instruction;
- keeps the owner's own standing instructions as today (PRD-256);
- leaves restated facts to consolidation, which already folds near-duplicates (`run_sleep_time_consolidation`);
  the Wave 0 eval measures whether they survive it.

Alongside distillation, an explicit write: `POST /api/memory` gains optional `subject`, `type`, `name` and `audience`
(§5.8). A product that knows its facts (a product's own structured facts, an incident tool's timeline) writes them directly, and a
failed store returns an error, not 201.

### 5.7 Continuity: "where were we"

**Who else:** anyone coming back after a break: Missions, an on-call shift handover, a returning user in any product.

A `resume` intent ("catch me up", "where were we"): recall the subject's L3 facts ranked by recency and
importance, plus the last session summary (`modules/memory/resume_context.py` and `GET /api/memory/resume` exist and
are the starting point). The spike's empty recall was not the temporal reading but the namespace: a chat turn read
only its agent's facts. Fixed in Wave 0 (#1434); the eval checks the `resume` intent on top of it.

### 5.8 Need-to-know: facts limited to the agents allowed to know them

**Who else:** a customer-facing agent beside internal notes (F155 patched this once, for widgets), HR or finance
agents in a shared workspace, an operations agent that should not see another team's notes, a product's
end-user-facing agent that should not see its operator's notes.

An optional `audience` label on a fact (a short list of names, e.g. `["operator"]` or `["finance"]`) and on an agent.
Recall returns a labelled fact only to an agent whose labels intersect it. Unlabelled facts behave as today. F155's
widget lane becomes one use of the general rule.

## 6. User stories

Each wave is its own branch and PR, opened as a draft and merged after this PRD. The order is §8-1's.

### Wave 0: measure on main, and fix what Auto already suffers from (built)

- `POST /api/memory` returns an error when the store fails, and nothing is kept in process memory (#1433).
- A chat turn's long-term recall reads the workspace's facts as well as its agent's (#1434).
- `evals/memory_pipeline.py`: `evals.memory_recall`'s corpus and gold set through the real chat-turn path, offline in
  CI or live against Qdrant and real embeddings, with look-alikes up to 414 facts; the acceptance test for Waves 3–5
  (#1435).
- `evals/memory_consolidation.py`: which restatements consolidation folds, and which distinct facts it loses (#1437).
  It found that consolidation deleted true facts about different subjects phrased alike: #1438, fixed on `main` in
  #1439.

### Wave 1: headless access (built)

- A real `POST /api/agents/{id}/execute`: the run is a board ticket assigned to the agent, answered at once with
  its id (#1461), in place of the fixed response (§8-8). `{id}` is the agent's integer id or its public id
  (`agents.public_id`), resolved within the caller's workspace; a public id of another workspace, or of none, is
  answered as an unknown integer id is, and a retry by public id under an `Idempotency-Key` replays the run. The
  answer, the run's read and its callback name the agent by `agent_public_id` beside the integer (decision 37). Its `input` is at most `agent_runs.input_max_chars`
  characters, a setting of the install (Settings → Limits, Advanced; environment twin `AGENT_RUN_INPUT_MAX_CHARS`):
  20,000 unless set, held from 1,000 to 100,000 (`orchestrator/core/agent_run_input.py` says why). A longer input
  is a 422 with the error type, message, location and context FastAPI gives a body field over its `max_length`,
  naming the setting's number; it is never cut. Two things differ from FastAPI's own: the published schema shows
  the ceiling (100,000) as `maxLength`, not the install's cap, and the error is raised once the rest of the body
  is valid, so it is never listed together with another field's.
- Signed completion callbacks with the run id: an https `callback_url`, checked against private addresses when the
  run is asked for and before every send, an HMAC-SHA256 signature with the workspace's rotatable signing secret,
  and five attempts (#1462).
- `Idempotency-Key` on `/execute`: a repeat answers with the run it started, the same key on a different request
  is a 409, and a race files one ticket (#1463).
- `Idempotency-Key` on a server key's chat turn (`POST /api/chat`): a repeat of a turn that answered gets its saved
  answer and runs nothing; a repeat while it runs, or the same key on a different request, is a 409 (kept 24 hours).
- Server keys on the named routes of §5.2, each with a declared scope, through one gate the shared auth dependency
  never learns about; empty permissions deny, a publishable key is refused (#1468).
- Per-key limits and ceiling: a key's requests and tokens a minute, under `SERVER_KEY_REQUESTS_PER_MINUTE`; on the
  key routes a valid key meets its own limits instead of the per-IP one (#1470).
- Memory read and write on keys (`memory:read`, `memory:write`); a key reads only facts no audience limits and none
  private to a person, and what it stores names the key (#1471).
- Starting a Playbook (`playbooks:execute`) and writing a Deliverable (`documents:write`) on keys (#1475).
- Knowledge documents on keys: a server key that already holds `documents:write` can now also upload
  (`POST /api/documents/upload`) and delete (`DELETE /api/documents/{id}`) knowledge documents in its own
  workspace, and one holding `documents:read` lists (`GET /api/documents`), gets (`GET /api/documents/{id}`) and
  searches (`POST /api/documents/search`) them. A key reaches only documents no team and no person limits; any
  other id answers 404. Its search maps a hit only by the hit's own document id. A server key's upload refuses a
  filename that a document the key can't reach already has, or whose workspace copy belongs to a document the key
  can't reach; the refusal tells the key such a filename exists in its own workspace.
- The headless chat turn: `POST /api/chat` with a key listing `agents:chat`, to a lean agent, with `model` and app
  context (§8-10); the model allow-list on the key (§8-5) (#1476). The key names that agent in `agentId` by its public
  id (`agents.public_id`, a UUID), so no product keeps a sequential id; an integer is a 422. A member's turn names it by
  integer, as the web app's agent picker does.
- Reporting a reply on keys (`reports:write`): `POST /api/v1/reports` takes a server key as well as a member. A key
  reports as its own service user, only an agent's reply in a chat that user holds, tagged with the end user it names
  in `end_user_id` (or with none when it names none); never a member's chat, a public chat, another key's chat, a
  Deliverable or an end user whose erase has started, each a 404. Its audit row names the key, never the end user (the
  erase leaves audit rows alone). It counts per end user, and per key for its own chats with no end user.
- Alongside: the caller's address read one way, from the header the proxy sets (#1474); stacked PRs get every
  required check (#1473); private memories kept to their owner on list and search (#1472).

### Wave 2: lean turns and app context (built)

- `runtime_profile: lean` on agents: the agent's own identity, memory and the owner's standing rules, only the tools
  its tool groups grant (the executor refuses the rest), no Composio apps (§8-9) (#1446).
- A per-request `model` from the agent's allow-list, and an `appContext` block in that turn's prompt only, never
  stored (#1451).
- Acceptance, met in `evals/lean_turn.py` with live memory recall: 346 tokens of platform overhead (target 2,000),
  and the first token 430 ms after the model's own (target 1.5 s).
- The reply's id on the stream: a turn's `chat-id` frame is `{chatId, messageId}`, and the reply is saved under
  `messageId`, so a product's server that streams the turn through can report it later. A failed turn's note takes
  its own id, so the said id then names no message (`consumers/chatbot/reply_id.py`).

### Wave 3: end-user memory and the memory write API (built)

- The end-user subject, asserted by the product's server key (§8-6), with its consent record, retention and
  erasure (#1479). A key deletes one end-user memory (#1480): at first only one it wrote; now any of the end
  user's facts whoever wrote it, so a product can forget a fact the platform distilled from the person's own
  conversation. Never one outside their namespace, one an audience limits, or one private to anyone but them.
- End-user chat turns: `endUserId` on a server key's `POST /api/chat`. Their consent must be on record (409), and
  a person's turn names no end user (422) (#1486). Held by the turn's end user (`core/security/end_user_turn.py`):
  - their turn writes only to their namespace, and nothing to the workspace's L2, its mirror or the daily log
    (#1484);
  - it recalls their facts, the workspace tier and the agent's own, never another end user's, with the caches,
    the private-row guard and the standing rules keyed on them (#1485);
  - each conversation is one end user's (`chats.end_user_id`), and erasing them deletes their conversations and
    those conversations' sessions (#1487). The erase marks them first (`end_users.erasing_at`), so a turn still
    running writes nothing more for them, and a failed erase is finished by the next one.
    An install with no durable memory (no `QDRANT_URL`) stored no memory for them, so there the erase deletes
    their conversations, sessions and record and reports no memory deleted; before 12 Dec 2026 it answered 503
    and deleted nothing.
- A key's turn that names no end user stores no memory anywhere, and every product turn (a key's own or an end
  user's) follows §5.5 for what it reads and for the work done after it (decision 35, 16 Nov 2026).
- Retention: once a day, each end user's facts made before their `retention_days`, retired ones too, their
  messages sent before it, and their conversations left empty are deleted
  (`services/end_user_retention.py`; #1488, #1489).
- "Where were we" per end user (§5.7): `GET /api/memory/end-users/{id}/resume` answers their recent conversations
  with each one's checkpoint, and the decisions and open loops in their facts and the workspace's, read as them,
  never another end user's and, for a key, nothing an audience limits (#1490, #1491).
- A key's service user goes with its workspace: the purge deletes it after the workspace's rows, and revoking a key
  keeps it (decision 23) (#1491).

### Wave 4: memory profiles and need-to-know (built)

- Profiles as seeded data (`general`, `customer`, `incident`, `case`) in `memory_profiles`, picked per agent or
  workspace (#1452). In `evals/memory_profiles.py` the incident profile keeps all of an incident's timeline where
  `general` kept 70%, and the case profile stops general legal background being kept as a case fact.
- Workspace-defined profiles (§8-7): create, change and delete a workspace's own, on the table #1452 already
  has (#1460).
- `audience` labels on facts and agents, held at the durable store by the run's reader; Auto and the owner's own
  pages read everything (§8-11); consolidation never crosses audiences (#1453). F155's stricter widget rule stays,
  with the labels on top of it.

### Wave 5: sub-tenants (built; approved in #1492)

- The product record (§8-3), find-or-create by external id with roster seeding, list, guarded purge; billed to the
  product's owner workspace (§8-2). Both registered verticals move onto it last, each keeping its behaviour: Shopify's
  re-provision mints a key, BudStacks' keeps the existing one.
- The build, one PR each: 5a the `products` table and admin routes; 5b the product's key and find-or-create; 5c list,
  close and restore; 5d the billing roll-up; 5e retention through the product; 5f Shopify, then BudStacks, onto
  product records. Decisions 24–28 below shape them.
- Built, 13 Nov 2026, behind `PRODUCTS_ENABLED` (off):
  - 5a, the product record and its admin routes (#1509). A product's owner workspace can't be purged while it
    owns one.
  - 5b, find-or-create by the product's key (#1510): one workspace per (product, external id).
  - 5c, list, close and restore (#1511): `PRODUCT_CLOSE_GRACE_DAYS` (7) and the daily purge
    `products.purge_closed`. A closed workspace's keys stop at once (`validate_api_key`).
  - 5d, the billing roll-up (#1512): `services/credits/payer.py`, and `credit_ledger.sub_tenant_id`.
  - 5f, Shopify (#1513) and BudStacks (#1514) onto product records: a boot seeds each record from its key once its
    owner setting is set (`SHOPIFY_PRODUCT_OWNER_WORKSPACE_ID`, `BUDSTACKS_PRODUCT_OWNER_WORKSPACE_ID`).
  - 5e, retention through the product: a new end user of a product's workspace, recorded with no `retention_days`,
    is given the product's `default_retention_days`; an explicit value, `null` included, is kept, and an end user
    who already exists never takes the default (decision 28). An update changes an end user's retention only when
    it sends `retention_days`, so a consent refresh keeps what they were told (Gerard's review of #1517).
  - Fixed, 11 Dec 2026: a fresh install (and an older database) kept a table-wide unique index on an agent's slug
    (`idx_agents_slug_unique`) that a later migration meant to replace with the per-workspace rule, so seeding a
    roster, whose copies keep the marketplace agents' slugs, failed there. `agents_slug_per_workspace_20261211` drops
    it: a slug is unique per workspace on every database.

### Follow-ups from Wave 1 (open)

| Follow-up | Waiting on |
| --- | --- |
| Set `CLIENT_IP_HEADER=X-Real-IP` on the hosted API service, then check Railway's edge replaces a client-supplied value | Done (13 Nov 2026): set by Gerard. Railway's edge replaces a client-supplied `X-Real-IP` (and `X-Forwarded-For`): 32 requests with a different forged value each, to a route allowing 30 a minute per address, were limited as one address. No service calls the API on the private network, and it has no TCP proxy. Still to run: the same check from a second address, to confirm the address read is the caller's own |
| Enforce a key's IP allow-list instead of refusing one (#1467) | The second-address check above: an allow-list needs the address read to be the caller's own, not a shared fallback |
| The app-wide per-IP limit is off in hosted (`AUTOMATOS_POLICY_PLANE` unset); the key routes are already exempt from it | A decision to turn the policy plane on |
| Re-send a callback a restart left `pending` (#1462 sends in-process) | Done: a durable job since PRD-276 Wave 1b (#1494); #1482 closed |
| A key's service user outlives the key and its workspace (no personal data in it) | Done: the purge deletes it with its workspace; revoking keeps it (decision 23) (#1491) |

### Follow-ups from Wave 5 (open)

| Follow-up | Waiting on |
| --- | --- |
| Delete `SHOPIFY_INTERNAL_API_KEY` and `BUDSTACKS_INTERNAL_API_KEY`, the seed's key read and the key check's environment fallback (decision 30) | Done in the PR that deletes them, merged after the deploy that seeded BudStacks' record; then Gerard removes the Railway variable. Shopify had no key set, so it has no record: an admin creates one when Shopify becomes a product |
| A per-workspace spend cap for a product's workspaces: today the owner's balance is their only limit | Gerard, before `PRODUCTS_ENABLED` is turned on: the proposal below |
| Products on in hosted | Gerard: `PRODUCTS_ENABLED`, and an owner for each vertical that becomes a product. Only BudStacks' key is set on Railway, so only BudStacks would |

### Proposal: a spend cap per product workspace (for Gerard to decide)

**The gap.** Since 5d, a product's workspaces spend their owner's credits, and the owner's balance is the only
limit. One customer's runaway agent, a loop, or a scraper behind a storefront can spend the whole balance, and then
every one of the product's workspaces pauses together (decision 34). A product needs to say "this customer may
spend up to N".

**Recommendation: a monthly credit cap per product workspace, checked at the credit gate.**

| Question | Recommendation | Why, and the alternative |
| --- | --- | --- |
| What is capped | Credits spent in a product's workspace per calendar month (UTC), by the meter and Auto Live calls together | The owner thinks in credits, and the ledger already records each workspace's spend (`sub_tenant_id`, 5d). (Not: a daily cap, which suits abuse but not a customer's plan; it can come later as a second number) |
| Who sets it | The product record carries a default (`workspace_monthly_credit_cap`, set by an admin as today's product fields). The product's key overrides it per workspace (`PATCH /api/products/{id}/workspaces/{workspace_id}`, `credit_cap`), since the product knows its own customers' plans | The product sells the tiers; the owner sets the floor. (Not: the owner only, which would need the owner's members to manage another company's customers, against decision 26) |
| No cap set | No cap, as today: the owner's balance limits | A product opts in. Gerard's call: a required default would make every new product pick a number first |
| Where it is enforced | At the credit gate (`before_platform_call`), as the balance is: an ask's budget becomes the smaller of the owner's spendable credits and the workspace's cap left this month (`asks.set_budget`), so a long run stops when either is reached. Background work (heartbeats, schedules) checks it too (`background_allowed`) | One place, the same "at most one call over" overrun the balance has today. (Not: refusing at the meter, which would be after the money is spent) |
| How it is counted | A running total per workspace and month, `product_workspace_spend` (workspace, month, credits), moved in the same transaction as each debit (`payer.debit`), so the gate reads one row. The ledger stays the record; the total can be rebuilt from it | One indexed row per check. (Not: summing the ledger on every ask, which grows with the month) |
| What is seen | A capped call fails as a paused one does, with its own code `workspace_cap_reached` (402), so the product can tell its customer "your plan's limit is reached" and offer its own upgrade. The owner gets one notice when a workspace reaches 80% and one at 100% (the `credits_low` / `credits_exhausted` destinations), naming the workspace by its external id | The product owns its customer's experience; the owner sees its exposure. Own-key calls are never capped, as they are never metered |
| The owner's view | The product console (§9) later; now, `by_product_workspace` in the owner's usage (5d) shows each workspace's month against its cap | No new screen before the console |

**What it takes:** one migration (the cap on `products`, the running total table), the gate and background checks,
the per-workspace route, the two notices, and the error code; about one PR. It goes before `PRODUCTS_ENABLED` is
turned on for BudStacks.

**For Gerard:** yes or no to the recommendation; the default when a product sets none (none, or a number); and
whether the 80% notice should also go to the product (a signed callback, as run callbacks are) as well as to the
owner.

## 7. Rollout

- Wave 0 fixes behaviour the platform already promises (a store that says when it failed, recall that reads the
  workspace's facts), so it ships unflagged.
- Waves 1–5 add capabilities. Each ships behind a flag in `orchestrator/config.py`, off by default, and changes
  nothing for the owner's Auto until enabled: `LEAN_TURNS_ENABLED` (Wave 2), `MEMORY_PROFILES_ENABLED` and
  `MEMORY_AUDIENCE_ENABLED` (Wave 4), `PRODUCTS_ENABLED` (Wave 5).
- Both editions: the local edition needs Waves 1–4 for self-hosted products; Wave 5 matters most to the hosted
  edition.
- The external tools above are the first products and the reference tests; Shopify moves onto Wave 5's product
  record last.

## 8. Decisions (decided 9 Nov 2026, Gerard: each as recommended)

1. **Order.** Wave 0 first: it improves Auto for every owner and builds the eval the rest is measured by. (Not:
   headless access first.)
2. **Who pays for a product's sub-tenant workspaces** (hosted): the product's owner workspace, rolled up. (Not: each
   sub-tenant on its own plan, or credits drawn from the product.)
3. **Products as data.** A product record created by an admin. (Not: a `VerticalProvisioner` in code per product.)
4. **The AI disclosure on lean turns.** Kept on every turn a person reads; the product may render it in its own words.
5. **Per-request model choice.** From an allow-list on the product's key. (Not: the agent's `model_config` only, or
   free choice.)
6. **End-user identity.** Asserted by the product's server key; the product is responsible for consent. (Not:
   Automatos-issued end-user tokens.)
7. **Memory profiles.** A small seeded set (`general`, `customer`, `incident`, `case`) plus workspace-defined ones.
8. **Signed completion callbacks with the run id, and the fake `POST /api/agents/{id}/execute`** (a route that
   returns a fixed response): in Wave 1, as machine-customer basics.
9. **Composio apps on lean turns.** Not offered until a product needs them: they need the per-turn app search, the
   main latency cost.
10. **`model` and app context on the widget chat route.** Not added there; they arrive with Wave 1's headless routes.
11. **Need-to-know and Auto.** Auto (and every system agent) reads every audience, as the owner's own pages do.

### Decisions made while building Wave 1 (10 Nov 2026, Dave)

12. **A key's chat turn runs as the key's own service user:** a non-login users row per key, never a workspace member.
    (Not: the workspace owner, whom a caller with no person used to default to.)
13. **Headless chat is its own scope, `agents:chat`.** (Not: `chat`, the widget's, which would grant it by accident.)
14. **A model a key names must be on the key's allow-list and the agent's.** (Not: the key's alone.)
15. **What a key starts is outside input.** A Playbook run a key starts is read as a payload, never the owner's
    words; a ticket a key files gets no operator consent and meets the workspace's approval policy.
16. **Memory delete and resume stay with people until Wave 3,** when a key's end users have their own scope.

### Decided for Wave 3 (10 Nov 2026, Dave)

17. **The end-user subject is scoped by workspace,** `(workspace, end_user_id)`, asserted by a server key of that
    workspace: `mem:{ws}:end_user:{id}`, inside the tenant boundary the store and its namespace guard already keep.
    Consent and retention hang off the key until Wave 5's product record, then move onto it. (Not: `(product_id,
    end_user_id)` across a product's workspaces, which would break the tenant boundary and wait on Wave 5.) §5.5 is
    read this way.

### Made while building Wave 3's chat turns (11 Nov 2026, Dave; confirmed by Gerard in #1492)

18. **An end user's turn writes nothing where the whole workspace reads:** no L2 transcript, no L2 mirror, no
    daily log. Their conversation stays in its chat. (Not: tagged L2 rows filtered on every read, which every
    reader of L2 would have to honour.)
19. **Their recall is their namespace, the workspace tier and the agent's own.** The agent's namespace holds only
    what turns that are no end user's wrote there (#1484 routes an end user's writes to theirs): the owner's
    directions for that agent.
20. **Their standing rules and private facts are their own** (`owner = end_user:{id}`), not the key's service
    user's (decision 12), whom every end user of the key shares.
21. **A conversation is one end user's, or none's.** A turn for another end user, or a key's turn for none,
    doesn't continue it (403), and a person's turn names no end user.
22. **Retention covers their conversations as well as their facts.** `retention_days` reads "days their memories
    are kept", and their messages are their own words too: the daily sweep deletes both. (Not: facts only, which
    would keep what they said for as long as the conversation lasts.)
23. **Revoking a key keeps its service user; the workspace's purge deletes it.** Deleting it on revocation would
    delete the key's conversations (`chats.user_id` cascades), its end users' among them, so a product rotating its
    key would lose them. Their retention and erasure still apply while it stays. (Not: delete on revocation.)

### Decided for Wave 5 (11 Nov 2026, Gerard, in #1492)

24. **The roll-up happens where a call is checked and where it is metered.** One place resolves the workspace that
    pays: a sub-tenant workspace (`settings.product_id`) is paid for by its product's owner workspace, under the
    owner's plan. The credit gate (`before_platform_call`, `workspace_funding`), the meter (`meter_call`), the
    balance alerts and the balance summary all use it. A sub-tenant has no credits and no trial, so a meter-only
    change would refuse every sub-tenant call at the gate first. (Not: debit the sub-tenant and sweep balances up,
    which the gate would block before there was anything to sweep.)
25. **A product closes a workspace with seven days to undo it.** The product's key soft-deletes it and the call
    answers 202; the workspace stops working at once. The same key can restore it within 7 days. A daily platform
    schedule (PRD-276) purges product workspaces soft-deleted more than 7 days ago, through `purge_workspace_sync`.
    The admin purge stays immediate, for urgent cases. Each debit the owner pays records which sub-tenant it was for,
    in a column not named `workspace_id`, so the owner's usage per sub-tenant survives the sub-tenant's purge.
    (Not: an immediate purge, which another company's bug or a wrong external id would make irreversible.)
26. **The owner doesn't see its sub-tenants.** They are separate tenants: the owner's Auto, memory pages and search
    never read them. The owner gets usage per sub-tenant now (24, 25) and the product console (§9) later.
27. **The verticals move off their environment keys with no sunset window.** Each vertical's PR seeds its product
    record with the hash of the key in its environment setting, so the deployed key keeps working with no client
    change, and deletes the setting and the registry entry in the same PR. Gerard removes
    `SHOPIFY_INTERNAL_API_KEY` and `BUDSTACKS_INTERNAL_API_KEY` from Railway after the deploy that seeds each record.
28. **An end user reaches their product through their workspace.** No `end_users.product_id`: every end user has a
    `workspace_id`, and a sub-tenant workspace carries `settings.product_id`. An end user with no `retention_days`
    takes the product's default, read through their workspace. `api_key_id` stays as the record of which key wrote
    the consent. (Not: a new column, which would need a migration and a backfill, and keep a second copy of the
    product to keep in step.)
    *Existing end users (proposed, for Gerard to confirm; built so in 5e):* the product's default applies only to end users created
    after their workspace belongs to the product. 5e writes the default into `retention_days` when it creates an end
    user, read through the workspace; the sweep, which today reads only `retention_days`, is unchanged. An end user who
    already exists with no `retention_days` keeps their memories until erased, as they consented to. Otherwise
    attaching a workspace to a product (5f does this for Shopify's and BudStacks' existing workspaces), or a product
    changing its default, would have the next sweep delete their older facts and messages, which can't be undone.

### Made while building Wave 5 (13 Nov 2026, Dave)

29. **A vertical's product owner is named in config** (`SHOPIFY_PRODUCT_OWNER_WORKSPACE_ID`,
    `BUDSTACKS_PRODUCT_OWNER_WORKSPACE_ID`). A boot seeds the record once products are on and both the owner and
    the key are set. (Not: an admin creating the record by hand with the key's value.)
30. **The environment keys stay one release** (amends 27). Settings reach code only through `config.py`, migrations
    included, so the seed reads the key there, and the setting can't go in the same PR. A follow-up deletes it
    once a deploy has seeded the record (§6, follow-ups).
31. **A vertical's existing workspaces join its product**: one per external id, the live one first. A reinstalled
    shop's new workspace takes the product over from the deactivated one.

Flagged in their PRs, for Gerard to confirm:

32. **A closed workspace's keys stop at once**: `ApiKeyService.validate_api_key` refuses a key whose workspace is
    soft-deleted (#1511). The widget's public-key paths never checked, so a closed workspace's public key worked
    until its purge.
33. **A product's find reuses a workspace's active key by default** (`reuse_existing_key`, #1510), so keys don't
    pile up. Shopify's record sets it off: its re-provision is its key recovery.
34. **A product's workspace sees only whether its work is paused**, never its owner's plan or balance (#1512).
    When the owner runs out of credits, all of the product's workspaces pause together.

### Decided 10 Dec 2026 (Gerard)

36. **A product-made workspace's callback signing secret is shared, by design.** A workspace has one signing secret.
    The product that made the workspace reads it with its own key
    (`GET /api/products/{product_id}/workspaces/{workspace_id}/callback-signing-secret`, a permissions change
    approved as such). A member of the workspace with `workspace:manage` (owner or admin) reads the same secret
    through the member route and can rotate it; a rotation makes the product's stored copy stale until the product
    reads it again. So anyone holding it can sign a callback as the workspace, the product included, and a callback
    receiver the product must not be able to sign for should not rely on a product-made workspace's secret. The
    member routes are unchanged.
    *Members today:* a product-made workspace is created with no membership row and no owner
    (`services/product_workspaces.py`), and the product's routes add none. Nothing refuses one later, and no path
    that adds a membership checks `settings.product_id`: a platform super-admin may name any workspace and passes
    its permission checks, so can invite a person to it (`POST /api/workspaces/{id}/team/invite`, the invitee
    joining on accepting) or give it to a person waiting for a workspace (`POST /api/workspaces/{id}/team/waiting/
    {user_id}`); an install's sign-in hook may set a membership in any workspace; and a member made admin may invite
    others.
37. **A run's answers name its agent by public id as well as by integer.** The execute answer (the first and a
    replay), the `agent_run.finished` callback body and the run's read (`GET /api/v1/tasks/{task_id}`, the
    `task_url`) carry `agent_public_id` beside the integer `agent_id` (`assigned_agent_id` in the run's read): the
    agent's public id as text, or null when the agent carries none or, in the callback, was deleted since. The
    board's list carries it too, as the read does; the board's create and edit answers (`POST /api/v1/tasks` and
    `PATCH /api/v1/tasks/{task_id}`, which answer the ticket's own columns, not the board's view of it) are unchanged
    and still give `assigned_agent_id` only. A
    product's server holds agents by public id only (the workspace answer gives no integer), so without it the
    product could not match the agent these answers name. Additive: every existing field keeps its meaning. (Not:
    turning `agent_id` into the public id, which would break any caller that reads the integer.)

### Made while building, 16 Nov 2026 (approved by Gerard)

35. **A server key's own turn stores no memory, and a product turn follows §5.5 for its reads and background
    work.**
    - *Writes.* A key's chat turn that names no end user is nobody's, as a widget turn is an anonymous visitor's
      (F154). It writes no distilled facts, nothing to L2, its mirror or the daily log, no L1 session, no tool
      outcome and no context-guard flush, and a tool that stores memory says nothing was saved. The rule is held where
      memory is written, for the whole turn and the work it starts in-process: its tool calls, and a Playbook run it
      starts (`keys_own_turn` in `core/security/end_user_turn.py`). A board ticket it files is dispatched later,
      outside the turn, as the board's own work. A key's turn for an end user still writes to their namespace, and
      a person's turn is unchanged.
    - *Reads.* A product turn, a key's own or an end user's, reads the workspace's durable facts (and an end user's
      turn their own) and what the workspace can look up, never the workspace's other conversations (L2, or a
      transcript promoted into the durable tier) or its daily logs (`on_a_products_turn`). A person's turn is
      unchanged.
    - *Knowledge.* Nothing a product turn makes is ingested into the workspace's knowledge (the flywheel's one seam).
    - *Checkpoints.* A product turn makes no on-demand checkpoint. The idle thread-checkpoint sweep checkpoints an
      end user's conversation as their turn: its summary stays on their conversation, and what it stores lands in
      their namespace, tagged with them and recalled for them only, while their consent counts. That keeps their
      resume (§5.7). It never checkpoints a key's own conversation or a widget visitor's (F154), so neither is
      written into any tier of the workspace.
    - (Not: storing a product's conversations as the workspace's memory, or reading the workspace's other
      conversations into them. A learner who has not consented, an analyst agent's account of one advisory, or one
      end user's conversation would come back in another turn's answer.)
    - *Open:* how long a key's own conversations (their messages) are kept; `services/end_user_retention.py` covers
      end users only.

## 9. Later

Proposals, for Gerard to place:

- **Field memory for products' multi-agent work** (Missions' shared field, `field_memory`) under the same subject and
  audience rules.
- **A product console** in the web app: a product's workspaces, usage and spend in one view.
- **Per-product Knowledge Graphs:** entities and relations from a product's facts (people, places, organisations;
  services and dependencies).
