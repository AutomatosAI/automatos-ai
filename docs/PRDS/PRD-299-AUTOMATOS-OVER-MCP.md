# PRD-299: Automatos over MCP — a server key drives a workspace from an outside AI client

**Status:** Accepted, 10 Dec 2026. Wave 1 is built: the floor a server key's turn runs on (§5.4), the route (`POST /api/v1/mcp`, off by default), the reads of seven categories (24 actions, §5.4) and the two lists (§5.7). Wave 2's writes, approvals and chat are built (31 writes in six of those categories, §5.4; the approvals a key's call waits on, §5.5; `chat_with_agent`, §5.6); and so is its key screen (§5.8). The first part of wave 3 is built: 52 more reads, 51 of them in 15 new scopes and one more under `documents:read` (§5.4). The first half of wave 3's second part is built: 28 more actions in five groups, the workspace's volume (8), the coding sandboxes (6), outside calls (7), people (5) and reaching the owner (2), 13 of them reads and 15 writes, 19 of which wait for a person on a key's call; 14 more actions are listed instead of offered (§5.4, §5.5, §5.7). The other 29 actions that carry a scope are its second half. No real client has connected (§10). Waves 4 and 5 are not started. Decisions D1 to D3 (§8) are the owner's, of 10 Dec 2026. D4 to D14 each carry a recommendation, and the recommendation stands unless the owner changes it.
**Owner:** Gerard · **Reviewer:** Dave
**Grounded on:** `automatos-ai` `main @ 9e2a4ed4f`, read on 10 Dec 2026. 299 is the next free number: 298 is held by open pull request #1853, and no open pull request, remote branch or worktree holds 299.
**Labels:** **[T]** read in code at `9e2a4ed4f`; **[I]** intended, to be confirmed during build; **[?]** open for decision. Lines marked "corrected" were read again at `main @ 002c0dca1` while wave 1 was built, on 10 Dec 2026.
**Relates to:** `PRD-245` (the session tools bridge, the MCP server a ticket's session uses), `PRD-274` (server keys and their scopes), `PRD-64` (platform actions and their dispatcher), `PRD-295` (MCP out: agents calling other people's servers), `PRD-193` (the confirmation gate and approval grants).
**Type:** Extension. The protocol code, the key model, the platform actions and their gates all exist. This PRD joins them behind one new route and adds the two lists that keep the result complete.

---

## 1. Introduction

A person who plans and writes in an AI client (Claude Code, Cursor, an editor's assistant) has to leave it to reach their workspace: its board, its agents, its Playbooks, its documents. The work is in Automatos and the person is somewhere else.

Automatos already speaks the protocol those clients use. It does so for one caller only: a ticket's own coding session, on the local edition. It already has keys with scopes for callers that are not people. And it already has a catalogue of 241 operations with names, descriptions and schemas written for a model to read, because Auto and every agent use them.

This PRD opens that catalogue to a server key over MCP. The owner chose the wide version (D1): every operation is offered, or it is on a list that says why not, and CI holds the list.

---

## 2. What exists today

| | What is there | Where |
|---|---|---|
| An MCP server | `POST /api/v1/session-tools/mcp`. One caller: a ticket's own session, with a token made for that ticket. Behind `CLI_RUNTIME_ENABLED`, which the boot gate refuses outside the local edition | `api/session_tools.py` **[T]** |
| The protocol | `initialize`, notifications, `tools/list`, `tools/call`, `ping`, in 268 lines. A tool's failure is a result, not a protocol error. It is written against a session's context | `services/session_tools_rpc.py` **[T]** |
| What a session is offered | Eleven fixed tools, each with its scope forced to the ticket. The list never varies, so a client's prompt cache holds | `services/session_tools.py` **[T]** |
| How a session's call runs | Through the executor every agent's call uses, by the `platform_execute` dispatcher. The policy gate, registry validation, admin gating and tool telemetry apply. There is no second path | `services/session_tools.py`, `modules/tools/execution/unified_executor.py` **[T]** |
| Platform actions | 241 definitions (corrected: counted from the source's syntax tree, not by text): 227 in `discovery/actions_*.py`, 8 workspace actions and 6 sandbox tools. 126 read, 106 write, 9 destructive. 18 ask for confirmation, 18 are for admins, 8 for the super admin, 78 are promoted. 46 categories. Each has a name, a description, a parameter schema and a permission level. Every agent is offered them | `modules/tools/discovery/action_registry.py`, `discovery/workspace_actions.py`, `modules/tools/sandbox_tools.py` **[T]** |
| A catalogue search and a dispatcher | `platform_find_tools` searches the catalogue by words and `platform_execute` runs an action by name. Auto is offered both in place of every schema (corrected: the first draft did not name them) | `discovery/actions_capabilities.py`, `modules/tools/execution/unified_executor.py` **[T]** |
| The gates an action clears | A registered definition, then the super admin gate, the admin gate and the confirmation gate, failing closed | `PlatformActionExecutor.clear`, `discovery/platform_executor.py` **[T]** |
| A turn made by nobody | A public widget visitor's turn carries a mark for its whole length, and so does work it starts that runs later. About 100 places read the mark. They decide who the turn is made for (nobody: never an admin, never autonomous, never the person whose instruction approves a card), what a handler shows a visitor, what the prompt holds, and what later work may do. A widget key's scopes map to the actions it may call, and the executor refuses anything else on the resolved action, before the policy gate (corrected: the first draft named the file and not what it already does) | `core/security/surface.py`, `core/security/widget_scopes.py`, `UnifiedToolExecutor._widget_gate` **[T]** |
| Who counts as an admin there | The driving person, if they are an owner or admin. Also any caller when the workspace is on full autonomy, and an agent's inherited standing when the call carries no caller context | `_caller_is_admin`, same file **[T]** |
| Server keys | `ak_srv_` keys with a list of scopes, requests and tokens a minute, a model list and a service user of their own (corrected: the first draft listed allowed addresses too. The column exists, no route enforces it, and minting refuses a value: `api/api_keys.py`). 20 scopes exist. A route accepts a key only where it names a scope: 24 places in `api/` do | `core/auth/server_key_gate.py`, `core/auth/scopes.py`, `core/models/sdk_api_keys.py`, `services/key_limits.py` **[T]** |
| A key's chat | With a lean agent of its own workspace, named by public id. Auto, mission, plan and spoken modes are a person's | `api/chat_server_key.py` **[T]** |
| Approvals | Six routes under `/api/v1/approval-grants`: list, view, answer, grant, deny, revoke. Each is guarded by a member's permission; none names a key scope | `api/approval_grants.py` **[T]** |
| MCP out | Agents call other people's MCP servers through a client of our own, with a page under Tools | `modules/tools/mcp_out/`, `/api/mcp-connectors` **[T]** |
| Routes | 1,137 in the committed manifest: 562 GET, 385 POST, 70 PUT, 31 PATCH, 88 DELETE and one with no method. CI already holds the frontend to it | `orchestrator/reports/route-manifest.json`, `frontend/scripts/check-route-contract.js` **[T]** |
| MCP libraries | The API's dependencies name none, and no code in `orchestrator/` or `services/` imports one. Both MCP halves that exist are our own code. The workspace worker's lock file carries `mcp` only because `claude-agent-sdk` asks for it | `orchestrator/requirements.in`, `services/workspace-worker/requirements.lock` **[T]** |
| The key screen | Lists the scopes a key can be given from a file of its own | `frontend/components/settings/api-keys/api-key-types.ts` **[T]** |

---

## 3. What stops an owner today

1. **No door for an outside client.** The one MCP route answers a ticket's session and nothing else, and it does not exist on the hosted edition.
2. **A key reaches 24 places.** It can file a ticket, run an agent, start a Playbook, chat with a lean agent, and read and write documents and memory. It cannot list agents, read a Playbook's run, see the board's summary or do most of what Studio does.
3. **The catalogue is closed to keys.** The 241 platform actions run for Auto and for agents. Nothing runs one for a key.
4. **Nothing says what is missing.** No list records which operations an outside caller can reach, which it cannot, and why.

---

## 4. Goals and non-goals

### Goals

- An owner gives an AI client a server key and works their workspace from that client.
- Every platform action is either offered over MCP or listed with the reason it is not. CI fails when a new one has no entry.
- Every route is either covered by an offered action or listed with a reason. The count of routes still undecided can only fall, and the PRD ends when it is zero.
- A key is offered only what its scopes allow. A tool it lacks is not in its list and cannot be called.
- A key's call is never a person's. It is never an admin's, never an instruction that counts as approval, and it never decides an approval.
- It works on all three editions.

### Non-goals

- **Auto over MCP.** A key chats with a lean agent only (D2). Auto stays a signed-in person's.
- **A key that decides an approval.** A key lists them (D3).
- **Sign-in for clients that cannot hold a key.** That is OAuth, it touches sign-in, and it needs the owner's word. This PRD is keys only (D5).
- **A command line.** It can share this PRD's scopes and client library. It is not specified here.
- **App tools.** `composio_execute`, tool packs and MCP-out tools are not offered to a key (D12). A client has connectors of its own.
- **MCP resources, prompts, sampling and elicitation.** Tools only.
- **A server-sent stream.** Each call is one request and one JSON answer.
- **Automatos Go.** It draws none of this.

---

## 5. Design

### 5.1 The route (Wave 1)

`POST /api/v1/mcp`. Streamable HTTP, POST only, a JSON answer, no session id and no stream. A client's GET for a stream is answered 405, which the transport allows a server that has none.

- **The protocol code is PRD-245's.** `services/session_tools_rpc.py` takes a caller rather than a session's context, and both routes use it. The session route's behaviour does not change, and its tests are the proof.
- **The protocol version.** `initialize` answers the version the client asked for when it is one of the five the wire speaks (`2025-11-25` back to `2024-10-07`), and `2025-11-25` otherwise.
- **No new dependency (D11).** The adapters that exist turn routes into tools, and the tools here are not routes (D4). A general MCP library would be a third implementation of a protocol this repository already speaks twice.
- **One setting, off by default (D10):** `MCP_SERVER_ENABLED`. Off, the route answers 404, as the session route does when its flag is off.
- **Limits.** The key's own requests and tokens a minute apply, as on every keyed route: a key over either is refused. Each `tools/call` after a request's first is counted against the requests a minute again, so a batch cannot multiply the limit. A read's own model calls (§5.4) are the workspace's usage and are not added to the key's tokens, which count the work a key starts (PRD-274). A bound on calls running at once applies as well (`MCP_SERVER_CONCURRENCY`), as `SESSION_TOOL_CONCURRENCY` does for sessions, and one key holds at most half of those slots (never fewer than one), so one client cannot take the route from the others.
- **Bounds on a request.** The body is counted as it arrives and refused past 1 MiB (413), whether its length was declared or not. A batch carries at most 20 messages. A read's arguments are at most 8,000 characters of JSON. A write carries what it writes (a document's text, a Playbook's steps, an agent's persona), so an offered action that is not a read may be sent up to 200,000 characters (wave 2); the route's own tools and every other name keep the read's bound. The name `run_action` is given must be shaped like an action's name. Each is refused before anything runs.
- **No list of allowed addresses (corrected).** The first draft said a key's allowed addresses are honoured. A key has none to honour: minting refuses a list, because no keyed route enforces one (`api/api_keys.py`).

### 5.2 Who may call (Wave 1)

A server key that lists the scope `mcp:connect` (D6). A publishable key is refused, as on every keyed route. A person's session token is refused: this is not a second way into Studio (`core/auth/server_key_gate.server_key_only`). A request with no token is answered 401, and any other token 403.

No key that exists today lists `mcp:connect`, so no key gains anything when this ships.

**Scopes follow the catalogue (D7).** An action's scope is its category and whether it reads or writes: `<category>:read` for a read, `<category>:write` for anything else. Where a scope of that name exists (`documents:read`, `agents:read`, `missions:read`, `playbooks:read`, `tasks:read`, `tasks:write`, `memory:read`, `memory:write`, `documents:write`) it is the same scope. The scope list is built from the registry's categories, and a test fails when a category has no scopes.

**Two cases the rule does not settle.** Each was settled before its category opened.

- *The same word, another meaning.* `reports:write` exists and means reporting an agent's reply in the key's own chat. The registry's `reports` category is agents' reports. Giving both one scope would widen a key that holds it. **Settled in wave 3:** the category takes a word of its own, so its reads are under `agent_reports:read`. The words are a closed list in the action list's file (`ITS_OWN_WORD`), held by its test, and no action is under a scope that begins `reports:`.
- *Another word, the same meaning.* `data:query` already grants `platform_query_data` to a widget key, and the category rule would name it `database:read`. `playbooks:execute` and `missions:execute` already name starting a run, and the rule would put those actions under `playbooks:write` and `missions:write` with create, edit and delete. Recommended: where a scope already grants exactly that action, the action keeps that scope.
  - **Settled for Playbooks in wave 2.** A key already starts a Playbook's run with `playbooks:execute` on its REST route (PRD-274), so `platform_execute_playbook` keeps that scope, and `playbooks:write` is making, changing and deleting a Playbook. The exceptions are a closed list in the action list's file (`KEEPS_ITS_SCOPE`), held by its test.
  - **Missions follow the rule.** No keyed route grants `missions:execute` to a key today, so no scope "already grants exactly that action": every Mission write is under `missions:write`.
  - **`data:query` stays the widget's.** `platform_query_data` runs SQL on every database the workspace connected, and a server key carries no list of which it may reach, so the action is not offered to a server key at all (§5.7, `past-a-keys-reads`). No `database` scope is named.

`records:read` and `records:write` are not such a case. They reach only the records of the module a key was minted for, over the records routes, which refuse every other key. The `modules` category's actions are not offered over MCP either (§5.7, `a-modules-own-key`): this route is no wider than those.

A key with `mcp:connect` and nothing else is offered nothing.

### 5.3 What a client is offered (Wave 1)

The tools are the platform actions (D4), under the names the registry gives them (D13).

`tools/list` answers:

- the **promoted** actions the key's scopes allow, each as a tool of its own;
- `find_action`: search the catalogue by words, and get back the names and schemas the key may use;
- `run_action`: run one by name, through the PRD-64 dispatcher.

`find_action` and `run_action` are the search and the dispatcher Auto already has (§2), narrowed to the key's scopes, as the widget's dispatcher is narrowed to its key's (`core/security/widget_scopes.narrowed_dispatcher`). Auto's own `platform_find_tools` is not offered: it does not know a key's scopes.

That is how Auto is offered the same catalogue, and for the same reason: listing every schema on every turn is expensive. PRD-295 measured about 13,000 schema tokens for a wide tool list against about 1,000 to 1,500 for a short one. A client that wants every action its key may call listed instead adds `?tools=all` to the address (D8). The choice is made in the address, so it is per client and the key does not change.

- **The list is stable.** For one key with one set of scopes the tools, their order and their text do not vary between calls, as PRD-245 requires for the prompt cache.
- **What the workspace is not shown is left out.** A category the workspace's own agents are not shown (Socials while it is off, an app that is not connected, the modules' tools while no module is on: `modules/tools/discovery/hidden_categories.py`) is neither listed nor found for its key.
- **The search reads the whole ranking.** `find_action` ranks the whole catalogue and then keeps what the key may call, so a match is not lost behind actions the key cannot use.
- **Hints come from the registry.** A read action is marked read-only, a destructive one destructive. A test checks every offered tool carries its hint, so none is set by hand.
- **Not offered, ever:** an action for admins or for the super admin (D9), and anything on the exclusion list (§5.7).

### 5.4 How a call runs (Waves 1 to 3)

Through `UnifiedToolExecutor.execute_tool` and the `platform_execute` dispatcher, as a session's call does. No second path.

A key's call is marked as a key's, the way a widget's turn is marked (`core/security/surface.py`: `SERVER_KEY`, beside `WIDGET`). That mark sets four rules. Rules 1 to 3 are built and tested in the floor below; rule 4 is built with the route:

1. **Never an admin's.** The admin gate refuses, including when the workspace is on full autonomy. That dial is an owner's grant to their own agents. It is not a grant to a key.
2. **Never an instruction that counts as approval.** A key's call carries no conversation and no driving person.
3. **The dial never skips a confirmation for a key.**
4. **It is recorded as the key's.** A call's row in the tool log (`tool_execution_logs`) names the key and the action it ran, under a source of its own (`server_key`). It names no person and no agent, and the reads that learn from the agents' calls or measure them leave it out (`modules/tools/execution/telemetry.py`, `services/mcp_server/runner.py`). No column and no migration was needed. A ticket a key files carries `created_by_type = api_key`, as PRD-274 does today; filing one over this route is wave 2.

**The floor (built first, before the route).** Until a category is opened on purpose, a server key's turn is treated at least as strictly as a public widget visitor's. `keyed_turn()` is true for both, and the readers of the widget's mark were sorted one by one:

| What | On a server key's turn |
|---|---|
| Standing | Nobody's: no driving person, never an admin or a super admin, never autonomous, no bypass for a system agent, and no instruction that approves a card or a Mission |
| What it may call | Only what its key's scopes grant, judged on the resolved action before the policy gate (`core/security/server_key_scopes.py`). The list is empty until the route supplies it, so every call is refused |
| What a handler shows | What it shows a visitor: a status in place of contents, counts in place of names |
| The prompt of an agent run on it | A visitor's: none of the owner's memory, rules, skills, plugins, connected apps or onboarding |
| Documents and the graph | Only what no team limits and no person keeps (`reads_only_the_shared()`), on every read path a room's turn is narrowed on |
| The memory tool the tool loop runs itself | Refused |
| Work it starts that runs later | Carries the key's mark and scopes on its config and runs under them again. It is nobody's then as well, is never handed to a Claude Code session, and stores no memory |

The widget's own scope map, team lock and agent lock are left as they are: they belong to a widget key.

Opening a category means replacing the visitor's view with the key's view for that category's data, with a test. A key that holds `tasks:read` reads its tickets; it does not read a visitor's summary of them.

**Later work (decided by the owner, 11 Dec 2026: the same as REST).** A Playbook a key starts through the REST route runs as a trigger's run does: it is recorded as started by a key (`triggered_by = api_key`, `services/playbook_given.py`), its details are not read as the owner's words, and its steps run as the workspace's own agents, with no surface mark. Wave 1's floor ran work started over MCP under the key's mark again. From wave 2, work a key starts over MCP follows the REST rule:

- **It runs as the workspace's own.** A ticket's run, a Playbook's run and a Mission's tasks carry no mark: `stamp_origin` stamps none on a server key's turn, and a task the turn starts for later work is started with none (`core/security/surface.as_the_workspaces_own`). A widget turn's later work keeps its mark, as before.
- **It is recorded as started by the key.** A ticket carries `created_by_type = api_key`, a Playbook's run `triggered_by = api_key` and the key in its metadata, as on REST. The turn names its key for that (`server_key_principal`).
- **What the key gave it is never read as the owner's words.**
- **What the key itself may set stays held.** A key sets none of the owner's settings on a Mission (its cost ceiling, auto-approve), and what runs on the key's own turn is still treated as a visitor's is.

So a key that may start work can have the workspace's agents do what those agents can do, exactly as a key holding `tasks:write` or `playbooks:execute` already can over REST. Where it also holds the read scope it reads the result, so such a key can learn what those agents can read. The floor's row "Work it starts that runs later" in the table above described wave 1.

**What a key reads.** A key has no person, so it reads only what no team limits and nothing private to a person. PRD-274 set that rule for documents (`services/document_key_access.py`) and memory. Each category opened in this PRD states the rule for its own data and has a test for it. This is where the work of "wide" is: not in offering a tool, but in proving what it returns to a caller with no person.

**What each category's key reads (wave 1, as built).** Seven categories are open: 24 read actions and no write. A widget's turn is not changed by any of them. A key without a category's scope is refused by the gate, and the handler behind the gate would still answer it the visitor's view.

| Scope | Actions | A key holding it reads | Not in the answer |
|---|---|---|---|
| `tasks:read` | `platform_board_snapshot`, `platform_board_summary`, `platform_get_task`, `platform_list_tasks` | The board as `GET /api/v1/tasks` and `GET /api/v1/tasks/{id}` give it to the key. A ticket carries no team, so this is every ticket of the workspace | A ticket's files, without `deliverables:read` as well |
| `agents:read` | `platform_fleet_status`, `platform_get_agent`, `platform_get_agent_heartbeat`, `platform_list_agents`, `platform_recommend_agent` | The workspace's agents as the owner's tools show them: model settings, tags, tools, the heartbeat as set, the first 200 characters of the persona, and the fleet's line for each | A session agent's working directory, which is a folder on a person's computer. What an agent is working on, unless the key also reads that work's category (`tasks:read` for a ticket, `missions:read` for a Mission's step). The ids of an agent's open questions: the fleet gives their count. What an agent's work cost, without the scope the cost actions open (`analytics:read`, opened in wave 3). A CLI host's name: hosts are read by number and whether each is online |
| `playbooks:read` | `platform_get_playbook`, `platform_get_playbook_execution`, `platform_list_playbooks` | Playbooks as the owner's tools show them (steps, inputs, tags, timers) and their runs: status, final output, each step's preview, one step's whole output from its stored log, and why a run stopped | A run's card number, and finding a run by it, without `tasks:read` as well |
| `missions:read` | `platform_get_mission`, `platform_list_missions` | A Mission's goal, state and dates, the plan's steps and their order, and each step's state, agent, result and error | Who started it, its settings and the chat it reports to, and a replan's notes. Its cards' numbers, and naming a Mission by a number or a card's title, without `tasks:read` as well |
| `documents:read` | `platform_get_brand_kit`, `platform_get_template_schema`, `platform_list_documents`, `platform_list_templates`, `platform_read_document`, `platform_search_documents` | The documents no team limits and no person keeps, which is the rule `GET /api/documents` holds a key to, and the templates and the brand kit | A team's documents and a person's. The board's finished tickets (`scope: "past_work"`), without `tasks:read` as well |
| `deliverables:read` | `platform_get_deliverable`, `platform_list_deliverables` | The workspace's Deliverables as every member's Deliverables page lists them, each with its text on request and what made it, by kind | A link to the file: those are app routes behind sign-in. The id of what made it, except a card's for a key that also holds `tasks:read` |
| `memory:read` | `platform_browse_memories`, `platform_search_memory` | What `GET /api/memory` gives the key: the workspace's own tier, less every fact an audience limits and every fact private to a person, at most 200 to a page | An agent's tier, an end user's, and anything private to a person. A person's standing rules are not looked up for a key; a rule its person shared with the workspace's tier is read with that tier, as `GET /api/memory` gives it |

Two of these categories' reads are not offered, and each keeps its scope for later: `platform_wait_for_task` (it holds the call, and one of the route's slots, for up to a minute and a half, and its "still running" answer promises a report only an agent's chat receives) and `platform_get_memory_stats` (it samples every tier, and no keyed route gives counts). Wave 1 also left out `platform_grep_documents` and `platform_render_preview`; wave 3 offers the first and excludes the second (below).

- **A scope opens its own category and nothing of another's.** A card's number and title are the board's, a card's files are Deliverables, finished tickets are the board's, and the fleet names work only where the key reads that work and gives cost only where it reads cost. Each is tested with a key that holds one scope and not the other.
- **A question a run stopped on is the run's own record (D14).** A Playbook run or a Mission's step that stopped to ask the owner keeps its question in its error and in the output of the step that asked, and a key that reads the run reads it there. Studio shows a run and its steps to every member of the workspace, every workspace role reads Questions (PRD-292), and a Playbook run's card already carries the same words for a key holding `tasks:read`. Reading a question is not answering it: no key answers one (D3).
- **A key's read runs as a call that may only read.** Every call a key can make in wave 1 is a read, and it runs under `core/read_only_call.py`, as a check-in's reads do (PRD-268). So `platform_read_document` writes no copy of a spreadsheet into the workspace's files, `platform_search_documents` does not stamp the documents as read, and a search for an action leaves no tool-gap row. What a call does write is its row in the tool log.
- **What a read still spends.** `platform_search_documents` makes an embedding call and a rerank, and a model call as well while `RAG_QUERY_ENHANCEMENT_ENABLED` is on. `platform_search_memory`, and `platform_browse_memories` with a query, make an embedding call. `platform_recommend_agent` makes one when the workspace's agents carry embeddings. `platform_get_deliverable` with its text reads the file through the workspace worker, and `platform_get_playbook_execution` with `step` reads that step's stored log. The key's requests a minute and the bound on a call's arguments (§5.1) limit all of them. Their model calls are the workspace's usage and are not counted against the key's tokens a minute.
- **A record's own words are read as written.** An agent's persona preview and its heartbeat's prompt and checklist, a Playbook step's prompt preview, and the error a run or a step stopped on are the owner's and the agents' own text. A key that holds the category's scope reads them as they are stored. An owner who gives a key `agents:read` or `playbooks:read` gives it those words.
- **The fleet is on a REST route as well** (`GET /api/v1/fleet`, PRD-228, for a key holding `tasks:read`). Over MCP the fleet is an agents read: it needs `agents:read`, and it names an agent's ticket only for a key that holds `tasks:read` too.

**What each category's key writes (wave 2, as built).** Six of the seven categories gain 31 writes; Deliverables has no write action. Three rules hold in all of them:

- **W1, by scope.** A write scope lets the key change that category's records, the instructions they carry included (an agent's persona, a Playbook step's prompt). Every call is recorded as the key's: its row in the tool log, and the key's name (`sdk:<key id>`) wherever the record itself says who made or changed it.
- **W2, never the owner's settings.** How far an agent or a run acts on its own, what it may use, run or read, what it may spend, whether a person checks it, and where it reports are the owner's. A field that sets one is refused by name, in the same sentence every time, and nothing is changed.
- **W3, a person for what cannot be undone and for what runs on a timer.** Each category's delete, a heartbeat's configuration and a Playbook's timer wait for a person (§5.5). A Mission plan a key made or changed is approved by a person.

| Scope | Actions | A key holding it | Never |
|---|---|---|---|
| `tasks:write` | `platform_assign_task`, `platform_create_task`, `platform_update_task`, `platform_update_task_status` | Files the ticket `POST /api/v1/tasks` files, through that route's own code: filed by the key (`created_by_type = api_key`), due by its priority, tagged for a module's key, with no operator's consent recorded, so it meets the workspace's approval policy. May file a card that carries an action for a person to approve (`publish_blog`, `create_blog`): it starts in Review, and nothing runs before the person's click. Words, re-prioritises, tags and notes any card; gives a card to an active agent; moves cards between Inbox, Assigned, In progress and Blocked; cancels and closes any card. An edit is checked whole before the card is given to an agent, so a refused edit changes nothing | Done, which is a person's approval. Moving on, sending back, re-briefing or giving away a card in Review or Done. Releasing a Blocked card that waits for a person, or one someone else stopped. Reopening a cancelled or closed card, its own cancel included. Taking a person's review off a card. `auto_approve` and `sla_deadline` on a new ticket. A tag only the module host gives (`module:<id>`, `module-install`) |
| `agents:write` | `platform_assign_skill_to_agent`, `platform_configure_agent_heartbeat` (waits), `platform_create_agent`, `platform_delete_agent` (waits), `platform_unassign_skill_from_agent`, `platform_update_agent` | Makes and changes the workspace's agents: name, description, persona, job title, tags, and the model and temperature by the checks each handler already makes. Gives a skill that is instructions alone, takes any skill away, and may stop an agent. A heartbeat's timer, prompt and checklist, once a person says yes | Auto and the platform's own agents. An agent's team and who it reports to. Making a session agent, or changing one's runtime, CLI or model. Setting an agent active again. Another agent's name. A heartbeat's `auto_act`, `proactive_level` and `notification_channel`. A skill that brings tools or scripts. A plugin: `platform_assign_plugin_to_agent` is not offered |
| `playbooks:write` | `platform_add_playbook_step`, `platform_create_playbook`, `platform_delete_playbook` (waits), `platform_delete_playbook_step`, `platform_schedule_playbook` (waits), `platform_update_playbook`, `platform_update_playbook_step` | Makes and renames the workspace's own Playbooks and sets their description, tags and inputs. Adds, edits, moves and removes steps, up to 30 steps and 20,000 characters a prompt, with the workspace's own agents. On a Playbook with a review step it adds and moves steps only after the last review. May add a review gate, or the owner's check on every run. A timer that fires at most once an hour, once a person says yes | A system Playbook, a Marketplace listing or another workspace's: each answers as one that is not there. `execution_config` and `schedule_config` on an update. `wait_for_me: false`. Changing, moving or deleting a step that is a review, or one that runs a command or a session on a computer. An add or a move that changes which steps run before a review, or their order. Auto, a platform agent or a session agent on a step |
| `playbooks:execute` | `platform_execute_playbook` | Starts a run as its REST route does, through that route's own code and of the Playbooks that route runs: `triggered_by = api_key`, counted against the key's limits, launched as the workspace's own | `wait_for_me: false`. The run's card number, without `tasks:read` as well |
| `missions:write` | `platform_cancel_mission`, `platform_create_mission`, `platform_pause_mission`, `platform_replan_mission`, `platform_resume_mission`, `platform_update_mission_plan` | Starts a Mission recorded as the key's, planned by the workspace's own planner. Edits the steps of one that waits for approval, runs or is paused: a step is named by its id or its sequence number, and the edit may change its agent, role, title and description. Asks for a failed one to be replanned; pauses, resumes a paused one, and cancels | Approving a plan: a plan a key made or changed always waits for a person, whatever the approval policy or the autonomy dial says, and a plan a person had approved waits again once a key edits it. The owner's settings on a Mission (its limits, approval, tools and apps, where it reports, its staffing). Any other key in a step's edit, an agent pinned to a step included: the whole call is refused. Resuming, editing or replanning one that waits on a person: its plan's approval, a step's check or question, or a budget only the owner raises. A second Mission with much the same goal as one this key started that still waits: it is refused, naming that Mission by its id (a person's waiting Mission is never compared or named) |
| `documents:write` | `platform_create_template`, `platform_delete_document` (waits), `platform_reprocess_document`, `platform_update_template`, `platform_upload_document` | Uploads the text sent in the call, under a file name of at most 255 characters, naming the key as its uploader. Rebuilds a document's chunks from its stored source. Makes and changes document templates: one it makes is tagged as the key's, and one it changes keeps its maker's tag and gains the key's (`changed-by:`), which no key writes itself | A document a team limits or a person keeps: each answers as one that does not exist. Fetching an address or reading a file to upload. A template image read from the workspace's files: a key's image is the brand's logo, a web address or inline data |
| `memory:write` | `platform_delete_memory` (waits), `platform_store_memory` | Stores a fact of at most 10,000 characters in the workspace's shared tier, recorded as written by the key and recalled as stored through an API key, never as the owner's words | A person's private tier, a pin, an `importance` (the owner's choice of what weighs more in recall), and a provenance that says a person said it or the platform checked it. An `evidence_uri` longer than 2,048 characters. Deleting anything but a shared memory the key reads; never a person's standing rule, shared or private |

- **Later work is the workspace's own, and recorded as started by the key** (the rule above, decided by the owner). Only the line that starts the work is taken off the key's turn (`as_the_workspaces_own`): a ticket's dispatch and run, a Playbook's run and its timer's registration, a Mission's planner, a document's ingestion.
- **What a key sends is never read as the owner's words.** A Mission's goal and steps, a replan's notes, a ticket's note and a stored memory are each labelled as a key's request on record.
- **A write is kept only when it succeeded.** A key's call runs on a session of its own. The route commits it when the action answered success or raised its approval, and rolls anything else back (`services/mcp_server/runner.py`).
- **The agents' reporting lines do not judge a key's call.** The hierarchy check (PRD-140) decides by the agent that acts, and a key's call has none. On a key's turn it is decided by the target instead: an agent of the key's workspace that is not protected, a Playbook the workspace owns, a ticket of the workspace. Nobody's standing is lent to the key.
- **A write's arguments are bounded** (`MAX_WRITE_ARGUMENTS_CHARS`, `services/mcp_server/caller.py`), and each category bounds what it stores where its handler bounded nothing.
- **The rule and the tool read the same record.** On a key's turn each card, Playbook and step a call names is read once, in a form that reads one way only: a card by the board's number or bare digits (in `task_id`, each entry of `task_ids` and a new ticket's parent), a Playbook by a whole number or digits alone, a step by a whole number. The tool is given the record the rule judged. A reference that reads no record of the workspace answers as one that is not there, one such entry in a list refuses the whole call, and nothing is changed. A field sent as null is not sent.
- **A failure names no internals.** Where a store or a tool fails unexpectedly on a key's call, the key is answered a fixed sentence and the detail goes to the log.
- **What memory keeps of a Mission a key started says so.** Its summary, a step that failed for good and a step that passed after retries open by saying a server key asked for the Mission, and carry the key as their writer, so they are recalled as stored through a key.
- **Three changes reach every caller, not only a key.** `platform_reprocess_document` now rebuilds a document in place, as `POST /api/documents/{id}/reprocess` does, and refuses one that is being processed (it claims the document in one statement, so of two calls at once one rebuilds); before, it made a second document. `platform_delete_document` commits its delete. A Mission that runs or is paused may go back to waiting for approval, which the state machine did not allow.
- **Held back.** `platform_assign_plugin_to_agent` keeps its scope and is offered to no key: a plugin brings commands, hooks, agents and skills with scripts.

**What each category's key reads (wave 3, first part, as built).** 52 more reads: 51 in 15 new scopes, and `platform_grep_documents` under `documents:read`. No write is added. Five rules hold in all of them:

- **R1, stored failure text is never given.** What a renderer, a channel, a store, a run or an outside service raised, and the platform stored, is read by a key as one fixed sentence that says it failed.
- **R2, an agent's name is the agents category's.** These reads give an agent's id. They give its name and its type only to a key that also holds `agents:read`. A ticket's row names its agent under `tasks:read`, as wave 1 built it.
- **R3, no person is named.** Who made, approved, reviewed or enabled something is left out, and so are a person's words in a record's history: the history says what was decided and when.
- **R4, a count counts what the key reads.** A document count covers the documents no team limits and no person keeps.
- **R5, a stored setting is read in its documented shape.** A name or a value the shape does not document is left out.

| Scope | Actions | A key holding it reads | Not in the answer |
|---|---|---|---|
| `analytics:read` | `platform_get_agent_ranking`, `platform_get_bottlenecks`, `platform_get_completion_time`, `platform_get_cost_breakdown`, `platform_get_cost_per_execution`, `platform_get_efficiency_score`, `platform_get_error_rates`, `platform_get_llm_usage`, `platform_get_peak_hours`, `platform_get_predictive_alerts`, `platform_get_queue_depth`, `platform_get_sla_compliance`, `platform_get_success_rate`, `platform_workspace_stats` | The workspace's usage and run numbers as the owner's tools give them: model calls and tokens by model and provider, cost by model, agent id or day, success and completion rates, the queue, peak hours, the threshold checks and alerts, and the agent ranking. The fleet's cost line (wave 1) opens with this scope | An agent's name or type, without `agents:read` as well: the ranking gives ids and numbers and is ordered by a number, and the error rates are one overall figure. A run's id. In the document count, a team's or a person's documents |
| `graph:read` | `platform_graph_impact`, `platform_graph_neighbors`, `platform_graph_path`, `platform_graph_stats`, `platform_query_graph` | The Knowledge Graph that the documents the key reads drew: a walk from a question, a concept's neighbours, what a change reaches, the shortest path between two concepts, and the counts of that view | Anything a team's or a person's document drew. What the platform drew itself (the roster, the blueprints, the database schema, the connected apps): each is another category's record. The whole graph's totals and its community count; a god node's count is taken from the view |
| `codegraph:read` | `platform_codegraph_architecture`, `platform_codegraph_call_graph`, `platform_codegraph_dependencies`, `platform_codegraph_get_symbol`, `platform_codegraph_list_projects`, `platform_codegraph_search` | The workspace's indexed code: its projects, a symbol with its code, a search by name or by meaning, a call graph, dependencies and a project's overview | The address a project's code was fetched from. Another workspace's project of the same name |
| `documents:read` | `platform_grep_documents` (one more) | Pattern matches over the stored text of the documents the key reads, each with its document, its position and a snippet. The pattern is at most 500 characters, matching stops after 2 seconds (the `regex` package's timeout, decided by the owner on 11 Dec 2026) and at most 5,000 chunks are scanned | A team's or a person's document, also when it is named by its id |
| `governance:read` | `platform_get_blueprint`, `platform_list_blueprints`, `platform_validate_agent` | The workspace's blueprints, each with its rules as stored, and whether one of its agents passes one: what it fails and what it is warned of | The checked agent's name, without `agents:read` as well. `platform_check_budget` keeps its scope and is not offered: it gives a Mission's cost ceiling, which `missions:read` withholds |
| `settings:read` | `platform_get_auto_reporting_prefs`, `platform_get_autonomy_level` | The autonomy dial as it is set, and the reporting setting: on or off, the channels, the digest's frequency and time, the quiet hours, and each route to a destination the shape names | Reading the dial never makes it apply to the key. Any stored name or value the reporting setting's shape does not document |
| `configuration:read` | `platform_get_power_mode` | The workspace's default power mode, where it comes from and the valid modes | |
| `discovery:read` | `platform_list_datasources`, `platform_list_llms` | The models the workspace can call now, as the model picker lists them (at most 50, with who pays, the price and the abilities), and file counts, sizes and chunk totals by file type for the documents the key reads | A model key's value: only whether one is present, and a workspace key its provider refused is named by the label its owner gave it. The connected databases, which are not queried on a key's turn |
| `workspace:read` | `platform_get_workspace_info`, `platform_list_workspace_plugins`, `platform_list_workspace_skills` | The workspace's id, name, plan, age and counts, and the plugins and skills it enabled, each with a 200-character description | Who enabled each. A skill's text. In the document count, a team's or a person's documents |
| `scheduling:read` | `platform_get_schedule`, `platform_list_scheduled_tasks` | The scheduled tasks as Command Center lists them: what each does, its ticket's title, priority and tags, its schedule and its run counts, one page with the total. The calendar's scheduled tasks | Who made a task. The text a failed run stored (R1). An agent's name, and a filter by one, without `agents:read` as well. A calendar entry of another kind without that kind's scope: an agent's routine needs `agents:read`, a Playbook's timer `playbooks:read`, a Mission's deadline `missions:read`, a ticket's deadline `tasks:read` and a social post `socials:read`. A person's follow-ups and a room's tasks |
| `blog:read` | `platform_get_blog_post`, `platform_list_blog_posts` | The workspace's blog posts as rows, and one post whole by id or slug, drafts included | An author and a reviewer |
| `socials:read` | `platform_get_social_history`, `platform_get_social_plan`, `platform_get_social_plan_slots`, `platform_get_social_post`, `platform_list_social_posts` | A post whole (copy, media, channels with their receipts, status, times), the posts as rows, what went out, a plan with its content bank, and a line for each of a plan's slots | Who made or approved a post or a plan. A person's words in a post's history (R3). An agent's name and comment, without `agents:read` as well. The stored text of a render, a preview, a slot's AI options or a publish that failed (R1), in the post, in its history and in the plan's slot lines |
| `marketplace:read` | `platform_browse_marketplace_plugins`, `platform_browse_marketplace_skills`, `platform_search_packages` | The Marketplace's approved plugins and active skills, each marked by the key's own workspace's switch, and the curated packages that match the signals sent | A listing that is pending, rejected or inactive. A skill's text. Another workspace's switch. `platform_browse_marketplace_agents` is opened with `platform_install_marketplace_agent`, the action its listing is for |
| `skills:read` | `platform_get_skill_content` | The text of a skill the workspace owns, or of a Marketplace skill it switched on | Another workspace's skill, which answers as not found. A Marketplace skill the workspace has not switched on |
| `channels:read` | `platform_list_channels` | The workspace's channel connections: platform, status, mode, when each was last verified, its default agent's id and its message count | A channel's configuration, its inbound address and who set its credentials. The stored text of its last error (R1) |
| `shopify:read` | `platform_shopify_sync_status` | The last catalogue sync's status, counts and times. The action is listed only for a workspace with a store | A failed sync's stored text (R1). The store's bulk operation id and the file's size |

- **A read that would write does not.** A key's read still runs as a call that may only read (wave 1). So `platform_search_packages` does not stamp an onboarding offer and a code graph read writes no query-log row.
- **What a read still spends.** `platform_codegraph_search` by meaning makes one embedding call. `platform_get_blog_post` reads the post's text through the workspace worker. The graph reads and `platform_grep_documents` make no model call.
- **What is not bounded.** The graph reads' `depth`, `max_depth` and `token_budget`, and the file list of `platform_codegraph_architecture`, have no upper bound; they cost processor time and answer size, not a model call. A caller cannot read past the first page of scheduled tasks, as before this wave.
- **Three reads keep their scope for later, and two scopes are not named yet.** `platform_load_skill` gives a Marketplace skill's text whether or not the workspace switched it on, which `platform_get_skill_content` refuses. `platform_get_widget_config` gives the widget's settings with the places its callbacks go. `platform_get_intake_status` gives an intake scan's stored notes whole, and R1 has no sentence for them yet. The last two were the only reads of `widgets:read` and `onboarding:read`, so neither scope is given to a key until it opens something.
- **Four actions are excluded as plumbing.** `platform_field_inject`, `platform_field_query` and `platform_field_stability` work on a running Mission's shared field, its agents' own working memory, and a key's call has no Mission run. `platform_render_preview` draws into a ticket session's folder, and a key's call has no session.
- **A hidden category is hidden at the list.** `platform_shopify_sync_status` is not listed or found for a workspace with no store; called by its name there, it answers that no sync has run.
- **The key screen names the new scopes by itself.** Its route builds the choices from the scopes core gives a key (§5.8), so the 15 scopes appear grouped by category, and "Read everything" includes each.

**What a key reaches in wave 3's second part (first half, as built).** 28 more actions, decided by the owner on 11 Dec 2026 (D18 to D20), in five groups: the workspace's volume (8), the coding sandboxes (6), outside calls (7), people (5) and reaching the owner (2). 13 are reads and 15 are writes. They open 16 new scopes, and `platform_get_activity_feed` is one more read under `analytics:read`. 19 of them wait for a person on every call a key makes (marked "waits" below; §5.5). R1 to R5 hold here as in the first part.

| Scope | Actions | A key holding it | Not in the answer, and never |
|---|---|---|---|
| `workspace_files:read` | `workspace_grep` (waits), `workspace_list_dir` (waits), `workspace_read_file` (waits) | Once a person says yes: one file of its workspace read by a path relative to the workspace root, one folder listed (the root by default), or the workspace's files searched for a pattern of at most 500 characters, up to 200 matches | An absolute path, a step out with `..`, and a file the worker keeps to itself (`.ssh`, `.gitconfig`, `.aws`, `.gcp`, the workspace's metadata file, `.canvas`, a task's environment file): each is refused before anyone is asked. A path the install serves from another workspace's folder. A search's matches in a file the worker keeps to itself: they are taken out of the answer and its count |
| `workspace_files:write` | `workspace_get_public_url` (waits), `workspace_write_file` (waits) | Once a person says yes: one file written in its workspace, replacing a file already there, and listed as a Deliverable whose source is the key and no agent when it is a kind of file the platform lists; one image of the workspace (`.png`, `.jpg`, `.jpeg`, `.gif` or `.webp`) published at a public link | A write outside the workspace or over a file the worker keeps to itself. A write whose request is 1 MiB or more. Any file but an image made public |
| `workspace_exec:write` | `workspace_exec` (waits) | Once a person says yes: one command run in its workspace, in the folder it names (relative to the root) or the first repository folder under `repos/`, stopped after at most 300 seconds | A command over 1,000 characters or of more than one line. One holding any of the characters `$ * ? [ \ { }` or a backtick, which the shell expands. A word that names an absolute path, a step out with `..`, a file the worker keeps to itself or a `file:` address. Each is refused before anyone is asked |
| `workspace_git:write` | `workspace_git` (waits) | Once a person says yes: one of the 14 git operations the worker runs (clone, status, diff, add, commit, push, pull, log, branch, checkout, stash, show, blame, fetch) in its workspace, with the workspace's own git connection; a clone goes into a folder under `repos/` | Arguments over 500 characters or of more than one line. Any of `;`, `&`, `<`, `>`, `$`, a vertical bar or a backtick, which start another command. Any of git's options `-c`, `--config`, `--config-env`, `--upload-pack`, `--receive-pack`, `--exec`, `--output`, `--no-index`, `--git-dir` and `--work-tree`, as a word or the start of one, read through quotes and escapes as the shell reads them. A path outside the workspace. A clone of anything but an `https` address, with no user name or password, that the install may reach |
| `workspace_render:write` | `workspace_html_to_png` (waits) | Once a person says yes: an `.html` or `.htm` page of its workspace (by its path or its `file://` address), or a web page the install may reach, drawn into a PNG in its workspace at up to 4,096 pixels a side, and listed as a Deliverable whose source is the key | A page of another workspace's folder. An address the install may not reach |
| `coding_sandbox:read` | `sandbox_list` (waits), `sandbox_read_artifacts` (waits), `sandbox_sync_repo` (waits) | Once a person says yes: the sandbox sessions this key started, active ones or every one; up to 20 files of one of them, each path relative and at most 512 characters, the contents inside the outside-text mark; the session's repository cloned onto its branches, with a short-lived git grant for that session alone | Another session: one an agent, a person or another key started, another workspace's, or one that does not exist, each answered the same way, as not found. A sync for a session with no repository and git connection bound, or onto a branch outside the session's prefix. A `base_ref` or `branch_name` that is not a plain git ref: letters, digits, `.`, `_`, `/` and `-` only, at most 255 characters, never starting with `-` and never holding `..` |
| `coding_sandbox:write` | `sandbox_create` (waits), `sandbox_destroy` (waits), `sandbox_exec` (waits) | Once a person says yes: a new coding sandbox for one of its workspace's tickets, from an image the install allows, optionally with a repository and a git connection of its own workspace, recorded as the key's; one command, as a list of words and never a shell string, run in a session it started; a session it started ended, its git grants revoked | A ticket that is not its workspace's. An image the install does not allow. A git connection of another workspace. A command longer than 2,000 characters as a shell would quote it, or a time limit over the sandbox's own. Any session but its own (as above). A session that is no longer active |
| `web:read` | `platform_web_fetch`, `platform_web_search` | On the call, inside its requests a minute: one public page fetched through the install, with every string the site sent (its title, text, brand, the content type its server gave, the address its redirects ended on and the address itself) inside the outside-text mark; a web search through the install's search engine, its results inside one mark. Each answer names its source as the web. A search may spend the workspace's credits | An address the platform's outbound check refuses (a private, local, link-local or metadata address, a host on the deny list, a scheme it does not fetch), on every hop and before any request is sent. A site's or an engine's own words when a call fails (below) |
| `onboarding:read` | `platform_get_intake_status` | One business site scan of its workspace by its id: its stage, domain, archetype, the company name it found and its page counts | The scan's stored notes and its quality list. A failed scan's reason: one fixed sentence (R1). Another workspace's scan, which answers as one that does not exist |
| `onboarding:write` | `platform_scan_business_site` (waits) | Once a person says yes: a scan of a business's site, which spends the install's crawler credits; the pipeline it starts runs as the workspace's own later work | A domain that is not a well-formed public host name (an address written as numbers, a port, a path, a name with no dot such as `localhost`). A name that leads to a local or private address or is on the deny list. A scan on an install with no crawler set up. Each is refused before anyone is asked |
| `codegraph:write` | `platform_codegraph_index` (waits), `platform_codegraph_reindex` (waits), `platform_codegraph_set_auto_reindex` (waits) | Once a person says yes: a repository indexed under a new project name, with the install's own git connection and the embedding model; one of its workspace's GitHub projects indexed again; indexing on every push switched on or off, given as true or false | An address off the code graph's own check (`https` on GitHub, GitLab or Bitbucket, no credentials, no git option) or a branch it refuses. A project name the workspace already uses, for an index. A project of another workspace, which answers as not found; one not indexed from GitHub; a reindex while it is being indexed. A project's stored address, on a card or in an answer. A failed run's words: one fixed sentence |
| `team:read` | `platform_list_members` | The workspace's active members, each with its membership id, name, email, role and joining date. This is the one place a key is given a person's email (D20) | The platform's own account id. Members who have left, and another workspace's. A failed listing's words: one fixed sentence |
| `team:write` | `platform_remove_member` (waits) | Once a person says yes: one member's membership of this workspace ended, the way the Team page's route ends it, with the audit row naming the key as who asked. The answer says the person's sign-in account and their organisation with the sign-in provider are left as they are | The owner. A member of another workspace, or one who has left, which answers as not found. A `member_id` that is not a whole number (`7.9` and `"7.0"` are refused, never read as member 7). Each is refused before anyone is asked, in the handler's own sentences. The platform's own account id in the answer |
| `analytics:read` | `platform_get_activity_feed` (one more) | The activity feed, each kind of item only where the key also reads that kind: a ticket with `tasks:read`, a Playbook's run with `playbooks:read`, an agent's routine with `agents:read`; visitors' chats with no other scope, by title, status and times only. The total counts what the key reads; a `type` filter naming a kind it does not read answers nothing of that kind, with a note naming the scope that reads it. At most 50 items | A chat's words, its link, and who or which agent it was with. An agent's name, without `agents:read` as well. A stored failure's text, and a summary built from it: one fixed sentence (R1). A routine's link to its report's file |
| `agent_reports:read` | `platform_browse_reports`, `platform_get_latest_report` | The reports the workspace's agents filed: type, status, title, summary, trigger, duration and time, counted by trigger; one agent's latest report with its text and its metrics through a list of the fields allowed; the files of the tickets it came from, with `deliverables:read` as well | Cost, tokens, calls and models, on a row, in a total, in the metrics and in the report's text, and any filter by model. An agent's name, and a filter or lookup by it, without `agents:read` as well: the report calls it `agent #<id>`. A file's path, the report's own included. A CLI session's section of a report. A failed run's stored words: one fixed sentence (below) |
| `notifications:write` | `platform_notify_owner` | A message to the workspace's owner, in the app, or on Telegram or Slack where the workspace set its owner to be reached or where the key names one of those three. A subject of at most 120 characters and a message of at most 2,000 | Any other channel, the workspace's webhook included. A ticket: a key that wants one files it with `platform_create_task`. Its words headed as Auto's. More than 10 messages from one key in an hour |
| `governance:write` | `platform_ask_human` | With `tasks:write` as well: a question of at most 4,000 characters to a person, on a Task's card it may move, which puts the card on hold. The owner is told in the app and on Telegram as for an agent's question | A card in Review or Done, one a person stopped or that waits for a person, one cancelled or closed (wave 2's rule for moving a card to Blocked). Another workspace's card, which answers as one that does not exist. More than 5 of the key's questions waiting at once. Answering a question |

- **Every call on the volume and in a sandbox waits for a person, the reads included (D18).** The volume and a sandbox hold whatever an agent or a person put there and whatever a clone brought in, and no team limit or person's keeping narrows it, so no rule holds a read there to a key's share. A person sees each call on its card before it runs. The six reads that wait are in §5.5.
- **Each such call meets its rule before anyone is asked, and again on the run after the yes.** The rules are `workspace_key_rules.py` and `sandbox_key_rules.py` (`modules/tools/execution/`). Besides the bounds in the table they refuse a web address the install may not reach (a page to draw, a clone): it is put to the platform's own outbound address check (`core.security.web_access`, the one web fetch uses), which checks every address the name resolves to and applies the deny list, and a check that cannot be made refuses. They refuse a command that holds a character the shell expands, git arguments that pass an option which runs a program, reads or writes elsewhere or changes git's own settings, and a sandbox ref that is not a plain git ref. The rules narrow what a key can ask for; they do not judge a command safe. The guard is the person's yes on a card that shows the whole call.
- **The card shows every value the key sent, quoted.** A command and git's arguments whole, a sandbox command as a shell would quote it, every path read, the refs of a sync, the ticket, image, repository, branch prefix, git connection, egress and time limit of a new sandbox. A written file's card gives its size in bytes and characters and its SHA-256, and its whole text when it is at most 600 characters; a longer text shows its first and last 300 characters and says how many between them are not shown. Nothing caps what a key may write.
- **A key's yes is single use.** The volume's lane never gives the yes back after a key's run, whatever the run answered, since a command that ended in an error may still have changed something; on every other turn a yes whose call did nothing is given back, as before. The sandbox lane gives none back to a key either.
- **A key names only the sandbox sessions its own create recorded, and lists only those.** A session a key starts is recorded for the key (`user_id` holds its `sdk:<key id>`, server-set). Its exec, read, sync and destroy name only such a session, and its list returns only those.
- **Web search and fetch answer on the call (D19).** Every string a site or the engine sent comes back inside the outside-text mark, each cut inside its mark to fit what the route answers, so the closing mark is never lost. A failed fetch reads one fixed sentence for its kind (a redirect to an address the install does not fetch, too many redirects, not text, a compressed page, no answer in time, or else that the page could not be fetched), and a failed search one fixed sentence: never the site's, the engine's or an error's own words. The platform's own refusal of the address the key gave is read as written, since no request was sent. Every other caller reads both answers as before.
- **The site scan and the three code graph writes wait for a person.** Each spends with nobody asking, now (the crawler's credits, the embedding model) or on every later push (D19). Their cards name the site, the repository and the project, never a project's stored address.
- **What a removal changes.** Ending a member's membership is done through the people service the Team page's route uses, so the owner is never removed and that rule is in one place. Its card names the member by name and role, never their email. The sign-in provider's organisation is not changed: the route does that with the signed-in person's own organisation, and a key's call has none.
- **What a report gives a key.** Its figures are analytics, and a key holding `agent_reports:read` does not read them. A failed run's stored words never reach a key, whatever wrote the report: a report filed as failed, a heartbeat report for a tick that ended in error, and a summary built from a failed check's words read one fixed sentence; a report's `## Error` section reads that sentence, cut from the heading to the last heading the platform writes after it (or to the end), so a line inside the stored error that looks like a heading never opens a kept section; a heartbeat's failed check keeps its name and reads the same sentence. Free text an agent wrote into a report is given as written.
- **A key's message to the owner.** Its record is the app's notifications: every message is posted there as the key's (linked to the key, addressed to the owner), counted against the key's cap of 10 an hour and committed before anything goes to Telegram or Slack, so two calls at once cannot both take the last place and a message that leaves the install is always counted. On Telegram and Slack the owner first reads which server key sent it, by its name, then its subject, then its message. Telegram shows the words as written; on Slack they are escaped, so none reads as a link, a mention or formatting. A send that does not go out leaves the message in the app, where it still counts, and the key is told so in a fixed sentence, never the channel's error.
- **A key's question.** Its record names the key as its asker and no agent, and what the person reads opens with the key's name, on the card, in the app and on Telegram. A key reads its own question and, once a person answers, the answer's words and when, through `list_approvals` and `get_approval` (§5.5); never who answered.
- **Since the first part.** `platform_get_intake_status` is offered: on a key's turn it gives the scan's state and counts, never its stored notes, and a failed scan reads R1's fixed sentence, so `onboarding:read` is given to a key. `platform_get_widget_config` keeps its scope, and `widgets:read` is still not given.
- **14 actions are listed instead of offered** (§5.7). `platform_acknowledge_report` decides an agent's report, which is a person's (`a-person-only`). `platform_link_report_to_task`, `platform_submit_report` and `platform_send_notification` are the agents' and the platform's own record and events (`plumbing`): a key's message to the owner is `platform_notify_owner`. The five module actions are a module's own key's (`a-modules-own-key`). `platform_get_memory_stats`, `platform_load_skill` and `platform_wait_for_task` give nothing an offered read does not (`another-action`). `platform_graph_communities` and `platform_query_data` answer from more than a key may read (`past-a-keys-reads`).
- **Two changes reach every caller, not only a key.** On an agent's turn `sandbox_destroy` ends only that agent's own session, as its exec, read and sync already required. `platform_remove_member` ends the membership through the people service on every turn, and off a key's turn its audit row names the person the call is made for, which the executor now stamps on the call, or the owner when there is none.

**A failure is a result.** A refused or failed call answers as tool output the model can read, with `isError`, as PRD-245 does.

### 5.5 Actions that ask a person (Wave 2)

18 actions ask for confirmation and 9 are destructive. For a key, none of them runs on the call.

- The call raises the approval the action would raise on any lane nobody is instructing, and answers "waiting on a person", naming the approval.
- Two more actions wait for a person on a key's turn, though the registry asks no confirmation of an agent for them: `platform_configure_agent_heartbeat` and `platform_schedule_playbook`. Each sets work running on a timer of its own, so what the key wrote would run again and again with nobody asking for a run. The list is `WAITS_FOR_A_PERSON` in `core/security/server_key_actions.py`; a test holds that each name on it is an offered write the registry does not already hold. A key's one run (a ticket, a Playbook's run) is not on it: that is what its scope is for.
- A person decides in Studio, as today. The card says a server key asked, and names the key.
- When it is granted, the call runs once, on the key's turn again, under the key's scopes as they stand at that moment. A key that was revoked, or lost the scope, since it asked runs nothing, and so does any key's call while the install's MCP route is switched off; the approval's outcome says why. A call that runs and does not succeed keeps none of its work, as on the key's own call.
- **A key's approval is its own.** The card is keyed by the asking key as well as by the call, so a person's yes to the same call in their own chat never opens the key's, and one key's yes never opens another's. Only the resume of the granted card consumes the yes; the key calling the same thing again raises the ask again, which is the same pending approval while one waits.
- **A key holds at most 20 pending approvals.** The next new ask is refused and makes none. One key's asks are counted one at a time, so two of its calls at once cannot both pass: the second is told to try again.
- **A person's decision on a key's card stores no decision memory.** A decision on an agent's card is remembered for Auto in the owner's name (PRD-256). A key's card carries what a key sent, so its record is the approval itself.
- **Nobody is asked about a call the key's own rules refuse.** A waiting call is put to its category's rule for a key before any approval is raised (`modules/tools/execution/key_pre_ask.py`): a heartbeat that sets the owner's dial, a timer that fires too often, a Playbook delete that names no id, a memory the key may not forget and a target the key may not reach are each refused on the call, and no card is made. A test holds that every waiting action a key is offered has its rule.
- The key reads the outcome with two read tools, `list_approvals` and `get_approval`, under the scope `approvals:read`. They read the workspace's tool-call approvals: the cards a confirmation, or a wait for a person, raised. A question is not among them, and neither is a Mission's plan, which is approved on the Mission.
- **What a key reads of an approval.** Always its id, the action, its state (`pending`, `approved`, `denied`, `expired` or `revoked`), the kind of its asker (a key, an agent or a person: a kind, never who, and never who decided), whether this key asked it, and its times. The words of what was asked, and the outcome, only for an approval this key asked: another caller's card can name a record the key may not read (a person's own document, a memory a team limits), so no scope opens its words.
- The two are the route's own tools, not platform actions (`services/mcp_server/route_tools.py`): each names the one key scope that opens it, is listed only to a key holding that scope, after the actions and before `find_action` and `run_action`, and is refused to any other key in the words the executor refuses an action. `run_action` runs none of them.
- No tool grants, denies, answers or revokes (D3). The six approval routes stay a member's.

**What wave 3's second part adds (first half, as built).**

- **15 more names on `WAITS_FOR_A_PERSON`.** The three code graph writes and the site scan, which spend with nobody asking (D19), and every call on the workspace's volume and in a coding sandbox that the registry does not already ask about (D18). With the four that already ask for confirmation (`sandbox_create`, `sandbox_exec`, `workspace_get_public_url`, `platform_remove_member`), 19 of the first half's 28 actions wait for a person on a key's call, and each has its rule in `key_pre_ask` (`RULE_HOMES`).
- **Reads that wait.** Six reads wait for a person as well: `sandbox_list`, `sandbox_read_artifacts`, `sandbox_sync_repo`, `workspace_grep`, `workspace_list_dir` and `workspace_read_file` (`READS_THAT_WAIT`, a closed list beside `WAITS_FOR_A_PERSON`). Such a call keeps its approval and nothing else; granted, it runs as a read. `sandbox_sync_repo` is a read in the registry (PRD-296), so it is offered under `coding_sandbox:read`; its granted run clones into the key's own session and issues that session's git grant.
- **The cards.** Each card names what the call does, with every value the key sent quoted (§5.4). A sandbox call whose card cannot be written is refused, and nobody is asked: a card that does not say what will run is never put to a person.
- **A key's yes on the volume is never given back.** After a key's granted run the lane keeps the yes as used, whatever the run answered. On every other turn a yes whose call did nothing is given back, as before.
- **A key reads its own question.** `list_approvals` and `get_approval` also read the questions this key asked a person (`platform_ask_human`): open reads `pending`, answered `approved` (decided when it was answered) and dismissed `denied`. The view gives the question's words, the choices it offered and, once answered, the answer's words and when; never who answered. Anyone else's question is not read.
- **A removal card names a person only with `team:read`.** A key that asked for a member's removal reads its own card's words back only when it also holds `team:read`; otherwise the subject reads as a member of the workspace, with no name.

### 5.6 Chat with an agent (Wave 2)

One tool, `chat_with_agent`, under the existing scope `agents:chat`. It is PRD-274's keyed chat turn and keeps every rule of it: a lean agent of the key's workspace, named by public id, with the key's model list and the key's own service user. Auto, mission, plan and spoken modes are refused (D2).

As built (`services/mcp_server/chat.py`): it runs the turn `POST /api/chat` runs for a server key, the same function with the same wrappers, so there is no second copy of a rule.

- **What it is sent.** `agent_id`, `message`, and optionally `chat_id`, `model`, `end_user_id` and `idempotency_key`. Any other argument is refused.
- **The answer** is the reply as the turn saved it, with the chat's id and the reply's id. Each refusal of the turn (Auto, an agent that is not lean, another workspace's agent, a model off a list, a chat that is not the key's, an end user with no consent) is a failure in the turn's own words, before any message is saved.
- **How long it waits.** At most 90 seconds. Then the tool answers that the turn is still running; the turn goes on to its end, and a call with the same `idempotency_key` reads its answer.
- **Limits.** Each call is charged to the key's requests a minute, and the turn's tokens count towards the key's tokens a minute, as its REST turns do.
- **Inside the turn it is still the key's turn (decided by the owner, 11 Dec 2026: over MCP the turn stays the stricter one).** The floor of §5.4 holds for the agent while it answers: its prompt carries none of the owner's memory, rules or connected apps, it stores no memory, and of the platform actions its tools grant it calls only those the key's scopes open. The same turn through `POST /api/chat` runs with no mark, and is left as it is.

How long a turn takes against a client's time limit is not measured (§10).

### 5.7 The two lists that make it wide (Waves 1, 3 and 4)

**The action list.** A committed file names every registered action as offered, with its scope, or excluded, with a reason. A test compares it with the registry in both directions: a new action with no entry fails, and an entry for an action that is gone fails.

**The route list.** A committed file of rules maps the routes of `route-manifest.json` to the action that covers each, or to a reason. A test checks every route in the manifest matches a rule, and that every action a rule names exists and is offered.

The reasons are a closed list:

| Reason | What it covers |
|---|---|
| `a-person-only` | Auto, mission, plan and spoken modes; deciding an approval; sign-in and step-up |
| `platform-admin` | Admin and super admin operations |
| `keys-and-secrets` | Minting or reading keys, credentials and model keys |
| `money` | Billing, plans and quotas |
| `inbound` | Webhooks and other callbacks from outside |
| `public-or-widget` | Routes a browser or a publishable key calls |
| `plumbing` | Health, system, session tools, CLI hosts |
| `streams` | Server-sent and socket routes |
| `device` | Pairing and push tokens |
| `apps` | Composio, tool packs and MCP-out tools (D12) |
| `a-modules-own-key` | A module's records and its page: that module's own key reads and writes them over the records routes (PRD-288), and those routes refuse every other key |
| `another-action` | An offered action already gives a key what this one would |
| `past-a-keys-reads` | The answer is drawn from more than a key may read, and no rule holds it to the key's share |
| `pending` | Not yet decided |

The last three were added in wave 3, for the 14 actions it listed instead of offering (§5.4).

`pending` is allowed only in a baseline file whose count can only fall, as `frontend/scripts/route-contract-baseline.json` works for the route contract. Wave 1 sets the baseline. The PRD is finished when it is empty.

**A route no action covers** is closed by writing the action. That action is then Auto's and every agent's as well, so closing the list also widens what they can do.

### 5.8 Studio (Wave 2)

The key screen gains "Connect an AI client":

- make a key with `mcp:connect`, and choose its scopes by category, with a "read everything" choice and a "read and write" choice;
- the address to give the client, and the lines to paste for the clients that take a key in a header **[I]**;
- which actions that key is offered, from the action list.

The screen's scope list comes from the API rather than from a file of its own, so the two cannot drift.

As built:

- **One route answers what the screen offers.** `GET /api/api-keys/scopes` (`services/key_scope_choices.py`), called by whoever may list the keys; a server key is refused there as it is on the key list. It is built on every call from the lists that decide what a key may do: the scopes core gives a key (`VALID_PERMISSIONS`) grouped by category, each with its words (`core/auth/scope_descriptions.py`); under each scope the actions it opens over MCP, which are exactly `OFFERED_BY_SCOPE[scope]`, each with the first sentence of its description, its level (read, write or destructive) and whether it waits for a person on a key's call; the route's own tools the scope opens; the two choices; and whether this install's MCP route is on, and its path. It names no key and no workspace: every caller of an install is answered the same.
- **Three scopes are not offered.** `records:read` and `records:write` reach only the records of the module a key was minted for, and `blog` is checked nowhere for a key. A test holds that every scope core gives a key has its words or is one of the three.
- **The two choices.** "Read everything" is `mcp:connect`, every read scope that opens something over MCP, and `approvals:read`. "Read and write" adds every write scope that opens an action, a Playbook's run (`playbooks:execute`) and the chat turn (`agents:chat`). Both are worked out from the action list, so a category that opens later joins them with no change to the screen.
- **The create form** (Settings, API keys: `frontend/components/settings/sections/api-keys/`). Ticking "Connect an AI client" gives the key `mcp:connect` and shows the scopes by category. Each scope says how many actions it opens; the list opens on request, and an action that waits for a person or cannot be undone says so. When the install's route is off, one sentence says an admin turns it on with `MCP_SERVER_ENABLED`, and the key can still be made.
- **What the client is given.** Once a key with `mcp:connect` is made, beside its value (shown once, as before): the route's full address on this install, a block for a client set up with a JSON file, and one command for Claude Code. Both send the key as `Authorization: Bearer`. No client was run against them (§10).
- **A key's row says what it opens.** Each server key in use has "What an AI client may call with this key" on its row, closed until asked. Opened, it reads the same route and lists the actions and route tools that key's own scopes open, or says the key holds no `mcp:connect` and so cannot connect. Nothing is read until it is opened. `find_action` and `run_action` are not listed: every key that connects has them.
- **The module screen reads the same words.** A module's switch-on dialog names the scopes its key will hold from the same route's answer, so one scope reads the same on both screens.
- The route is in the route manifest, and the route list of §5.7 gives it the reason `keys-and-secrets`.

### 5.9 Settings

| Setting | Default | What it does |
|---|---|---|
| `MCP_SERVER_ENABLED` | off | Off, `POST /api/v1/mcp` answers 404 |
| `MCP_SERVER_CONCURRENCY` | 6 | Calls running at once, as `SESSION_TOOL_CONCURRENCY` |

---

## 6. Waves and user stories

Each wave is one or two pull requests, and each can ship alone behind the setting.

### Wave 1 — The route, the reads and the lists

- **US-101 · M.** As an owner, I give a client a server key with `mcp:connect` and it connects.
  - [x] `initialize`, `tools/list`, `tools/call` and `ping` answer on `POST /api/v1/mcp`. `orchestrator/tests/test_prd299_w1_mcp_route.py`.
  - [x] A key without `mcp:connect`, a publishable key and a person's token are each refused. `orchestrator/tests/test_prd299_w1_server_key_only_gate.py`.
  - [x] With the setting off, the route answers 404. The same route test file.
  - [x] The session route's tests pass unchanged: `orchestrator/tests/test_prd245_session_tools.py` is not edited by the change.
- **US-102 · M.** As an owner, my key is offered only what its scopes allow.
  - [x] `tools/list` holds the promoted actions the scopes allow, `find_action` and `run_action`, in a fixed order, and the same bytes on every call. `orchestrator/tests/test_prd299_w1_mcp_route.py`.
  - [x] `run_action` on an action outside the key's scopes is refused in one sentence. The same file, and each category's own test.
  - [x] No admin or super admin action is listed, found or run. The same file.
- **US-103 · L.** As an owner, my key reads the board, agents, Playbooks, Missions, documents, Deliverables and memory.
  - [x] Each category's read actions run through the executor with the key's mark. One file a category: `orchestrator/tests/test_prd299_w1_key_reads_tasks.py`, `_agents.py`, `_playbooks.py`, `_missions.py`, `_documents.py`, `_deliverables.py` and `_memory.py`, each through the route with a real key.
  - [x] Each returns nothing a team limits and nothing private to a person, with a test for each category. What each returns is in §5.4.
- **US-104 · S.** As a maintainer, I am sure a key is never an admin.
  - [x] A key's call is refused at the admin gate with full autonomy on, and with no caller context. Built in the floor (§5.4), `orchestrator/tests/test_prd299_w1_server_key_surface.py`.
  - [x] A key's call is never recorded as directed by a person: its row in the tool log names the key and the action, under a source of its own. `orchestrator/tests/test_prd299_w1_mcp_route.py`.
- **US-105 · M.** As a maintainer, CI tells me when an action or a route has no decision.
  - [x] The action list matches the registry in both directions. `orchestrator/tests/test_prd299_w1_action_list.py`.
  - [x] Every route in the manifest matches a rule or is in the `pending` baseline. `orchestrator/tests/test_prd299_w1_route_parity.py`.
  - [x] The `pending` baseline is committed (901 routes), and a change that raises its count fails. The same file.

### Wave 2 — Writes, approvals, chat and the screen

- **US-201 · L.** As an owner, my key writes in the categories of wave 1.
  - [x] Each write action runs with its `<category>:write` scope and is recorded as the key's. One file a category, through the route with a real key: `orchestrator/tests/test_prd299_w2_key_writes_tasks.py` (and `_tasks_refs.py`), `_agents.py` (and `_agents_handlers.py`), `_playbooks.py` (with `test_prd299_w2_key_runs_a_playbook.py` and `test_prd299_w2_key_deletes_and_times_a_playbook.py`), `_missions.py` (and `_missions_lifecycle.py`), `_documents.py` and `_memory.py`. Later work: `test_prd299_w2_work_a_server_key_starts.py`. Bounds: `test_prd299_w2_write_call_bounds.py`.
- **US-202 · M.** As an owner, an action that asks a person waits for one.
  - [x] A confirming or destructive action raises its approval and answers "waiting on a person". `orchestrator/tests/test_prd299_w2_key_approvals.py`; what is refused before anything is asked, `test_prd299_w2_key_pre_ask.py`.
  - [x] Granted, it runs once. Denied, it does not run. The same approvals file.
  - [x] `list_approvals` and `get_approval` read under `approvals:read`. No tool decides. `orchestrator/tests/test_prd299_w2_key_approval_reads.py`, and `test_prd299_w2_route_tools.py` for how the route's own tools are listed and refused.
- **US-203 · S.** As an owner, my client chats with a lean agent.
  - [x] `chat_with_agent` keeps every rule of the keyed chat turn. Auto is refused. `orchestrator/tests/test_prd299_w2_key_chats_with_an_agent.py`.
- **US-204 · M.** As an owner, I set this up from the key screen.
  - [x] I make the key, choose scopes by category and copy what the client needs. `frontend/components/settings/sections/api-keys/__tests__/api-key-connect-client.test.tsx`, with `api-key-server-scopes.test.tsx` for the scopes a server key is offered.
  - [x] The screen shows which actions the key is offered: while it is made, and on its row afterwards (`__tests__/key-mcp-actions.test.tsx`, beside the file above). The route behind both: `orchestrator/tests/test_prd299_w2_key_scopes_route.py`.

### Wave 3 — Every category

- **US-301 · L.** As an owner, my key reaches the rest of the catalogue.
  - [ ] Every remaining category is opened, reads then writes, each with its rule for a caller with no person and a test.
    - [x] First part: 52 reads, in 15 new scopes and one more under `documents:read`, each through the route with a real key (§5.4). `orchestrator/tests/test_prd299_w3_key_reads_analytics.py`, `_graph.py`, `_codegraph.py`, `_governance.py`, `_workspace.py` (workspace, settings, configuration and discovery), `_scheduling.py`, `_blog.py`, `_socials.py`, `_marketplace.py` (Marketplace and skills) and `_channels.py` (channels and Shopify); `platform_grep_documents` in `test_prd299_w1_key_reads_documents.py`.
    - [ ] Second part: the 71 actions that carried a scope and were offered to no key after the first part. They are the reads held back above and in waves 1 and 2, and the actions that write, run code or git, reach outside the workspace, spend, or name people. The owner decided each group on 11 Dec 2026 (D15 to D21). Open: its second half.
      - [x] First half: 28 actions in five groups (the volume, the coding sandboxes, outside calls, people, reaching the owner), each with its rule for a caller with no person, and 14 more listed instead of offered (§5.4, §5.5, §5.7). Tests: `orchestrator/tests/test_prd299_w3_key_volume.py`, `_sandbox.py`, `_web.py`, `_intake.py`, `_codegraph_writes.py`, `_team.py`, `_activity.py`, `_reports.py`, `_notify.py` and `_asks.py`; the list in `test_prd299_w1_action_list.py`. They first run in CI.
      - [ ] Second half: the other 29 actions, still open: content (blog posts, their cover image and social posts), the catalogue (Marketplace installs, the workspace's skills and an agent's plugin), rules (blueprints, the budget check, the reporting setting, the widget's settings) and timers (scheduled tasks and watches).
  - [ ] The action list has no `pending` entry.

### Wave 4 — Every route

- **US-401 · L.** As an owner, what Studio can do, my key can do, or the list says why not.
  - [ ] Each route no action covers gets an action, or a reason from the closed list.
  - [ ] The route list has no `pending` entry, and the baseline file is removed.

### Wave 5 — Said and measured

- **US-501 · S.** As someone setting this up, I can follow a page.
  - [ ] A docs page covers the key, the scopes, the address and one worked client.
- **US-502 · S.** As a maintainer, I know what the list costs.
  - [ ] The schema tokens of the default list and of the full list are measured, by PRD-295's method, and written into the docs page.

---

## 7. Changes that need the maintainer's yes

- **Authentication and permissions.** A server key reaches platform actions for the first time. New scopes are added. The security review is before wave 1 merges, and it reads §5.4's four rules against the executor. The floor had its review on 10 Dec 2026, before its pull request was opened. It found nothing critical or high, and its three medium findings (the memory tool, later work, and the prompt and document reads) were fixed in the same change. The route had its review on 10 Dec 2026, before its pull request was opened: two reviewers, one on the route and one on what a key reads. Neither found anything critical or high, and what they found was fixed in the same change. The route now bounds a request's body, a call's arguments and the name `run_action` is given (§5.1). A key's read runs as a call that may only read, and leaves no tool-gap row (§5.4). One key holds at most half the route's slots. A key that may call nothing has nothing searched for it. The fleet gives cost only to a key that reads cost and names no host, a Deliverable's source is named by kind, a page of memories is at most 200, and `platform_grep_documents` was not offered until wave 3 bounded it (§5.4). Wave 2's writes, approvals and chat had their review on 11 Dec 2026, before their pull request was opened: three readers, one on the floor and the approvals, one on tasks, agents, documents and memory, and one on Playbooks and Missions. None found anything critical, and what they found was fixed in the same change, each with a test: a rule and its tool read a call's references through one reader, a key reads the words of an approval only when it asked for it, an approved call that fails keeps none of its work, and a failure names no internals (§5.4, §5.5). Wave 3's first part had its review on 11 Dec 2026, before its pull request was opened: three readers, one on analytics and the two graphs, one on the workspace's settings and scheduling, and one on content, the catalogue and the list. None found anything critical, and what they found was fixed in the same change, each with a test: a key reads the Knowledge Graph its documents drew and nothing the platform drew, an agent is named only for a key that reads agents, and stored failure text is one fixed sentence wherever a post, a plan's slot, a channel or a scheduled task kept it (§5.4, R1 to R5).
- **A new setting,** `MCP_SERVER_ENABLED`, off by default. Its name goes in `orchestrator/reports/config-surface.json`.
- **A new route,** `POST /api/v1/mcp`, added to `orchestrator/reports/route-manifest.json`. The route list of §5.7 gives it the reason `plumbing`.
- **A shared file changes.** `services/session_tools_rpc.py` is PRD-245's, and wave 1 changes its signature.
- **No new dependency, no new table and no migration** are planned. If a wave finds it needs one, it stops and asks.

---

## 8. Decisions

| # | Decision | Decided, or recommended |
|---|---|---|
| D1 | Narrow or wide | **Decided by the owner, 10 Dec 2026: wide.** Every operation is offered or is listed with a reason, and a test holds it |
| D2 | Whether a key reaches Auto | **Decided by the owner, 10 Dec 2026: a lean agent only.** Auto stays a signed-in person's |
| D3 | Whether a key decides an approval | **Decided by the owner, 10 Dec 2026: it lists them and never decides one** |
| D4 | What a tool is | A platform action, not a route. 241 actions already have names, schemas, permission levels and gates written for a model. 1,137 routes have none of that. Routes are covered through actions (§5.7) |
| D5 | Keys or sign-in | Keys only here. OAuth touches sign-in and waits for the owner's word |
| D6 | Which keys may connect | Only a key that lists `mcp:connect`. No key that exists gains anything |
| D7 | The shape of the scopes | The registry's categories, read and write. One vocabulary with the scopes that exist |
| D8 | What is listed by default | Promoted actions, `find_action` and `run_action`. A client lists everything its key may call by adding `?tools=all` to the address |
| D9 | Admin and super admin actions | Not offered to a key. They need a person who is an admin, and a key is not a person |
| D10 | On or off | Off by default behind one setting. Turning it on by default is the owner's call, after wave 4 |
| D11 | A library or our own code | Our own. PRD-245's handler already answers these methods |
| D12 | App tools | Not offered. A key with no agent would inherit every app the workspace has connected, which `services/session_tools.py` already guards against for sessions |
| D13 | A tool's name | The registry's name, unchanged. One vocabulary for Auto, agents, sessions and keys |
| D14 | Whether a key that reads a run reads the question it stopped on | Yes. The question is the run's own record: Studio shows it to every member, every workspace role reads Questions, and a Playbook run's card carries it for `tasks:read`. Hiding it from `playbooks:read` and `missions:read` kept nothing back. Answering stays a person's (D3) |
| D15 | Work a key starts that runs later | **Decided by the owner, 11 Dec 2026: the same as REST.** It runs as the workspace's own and is recorded as started by the key (§5.4). The planner of a key-started Mission plans as it does for any Mission |
| D16 | A keyed chat turn over MCP and over REST | **Decided by the owner, 11 Dec 2026: over MCP it stays the stricter one** (§5.6) |
| D17 | A Watch on a Mission a key started | **Decided by the owner, 11 Dec 2026: its replan waits for a person too**, whatever the Watch's policy |
| D18 | Code, git and files on the workspace's volume, and the coding sandboxes | **Decided by the owner, 11 Dec 2026: all 14 are offered, and every call waits for a person**, the reads included (§5.5) |
| D19 | What reaches outside the install or spends | **Decided by the owner, 11 Dec 2026:** a web search and a page fetch answer on the call, inside the key's rate limit; a site scan, a cover image and the three code-graph indexing actions wait for a person |
| D20 | People | **Decided by the owner, 11 Dec 2026:** the members list gives name, email, role and joining date; the activity feed gives a chat's title; a message to the owner may go by Telegram or Slack; a question to a person needs `tasks:write` as well; removing a member waits for a person; the platform's own notification is never offered |
| D21 | Writes that publish, install or set something running | **Decided by the owner, 11 Dec 2026:** drafts, topics and a draft sent for review are free; what publishes, installs, deletes, runs on a timer or sets the workspace's own rules waits for a person |

---

## 9. How we will know it worked

- A client holding a key lists its tools, reads the board, files a ticket and reads the result, with Studio closed.
- A key with one read scope is offered that category's reads and nothing else.
- A destructive call by a key waits. It runs after a person grants it, and never before.
- No audit row shows a key's call as an admin's or as directed by a person.
- A pull request that adds a platform action or a route with no entry in the lists fails CI.
- The `pending` count is zero, and the baseline file is gone.
- The session route behaves as it did.

---

## 10. Not checked

- **How many routes no action covers.** Wave 1's baseline is the first measurement. Until then the size of wave 4 is not known.
- **Whether every action runs with no agent.** A session's call always has its ticket's agent. A key's has none. The hierarchy check and the attribution code in `platform_executor.py` were not read for that case.
- **Which handlers read caller context a key lacks.** Each category's wave has to look. A handler written for an owner's chat turn may assume a driving person.
- **How an approval is raised with no ticket and no chat.** The lanes that raise one today each have one of the two.
- **Whether a parameter schema passes as it is.** The registry holds function-calling schemas. MCP asks for JSON Schema. For an object with properties these look the same, and none was tested against a client.
- **Which clients take a key in a header.** Not tested here. Clients that take OAuth only are outside this PRD.
- **How long a lean chat turn takes** against a client's limit on one tool call.
- **The token cost of our own lists.** PRD-295's numbers are for another server. US-502 measures ours.
- **The count of 241** is from the source's syntax tree at `002c0dca1`. The action list's test reads the live registry in CI, and that is the proof. A module's built-in tools (PRD-297) are registered only when a deployment names the module, and are not counted.
- **The words a key is refused in.** Some refusals and notes a key's turn can meet still speak of the website chat, because they are the widget's. None can be reached until its action is offered. Each is given the key's own words when its category opens.
- **A test for every reader.** The floor changed about 75 readers of the mark. Standing, the gates, the handler views, the prompt, document reads and later work are tested. The thin wrappers that add a number or a timer to an answer are covered only through the handlers that use them.
- **No real client has connected.** The route's tests speak JSON-RPC to it as a client would, with real keys. No MCP client has been pointed at a running install, so the handshake, the version a client asks for and the way it shows a refusal are read from the specification and not seen.
- **Two request headers are not read.** The route checks neither `Origin` nor the request's `MCP-Protocol-Version`. It takes a bearer key and no cookie, so a browser page cannot call it as someone else; a client that sends a version the wire does not speak is answered in the newest.
- **A handler's own error text reaches the key.** A failed action answers with the sentence its handler wrote for an agent. The route's own failures are fixed sentences; the handlers' were not each read for what they name.
- **Wave 2 has not been seen with a real client or a real model.** Its tests drive the route with real keys and stand in for the planner, the chat model and the stores CI has none of. No key has filed a ticket, started a run or waited on an approval against a running install.
- **The key screen has not been seen in a browser.** Its tests draw the form and read what it sends. Nobody has made a key on it against a running install, and the two blocks it gives a client were not run with one.
- **The planner of a Mission a key started reads what it reads for any Mission (decided by the owner, 11 Dec 2026: as built, D15).** It plans from the key's goal and steps, the roster, the documents retrieved on the goal, what memory keeps of earlier Missions, the Knowledge Graph and the field digest, with no key's read limits, and it runs when the Mission is made. A key holding `missions:write` and `missions:read` reads that plan before a person approves it.
- **A watch's automatic replan** of a Mission a key started still decides approval by the workspace's policy (`services/watch_actions.py`). It was not changed.
- **Limits on what a key starts.** A Mission has no default cost limit, and nothing bounds how many Missions or tickets one key may have open beyond its requests a minute, the workspace's writes a minute and the check for the same goal already waiting.
- **What a rerun quotes.** A run's step outputs are read as stored. A step that ran again after the owner answered a question can quote that answer in its output.
- **Wave 3's reads have not been seen with a real client.** Their tests drive the route with real keys and real rows. They stand in for the graph's store (CI builds no table for it), the code graph's embedding call, the workspace worker's file read, the channel poller's running set and the Socials master switch. A search of the code graph by meaning over a project the key owns is not tested: CI's table has no vector column.
- **A ticket's row names its agent [?].** Wave 3's reads name an agent only for a key that holds `agents:read` (R2). Wave 1's ticket reads name a ticket's agent under `tasks:read` (`modules/tools/discovery/board_task_list.py`). Whether the board should follow R2 is the owner's to decide.
- **Agents kept to their maker.** An agent's `is_shared` flag is not read by any read of this PRD; a key that reads agents reads every agent of the workspace, as the owner's tools list them.
- **A record's own words in wave 3.** A scheduled task's description, a blueprint's rules, a blog post's text, a social post's copy and a plan's notes are read as stored (the rule of wave 1). They were not each read for what an owner may have written into them.
- **Wave 3's second part has not been seen with a real client or in a browser.** No MCP client has called its actions against a running install, and no person has decided one of its cards in Studio. Its tests stand in for the sandbox driver, the workspace worker's volume, Telegram and Slack, the outside sites and search engine, and the address lookups; none of them was run against the real thing.
- **Slack's display of escaped text.** A key's message to Slack has `&`, `<` and `>` escaped as Slack documents and a zero-width space before each formatting mark. How a Slack workspace shows that was not seen.
- **Telegram's tappable items.** Telegram shows a key's message as plain text, but it turns bare links, `@` names and `/` commands in it into tappable items itself, and the send has no option to stop that.
- **The stored state of a key's granted run that failed.** When a key's run on the volume or in a sandbox does not succeed, the approval route rolls back the run's work before it records the outcome, and the yes's use is rolled back with it: the approval is stored as granted, not as used, with its outcome recorded. The key cannot run it again (only the one resume of the granted card carries the yes), but the stored state does not say the yes was used.
- **A report's error section with no platform heading after it.** For a key, a report's `## Error` section is cut to the last heading the platform writes after it, or to the end. If a stored error's last line shaped like a heading is `## Result` and no heading of the platform's follows it, the lines after that line are read. Every report the platform files ends with its metrics block, so the platform's own reports do not meet this; a report an agent wrote itself might.
