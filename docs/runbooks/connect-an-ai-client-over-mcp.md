# Runbook — connect an AI client over MCP

**Scope:** letting an AI client you already use (Claude Code, or any client that speaks MCP over HTTP and can send
a header) work one Automatos workspace: read the board, file a Task, run a Playbook, read a Deliverable. The
client calls the same platform actions Auto and your agents call, through one address, with a server key you
make and can revoke. The design and every rule behind it are in
[PRD-299](../PRDS/PRD-299-AUTOMATOS-OVER-MCP.md); this page is the setting up.

**What this was checked on (11 Dec 2026):** the route's tests speak the protocol to it with real keys, as a
client would. No MCP client has been run against a live install by us yet, so the client lines in section 4 are
what the key screen gives and have not been seen working end to end. If a step here does not match what your
client shows, open an issue.

---

## 1. Turn the route on

The route is off on every install until an admin of the install turns it on. Off, it answers 404.

| Setting | Default | What it does |
|---|---|---|
| `MCP_SERVER_ENABLED` | off | On, `POST /api/v1/mcp` answers a server key that holds `mcp:connect` |
| `MCP_SERVER_CONCURRENCY` | 6 | How many calls run at once across all keys. One key holds at most half of them |

On a self-hosted install, add `MCP_SERVER_ENABLED=true` to `envs/api.local` in the checkout (the file for your
own backend settings, see [the self-hosting guide](../getting-started/self-hosting.md)) and restart the stack.
Turning it on gives no existing key anything: a key reaches the route only when it lists the scope `mcp:connect`.

## 2. Make the key

In Studio: **Settings → API keys → Create API key**, choose the key type **Server**, and tick **Connect an AI
client or CLI**.

- The tick gives the key `mcp:connect`. On its own that opens nothing: the client may call only the actions the
  key's other scopes open.
- Pick **Read everything**, or **Read and write**, or tick scopes one by one. They are grouped by category
  (Tasks, Agents, Playbooks, Missions, Documents and so on), and each scope says how many actions it opens. Open
  the list to see them; an action that waits for a person, or cannot be undone, says so.
- Give the key the narrowest scopes the client needs. A narrow key is safer, and its tool list is smaller
  (section 6).

When the key is made its value is shown once. Beside it the screen gives the address for the client and two
paste-ready blocks that hold the key: one for a client set up with a JSON file, one command for Claude Code.
Keep them where only you can read them.

Later, each server key's row has **What an AI client may call with this key**: the actions that key's scopes
open now.

## 3. The address

```
POST https://<your install's API>/api/v1/mcp
Authorization: Bearer <the server key>
```

- Streamable HTTP, POST only. Each request is one JSON-RPC message (or a batch of at most 20) and gets one JSON
  answer. There is no session id and no event stream: a `GET` is answered 405.
- Only a server key that holds `mcp:connect` is answered. No token, or a key that does not exist, is 401; a public
  key, a person's session token or a server key without `mcp:connect` is 403.
- By default the tool list is short (section 5). Add `?tools=all` to the address to have every action the key
  may call listed as its own tool. That choice is the client's, per connection; the key does not change.

## 4. One worked client

### Claude Code

Paste the command the key screen gives. It has this shape:

```
claude mcp add --transport http automatos "https://<your install's API>/api/v1/mcp" --header "Authorization: Bearer <the server key>"
```

For a client set up with a JSON file, the block is:

```json
{
  "mcpServers": {
    "automatos": {
      "type": "http",
      "url": "https://<your install's API>/api/v1/mcp",
      "headers": { "Authorization": "Bearer <the server key>" }
    }
  }
}
```

### By hand, to see what a client sees

With the address in `ADDRESS` and the key in `AUTOMATOS_KEY`:

```sh
# What this key is offered
curl -s -X POST "$ADDRESS" -H "Authorization: Bearer $AUTOMATOS_KEY" -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'

# Look an action up by what you want done
curl -s -X POST "$ADDRESS" -H "Authorization: Bearer $AUTOMATOS_KEY" -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"find_action","arguments":{"query":"list the open tasks on the board"}}}'

# Run one by name
curl -s -X POST "$ADDRESS" -H "Authorization: Bearer $AUTOMATOS_KEY" -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"run_action","arguments":{"action":"platform_list_tasks","params":{}}}}'
```

A tool that fails answers a result that says so, not a protocol error, and a refusal says in a sentence why.

## 5. What the client is offered

`tools/list` answers, in a fixed order that does not change between calls for the same key:

1. the actions of a short list that the key's scopes open, each as a tool of its own. The list is twelve
   actions for the board, the agents, the Playbooks, the documents and the Missions: `platform_board_snapshot`,
   `platform_get_task`, `platform_create_task`, `platform_list_agents`, `platform_get_agent`,
   `platform_list_playbooks`, `platform_get_playbook`, `platform_execute_playbook`, `platform_search_documents`,
   `platform_read_document`, `platform_list_missions` and `platform_get_mission`;
2. `list_approvals` and `get_approval` for a key with `approvals:read`, and `chat_with_agent` for a key with
   `agents:chat`;
3. `find_action` (search what the key may call, by what you want done) and `run_action` (run one by name).

Every action the key may call is reachable through `find_action` and `run_action`, whether it is listed or not.
`run_action` takes the action's name as `find_action` gives it; its schema does not list the names.
`find_action` answers each match's parameters whole: the schema `?tools=all` lists for that action, with a
parameter's allowed values and an array's items.
The route answers at most 40,000 characters. When the matches do not fit, `find_action` leaves out the
lowest-ranked ones and its note says how many: narrow the query, or ask for fewer with `limit`.
Any other answer that is too long is still answered whole: its longest list ends early, and `shortened` in the
answer says, list by list, how many rows are listed and of how many. To read the rest, ask again with a narrower
filter or for the next page, where the action takes an `offset`. A page of tickets that ends early gives
`returned` and `next_offset` for the rows it lists, so reading on from `next_offset` misses none. Any other count
beside a shortened list may be of the whole list. An answer with no list to shorten (one long
text) is answered as an error that says how long it was; the call itself ran. `platform_board_snapshot` lists a
key its 50 most recently updated open tickets unless `limit` asks for more (at most 200), and `open_task_total`
counts every open one. The snapshot takes no filter or offset: read the other open tickets with
`platform_list_tasks`, a page at a time.
A category the workspace itself is not shown (Socials while it is off, for example) is neither listed nor found.

**A call that waits for a person.** What deletes, publishes, installs, spends with nobody asking, or sets work
running on a timer does not run on a key's call. The call answers `waiting_on_a_person` with an `approval_id`,
and a person approves or denies it in Studio, where the card names the key that asked. Granted, it runs once,
under the key's scopes as they stand then. The client reads the outcome with `get_approval`. No tool approves,
denies or revokes: that stays a person's. A key holds at most 20 pending approvals.

**Dashboards.** A key holding `dashboards:write` (and `dashboards:read`) builds a dashboard: it lists what a feed
can read, reads the guide, tries a feed, checks a draft and saves. What it saves is shown at once, unless the install
holds page changes for approval; a delete waits for a person. It reads how each feed goes and the outline of its
data, never a figure.

**A ticket that waits.** A ticket a key assigns to an agent can turn Blocked: where the workspace approves each
ticket before an agent runs it, that approval is the board's own, not one the key asked for, so `list_approvals`
does not show it to the key. `platform_get_task` and `platform_list_tasks` say why a ticket waits in
`blocked_reason`, on a ticket that has a reason (for an approval it gives the approval's number). A person
approves it in Studio.

**Chat with an agent.** `chat_with_agent` sends one message to one agent and answers with the reply the turn
saved. It waits at most 90 seconds; after that it answers that the turn is still running, and the turn goes on.

**What no key is offered.** Platform administration, keys and secrets, money, connected apps, and what only a
person may do. The full list, each entry with its reason, is `orchestrator/core/security/server_key_excluded.py`.

**Limits.** The key's own requests and tokens a minute apply, as on every keyed route, and each call in a batch
counts. A request's body is at most 1 MiB (413 past it). A read's arguments are at most 8,000 characters of JSON,
a write's at most 200,000.

## 6. What the tool list costs

A client gives its model the tool list on every turn, so the list's size is paid in tokens each time. These are
the sizes of our own lists, measured on 11 Dec 2026 with every category shown to the workspace.

| Key | List | Tools | Schema bytes | Tokens (estimate) |
|---|---|---:|---:|---:|
| The board only (`tasks:read`, `tasks:write`) | default | 5 | 4,719 | 1,200 |
| The board only (`tasks:read`, `tasks:write`) | `?tools=all` | 11 | 13,842 | 3,500 |
| Read everything | default | 14 | 10,656 | 2,700 |
| Read everything | `?tools=all` | 148 | 99,582 | 24,900 |
| Read and write | default | 17 | 15,429 | 3,900 |
| Read and write | `?tools=all` | 271 | 239,980 | 60,000 |

- **How it is measured.** Each tool as the function schema a model is given (its name, description and
  parameters), the list as compact JSON, its bytes divided by four. No tokenizer is run: it is an estimate for
  comparing one list with another, and a model's own count differs. To measure again, or to measure the scopes
  you plan to give a key: `cd orchestrator && python -m scripts.mcp_tool_list_size [scope ...]`.
- **What it means.** The default list stays small whatever the key holds, because it is a fixed short list and
  not every action the key may call. Before 11 Dec 2026 it was every action marked as promoted, and a key that
  held everything was listed 63 tools, about 19,000 tokens: wider than the wide list of another server that
  [PRD-295](../PRDS/PRD-295-IN-BOUNDARY-CONNECTORS-AND-SANDBOX-BRIDGE.md) measured at about 13,000 tokens.
- **What to do with it.** Keep the default list unless the client cannot use `find_action`: for a key with many
  scopes, `?tools=all` is about fifteen times the size. Give a key the scopes its client needs and no more: that
  is what bounds what the key may do, whatever is listed.

## 7. When it does not work

| What you see | Why |
|---|---|
| 404 | `MCP_SERVER_ENABLED` is off on this install |
| 401 | No `Authorization` header reached the route, or the key does not exist |
| 403 | The token is not a server key, or the key does not hold `mcp:connect` |
| 405 | The client asked for an event stream with `GET`. This route has none; the client should fall back to POST |
| 413 | The request's body is past 1 MiB |
| An empty tool list | The key holds `mcp:connect` and no scope that opens an action |
| "waiting on a person" | The action waits for a person's approval in Studio (section 5) |
| "Memory search error: the memory service failed." | The memory store could not make the search (its embedding provider refused the call, for example). It is not an empty memory: the cause is in the server log |
| A refusal that names a limit | The key is over its requests or tokens a minute |
