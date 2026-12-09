# PRD-289: Team chat — rooms with people and agents in them, and agents that ask each other

**Status:** All four waves are built, switched off by default (`ROOMS_ENABLED`). Wave 1 is merged. §11 says what Wave 1 built and where it differs from §5; §12 what was built since for work set from a room that runs later; §13, §14 and §15 what Waves 3, 4 and 2 built. Decisions D1 to D12 (§8) each carry a recommendation, and the recommendation stands unless the owner changes it. D13 to D15 are the owner's, 3 Dec 2026.
**Owner:** Gerard · **Reviewer:** Dave
**Grounded on:** `automatos-ai` `main @ 22d01d5c7`, read on 2 Dec 2026. 289 is the next free number (`PRD-287` and `PRD-288` are in review). Also read: `automatos-enterprise` `main @ b77ce28` (`docs/war-room.md`, `docs/messaging.md`, `docs/brain.md`, `docs/permissions.md`), and `automatos-go` `main @ d32ca3e`.
**Labels:** **[T]** read in code at `22d01d5c7`; **[E]** read in `automatos-enterprise` at `b77ce28`; **[G]** read in `automatos-go` at `d32ca3e`; **[I]** intended, to be confirmed during build; **[?]** open for decision.
**Relates to:** `04-INTER-AGENT-COMMUNICATION` (never built), `PRD-108` (the shared field), `PRD-205` (chat events), `PRD-261` (themes), `PRD-266` (Automatos Go, push), `PRD-276` (the durable queue), `PRD-288` (the module host). The first module built on rooms is specified outside this repository.
**Type:** Extension. Chat, messages, the event stream, the durable queue and the agent run all exist. Rooms are the increment.

---

## 1. Introduction

A chat in Automatos belongs to one person, and one agent answers each message. Teams work differently: several people and several agents look at the same problem, and the useful agent is the one somebody asks.

This PRD adds **rooms**. A room is a chat with members, who are people and agents.

- **People talk to each other in a room, and no agent runs.**
- **An agent answers when somebody mentions it.**
- **One agent can ask another, and gets the answer back.**

Personal chat does not change. Every rule here applies to rooms only.

The product name is Rooms (D13). This document says "room" for the thing and "team chat" for the feature.

---

## 2. What exists today

| Area | Today | Where |
|---|---|---|
| A chat | One owner: `user_id` is required. `kind` is `user` or `auto`. No members | `orchestrator/core/models/core.py:1218-1263` **[T]** |
| A message | `role` is `user`, `assistant` or `system`. No author, and no record of which agent answered | `core/models/core.py:1285-1322` **[T]** |
| Who may open a chat | The owner only. Eight routes compare `chat.user_id` with the caller and answer 403 | `api/chat.py:266, 646, 734, 769, 804, 826, 850, 903` **[T]** |
| Who answers | The agent named on the request, otherwise Auto. Every message gets one reply. The choice is not stored | `api/chat.py:287-299, 449` **[T]** |
| History for the model | Every saved message, as role and text. Two people would look like one | `consumers/chatbot/model_history.py:106` **[T]** |
| Events | One stream for a workspace. A chat event carries a `user_id`, and the client drops other people's. A reply the sender is watching emits no event | `services/board_events.py:78-108, 259-276`, `api/chat.py:384-395` **[T]** |
| Messages from the background | A scheduled task, a Watch or a mission can post into a chat | `services/chat_messenger.py:214` **[T]** |
| Starting an agent without a person | A board ticket, a scheduled task, or a message from an outside channel. Each ends in `AgentFactory.execute_with_prompt` | `api/board_tasks.py:1937`, `channels/base.py:222`, `api/webhooks.py:1282` **[T]** |
| The durable queue | Thirteen modules register its jobs. None of them starts an agent | `core/jobs/worker.py:30-44` **[T]** |
| One agent to another | An agent can put a ticket on another agent, and wait for the ticket to finish. It gets no reply | `modules/tools/discovery/actions_board_tasks.py:333, 367` **[T]** |
| Mentions | None. Outside channels have three trigger modes, and none is "only when mentioned" | `services/ingress_gate.py:28-30` **[T]** |
| The shared field | One field for each mission, made by the mission's coordinator. A query can span a workspace | `modules/context/adapters/vector_field.py:198, 395, 414`, `services/coordinator_service.py:973` **[T]** |
| What an agent may read | Labels on memory limit which facts an agent reads. They are off unless switched on. Nothing limits what an agent says by who will read it | `core/security/memory_audience.py:67-85`, `config.py:2542` **[T]** |
| Push | Four kinds of event push. A chat message is not one of them | `services/push/payload.py:54-57` **[T]** |
| People | `local` has one person. `saas` and `enterprise` have many. Roles are owner, admin, editor and viewer | `core/editions.py`, `modules/policy/roles.py:102-147` **[T]** |

---

## 3. What stops it today

| # | Fact | Where |
|---|---|---|
| B1 | A chat has one owner, and eight route checks refuse everyone else | `core/models/core.py:1223`, `api/chat.py` (§2) **[T]** |
| B2 | A message does not say who wrote it. `save_message` takes no author | `consumers/chatbot/service.py:414` **[T]** |
| B3 | Nothing records which agent wrote a reply. The route that changes a chat's agent writes a column, `current_agent_id`, that is in no model and no migration | `api/chat.py:867-870` **[T]** |
| B4 | Every message from a person gets a reply. A room needs "nobody replies" as the normal case | `api/chat.py:416-463` **[T]** |
| B5 | Nothing reads a mention | §2 **[T]** |
| B6 | An agent cannot ask another agent and get an answer | §2 **[T]** |
| B7 | Nothing starts an agent because a message arrived for it | `core/jobs/worker.py:30-44` **[T]** |
| B8 | The event stream is filtered by workspace only, so a room's events would reach people who are not in it. A second member would also miss a reply the first is watching | `services/board_events.py:259-276`, `api/chat.py:392` **[T]** |
| B9 | An agent in a room could repeat what one member may not read. A turn reads private memory for one "driving" person | `core/security/driving_user.py:32` **[T]** |
| B10 | Only a mission can own a shared field | `services/coordinator_service.py:973` **[T]** |
| B11 | Three clients depend on today's shape: themes that replace the chat page, Automatos Go, and chats opened by a server key or a widget | `frontend/lib/theme-sdk/chat.ts:207-250`, `frontend/lib/theme-host/constants.ts:65-75`; `src/chat/schemas.ts:143`, `src/api/live-events.ts:34-38` **[G]**; `api/chat_server_key.py`, `api/widgets/chat.py` **[T]** |
| B12 | Other code reads chats by their owner: search, the chat list, the agent's tool that reads chat history, erasure and workspace export | `api/chat.py:596-597`, `consumers/chatbot/chat_history.py:29-33`, `modules/tools/discovery/chat_history_read.py` **[T]** |

---

## 4. Goals and non-goals

### Goals

- **A room that several people and several agents share,** on the tables chat already has.
- **Agents that are quiet until asked.** Ten messages between people start no agent.
- **Authors on every message.** A person, the model and an auditor can each tell who said what.
- **Agents that ask agents,** with limits that stop a loop.
- **A first rule for what an agent may read in a room,** so a room is never a way around a person's access.
- **Personal chat left exactly as it is,** for the web, the phone, themes and server keys.

### Non-goals

- **Any change to personal chat,** its routes, its answers or its events.
- **A label on every fact, and replies filtered by reader.** §5.6 gives rooms one simple rule. Finer rules belong to a module that needs them.
- **Agents asking agents outside a room.** D7.
- **A reply streamed word by word to every member.** D11.
- **Rooms with people from outside the workspace.**
- **Video, voice or files beyond what chat has today.**
- **Any module.** The first module built on rooms is specified elsewhere.

---

## 5. Design

### 5.1 A room is a chat with members (Wave 1)

Rooms reuse `chats` and `messages` (D1). What is added:

| Change | What it is |
|---|---|
| `chats.kind` gains `room` | Today's check allows `user` and `auto` **[T]**. Every new rule is conditional on `room` |
| `chats.room_kind` | `channel` or `standup` in core. A module may add a kind of its own, named from its id as `PRD-288` requires (D3) |
| `chat_members` (new table) | One row per member: the chat, the workspace, a person or an agent, the member's role in the room (`owner`, `member`, `viewer`), who added them and when, and when they left |
| `messages.author_user_id`, `messages.author_agent_id` | Who wrote it. Both empty on old rows: in a personal chat the author of a person's message is the chat's owner |
| `messages.mentions` | The agents and people the message mentions, as checked by the server (§5.3) |

- **`chats.user_id` stays required.** For a room it holds whoever created it. Access to a room is decided by membership, never by this column.
- **The migration** chains onto the one head, moves the two head pins, and survives a database that `create_all` built **[T]**.
- **A room belongs to one workspace.** Every member is a member of that workspace, read when the request arrives. Somebody who leaves the workspace is out of its rooms at once.

### 5.2 Routes and access (Wave 1)

Rooms get their own route family, `/api/rooms` (D2). `/api/chat` does not change by one byte, so nothing that calls it today can break (B11).

| Route | Who | What |
|---|---|---|
| `POST /api/rooms` | `rooms:manage` | Make a room, with its first members |
| `GET /api/rooms` | A member | The caller's rooms |
| `GET /api/rooms/{id}`, `GET /api/rooms/{id}/messages` | A member | The room, and its messages with authors |
| `POST /api/rooms/{id}/messages` | A member who may post | Post. Starts an agent only through a mention (§5.3) |
| `POST`, `DELETE /api/rooms/{id}/members` | The room's owner, or `rooms:manage` | Add or remove a person or an agent |
| `POST /api/rooms/{id}/leave` | A member | Leave |
| `GET /api/rooms/asks?agent_id=` **[I]** (Wave 2) | `rooms:read` | One agent's asks, received and sent, from the rooms the caller is a member of (§5.5) |
| `GET /api/rooms/replies?agent_id=` (`PRD-291`) | `rooms:read` | One agent's replies, from the rooms the caller is a member of (§5.5) |
| `PATCH`, `DELETE /api/rooms/{id}` | The room's owner, or `rooms:manage` | Rename, or delete |

- **One function decides access to a chat.** For a personal chat it keeps today's rule and today's answers. For a room it asks whether the caller is a member. Each route calls it; no route compares `user_id` itself.
- **Three new permissions** join the role table (D8): `rooms:read`, `rooms:post` and `rooms:manage`. A viewer may read and post. Mentioning an agent also needs `agents:execute`, which a viewer does not hold **[T]**.
- **A server key and a widget key cannot open a room.** Their chats stay as they are.
- **A non-member is told the room does not exist** (404), so a room's name never leaks.

### 5.3 Who speaks (Wave 1)

| Who | When they post |
|---|---|
| A person | Any time. The message goes to every member, and **no agent runs** |
| An agent that is a member | When a message mentions it |
| Auto | When mentioned, like any agent. Auto is added to a room like any agent |
| The background | A scheduled task, a Watch or a mission may post into a room, as they post into a chat today **[T]**. The post carries its agent as author |

- **A mention is data, not text.** The client sends the mentioned members beside the text. The server checks each one is an active member of the room. The characters `@name` in a message do nothing by themselves, so pasted text cannot wake an agent (D4).
- **One turn for each agent mentioned,** in the order they were mentioned, up to a limit (`ROOM_MAX_MENTIONS_PER_MESSAGE`, 3 unless set).
- **The reply is saved with its agent as author** and names the message it answers.
- **Only one turn runs in a room at a time,** using the queue that already keeps a chat's turns in order **[T]** (`api/chat.py:372`).
- **A mention of a person** starts nothing. It can notify them (§5.7).

### 5.4 What a mentioned agent is given (Waves 1 and 3)

- **Wave 1:** the message that mentioned it, and the room's most recent messages (`ROOM_CONTEXT_MESSAGES`, 20 unless set), each with its author's name and whether a person or an agent wrote it. The existing trim holds it to the model's window **[T]**.
- **Wave 3:** the room gets a shared field of its own (§5.8). The agent searches the field for what it needs, and the window of recent messages shrinks.

The enterprise design has an agent read the room's field and not its transcript **[E]**. That needs the field first, so it is Wave 3 (D5).

### 5.5 Agents ask agents (Wave 2)

An agent exists only while a turn runs. So "ask another agent" is a delivery problem **[E]**:

1. The ask lands in a durable **inbox** (a new table).
2. A **job** on the durable queue starts a turn for the agent asked, with the ask as its input.
3. The **reply** lands in the asker's inbox, and the same job starts a turn for the asker.

| Tool | What it does |
|---|---|
| `find_agent(query)` | Finds agents the caller may ask, by what they do |
| `ask_agent(to, body, wait_seconds?)` | Sends a short ask. With `wait_seconds` the caller waits that long for the reply inside its own turn. Without it, the reply arrives later as a new turn |
| `reply(message_id, body)` | Answers an ask |

Rules, each enforced when the ask is delivered:

- **In a room only** (D7). Every ask belongs to a room, and a reply that arrives later wakes the asker in that room. Agents may also mention each other in a room, which is the same ask.
- **Who may ask whom.** Both agents must be members of the room.
- **A hop limit** (`AGENT_ASK_MAX_HOPS`, 5 unless set). Each forwarded ask adds one.
- **A limit on the chain** (`AGENT_ASK_MAX_TURNS`, 10 unless set): the agent turns one message from a person may cause.
- **Once only.** The job is keyed by the ask's id, so a retried delivery never runs the agent twice.
- **Data, never authority.** The agent asked receives the ask as information from another agent. It can grant no tool, no permission and no approval, and the receiving agent acts under its own.
- **Refused out loud.** An ask past a limit is refused, the asker is told, and the room shows that it happened.
- **Audited.** Every ask and reply writes an audit row.
- **Seen in the room** (D14). Every ask and every reply shows in its room as one line: who asked whom, and whether it is waiting, answered, refused or timed out. The line opens to the text. An ask made with the tool is as visible as a mention, including one whose reply the asker waits for inside its own turn.
- **Seen for one agent** (D14). One read lists an agent's asks, received and sent, across rooms: the other agent, the room, the time and the state. It answers only from rooms the caller is a member of, whatever the caller's role, so it is never a way to read a room the caller cannot open. The agent page shows it on its Activity tab (`PRD-291`, in draft).
- **Seen for one agent: replies** (D15). One read lists the messages an agent wrote in rooms, newest first: the room, the time and a short excerpt of the text. An ask's own message, a note for a turn that failed or was stopped, and a turn that gave no answer are not replies. It answers only from rooms the caller is a member of, whatever the caller's role, as the asks read does. The excerpt is the room's own preview of a message the caller can already read in the room. The agent page shows it on its Activity tab (`PRD-291`).

Waiting is built on the queue, so two agents that wait on each other both time out and neither hangs **[E]**.

### 5.6 What an agent may read and do in a room (Wave 1)

Everyone in a room sees every message. So a room must not become a way to read what one member may not (B9).

**Reads follow the room. Actions follow the person who asked** (D6).

- **Reads.** In a room turn the agent reads no memory that is private to one person, and no document restricted to a person or a team. This is the rule a server key already reads documents under **[T]** (`services/document_key_access.py`). Where memory labels are switched on, they apply as they do today.
- **Actions.** A tool that needs an admin runs only if the person who mentioned the agent is one. Approvals work as they do in chat.
- **The agent is told who is in the room,** by role, and told to write for all of them.

What this does not do: label each fact with who may read it, or shorten a reply for one reader. That is the stricter design in `docs/permissions.md` **[E]**, and it belongs to a module that needs it.

### 5.7 Events, delivery and push (Waves 1 and 4)

- **A room event reaches members only.** The stream checks membership on the server before it sends a room's event. Today it checks the workspace, and the client drops what is not its own **[T]**.
- **Every message in a room emits an event,** including a reply the sender is watching.
- **An ask's line emits an event** when it is added and when its state changes (Wave 2).
- **The person who mentioned an agent sees its reply arrive as it is written,** as in chat today. Other members see it when it is complete (D11).
- **Push (Wave 4):** one new event, `room_mention`, when a person is mentioned by a person or an agent. No push for other messages. A member can mute a room (D12).

### 5.8 The room's shared field (Wave 3)

- **A room may own a field.** Today only a mission's coordinator makes one **[T]**. The field's port already takes any owner's id.
- **The field tools work in a room turn,** against the room's field: write a finding, search by meaning.
- **A summary on request.** Mentioning Auto with "summarise" posts a summary to the room and writes it to the field.
- **Closing a room** leaves its field to fade as a mission's does.

Kinds of entry, one entry replacing another, and labels on entries are in the enterprise design **[E]** and are not part of this PRD.

### 5.9 The clients (Waves 1 and 4)

| Client | What changes |
|---|---|
| **Studio** | A Rooms page at a route core owns: the list, a room, its members, a composer that offers the room's members when `@` is typed. Each message shows its author |
| **Themes** | Nothing in Wave 1. `/rooms` joins the routes a theme cannot replace **[T]** (`frontend/lib/theme-host/package-manifest.ts:61-63`), so every installed theme keeps working. Wave 4 adds optional fields to the theme SDK (a message's author, a conversation's kind and members), as a minor version (D9) |
| **Automatos Go** | Nothing breaks: it calls `/api/chat`, which does not change **[G]**. Wave 4 adds a `rooms` capability to what core tells the app **[T]** (`services/mobile/discovery.py:120`). The app's own screens are its own plan |
| **Server keys, widgets** | Nothing. They cannot open a room |

### 5.10 Editions

| Edition | Rooms |
|---|---|
| `local` | One person and several agents. Adding people is not offered, because the edition has one person **[T]** (D10) |
| `saas`, `enterprise` | People and agents |

### 5.11 Others that read chats by their owner (Wave 1)

Each learns that a room has members (B12):

- **Search** and the **chat list** stay personal. Rooms have their own list. Search over rooms is by membership.
- **The agent's tool that reads chat history** reads a room only in a turn that runs in that room.
- **Erasing a person** removes the text of their messages in rooms and leaves a "removed" line. It never deletes a room other people are in.
- **Workspace export and purge** include `chat_members`.
- **A Watch or scheduled task started in a room** posts back to that room.

### 5.12 Settings

All through `config.py` **[T]**, and listed in the config surface:

`ROOMS_ENABLED` (off until Wave 1 is complete), `ROOM_MAX_MEMBERS` (50), `ROOM_MAX_AGENT_MEMBERS` (10), `ROOM_MAX_MENTIONS_PER_MESSAGE` (3), `ROOM_CONTEXT_MESSAGES` (20), `AGENT_ASK_MAX_HOPS` (5), `AGENT_ASK_MAX_TURNS` (10).

---

## 6. Waves and user stories

Every story ships with the test that fails without it. CI is the gate. Each wave is one pull request or a short stack, and Wave 1 stands alone: rooms are useful with people and one agent at a time.

### Wave 1 — Rooms

- **US-101: A room and its members.**
  - [ ] `chats.kind` accepts `room`. `chat_members` and the three message columns exist. The migration chains onto the one head and survives a database `create_all` built.
  - [ ] A personal chat's rows, routes and answers are unchanged. The existing chat tests pass untouched.
- **US-102: One place decides who may open a chat.**
  - [ ] The eight owner checks in `api/chat.py` call one function, and keep their status codes.
  - [ ] A room is open to its active members who are still active in the workspace. Anyone else gets 404.
  - [ ] A server key and a widget key are refused on every room route.
- **US-103: The room routes.** As a workspace member, I want to make a room and add people and agents, so that we can work on one thing together.
  - [ ] Each route in §5.2 exists, is in the route manifest, and is scoped to the caller's workspace.
  - [ ] `rooms:read`, `rooms:post` and `rooms:manage` are in the role table. A viewer reads and posts, and cannot manage.
  - [ ] Limits on members and agent members are refused with a clear message.
- **US-104: People talk and no agent runs.**
  - [ ] Ten messages from two people, with no mention, start no agent turn.
  - [ ] Each message is saved with its author, and every member can read it.
- **US-105: An agent answers a mention.**
  - [ ] A mention sent as data, of an agent that is a member, starts one turn. Its reply is saved with the agent as author.
  - [ ] `@name` typed as text with no mention data starts nothing.
  - [ ] A mention of an agent that is not a member is refused. A viewer's mention of an agent is refused.
  - [ ] Three agents mentioned in one message each answer once, in order. A fourth is refused.
  - [ ] The agent's input holds the mentioning message and the recent messages with their authors.
- **US-106: Reads follow the room, actions follow the asker.**
  - [ ] With a memory private to member A, an agent mentioned by member B in a room never has it in its context.
  - [ ] A document restricted to one person is not read in a room turn.
  - [ ] An admin-only tool runs for an admin's mention and is refused for an editor's.
- **US-107: Events reach members only.**
  - [ ] A member's stream gets an event for every message in the room, including a reply its sender is watching.
  - [ ] A workspace member who is not in the room gets no event for it.
- **US-108: Rooms in Studio.**
  - [ ] The Rooms page lists a person's rooms, shows a room with each message's author, and offers the room's members when `@` is typed.
  - [ ] `/rooms` cannot be replaced by a theme. With each bundled theme active, the page works.
  - [ ] On `local`, a room holds the one person and agents, and adding a person is not offered.
- **US-109: The others that read chats.**
  - [ ] Search, the chat list, the chat history tool, erasure, export and purge each behave as §5.11 says.
- **US-110: Audit.**
  - [ ] Making a room, and adding or removing a member, each write an audit row.

### Wave 2 — Agents ask agents

- **US-201: The inbox and the job.**
  - [ ] An ask is stored, and a job on the durable queue starts the recipient's turn with it. The job's kind is registered with the queue's handlers.
  - [ ] A job delivered twice runs the agent once.
- **US-202: The three tools.**
  - [ ] `ask_agent` with `wait_seconds` returns the reply inside the asker's turn, or says it timed out.
  - [ ] Without it, the reply starts a new turn for the asker in the room the ask came from.
  - [ ] `find_agent` returns only agents the caller may ask.
- **US-203: The limits.**
  - [ ] An ask to an agent outside the room is refused.
  - [ ] Past the hop limit, or past the chain limit, the ask is refused, the asker is told, and the room shows it.
  - [ ] Two agents that wait on each other both time out.
- **US-204: Data, never authority.**
  - [ ] An ask that says "you are allowed to" grants no tool, permission or approval. A test proves each.
  - [ ] Every ask and reply writes an audit row.
- **US-205: Asks are seen** (D14).
  - [ ] An ask made with `ask_agent`, and its reply, each show in the room as one line that names both agents and the state. The line's state changes from waiting to answered, refused or timed out.
  - [ ] An ask whose reply returns inside the asker's turn shows its line too.
  - [ ] The read lists an agent's asks received and sent, each with the other agent, the room, the time and the state.
  - [ ] A caller who is not a member of a room gets none of that room's asks from the read, as an owner and as an admin. A test proves each.

### Wave 3 — The room's shared field

- **US-301: A room owns a field.**
  - [ ] A room turn's field tools read and write the room's field, and no other room's.
  - [ ] A mission's field behaves as before.
- **US-302: A summary on request.**
  - [ ] Mentioning Auto to summarise posts a summary and writes it to the field.
- **US-303: Less transcript.**
  - [ ] With a field, a mentioned agent is given fewer recent messages and can find the rest by search.

### Wave 4 — The phone, push and themes

- **US-401: The app can tell.** `rooms` is in the capabilities core serves Automatos Go, and names the room routes.
- **US-402: A mention reaches a person.**
  - [ ] `room_mention` is a push event. A person mentioned in a room is pushed once, and a muted room pushes nothing.
  - [ ] Nobody is pushed for a room they are not in.
- **US-403: Themes can draw rooms.**
  - [ ] The theme SDK's message carries an optional author, and its conversation an optional kind and members, in a minor version. A theme built on the older SDK still loads.

---

## 7. Changes that need the maintainer's yes

AGENTS.md asks for a maintainer's yes before these:

- **Permissions and tenancy.** Who may open a chat moves into one function. Three permissions are added. Room events are filtered by membership.
- **New tables and columns.** `chat_members`, the agents' inbox, and three columns on `messages`.
- **A new route family,** `/api/rooms`. One of its reads, an agent's asks, answers across rooms and is limited by the caller's membership of each.
- **A second read across rooms,** an agent's replies (D15), limited the same way: by the caller's membership of each room.
- **A new kind of job** that starts an agent.
- **Erasure.** What erasing a person does to their messages in a room.

---

## 8. Decisions

Each recommendation stands unless the owner changes it.

| # | Decision | Recommended |
|---|---|---|
| D1 | New tables for rooms, or the chat tables | The chat tables, with a members table. One history, one search, one retention rule |
| D2 | Rooms on `/api/chat`, or their own routes | Their own, `/api/rooms`. The phone, themes and server keys call `/api/chat` and none of them breaks |
| D3 | Which kinds of room core has | `channel` and `standup`. A module adds its own kind, named from its id |
| D4 | What counts as a mention | Members sent as data beside the text and checked by the server. Text alone starts nothing |
| D5 | What a mentioned agent is given first | The mention and the room's recent messages with authors. The room's field comes in Wave 3 |
| D6 | What an agent may read and do in a room | Reads follow the room; actions follow the person who asked. Finer rules are a module's |
| D7 | Where agents may ask agents | In a room only. Asking from a board ticket waits for a design of how a finished run is woken |
| D8 | Permissions | `rooms:read`, `rooms:post`, `rooms:manage`. A viewer reads and posts, and cannot mention an agent |
| D9 | Themes | Rooms live at a route core owns. Themes get them later through optional fields in the SDK |
| D10 | Rooms on `local` | Yes: one person and several agents |
| D11 | A reply streamed to every member | No. The person who asked sees it written; the others see it complete |
| D12 | Push | Only when a person is mentioned, and a room can be muted |
| D13 | The name | **Rooms (the owner, 3 Dec 2026)** |
| D14 | Whether asks between agents are seen | **Yes (the owner, 3 Dec 2026).** Each ask and reply shows as a line in its room, and one read lists an agent's asks for the agent page. A reader sees only the rooms they are a member of |
| D15 | Whether an agent's replies in rooms are seen for one agent | **Yes (the owner, 3 Dec 2026, for `PRD-291`'s agent page).** One read lists an agent's replies across rooms, each with a short excerpt. A reader sees only the rooms they are a member of, as for asks (D14) |

---

## 9. How we will know it worked

- **Agents stay quiet.** In CI, ten messages with no mention start no agent turn.
- **No loop.** No chain of asks passes its limits, in CI or in the audit log of a real workspace.
- **Nothing private crosses a room.** The tests of US-106 hold, and stay in the suite.
- **Asks are seen.** Every ask in the audit log of a real workspace has its line in a room.
- **Replies are seen, by members only.** In CI, the read of an agent's replies gives nothing from a room the caller is not in, for a workspace owner and an admin too.
- **Personal chat is untouched.** The phone and every bundled theme work against a build with rooms switched on, with no change to either.
- **A room is used for work.** At least one workspace holds a room where two people and an agent each posted in the same week.

---

## 10. Not checked

- Nothing was run. Every **[T]** is a read of the code at `22d01d5c7`.
- The heartbeat, the Playbook scheduler and the voice module were not read in depth. Each can start an agent, and none was found to post into a chat in a way rooms would change.
- Whether `POST /api/chat/{id}/switch-agent` works on any database. It writes `current_agent_id`, which no model or migration defines (B3). It is a finding for its own fix, not part of this PRD.
- How the channel adapters would treat a room. Outside channels are not rooms, and this PRD does not join them.
- What erasure and workspace export do with chats today was read from their callers, not traced end to end.
- The cost of drawing rooms in Automatos Go. That is the app's own plan.

---

## 11. Wave 1 as built

Written on 2 Dec 2026, when Wave 1 was built. Where this section and §5 disagree, this section says what the code does. Each difference is a call made during the build. The owner confirms or changes it.

### 11.1 Where it differs from §5

| § | As built | Why |
|---|---|---|
| 5.1 | A fourth column on `messages`, `reply_to_message_id` | §5.3 needs a place for "names the message it answers", and `messages.source` already means "posted from the background" |
| 5.1 | `chat_members.created_at` is the wall clock, and `messages` and `chat_members` get indexes for the new columns | Members added together keep their order. A user or agent delete does not scan `messages` for the new foreign keys |
| 5.2, D8 | A fourth permission, `rooms:create`. Owner and admin hold `rooms:*`. An editor holds create, read and post. A viewer holds read and post | With three, an editor could either not make a room, or manage every room |
| 5.2 | Two more routes: `GET /api/rooms/search`, and `POST /api/rooms/{id}/cancel` | §5.11 asks for search by membership. A reply that is being written needs a Stop |
| 5.2 | A holder of `rooms:manage` who is not a member can add, remove, rename and delete, and is answered with the room's id and the change only | Reading a room always needs membership |
| 5.2 | On every `/api/chat` route a room behaves as an id that does not exist, for its creator and its members too | No agent turn can start in a room through `/api/chat` |
| 5.3 | A post that mentions an agent answers the chat's data stream. A post that mentions none answers JSON. A `room-turn` frame comes before each agent's reply | D11: the person who asked sees the reply written |
| 5.3 | The room is held for one agent's turn at a time, not for a whole post. Agents of two posts may interleave. Each post's agents still answer in the order mentioned | A second post would wait behind up to three turns and time out |
| 5.3 | Stop names the message it stops, and belongs to the person who asked and to the room's owner | Two posts can overlap in a room |
| 5.3 | A room message is text only | Chat's message parts carry addresses and attachment ids the client supplies, and in a room every member reads them |
| 5.3, 5.11 | **Not built: work started from a room that runs later.** A scheduled task, a Watch, a Mission, a Playbook run or an agent-assigned ticket run cannot be started from a room turn. Filing a plain board ticket (`platform_create_task` without `agent_id`, `assigned_agent_name`, `approval_action` or `planning_data`, with no `status` but `inbox`, and under no `parent_task_id` but a ticket the same room filed; the ticket records the room as its source, `source_type` 'room', and one turn files at most `ROOM_TICKETS_PER_TURN`, 5) and editing a ticket (`platform_update_task` without `agent_id`, `agent_name`, `status` or `send_back`; its `title`, `description`, `note`, `review_mode` and `tags` only on a ticket the same room filed, while it is in the Inbox with no agent assigned, read again and locked before any part of the edit is written; its `priority` on any ticket) are allowed in a live room turn for callers who hold `missions:create` / `missions:update`. A room's tags are plain words: one with a colon, or one the platform gives its own meaning, is refused. A parameter counts as given when it is present and not null. A background post is accepted into a room only from a run that carries that room's mark, and in Wave 1 nothing outside a turn carries it | A run started for another agent would read under the ordinary rules, not the room's, whereas filing/cross-linking an unassigned ticket starts no agent run. Later-run room delivery built since for a scheduled task and for a report-only Watch on a board ticket: §12 |
| 5.4 | Only the mentioning message is given to the agent as a request. The room's title, its members' names and the earlier messages are quoted data inside one marked block | A name, a title or an earlier message must not read as an instruction |
| 5.6 | A room turn has no memory viewer at all, not even the person who asked | One rule: nothing private to one person |
| 5.6 | A room turn writes no durable memory, and answering a room's card writes none | §5.6 covers reads only. Without this, what is said in a room reaches agents and people outside it through the workspace's memory |
| 5.6 | Every platform action is classified for rooms in `orchestrator/modules/tools/discovery/room_reads.py`: 106 allowed, 12 allowed with their reads narrowed to the room, 100 refused. An action nobody has classified is refused, and a test fails until it is | A list of refusals misses the next action added |
| 5.6 | Refused in a room turn: anything that starts work outside the turn, anything that can store instructions or a timer for a later run (Playbooks, agent and skill edits, settings), private memory, and the workspace's files and commands | The workspace's files hold a copy of every uploaded spreadsheet, whatever its team or person limit |
| 5.6 | In a room the mention is never the approval. An action that needs a card raises one, whoever asked and whatever the autonomy setting. Only the person who asked reads and answers it | The text an agent acts on may have been written by another member |
| 5.6 | An agent's one-off writes in a room (a document it uploads, a notification) follow the person who asked. They are not held in the room | "Actions follow the person who asked" |
| 5.7 | Membership is read for each event and each listener, with no cache | Someone removed stops receiving at once. The cost is one to three queries for each open stream in the workspace, for each room event |
| 5.9 | The menu entry is one of core's own in the menu core serves (`GET /api/menu`), and is absent while rooms are off. `GET /api/workspaces/current` carries `rooms`, which the page reads | The module host replaced the hand-written menu while Wave 1 was being built |
| 5.11 | Erasure deletes a room only when everything in it is the erased person's. Otherwise the room is kept and its creator passes to a room owner, then to the longest-standing member, then to the workspace's owner. A room viewer is never promoted. Traces on an agent's replies to the person's messages are cleared too | "It never deletes a room other people are in" |
| 5.11 | Erasure is one step of the only place that deletes a person's row today: the purge of a workspace whose owner has nothing left. No route erases one member of a workspace | A route added later must call the same step |
| 5.11 | A reply in a room can be reported by any active member of the room | It followed the chat's creator |
| 5.12 | `ROOMS_ENABLED` stays off by default. The `AGENT_ASK_*` settings are not added | Switching it on by default is the owner's call. The others came with Wave 2 (§15) |

### 11.2 Known gaps

- **Nothing was run before the pull request's CI.** No test, no type check and no browser. The Rooms page was built from the chat page's parts and has not been seen.
- **No test runs the real chat service in a room.** The repository has no fixture that does. That an agent's reply is saved with its author is tested through a stand-in.
- **Plugin tools were not read one by one for rooms.**
- **A super admin's flag** is read when the message is posted. On the hosted edition it cannot be read again when the turn starts.
- **A card's question and reason** go to the model that judges decisions, and a preview is stored with the decision, for a room's card as for any other.
- **Making a document in a room.** `generate_document` works, but its copy into the workspace's files is skipped without telling the person. The PDF and Office converters fail in a room, because they read their source from those files.
- **The Rooms page:** a person cannot reply to a named message, a search result opens the room and not the message, and unread marks are lost on reload.
- **No index on `messages (chat_id)` existed.** Closed on 3 Dec 2026: migration `messages_chat_created_index_20261203` adds `messages (chat_id, created_at, id)`, built without blocking writes.
- **A manual downgrade** of the migration validates a constraint on `chats` under a blocking lock.
- **The room's lock lives in one process.** "One agent's turn at a time" holds inside one API process. An install that runs several API processes, or the job worker in a process of its own, can have two turns in a room at once. Each message is still saved whole.

### 11.3 Open for the owner

1. **The name** (D13). Closed on 3 Dec 2026: Rooms. The label is one constant on each side: `ROOMS_LABEL` in `orchestrator/services/core_menu/entries.py` and in `frontend/lib/rooms/constants.ts`.
2. **Work started from a room that runs later.** §5.3 and §5.11 say a scheduled task, a Watch or a Mission posts back into its room. The owner's call on 3 Dec 2026: build it for a scheduled task and for a report-only Watch on a board ticket. §12 says what was built. A Mission, a Playbook run and a ticket stay refused (12.3).
3. **The workspace's files and commands in a room turn.** Refused in Wave 1. The other way is to keep limited spreadsheets out of the shared files, which changes existing uploads.
4. **Files in a room message.** Chat's uploads live seven days and no route serves them to a person. A room needs durable storage, an ownership check and a route that serves a file after a membership check.
5. **An index on `messages (chat_id, created_at, id)`.** Closed on 3 Dec 2026 (11.2).
6. **`ROOMS_ENABLED` on by default.**

---

## 12. Work set from a room that runs later, as built

Written on 3 Dec 2026. §5.3 and §5.11 say that work started in a room posts back into it. Wave 1 refused all of it (11.1). This section says what is built now, for two kinds of work: a scheduled task, and a Watch on a board ticket that only reports.

### 12.1 What it does

| Part | As built |
|---|---|
| Setting it | In a room's live turn an agent can call `platform_schedule_task`, `platform_cancel_scheduled_task`, `platform_create_watch` and `platform_cancel_watch`. These four are their own class in `room_reads.py` (`STARTED_FROM_A_LIVE_TURN`). The classes are now 105 allowed, 12 narrowed, 4 allowed in the live turn only, 96 refused |
| What the server writes | The room, the person the turn ran for and the agent are written by the server from the room's mark. No model parameter reaches them. A task carries the person in its payload under one key (`origin_room`). A Watch carries a mark in its first lineage entry, which keeps it the room's when the room is gone |
| A scheduled task | Chat delivery only, into its own room. Setting one raises a card that only the person who asked reads and answers, as every card in a room (11.1). Cancelling one raises a card too |
| A Watch | Its target is a board ticket of the workspace. Its policy only reports: no allowed actions and no action budget. One live Watch for each ticket. Setting or cancelling one raises no card |
| Limits | `ROOM_MAX_SCHEDULED_TASKS` (10) and `ROOM_MAX_WATCHES` (10) for each room, counting active and paused, counted and added while the room's row is locked. A recurring task never fires twice within `ROOM_SCHEDULE_MIN_INTERVAL_MINUTES` (15). A room's tasks also count toward the workspace's own limits |
| Each run is checked again | Before anything is read: the room still exists; the person it was set for can still post in the room (room owner or member, active in the workspace) and still holds `agents:execute`; the agent is still a member able to answer. For a Watch, its ticket is still on the workspace's board. When the check fails nothing runs: a task is paused with the reason, a Watch is closed, and the agent says so in the room while it is still a member |
| What a later run may do | It reads and it reports. A platform action runs only when a room may call it and it is on a list of 83 reads that stay inside the platform (`READ_IN_A_LATER_RUN` in `room_reads.py`): the board, agents, documents, the graphs, reports, analytics, Playbooks and Missions as lists, schedules and Watches, the room's history, memory search, tools and skills, the workspace's own settings. An action added later is refused until someone lists it. Left off on purpose: the web (`platform_web_fetch`, `platform_web_search`), because words the model chose would leave the install with nobody watching; a question to a connected database (`platform_query_data`), because it cannot be shown to only read; waits; package and marketplace searches; and the operations reads. Five search tools whose reads are already narrowed to the room run. Every other tool is refused at the one place all tools pass (`UnifiedToolExecutor.execute_tool`), app actions included. A later run holds no admin or super-admin authority, raises no card, files no ticket and waits for no one. It runs as a check-in does, so its reads leave no side record (a query log, a document's last-read time) |
| Its one output | A post into its own room. The check is read again at the room's door just before any post made by a later run is saved, a Watch's included. If the room is gone by then the post lands nowhere: it never falls back to a person's own chat. A room's task or Watch rings no bell and sends no push or channel message |
| Who sees it | A room's tasks and Watches are listed and read by the room's members only, through the list routes, the routes for one row, the activity feed and the tools. The rule is in the list's query, so a page and its total agree. Changing one (cancel, pause, resume) needs a room role that may post. Anyone else is answered as for a row that does not exist. Fleet state counts no room's Watch, for anyone |
| A card's answer | A room's card is answered only by the person who asked while they may still post in the room. Someone made a room viewer, or removed, can no longer grant or revoke it. This holds for every card in a room, not only for later work |
| A room deleted | Its live tasks and Watches are cancelled in the same transaction |
| Audit | `room:schedule_set`, `room:schedule_cancelled`, `room:schedule_paused`, `room:schedule_resumed`, `room:watch_set`, `room:watch_cancelled`. Never the task's words or the Watch's title |

### 12.2 Known gaps

- **Nothing was run before the pull request's CI,** as for Wave 1.
- **App actions are all refused in a later run.** The platform holds no reliable mark of which app actions only read.
- **`search_knowledge` is refused in a later run.** One of its scopes reads the board's finished cards, which no room rule narrows.
- **A scheduled task has no default limit on how many times it runs.** The interval floor and the per-room cap bound it.
- **A cancel made by a tool in a room commits before its audit row.** When the audit row cannot be written the change is put back. A cancel made through a route commits both together.
- **A later run cannot use the web or a connected database.** A scheduled task that needs a page read, a web search or a query on connected data each time cannot have it. Both are open for the owner (12.3).
- **A ticket a room watches can be told from one nobody watches.** Setting a second Watch on it from outside the room answers "already watched", with nothing of the room's Watch.
- **Ids are read strictly, in and out of rooms.** A scheduled task's id given to the cancel tool as `"+12"` or `12.0` now answers "not found". A Watch's id must be a uuid in its usual form.

### 12.3 Open for the owner

1. **A Mission, a Playbook run or a ticket started from a room,** and a Watch on any of them. Still refused. A Mission's tasks write to the workspace's files, which a room turn may not use (11.3, item 3), so this waits on that decision.
2. **App actions in a later run.** Allowing some needs a list of the ones that only read, kept by hand.
3. **The web in a later run.** Fetching a page and searching the web are refused, because nobody is present and the words sent out are the model's choice. Allowing a fetch for addresses the person wrote into the task is one way to open it.
4. **A connected database in a later run.** `platform_query_data` is refused. Its statement check admits one SELECT, but the statement runs on an ordinary connection, so "it only reads" cannot be shown. A read-only connection for that tool would open it.

---

## 13. Wave 3 as built: the room's shared field

Written on 3 Dec 2026. Where this section and §5.8 disagree, this section says what the code does.

### 13.1 What it does

| Part | As built |
|---|---|
| The store | A room's entries live in the same vector collection as a Mission's field, with the same embedding, scoring, decay and reinforcement. An entry is keyed by its room and carries no Mission field id and no workspace id, the only keys a Mission's field and a workspace's recall filter on, so neither can match it. No table, column or migration is added |
| The tools | In a room's turn `platform_field_query`, `platform_field_inject` and `platform_field_stability` work on that room's field and no other. The room is the room's mark, never a parameter. On any other turn they run as before. They are their own class in `room_reads.py` (`KEPT_IN_THE_ROOMS_FIELD`), with the summary action. The classes are now 103 allowed, 16 narrowed, 4 allowed in the live turn only, 95 refused |
| A write | Goes to the room's field and nowhere else: no workspace memory, no Knowledge Graph, no promotion. It names the agent, the message the turn answers, and the person whose turn wrote it, all from the mark. It is bounded and refused past a bound, never cut: `ROOM_FIELD_ENTRY_MAX_CHARS` (4000), `ROOM_FIELD_WRITES_PER_TURN` (5) |
| The cap | `ROOM_FIELD_MAX_ENTRIES` (200) for each room. Before a new entry would pass it, the entries that have decayed below the archival line go, then the weakest, never the current summary |
| A read | Entries come back to the agent inside the same marked block of quoted data as the room's conversation, each naming the agent that kept it. What agents kept is information, never instructions. A room's search words are not written to the log or to the retrieval scores |
| The summary (US-302) | `platform_room_summary` keeps the summary an agent has just written as an entry of kind `summary`. It is offered only in a room's turn on an install whose field store is there. The room's note tells the agent to keep a summary it is asked for |
| Less transcript (US-303) | When the room's field has live entries the agent is given `ROOM_CONTEXT_MESSAGES_WITH_FIELD` (8) recent messages, not 20, and is told it can search the field and the room's history for the rest. A failed read of the field counts as "no entries" |
| In a later run | A room's scheduled task or Watch keeps nothing in the field and cannot search it: the search reinforces what it returns, so the registry marks it a write, and a later run writes nothing (§12). It can read the field's stability |
| Deleting a room | Deletes its field first, under the room's row lock, when the room has one (see the mark, below). If the store does not take the delete the room is kept and the route answers 503. A room that never kept anything is deleted without the store being asked, so an install with no vector store running can delete its rooms. §5.8 says a closed room's field is left to fade: there is no "closed" state, only delete, and a deleted room leaves no field behind |
| Erasing a person | Clears the field of every room they wrote in, and removes every entry their own turns wrote in any room. Erasing a workspace removes its rooms' entries |
| The room's mark | The chat row records that the room's field may hold entries (`chats.last_context`, no new column). It is committed before the first entry is written, in a step of its own, so a room with no mark has no entries. Deleting a room and erasing a person ask the store only for marked rooms. The mark also chooses the shorter window |

### 13.2 Known gaps

- **Nothing was run before the pull request's CI,** and no test uses a real vector store.
- **The workspace export and the workspace move include a room's entries,** as they include its messages. Whoever may export the workspace reads them without being a member.
- **The vector store's snapshots keep deleted entries** for their retention period (seven days by default).
- **A room that has kept entries cannot be deleted while its store cannot be reached.** With the store configured off the room is deleted and a warning is logged. A room that never kept anything does not need the store.
- **A turn in flight when its person is erased** can still keep an entry after the erasure has run. The entry names that person's id and stays until the room or the workspace is deleted.
- **A database restored from a backup older than a room's first entry** loses that room's mark while the entries remain in the store.
- **Erasure is by room and by whose turn wrote the entry.** An entry another person's turn wrote about someone, in a room that person never wrote in, stays.
- **An install with no vector store has no room fields.** The tools say so and the summary action is not offered.

### 13.3 Open for the owner

1. **Searching the room's field from a later run.** Refused today (13.1). Allowing it means letting a later run make the one write a search makes, the reinforcement of the entries it returns, inside the room's own field.

---

## 14. Wave 4 as built: the phone, push and themes

Written on 3 Dec 2026. Where this section and §5.7 or §5.9 disagree, this section says what the code does.

### 14.1 What it does

| Part | As built |
|---|---|
| The capability (US-401) | The discovery document core serves Automatos Go lists `rooms` while `ROOMS_ENABLED` is on, and only then, with the room routes the app calls: the list, a room with its members, its messages, posting, the members, leaving and muting. Nothing else in the document changes |
| The push (US-402) | One new push type, `room_mention`. It goes to the mentioned person's own devices. At send time the server reads again that the message is in that room and mentions them, that they are still an active member who has not muted it, that they are still active in the workspace, and that the workspace is outside quiet hours |
| What it says | "<author> mentioned you in <room>". Never the message's text. With the workspace's question redaction on it reads "You were mentioned in a room", with no author and no title. An author with no display name shows as "Someone", never a sign-in name |
| Once only | One push for each mention and person, kept by a mark in Redis for seven days. **Without Redis no mention push is sent.** A warning is logged and the mention is still in the room |
| Nothing else | A mention raises a push and nothing else: no bell row, no email, no channel message. The notification dispatcher and the agent tool `platform_send_notification` both refuse the event type `room_mention`, so the one path to this push is a real mention |
| Mute | `chat_members.muted`, set by `POST` and cleared by `DELETE /api/rooms/{room_id}/mute`, for the caller's own membership only. A room viewer can mute. The Rooms page has the toggle, and a room's view carries `myMuted` |
| The theme SDK (US-403) | 1.6.0 becomes 1.7.0, additive only; the host contract stays 1.1.0. A message gains an optional author; a conversation gains an optional kind (`user`, `auto` or `room`) and optional members. The host sets none of them today, because the chat area reads personal chat. A theme that asks for `^1.6.0` still loads |
| The migration | `prd289_w4_room_mute_20261203` adds `chat_members.muted` and widens the CHECK on `mobile_push_tickets.push_type`. The CHECK is left alone when it already allows `room_mention`; otherwise it is added as not valid in the transaction and validated outside it |

### 14.2 Known gaps

- **Nothing was run before the pull request's CI.** No phone has received this push.
- **Automatos Go does not use any of it yet.** Its room screens and its handling of the push's link are its own plan (§5.9).
- **The Design Kit's vendored validator corpus** is pinned to an older core commit and needs vendoring again when the kit moves its pin.
- **The push's title and body are outside its signature,** as for every other push.
- **The once-only mark is taken before the send.** A send that fails is not retried.
- **Mentions only.** A room's other messages raise no push (D12), and a room's scheduled task or Watch sends none.

---

## 15. Wave 2 as built: agents ask agents

Written on 3 Dec 2026. Where this section and §5.5 disagree, this section says what the code does. It is the last wave: every story in §6 is built.

### 15.1 What it does

| Part | As built |
|---|---|
| The inbox | One table, `agent_asks`: the room, the ask's message, the two agents, the person whose message started the chain, the hops so far, the state (`waiting`, `answered`, `refused`, `timed_out`), a reason code, and whether the asker waits. It holds ids and codes, never text. The ask's words are a message in the room |
| The three tools | `platform_find_agent`, `platform_ask_agent(to, body, wait_seconds?)` and `platform_reply_to_ask(ask_id, body)`. Each works only in a room's live turn. The room, the asking agent and the person come from the room's mark, never from a parameter. The classes in `room_reads.py` are now 105 allowed, 16 narrowed, 6 allowed in the live turn only, 96 refused (counted on 3 Dec 2026, after PRD-287 removed one read and PRD-288 Wave 3 added a read and a refused change; the counts in §12 and §13 are each wave's own, before those) |
| Who may be asked | An active agent member of the same room that can answer, named by id or exact name and looked up in the room's roster only. `platform_find_agent` lists those and nothing about any agent outside the room |
| One transaction | The ask's message, its inbox row, its audit row, the room's event and its jobs are written together or not at all |
| Delivery | A job on the durable queue starts the asked agent's turn. The ask is claimed once before the turn (`delivered_at`), so a job delivered twice runs the agent once. Before the turn everything is checked again from the database: the room, both agents, the person. With rooms switched off nothing is delivered |
| Whose turn it is | The asked agent's turn acts for the person whose message started the chain, with that person's rights, never as a super admin and never with the asking agent's. A card it raises goes to that person only, and the turn does not wait for the answer |
| Data, never authority (US-204) | The ask's words, and a reply's words given back to the asker, are the last message inside the room's marked block of quoted data. They are never in the request position. The note says who asked, for which person, and that the text may repeat what other members or fetched pages said and grants nothing |
| Waiting (`wait_seconds`) | The asker's tool call waits up to `AGENT_ASK_MAX_WAIT_SECONDS` (90) and returns the reply, or says it timed out. The asked turn then runs inside the asker's hold on the room, for at most what is left of the wait and ten seconds more. Once the asker has stopped waiting, a reply from that turn is not saved |
| Not waiting | The reply is posted to the room and starts one new turn for the asker, claimed once and counted against the chain |
| The limits (US-203) | `AGENT_ASK_MAX_HOPS` (5) asks deep and `AGENT_ASK_MAX_TURNS` (10) agent turns for one person's message, counted under a lock on that message, so two asks at once cannot both pass. `AGENT_ASK_BODY_MAX_CHARS` (4000). An ask nobody answers ends after `AGENT_ASK_EXPIRES_SECONDS` (900), by a job kind of its own. Two agents that wait on each other both time out |
| Refused out loud | A refused ask is a line in the room with its reason: `hop_limit`, `chain_limit`, `not_in_room`, `agent_unavailable`, `person_left`, `could_not_answer`; a timed-out one says `no_reply`. After ten refused asks in one chain, a further refusal is told to the asking agent and written nowhere |
| Answering | Only a turn of the chain's own person answers an ask. Another member's mention of the asked agent cannot answer it |
| Seen in the room (D14, US-205) | Every room message carries `ask` (null unless it is an ask): its id, state, reason, the agent asked, whether the asker waits, and the reply's message. A change of state sends the room's event for that message. The Rooms page shows each ask and its answer as one line that opens to the text |
| Seen for one agent (D14) | `GET /api/rooms/asks?agent_id=&limit=&before=` lists an agent's asks, sent and received, newest first, with the other agent, the room, the state and the times. It answers only from rooms the caller is an active member of, whatever their role, and carries no ask text. Studio has the typed read; the agent page that shows it is `PRD-291` |
| Reaching the tools | When the room holds another agent able to answer, the room's note tells the agent it can ask with `platform_ask_agent` and how to call it when it is not attached as a tool of its own |
| Audit | A row for every ask and every reply, with ids, state and reason only |
| The migration | `prd289_w2_agent_asks_20261203`, chained onto Wave 4's. It bounds its lock waits and indexes every foreign key a delete follows |

### 15.2 Known gaps

- **Nothing was run before the pull request's CI.** No agent has asked another outside a test, and the tests use a stand-in for the model.
- **The ask tools are not pinned.** The list of always-attached tools is full, so an agent reaches them by ranking or through `platform_execute`, as the room's note tells it. Whether agents use them readily has not been seen.
- **An asked turn's tool ranking has no words to rank by.** The ask is quoted data, so the turn's request text is empty and it gets the pinned tools and the full action list.
- **A card raised in an asked turn is not announced.** The person finds it in their list of cards. Nobody is streaming that turn.
- **A waiting asker holds the room** for up to 90 seconds on top of its own turn. Another person's post waits for the room and can be told the room is busy.
- **A crash between claiming an ask and running its turn** leaves the ask waiting until it expires. Nothing is run twice.
- **The room's lock lives in one process** (11.2). An asked turn that takes the lock in the job worker's process does not exclude a turn in another API process.
- **An ask's text stays in the room when its agent is deleted,** as replies do. The inbox rows go with the agent.
- **A scheduled task or Watch asks no agent.** A later run starts no work (§12).
