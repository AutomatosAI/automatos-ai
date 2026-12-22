# PRD-303: End users in rooms — a product's people and its agents in one chat

**Status:** Draft for review, 13 Dec 2026. Nothing is built. The owner answered D1 to D4 on 13 Dec 2026, each as recommended (§8); D5 to D10 carry recommendations that stand unless changed in review. Built in pull request #1942 on the owner's word (13 Dec 2026); the points settled in the build are marked **[B]** below.
**Owner:** Gerard · **Reviewer:** Dave
**Grounded on:** `automatos-ai` `main @ e143e3b95`, read on 13 Dec 2026. 303 is the next free number: 302 is on `main`, and no open pull request, remote branch or worktree holds 303.
**Labels:** **[T]** read in code at `e143e3b95`; **[I]** intended, to be confirmed during build; **[B]** settled in the build (pull request #1942); **[?]** open for decision.
**Relates to:** `PRD-274` (Automatos for products: server keys, end users, consent, lean turns, app context), `PRD-289` (rooms), `PRD-299` (the server-key-only gate).
**Type:** Extension. Rooms, end users, lean turns and the end-user erase all exist. This joins them.

---

## 1. Introduction

PRD-274 lets a product put Automatos behind its own app. The product's server holds one server key, names each of its customers as an end user, and runs one-to-one turns for them with a lean agent.

PRD-289 gave a workspace rooms: a chat whose members are people and agents, where an agent answers when it is mentioned, in front of everyone.

The two do not meet. A product whose customers talk to each other, with agents in the conversation, cannot use a room: a room admits only members of its workspace, and a server key is refused on every room route. Such a product would have to build its own group chat and its own way of running an agent in it, outside the rules rooms already keep (a mention is data, one turn at a time, nothing private is read in front of the group).

This PRD lets a product's end users be members of a room, through the product's key. It adds four things:

1. **End users as members.** A room made by a product holds end users and agents. An end user can write a message and can be mentioned.
2. **App context on a room turn**, for that turn only, as a one-to-one turn already takes it.
3. **An agent's post with no person's message**, asked for by the product (a weekly summary, for example).
4. **Erase reaches rooms.** Erasing an end user removes the text of what they wrote in rooms.

## 2. What exists today

| | What is there | Where |
|---|---|---|
| A room's members | A person (`user_id`) or an agent (`agent_id`), exactly one of the two (`ck_chat_members_one_member`), with a role and `left_at` | **[T]** `orchestrator/core/models/rooms.py` |
| Who may join | A person active in the room's workspace, or an active agent of that workspace that can answer in chat. `ROOM_MAX_MEMBERS` 50, `ROOM_MAX_AGENT_MEMBERS` 10 | **[T]** `orchestrator/services/rooms/eligibility.py`; `orchestrator/config.py` |
| Who may open a room | A person with an active membership who is still active in the workspace. Anyone else is told it does not exist: "a server key and a widget key" among them | **[T]** `orchestrator/services/rooms/access.py` (`room_open_to`, `_persons_id`) |
| Keys on the room routes | Every `/api/rooms` route is gated by `require_workspace_permission`, which "refuses every SDK key by design: a key is never a workspace member" | **[T]** `orchestrator/api/rooms.py`, `rooms_members.py`; `orchestrator/core/auth/server_key_gate.py` |
| A message's author | A person (`author_user_id`) or an agent (`author_agent_id`), one and only one, checked in code | **[T]** `orchestrator/services/rooms/messages.py` (`ONE_AUTHOR`) |
| A mention | Data beside the text: `{"type": "agent" \| "user", "id": <int>}`. At most `ROOM_MAX_MENTIONS_PER_MESSAGE` (3) agents answer one message | **[T]** `orchestrator/services/rooms/mentions.py`; `rooms.py` |
| A room turn | One turn at a time in a room. It runs under the room's mark: reads follow the room (no person's private memory, no other conversation, no memory written), actions follow the asker, a person (`asker_id`, a `users.id`) | **[T]** `orchestrator/services/rooms/turns.py` (`_answer`); `orchestrator/core/security/room_turn.py`; `orchestrator/core/security/end_user_turn.py` (`turn_viewer`, `stores_no_memory`) |
| Extra context on a room turn | None. The post body forbids unknown fields, and the turn passes no app context, although the streaming service accepts one | **[T]** `orchestrator/api/rooms_models.py` (`PostMessageRequest`); `turns.py` (`_answer`) |
| A post with no person's message | Only a run that carries the room's own mark posts into it. The mark is set by a room's live turn, a card's resume, a scheduled task or a Watch set from a room, and a ticket handoff. No route a server key can call sets it | **[T]** `orchestrator/services/rooms/background.py`; `orchestrator/api/agent_execute.py` (no chat field) |
| An end user | An id the product makes (`^[A-Za-z0-9._:@-]{1,128}$`), a consent record with a retention period, one-to-one chats tagged `chats.end_user_id`. A turn for an end user with no consent on record answers 409 | **[T]** `orchestrator/core/models/end_users.py`; `orchestrator/api/chat_server_key.py` (`_for_its_end_user`) |
| A key's turn | Names a lean agent by its public id. No mission, plan or spoken mode. The model must be on the key's list | **[T]** `orchestrator/api/chat_server_key.py` |
| App context | Up to `APP_CONTEXT_MAX_CHARS` (8,000) characters, added to the system prompt for that turn: "never saved with the message, never in the history, never distilled into memory and never in the turn's trace" | **[T]** `orchestrator/consumers/chatbot/lean_request.py` |
| Erasing a person, in rooms | Their messages keep their row and lose their words (`parts` becomes `[{"type": "removed"}]`), mentions of them go, their memberships go, a room that holds only theirs goes | **[T]** `orchestrator/services/rooms/erasure.py` |
| Erasing an end user | Their memories, their chats' sessions, their one-to-one chats, then their consent record. It does not look at rooms, because no end user is in one | **[T]** `orchestrator/services/end_user_memory.py` (`erase`) |
| A room's events and push | Events reach signed-in members only: "any SDK key, whatever its scope" receives none. Push goes to a mentioned person of the workspace | **[T]** `orchestrator/services/rooms/delivery.py`; `orchestrator/services/notification_events/room_mention.py` |
| The switches | `ROOMS_ENABLED`, `PRODUCTS_ENABLED` and `LEAN_TURNS_ENABLED` are each off by default | **[T]** `orchestrator/config.py` |

## 3. Who this is for

A product built on PRD-274 whose customers do something together: a team, a class, a household, a group of friends. Each customer is an end user. They have no Automatos account and never see Studio. The product's server is the only caller.

## 4. Goals and non-goals

### Goals

- A product's server can make a room, put its end users and its lean agents in it, and remove them.
- An end user's message is saved as theirs, can mention an agent or another member, and starts an agent's turn exactly as a person's does.
- The product can add app context to the turns one message starts, for those turns only.
- The product can ask an agent that is a member to post once, with no person's message shown.
- Erasing an end user removes their words from every room, and is safe to run twice.
- Every rule a room keeps today still holds, for both kinds of room.

### Non-goals

- **Pictures or files in a room message.** A room message stays text. A later PRD.
- **Room events sent to the product's server as they happen.** The product reads again when it needs to. A later PRD.
- **Push to end users.** Core holds no device for an end user. The product sends its own notifications.
- **End users in Studio**, or signing in to Automatos at all.
- **A room that mixes workspace people and end users** (D2).
- **A key on the existing `/api/rooms` routes.** Those stay for people (D1).
- **Reporting a room's reply through a key.** PRD-289's content reports stay as they are.

## 5. How it works

### 5.1 A product room

A room made through this PRD's routes is a **product room**: `room_kind` is `product` **[I]**, a new core kind beside `channel` and `standup`. The kind is what keeps the two families apart:

- The product routes open only product rooms, and only those in the key's own workspace.
- The people routes (`/api/rooms`) treat a product room as they treat any room the caller is not a member of: it does not exist. No person can be added to one (D2). The existing rule that a holder of `rooms:manage` may delete any room of the workspace still holds, so an owner can remove one from Studio's side **[I]**.
- A room that is not a product room is, to a key, a room that does not exist: 404, never 403, as `access.py` answers today.

### 5.2 Members

A member becomes one of three: a person, an agent, or an end user.

- `chat_members` gains a nullable reference to the end user's consent record (`end_users.id`) **[I]**, and `ck_chat_members_one_member` becomes "exactly one of the three". One active row per end user in a room, as for a person.
- An end user joins as `member`. Room roles (`owner`, `viewer`) are for people: who runs a group is the product's business, and the key manages the room.
- An end user can be added only while their consent is on record and no erase has started (`consent_record_id`, the read a keyed turn already makes). Otherwise 409, with the message a turn gives today.
- An agent can be added only if it is a lean agent of the key's workspace, named by its public id. This is the rule a key's one-to-one turn already keeps.
- `ROOM_MAX_MEMBERS` and `ROOM_MAX_AGENT_MEMBERS` count end users and agents as they count people and agents today.

**The display name.** Core holds no name for an end user, by design. A room needs one: the turn's input says who wrote each line, and an agent that answers "well done, Sam" has to know which line was Sam's. So the product gives each end-user member a display name when it adds them, and may change it (D3).

- It lives on the membership row and nowhere else, and goes when the membership goes.
- It is at most 40 characters of letters, digits, spaces, `.`, `'` and `-` **[I]**. It is placed in a prompt beside other members' words, so it may not hold a line break or a bracket.
- **[B]** It holds at least one letter or digit and no invisible character, and two members of one room may not hold the same name (compared without case): a member must not be able to pose as another in front of the agent or the group.
- It is personal data. The product's consent wording has to cover it.

### 5.3 The routes

A new family, for server keys only (`server_key_only`, PRD-299's gate), each with a key scope. Each answers 404 unless `ROOMS_ENABLED` and `PRODUCTS_ENABLED` are both on **[I]**.

| Route **[I]** | Key scope **[I]** | What it does |
|---|---|---|
| `POST /api/product-rooms` | `rooms:manage` | Makes a product room with a title and its first members |
| `GET /api/product-rooms/{room_id}` | `rooms:read` | The room and its members |
| `POST`, `DELETE /api/product-rooms/{room_id}/members` | `rooms:manage` | Adds or removes an end user or an agent. `PATCH` changes a display name |
| `GET /api/product-rooms/{room_id}/messages` | `rooms:read` | A page of messages, read **for** an end user |
| `POST /api/product-rooms/{room_id}/messages` | `rooms:post` | Saves a message written **by** an end user. With agents mentioned, answers the stream of their turns |
| `POST /api/product-rooms/{room_id}/agent-posts` | `rooms:post` | Asks an agent member to post once (§5.6) |
| `DELETE /api/product-rooms/{room_id}` | `rooms:manage` | Deletes the room |

`rooms:read`, `rooms:post` and `rooms:manage` exist today as workspace permissions a role grants. As key scopes they are new: no key holds any of them today, and a key holds one only when it is minted with it.

**Acting for an end user.** Reading messages and posting one each name the end user the call is for (`endUserId`, the field a keyed turn uses). Core checks, on every call, that this end user is an active member of that room and that their consent is on record. A product's server that asks for the wrong person's room is refused, with the same 404 a non-member gets. The key is trusted to say who its caller is, as it is on `/api/chat`. It is not trusted to put a person in front of a room they are not in.

The access rule goes in `services/rooms/access.py`, beside the one for people, so that one place still decides who may open a chat.

**[B] The boundary is the workspace**, as it already is for end users under PRD-274: every server key of a workspace that holds the scopes reaches that workspace's product rooms and end users. A product that must be kept apart from another has its own workspace.

### 5.4 A message and its mentions

- A message gains a third author, the end user (a nullable reference to `end_users.id`, set null when that row goes) **[I]**. `ONE_AUTHOR` becomes one of three.
- The body is today's: text parts or content, mentions, `replyTo`, with today's limits (20,000 characters, 20 parts, 50 mentions). It adds `endUserId` and, optionally, `appContext` (§5.5).
- A mention is still data beside the text. Its types become `agent`, `user` and `end_user`. From a key, an agent is named by its public id and an end user by their end-user id. A mention of anyone who is not an active member of the room is refused, as today.
- What the routes answer names an end-user author or member as `{type: "end_user", id: <end-user id>, name: <display name>}`. An internal number never leaves core for an end user.
- **[B]** What a product receives is what its end users may see: a message's text parts (and the "removed" line), an agent by its public id, and a `source` cut down to its origin. An agent's reasoning, receipts and tool output do not leave core on these routes, in a page or in the stream.
- **[B]** A turn that fails reaches a product as one fixed sentence, with a code only from a short fixed list. What went wrong goes to the log: an error's own words can name a provider, a model or an internal id.
- **[B]** Text an agent showed that turned out not to be its reply (what it said before using a tool, or a draft a retry replaced) is withdrawn on the stream by a frame that carries the exact text, `room-turn-withdraw`. The product takes that text off the screen. The saved message never holds it.

### 5.5 A turn an end user starts, and its app context

A message that mentions agents starts one turn for each, in order, one at a time in the room, as today. What changes is who asked.

- **The mark names the asker as a person or as an end user, never both.** `RoomTurn.asker_id` is a `users.id` today. Every reader of the mark is listed and re-read in the build. A reader that assumed a person and finds none refuses: it never falls back to the workspace's default user.
- **Reads follow the room.** Unchanged. The turn reads no one's private memory: not the asker's memories from their one-to-one turns, not another member's. It reads no other conversation and writes no memory.
- **Actions follow the asker, and an end user has no authority in the workspace.** **[B]** The turn runs only actions marked as reads, whatever the lean agent was granted, exactly as an agent's post does (§5.6): no message in a room can change anything in the workspace. Nothing in the turn waits for a person, because no person of the workspace is there to answer a card. No admin, owner or super-admin authority applies. The turn's input names the asker as a member of the app, never as a person of the workspace.
- **The model** follows the rule for a key's turn: the agent's own, or one on both the key's list and the agent's.
- **Limits.** The key's requests and tokens a minute apply to the post and to the turns it starts.

**App context.** The post may carry `appContext`, up to `APP_CONTEXT_MAX_CHARS`. It is added to the system prompt of each turn that message starts (`with_app_context`), and is never saved, never in the room's history, never in the trace, never written to the room's field **[I]**.

One rule is the product's to keep, because core cannot check it: **an agent in a room answers in front of everyone, so app context for a room turn holds only what every member of that room may see.** The route's documentation says so in those words.

### 5.6 An agent's post with no person's message

`POST /api/product-rooms/{room_id}/agent-posts` takes an agent member's public id, an instruction, optional app context, and an `Idempotency-Key`.

- The agent runs one turn under the room's mark, with no asker, as a later run does today: it may read what the room may read, it runs only actions marked as reads, it waits for no one, and it posts one reply as itself.
- **The instruction is the product's words, not a person's.** It is the request of that one turn, marked in the input as coming from the product, as outside input is everywhere else. It is not saved as a message and nobody in the room sees it.
- The reply is saved through the one write path for a room message, with the agent as its author and a `source` that says a product asked for it and which key **[I]**.
- **The same `Idempotency-Key` again answers with the message already posted**, and starts nothing. Without this, a product that retries after a timeout posts twice in front of the group.
- **[B]** This holds when the process dies between saving the reply and recording it: the reply carries a mark made from the server key and the `Idempotency-Key`, never shown to a product, and a retry that finds a reply so marked answers it and runs nothing. One case remains: a turn that is still running after the time core takes a request for dead can be run a second time by a retry.
- **[B]** The agent must still be a lean agent when its turn starts, not only when the call was checked. If it was changed while the turn waited for the room, the turn is refused as for an agent that cannot answer.
- The room runs one turn at a time. When the room cannot be had in time, the call answers "busy" and nothing is posted. The product tries again with the same key.

### 5.7 Erase

`services/end_user_memory.erase` gains a step, after the erase mark is set and before the consent record goes:

1. Lock the product rooms the end user is in or wrote in, in id order (the order `erasure.py` and the member routes take).
2. Remove their words as a person's are removed today: `parts` becomes `[{"type": "removed"}]`, attachments and mentions are cleared, the author reference is cleared, and so are the message's retrieval context and trace.
3. Remove mentions of them from other members' messages.
4. Delete their memberships, and with them their display name.
5. Delete a room that holds only theirs: no other end user was ever a member and no other end user wrote in it.
6. Where the install keeps fields, clear the field of each room they wrote in, as `field_erasure.py` does for a person.

The erase's answer adds how many rooms they left and how many messages lost their words. A step that fails keeps the record and its erase mark, so the next call finishes it, as today. A post or a reply that is in flight when the erase starts is not saved. **[B]** Once an erase has finished, a second call answers not found, as it does today: the rooms step itself changes nothing when run again.

Two things stay, as they do for a person today. A reply an agent wrote that repeats their words is the agent's message and stays. Another member's message that quotes them stays. The product's consent wording should say that what a person writes in a group is read by the group.

**Retention.** The daily job that removes what is older than an end user's `retention_days` works on their own chats. Whether it also removes the words of their old room messages is D8.

### 5.8 What does not change

- A mention is data. The characters `@name` in a message do nothing.
- One turn at a time in a room, and the cancel of one message's turns.
- The room's conversation is given to the agent as information inside a block with a mark made for that turn. Nothing a member wrote can close the block. Display names go through the same marking.
- No room event and no push goes to a key. Core sends no push for a product room.
- `/api/chat` treats every room, product rooms included, as an id that does not exist.

## 6. Security

This PRD opens rooms to a caller that was refused on purpose. The threats, and what answers each:

| Threat | Answer |
|---|---|
| A key reaches a room of workspace people | The product routes open only rooms whose kind is `product`. Any other room is a 404 to a key. The people routes are untouched |
| A key reaches another workspace's room | A key's workspace is the key's own. The room is looked up in that workspace only |
| The product's server shows a room to an end user who is not in it | Every read and every post names the end user. Core checks the membership on each call |
| A person with no consent, or mid-erase, is written into a room | Consent is read when they are added, when they post and when a call acts for them. The erase mark refuses all three |
| A display name forges another member's line or closes the conversation block | The name's characters are limited (§5.2), and it is placed inside the marked block like every other member's text |
| One member's words steer the agent against another | Unchanged from PRD-289: the room's conversation is information, and only the asker's message is the request |
| The agent acts with someone's authority | An end user has none. The agent is lean. Nothing waits for approval. A post the product asks for runs reads only |
| Private memory leaks into the group | Unchanged: a room turn has no viewer and writes no memory. The asker's one-to-one memories are not read |
| App context shows one member's data to the others | Core cannot check it. The rule is written on the route (§5.5), and the turn's trace keeps the size, never the words |
| A retried agent post appears twice | `Idempotency-Key` (§5.6) |
| A key floods a room | The key's own limits, one turn at a time in a room, and the mention limit |

**Tests that pin today's rule and change on purpose.** Each is changed in the story that changes the rule, never loosened in passing:

- `test_prd289_w1_room_access.py`: a server key is told a room does not exist. Stays true for every room that is not a product room. A new test says the same of a product room on the people routes.
- `test_prd289_w1_room_routes.py::test_who_reaches_each_route`: keys stay refused on `/api/rooms`.
- `test_prd289_w1_room_management.py`: who may not be added. Gains the product room's rules.
- `test_prd289_w1_room_writes.py::test_one_author_exactly` and `test_prd289_w1_rooms_schema.py`: one author and one member kind, now of three.
- `test_prd289_w1_room_event_delivery.py`: a key receives nothing. Unchanged.
- `test_prd289_w1_room_erasure.py`: gains the end user's erase.

## 7. Stories

Each story is done when its tests pass in CI. Each is behind `ROOMS_ENABLED` and `PRODUCTS_ENABLED`, both off by default.

**US-C1: A product room and its members.**
- [ ] A migration adds the end-user member, the end-user author, the display name and the `product` kind. It adds columns and widens two checks. It rewrites no row
- [ ] A key with `rooms:manage` makes a product room, adds and removes end users and lean agents, renames a member, deletes the room
- [ ] An end user with no consent, or mid-erase, is refused with 409. A non-lean agent, another workspace's agent and a person are refused
- [ ] A key without the scope is refused. A publishable key and a signed-in person are refused on every product route
- [ ] A product room does not exist on `/api/rooms`, and a people room does not exist on `/api/product-rooms`
- [ ] The limits on members and agents hold

**US-C2: Reading and posting for an end user.**
- [ ] A key with `rooms:read` reads a page of messages for a member. For a non-member it is told the room does not exist
- [ ] A key with `rooms:post` saves a message as an end user's. The message carries its author and its checked mentions
- [ ] A mention of an agent member starts that agent's turn, streamed as a person's post is. One turn runs at a time
- [ ] The turn runs with no person's authority and reads only: an action that writes is refused in words, whether or not it needs approval, and no admin gate passes
- [ ] The turn reads no private memory of the asker or of any member, and writes none (a test puts a memory in the asker's one-to-one namespace and shows the room turn does not read it)
- [ ] Every reader of the room's mark is covered by a test with an end-user asker

**US-C3: App context on a room turn.**
- [ ] `appContext` on a post reaches the system prompt of each turn that post starts
- [ ] It is refused over the limit, before the message is saved
- [ ] It is in no saved message, no page of history, no field entry and no trace (the trace keeps its size)

**US-C4: An agent's post.**
- [ ] A key with `rooms:post` asks an agent member to post. One message is saved, the agent's, with its `source`
- [ ] The instruction is saved in no message and shown to no member
- [ ] The same `Idempotency-Key` again answers with the same message and starts no turn. The same key with a different body is refused
- [ ] The turn runs reads only and waits for no one
- [ ] An agent that is not a member, or a room that is busy past the wait, posts nothing

**US-C5: Erase.**
- [ ] Erasing an end user removes the words of every message they wrote in a room and leaves the "removed" line
- [ ] Mentions of them are gone. Their memberships and display name are gone. A room that held only theirs is gone
- [ ] Where fields are kept, the fields of the rooms they wrote in are cleared
- [ ] Running the rooms step again changes nothing. A second erase of a person already erased answers not found, as today
- [ ] An erase that fails part-way is finished by the next call

## 8. Decisions

| # | Decision | Recommendation |
|---|---|---|
| D1 | **A new route family, or keys on `/api/rooms`?** | **Decided, 13 Dec 2026: as recommended.** A new family (`/api/product-rooms`). Every people route assumes its caller is a person with a role in the workspace. Adding a second kind of caller to each would spread the rule that `access.py` keeps in one place |
| D2 | **May a product room hold workspace people as well?** | **Decided, 13 Dec 2026: as recommended.** No, in this PRD. Two kinds of person in one room means two sets of authority and two erasure paths in one conversation. An owner who needs to watch a product's rooms is a later question |
| D3 | **Does core hold a display name for an end user?** | **Decided, 13 Dec 2026: as recommended.** Yes, on the membership only. An agent cannot write for a group without knowing who said what. The alternative, numbering the members ("member 3"), keeps the name out of core and makes every reply worse |
| D4 | **With whose authority does a turn run when an end user asked?** | **Decided, 13 Dec 2026: as recommended.** No one's. The lean agent's granted actions only, and nothing that waits for approval |
| D5 | **The key scopes** | `rooms:read`, `rooms:post`, `rooms:manage`, as new key scopes |
| D6 | **The agent post** | One reply, reads only, an `Idempotency-Key` required |
| D7 | **What erase leaves** | The agent's replies and other members' quotes stay, as for a person today |
| D8 | **Retention and room messages** | **[?]** Either the daily job removes the words of an end user's room messages older than their `retention_days`, or a room's messages live as long as the room. Recommended: the first, so one promise covers everything a person wrote. It leaves gaps in a long-lived room's history |
| D9 | **Limits** | Today's: 50 members, 10 agents, 3 agents answering one message |
| D10 | **Studio** | Product rooms are not listed in Studio. A holder of `rooms:manage` can still delete one |

## 9. Risks

| Risk | What reduces it |
|---|---|
| The mark's readers assume a person | US-C2's last line: every reader has a test with an end-user asker, and fails closed |
| A product puts private data in a room turn's app context | The rule on the route. Nothing in core can check it |
| A migration on `chat_members` and `messages`, two busy tables | Nullable columns and wider checks only. No backfill |
| The two families drift apart | Both use the same services for members, messages, mentions and turns. Only the routes and the access rule differ |

## 10. Not checked

- Every Playbook and platform action was not traced end to end for a path by which a key could already cause a post into a room. None was found in the routes and services named in §2.
- Whether a lean agent is honoured as lean inside a room turn is read from the code (`lean_grant_for` is keyed on the agent alone). No existing test covers it. US-C2 adds one.
- What the room's shared field does with a turn that carries app context. §5.5 says it must never be written there. The build confirms how.
