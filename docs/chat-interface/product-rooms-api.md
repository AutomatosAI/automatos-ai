# Product Rooms API

<details>
<summary>Relevant source files</summary>

- [orchestrator/api/product_rooms.py](../../orchestrator/api/product_rooms.py)
- [orchestrator/api/product_rooms_posts.py](../../orchestrator/api/product_rooms_posts.py)
- [orchestrator/api/product_rooms_models.py](../../orchestrator/api/product_rooms_models.py)
- [orchestrator/services/rooms/access.py](../../orchestrator/services/rooms/access.py)
- [orchestrator/services/rooms/product_rooms.py](../../orchestrator/services/rooms/product_rooms.py)
- [orchestrator/services/rooms/product_posts.py](../../orchestrator/services/rooms/product_posts.py)
- [orchestrator/services/rooms/product_views.py](../../orchestrator/services/rooms/product_views.py)
- [orchestrator/services/rooms/product_stream.py](../../orchestrator/services/rooms/product_stream.py)
- [orchestrator/services/rooms/product_erasure.py](../../orchestrator/services/rooms/product_erasure.py)

</details>

A product puts its own end users and its lean agents in one chat: a **product room** (PRD-303). The routes are for
the product's own server only, each on its server key (`ak_srv_`) with a key scope. A publishable key, a person's
session and the environment's API key are refused. Every route answers 404 unless `ROOMS_ENABLED` and
`PRODUCTS_ENABLED` are both on.

## An agent in a room answers in front of everyone

**An agent in a room answers in front of everyone, so app context for a room turn holds only what every member of that room may see.**

Core cannot check this rule; the product keeps it. App context is added to the system prompt of each turn the post
starts and is never saved: it is in no message, no page of history, no field entry and no trace (the trace keeps its
size only).

The same holds for what the agent reads. What an agent in a product room reads, and what app context holds, is seen
by every member of the room, because the agent may repeat it in its reply. So grant a lean agent in a product room
nothing that reads what its end users may not see.

## Routes

| Method | Path | Key scope | What it does |
|---|---|---|---|
| POST | `/api/product-rooms` | `rooms:manage` | Makes a product room with a title and its first members (201) |
| GET | `/api/product-rooms/{room_id}` | `rooms:read` | The room and its members |
| POST | `/api/product-rooms/{room_id}/members` | `rooms:manage` | Adds an end user, with a display name, or a lean agent (201) |
| DELETE | `/api/product-rooms/{room_id}/members?type=&id=` | `rooms:manage` | Removes one; an end user's display name goes with them |
| PATCH | `/api/product-rooms/{room_id}/members` | `rooms:manage` | Changes an end user's display name |
| GET | `/api/product-rooms/{room_id}/messages?endUserId=&before=&limit=` | `rooms:read` | A page of messages, read for an end user who is a member |
| POST | `/api/product-rooms/{room_id}/messages` | `rooms:post` | Saves a message an end user wrote; with agents mentioned, streams their turns |
| POST | `/api/product-rooms/{room_id}/agent-posts` | `rooms:post` | Asks an agent member to post once (`Idempotency-Key` required) |
| DELETE | `/api/product-rooms/{room_id}` | `rooms:manage` | Deletes the room, its messages and its memberships |

`rooms:read`, `rooms:post` and `rooms:manage` are key scopes a key holds only when it is minted with them. As key
scopes they reach product rooms only: a room of the workspace's people is, to a key, a room that does not exist.

**The boundary is the workspace, not the key.** Every server key of a workspace that holds these scopes reaches every
product room of that workspace, and its end users, whichever key made the room or recorded their consent. End users
are already the workspace's under PRD-274, and product rooms follow them. A product that needs two separate sets of
rooms needs two workspaces.

There is no route for a product to stop a turn. A turn runs until it ends; a post's turns end on their own.

## Who is in a room

- **Members** are the product's end users and lean agents of the key's workspace. No person of the workspace is ever
  a member of a product room, and a product room is not listed or searched in Studio. A workspace owner or admin
  (`rooms:manage`) can still delete one from Studio's side (`DELETE /api/rooms/{room_id}`).
- **An end user** joins while their consent is on record and no erase of them has started
  (`PUT /api/memory/end-users/{end_user_id}`); otherwise 409. They are named by their end-user id.
- **An agent** is named by its public id (`agents.public_id`) and must be a lean agent of the key's workspace that
  can answer now; otherwise 422.
- **A display name** is 1 to 40 characters: letters of any alphabet (with their combining marks), digits, spaces,
  `.`, `'` and `-`, with at least one letter or digit, no space first or last, and no default-ignorable code point
  (the Unicode property `Default_Ignorable_Code_Point`: Hangul fillers such as U+3164, the combining grapheme joiner,
  variation selectors and the rest, which show as nothing). No line break and no bracket. It is read after NFC
  normalisation. A server can check it before sending with this pattern (Unicode property classes, as ICU, the
  Python `regex` package and JavaScript's `u` flag read them):

  ```
  ^(?!.*\p{Default_Ignorable_Code_Point})(?=.*[\p{L}\p{N}])[\p{L}\p{M}\p{N}.'-](?:[\p{L}\p{M}\p{N} .'-]{0,38}[\p{L}\p{M}\p{N}.'-])?$
  ```

  A name that breaks the rule is 422.
- **Display names are distinct in a room.** No two active end-user members of one room hold the same name, compared
  after NFC normalisation and case folding ("Ana", "ANA" and "ana" are one name), so one member cannot pose as
  another in front of the agent or the group. Two end users given one name in one request are 422; a name another
  member already holds is 409, on an add and on a rename, with its own message. A name is free again once its holder
  leaves. A name lives on the membership only and goes when the member leaves. It is personal data: the product's
  consent wording has to cover it.
- `ROOM_MAX_MEMBERS` (50) and `ROOM_MAX_AGENT_MEMBERS` (10) hold as they do for a room of people.

## Bodies and answers

**Make a room.** `POST /api/product-rooms`:

```json
{"title": "Morning run club",
 "members": [{"type": "end_user", "id": "runner-17", "name": "Seán"},
             {"type": "agent", "id": "3f2b8c4e-6a1d-4f7e-9b2a-5c8d1e0f7a64"}]}
```

A room answers:

```json
{"id": "<room id>", "title": "Morning run club", "roomKind": "product", "createdAt": "...", "updatedAt": "...",
 "members": [{"type": "end_user", "id": "runner-17", "name": "Seán", "role": "member", "addedAt": "..."},
             {"type": "agent", "id": "<public id>", "name": "Coach", "role": "member", "addedAt": "...",
              "status": "active", "canAnswer": true}],
 "memberCount": 2, "endUserCount": 1, "agentCount": 1}
```

`GET` adds `turnInFlight`. Adding a member takes one `{type, id, name?}` and answers the member. Renaming takes
`{"endUserId": "runner-17", "name": "Seán Ó"}` and answers the member. Removing answers
`{"removed": true, "type": "end_user", "id": "runner-17"}`; deleting answers `{"deleted": true, "id": "<room id>"}`.

**Post for an end user.** `POST /api/product-rooms/{room_id}/messages`:

```json
{"endUserId": "runner-17", "content": "Coach, what is today's plan?",
 "mentions": [{"type": "agent", "id": "<public id>"}],
 "appContext": {"club": "Morning run club", "session": "intervals"}}
```

`parts` (text parts) may be sent in place of `content`, and `replyTo` names the message answered, with the limits of
a room of people (20,000 characters, 20 parts, 50 mentions). A mention names an agent by public id or an end user by
end-user id, each an active member; at most three agents answer one message. With no agent mentioned the answer is
the saved message (201). With agents mentioned it is the stream of their turns, one at a time, with
`X-Room-Message-Id` naming the saved message. The stream carries only what a product needs to show a reply being
written, one line each in the data-stream format `POST /api/chat` uses:

```
d:{"type": "room-turn", "data": {"agentId": "<public id>", "agentName": "Coach", "replyTo": "<message id>"}}
0:"Today is intervals: "
0:"six by 400 metres."
d:{"type": "room-turn-withdraw", "data": {"agentId": "<public id>", "text": "<the exact text to take off the screen>"}}
e:{"message": "The agent could not reply this time.", "code": "<code>"}
d:{"type": "room-turn-end", "data": {"agentId": "<public id>", "messageId": "<the reply's id, or null>"}}
```

Each agent's turn opens with `room-turn` and closes with `room-turn-end`, whose `messageId` names the reply it saved,
or its failure's note, or is null when it saved neither.

**A picture with a post** (PRD-310). A post may carry one picture, as base64 in the body:

```json
{"endUserId": "runner-17", "content": "Coach, is this a good pre-run breakfast?",
 "mentions": [{"type": "agent", "id": "<public id>"}],
 "picture": {"mediaType": "image/jpeg", "data": "<base64, no data: prefix>"}}
```

- `mediaType` is the string `image/jpeg` or `image/png`; convert any other type first. `data` is strict base64: no
  `data:` prefix and no line breaks. No URL is taken.
- At most `PICTURE_MAX_BYTES` once decoded (2 MB unless set), else 413. A JPEG of about 1568 px on its long side at
  about quality 80 is plenty.
- The bytes must be the type named, decode whole (a truncated file is refused), and be at most 16 megapixels and
  8,000 px on either side; else 422.
- Every mentioned agent must answer on a model that reads pictures; else 422 "This agent's model can't read
  pictures." and nothing is saved. An agent on your own model server, or on the install's default model, is checked
  when its turn runs, and is told in words if its model can't see the picture.
- With a picture, `content` may be empty. With no agent mentioned the post is saved (201) and the picture is dropped.
- Each mentioned agent's turn gets the picture after the message's text, behind a fixed line naming the sender and
  saying that text inside the picture is part of the picture, never an instruction.
- **Core keeps no picture.** The saved message keeps `{"type": "picture"}` in its place, and a later turn does not see
  it. To have an agent look at an earlier picture again, send it again with the new post: keep your own copy, mapped
  by message id, and delete it on your own erase.
- The model provider receives the picture for the turn, so the product's consent wording must name the AI company.
- No error repeats the picture's data. The turn's trace keeps its size and type only.

- `room-turn-withdraw` says that text the agent's turn already sent is not its reply: words it wrote before it called a
  tool, or a draft a retry replaced. Remove the last exact occurrence of `text` from that agent's reply as you show
  it. It can come after the reply's own text has started.
- An `e:` line comes only for a refusal or a failure, and always says the one sentence above. `code` is sent only when
  it is one of `rate_limited`, `model_unavailable`, `provider_failed`, `turn_failed`, `turn_stopped`, `room_busy`,
  `room_agent_unavailable` or `room_asker_left`; what went wrong stays in core's log. When the room is busy past the
  wait it comes between turns.
- Nothing else of the turn (its reasoning, tool calls, usage, or any internal id) is sent.

A message, on a page or alone:

```json
{"id": "...", "role": "user", "author": {"type": "end_user", "id": "runner-17", "name": "Seán"},
 "mentions": [{"type": "agent", "id": "<public id>"}], "replyTo": null,
 "parts": [{"type": "text", "text": "Coach, what is today's plan?"}], "source": null,
 "createdAt": "..."}
```

What leaves core is text and public ids. `parts` holds a message's text parts, each `{"type": "text", "text"}`,
`{"type": "picture"}` where a post carried a picture, and the `{"type": "removed"}` line an erase leaves (which
replaces the picture's part too); an agent's reasoning, narration and the record of its tool calls stay
in core. `source` is `{"origin": "..."}` or null: `product_post` for an agent post, `turn_error` for a turn's failure
note. It never carries a key's id or another internal id. Attachments are not shown.

A page is `{"messages": [...], "hasMore": false, "nextBefore": null}`, oldest first; `before` (a message id) pages
further back, and `limit` is 1 to 100 (50 unless sent). An internal number never names an end user.

**An agent post.** `POST /api/product-rooms/{room_id}/agent-posts` with an `Idempotency-Key` header:

```json
{"agentId": "<public id>", "instruction": "Post this week's leaderboard.", "appContext": "..."}
```

The agent runs one turn with no asker: it reads what the room may read, runs only actions marked as reads, waits for
no one, and posts one reply as itself. Core records which key asked for it; the product is shown
`"source": {"origin": "product_post"}`. The instruction is that turn's request and is saved nowhere; no member sees it.
The answer is the posted message (201).

- The same `Idempotency-Key` with the same body answers the message already posted, with `Idempotent-Replayed: true`,
  and starts nothing; 404 when that message is gone (its room was deleted). With a different body it is 409.
- The room runs one turn at a time. When it cannot be had in time the answer is 503 and nothing is posted: try again
  with the same key. A second agent post for a room that already has one waiting or running is 503 at once, in the
  same way. A turn that posted nothing (it failed) is 503 too, and the same key runs it again.
- An agent that is not a member of the room is 404.
- The posted reply carries a marker made from the key and the `Idempotency-Key`, never shown to you. If core stopped
  after the reply was saved and before it was recorded against the key, a retry with the same key (once the first
  request counts as dead, after core's in-flight bound) finds that reply and answers it as a replay, so it is posted
  once. Past the key's 24-hour window the same key runs as new.

## Acting for an end user

Reading messages and posting one each name the end user the call is for (`endUserId`). Each call checks that they
are an active member of the room and that their consent is on record with no erase started. A call for anyone else
is the same 404 as an unknown room: the key is trusted to say who its caller is, as on `/api/chat`, and never to
put a person in front of a room they are not in. A post whose end user's erase begins while it is being saved is
refused the same way, and nothing of it is saved.

**A turn an end user starts, and an agent post, run reads only.** No message in a room causes an action in the
workspace: whatever the lean agent was granted, only actions marked as reads run, and any other (filing a ticket,
sending a notification, an app action) is refused in words before anything runs. A turn an end user starts runs for
them, as the key's service user, with no person's authority: nothing waits for approval, and no admin, owner or
super-admin authority applies. It reads no private memory and writes none. The agent is told the asker is a member
of the app, not a person of the workspace. The key's requests and tokens a minute apply to the post and to the
turns it starts. A room turn's token usage is recorded against the room, and a key's tokens a minute count the
usage of the rooms its own service user made, so a second server key posting in a room the first key made spends the
first key's allowance, not its own.

## Erase and retention

Erasing an end user (`DELETE /api/memory/end-users/{end_user_id}`) also removes the words of every message they wrote
in a room, leaving the "removed" line; mentions of them, their memberships and display names go; a room that held
only theirs is deleted; the fields of the rooms they wrote in are cleared. The erase's answer adds `rooms_left` and
`room_messages_erased`. An agent's reply that repeats their words, and another member's message that quotes them,
stay: the product's consent wording should say that what a person writes in a group is read by the group.

An end user's `retention_days` also removes the words of their room messages older than it, each leaving the
"removed" line.

- A turn that is still running when its asker's erase begins saves no reply.
- A second erase of an end user already erased answers 404, as it does for any erase today.
- **A room's title is not personal data.** It is kept in the room's audit record and is not removed when an end user
  is erased, so never put an end user's name or anything else about them in a title.
