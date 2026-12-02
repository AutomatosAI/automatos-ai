# PRD-287: Modules in one Studio — the module host, team rooms, approvals bound to a change, and brain scopes

**Status:** Draft for review, 2 Dec 2026. Nothing is built. Decisions D1 to D6 (§7) are proposed and wait on Gerard.
**Owner:** Dave · **Reviewer:** Gerard
**Grounded on:** `automatos-ai` `main @ 22d01d5c7`, read on 2 Dec 2026. 287 is the next free number. Also read: `automatos-enterprise` `main @ b77ce28` (ENT-005, ENT-010, `docs/war-room.md`, `docs/roadmap.md`, `docs/automatos-fit.md`).
**Labels:** **[T]** read in code at `22d01d5c7`; **[E]** read in `automatos-enterprise` at `b77ce28`; **[G]** decided by Gerard, with the date; **[I]** intended, to be confirmed during build; **[?]** open for decision.
**Relates to:** `PRD-150` (provider registry, not built), `PRD-155` (router manifest), `PRD-163` / `PRD-181` (approval grants), `PRD-204` (Watches), `PRD-261` (themes and the theme host), `PRD-270` (Marketplace bundles), `PRD-274` (server keys), `PRD-277` (editions). In `automatos-enterprise`: ENT-005 (what a module is), ENT-010 (switching a module on at install), ENT-013 (the module standard, and the War Room as the first module).

---

## 1. Introduction

An enterprise install of Automatos can be extended with modules: larger pieces of product, such as an incident room, that add their own screens to Studio and use the same Auto, board, approvals and record as everything else. `automatos-enterprise` defines what a module is: it fills a socket, and each socket keeps its own format (D-018, ENT-005 **[E]**). It also defines how the operator adds a module's workloads to an install: one line in `versions.yaml` (ENT-010 **[E]**).

Core has nothing for a module's screens. None of ENT-005's sockets puts a page or a sidebar entry into Studio. The only way in from outside is a theme's route, and that renders only while the theme is the active style **[T]**. Without a module host, every module would need its own copy of the frontend.

The first module, the War Room (specified in ENT-013), also needs three things that are useful well beyond it, and that core lacks:

- **Team rooms,** where people and agents work together. Chat today belongs to one person **[T]**.
- **Approvals bound to a change.** A grant records who approved what, but not a hash of exactly what was approved, except in Socials **[T]**. Without the hash, nothing outside core can check that the change it lands is the one a person saw.
- **Brain scopes.** Memory has no scope smaller than the workspace, so an incident's findings and guesses mix with everything else **[T]**.

This PRD builds those four parts. They are open core, under Apache-2.0, and useful to any workspace. Modules themselves, and anything about licensing them, are outside this PRD.

---

## 2. What exists today

| Area | Today | Where |
|---|---|---|
| Studio's rail | A fixed list of 11 items in three groups (OPERATIONS, WORKFORCE, WORKSPACE). An item can be gated by plan exposure (`requiredExposure`) or by role (`requiredRole: 'admin'`). The classic and mobile rails keep their own lists. | `frontend/lib/studio-menu.ts:48-95`, `components/layout/studio-sidebar.tsx`, `lib/nav-exposure.ts` **[T]** |
| Edition gating in the frontend | Deny and allow lists of routes (`SAAS_ONLY_ROUTES`, `ENTERPRISE_ROUTES`), with `isSaaS` / `isLocal` / `isEnterprise` taken from the build-time edition. Enterprise ships its own web image, built from the same source. | `frontend/lib/auth-edition.ts`, `lib/edition-name.ts`, `charts/automatos/values.yaml` (`enterpriseImage`) **[T]** |
| Pages added from outside | Only a theme can add a page. `registerRoute` serves it at `/x/<path>`, and only while that theme is the active style. A theme's nav items appear in search, not on the rail. | `frontend/lib/theme-host/types.ts:21-29`, `app/x/[...path]/page.tsx` **[T]** |
| Backend routers | About 100 plain `include_router` calls, and a static manifest of router specs. A switched-off feature's router stays mounted and answers 404, as Socials, partner packs and OIDC sign-in do. | `orchestrator/main.py`, `router_manifest.py` (PRD-155), `modules/socials/settings.py` **[T]** |
| Plug-in discovery | None. No `entry_points` call in the orchestrator. PRD-150's provider registry is still a draft. | **[T]** |
| Editions and switches | `AUTH_EDITION` is `local`, `saas` or `enterprise`. A table of named capabilities, `EditionCapabilities`, and a test that forbids comparing editions anywhere else. Features are switched by `*_ENABLED` settings; Socials adds a second switch per workspace. | `orchestrator/config.py`, `core/editions.py:80`, `modules/socials/settings.py` **[T]** |
| Auto's actions | `ActionRegistry`. A whole category of actions can already be hidden per workspace (`hidden_scope`, added for Socials). | `modules/tools/discovery/action_registry.py` **[T]** |
| Board | `board_tasks`, numbered tickets, `/api/v1/tasks`. A task records its source (`source_type`, `source_id`) and a review mode. Server keys (PRD-274) hold scopes such as `tasks:write`. | `core/models/core.py`, `api/board_tasks.py`, `api/api_keys.py:44-65` **[T]** |
| Approvals | `approval_grants` for a board task, a Playbook run or a tool call, with a risk tier, the person who granted it and a `details` field. Every state change is audited. Grants expire and can be revoked. No grant records a hash of what was approved, except in Socials. | `core/models/approval_grants.py`, `api/approval_grants.py`, `modules/socials/service.py` **[T]** |
| Brain | Memory and its profiles, the Knowledge Graph, documents and RAG. No scope smaller than the workspace. | `modules/memory`, `api/knowledge_graph.py`, `modules/knowledge` **[T]** |
| Audit | `audit_logs`, read through the governance API; structured audit logging. | `api/governance.py`, `core/services/audit_service.py` **[T]** |
| Chat | A chat belongs to one user (`chats.user_id`, `visibility`, `kind`). External channels (Slack, Discord, Telegram, WhatsApp) exist. No conversation has several people and agents as members. | `core/models/core.py`, `orchestrator/channels/` **[T]** |
| In `automatos-enterprise` | The Executor applies only a grant bound to a change's hash. It is installed switched off, because nothing in core can hand it such a grant. | ENT-002, ENT-010 **[E]** |

---

## 3. Goals and non-goals

### Goals

- **One Studio.** A module adds pages, a rail entry, Auto actions and cards to the one frontend, through a manifest. There is never a second copy of the frontend.
- **One place that says whether a module is on,** and why not when it is not.
- **Team rooms** that any workspace can use, and that an incident room can be built on.
- **Approvals bound to a change,** for every kind of grant, that a service outside core can fetch once and check.
- **Brain scopes,** so an incident's findings are kept and read apart from the workspace's.

### Non-goals

- **Any module.** The War Room is specified in ENT-013 in `automatos-enterprise`. Other modules get their own specs.
- **Licensing.** Core asks one provider which modules an install may use (§4.4). Core's own provider answers "none". How an install is licensed is not specified here.
- **Replacing ENT-005's sockets.** A partner pack stays a partner pack. The manifest (§4.2) is the format of one more socket.
- **Modules in the `local` and `saas` editions.** The host is on in `enterprise` only (D4).
- **Loading code at run time.** A module is compiled into an image; nothing adds a screen to a running install.

---

## 4. Design

### 4.1 What a module may count on (all waves)

A module's manifest names the core services it needs, each with a version. The host refuses to switch on a module whose needs the core does not meet, and says which one is missing.

| Service | Name in a manifest | What a module may do with it | State |
|---|---|---|---|
| Auto | `auto.actions@1` | Add actions in one category of its own, hidden while the module is off | Built **[T]** |
| Board | `board@1` | File and update tickets with `source_type = "module"` and its id | Built **[T]** |
| Approvals bound to a change | `approvals.hash-bound@1` | Ask for a grant bound to a change's hash; a server key fetches it once | Wave 3 |
| Brain scopes | `brain.scopes@1` | Write and read a scope of its own | Wave 4 |
| Audit | `audit@1` | Every action audited with its module id | Wave 1 |
| Team rooms | `rooms@1` | Open a room, add people and agents, post as the module | Wave 2 |
| Watches and alerts | `watches@1` | Be told when a Watch fires or an alert arrives | Built **[T]** |
| Notifications and Automatos Go | `notify@1` | Notify a person; ask for an approval from the phone | Built |

**A module never widens a service.** It acts within the permissions of the person or agent it acts for. This repeats ENT-005's rule for every socket **[E]**.

### 4.2 The module manifest (Wave 1)

A module ships a manifest, `automatos-module/v1`, beside its code. ENT-005's module card lists and describes a module **[E]**; the manifest says what the module adds to Studio.

```json
{
  "schema": "automatos-module/v1",
  "id": "example",
  "version": "0.1.0",
  "name": "Example",
  "summary": "One sentence a person reads on Settings → Modules.",
  "icon": "box",
  "core": ">=0.13.0",
  "needs": ["board@1", "rooms@1"],
  "contributes": {
    "rail": {"label": "Example", "href": "/m/example"},
    "pages": ["/m/example", "/m/example/items/:id"],
    "api": "/api/m/example",
    "auto_actions": "example",
    "cards": ["command-center.summary@1"]
  },
  "workloads": ["example-runner"]
}
```

- **`contributes` is all a module may add.** Its pages live under `/m/<id>/`, its API under `/api/m/<id>/`, and its Auto actions in one category named for it. It cannot put a page anywhere else, or replace a core page.
- **`workloads`** names what must run in the cluster for the module to work. The operator installs them through `versions.yaml` (ENT-010 **[E]**). Studio never installs a workload.
- **Unknown fields are refused,** as the partner pack format refuses them **[T]**.

### 4.3 Screens without a second frontend (Wave 1)

- **Compiled in, never loaded.** A module's frontend code is compiled into the enterprise web image that already exists. The build writes the list of the modules it compiled. The `local` and `saas` images are built without module code (D2).
- **A MODULES group on the rail.** It holds each module that is on, in the order an admin sets, below OPERATIONS. Studio's, the classic and the mobile rail read the same list.
- **One route host.** `frontend/app/m/[module]/[...path]` renders a module's page only when the module is on. Otherwise one page says why, with the next step for an admin. `/m/` joins the enterprise edition's allowed routes.
- **One look.** A module's pages use Studio's components and the active style. A module registers no theme slot, and a theme cannot draw a module's page.
- **Cards and search.** A module may add a card to Command Center through a named slot. Its pages appear in search.

### 4.4 The module host in the backend (Wave 1)

- **A module's state.** For each module the host knows four things: installed (in the image, and its workloads reported running), allowed (the entitlement provider says yes), switched on (an admin turned it on), and read-only (the provider says the module may show its records but not start new work).
- **`GET /api/modules`** lists each module with its state, and the reason for each part that is false. Any signed-in member may read it.
- **`require_module(id)`** is the one dependency for a module's routes. A route of a module that is off answers 404, as Socials and partner packs do **[T]**. In read-only, a module's reads answer and its writes are refused with a message saying why. A module's routers are listed in the router manifest (PRD-155) as optional.
- **The entitlement provider.** Core asks one provider which modules the install may use, and which are read-only. Core's own provider answers "none". A provider is chosen at build time, never by a setting a person can change at run time (D3). Core never reads a licence itself.
- **On in `enterprise` only.** `EditionCapabilities` gains `modules`. A test fails if a module route is reachable in `local` or `saas`.
- **A module's tables** are created by migrations that chain onto core's one Alembic head, like every other migration, whether or not the module is on (D5). Switching a module off never drops a table.

### 4.5 Settings → Modules (Wave 1)

An admin page that lists every module the image holds, with its state and the next step:

| State | What the admin sees |
|---|---|
| Installed and allowed, switched off | **Turn on.** The rail shows it at once |
| Allowed, workloads not running | The exact `versions.yaml` line the operator must add |
| Installed, not allowed | **Ask for it:** one ticket on the board for the install's owner, naming the module. Asking twice files one ticket |
| Read-only | Since when, and that its records are kept |

- **Turning a module on or off** is audited and takes effect at once, for the whole install (D4).
- **Turning off keeps everything.** The module's rail entry, pages and Auto actions go, and it starts no new work. Its tables, tickets, rooms and audit stay. Turned on again, it shows everything it had.
- **Deleting a module's data** is a separate step for an admin, with a warning that lists what will go.

### 4.6 Team rooms (Wave 2)

A room is a conversation with several people and agents in it. An incident room and a standup are the same thing with different rules for who speaks (`docs/war-room.md` in `automatos-enterprise` **[E]**).

- **What a room is.** A chat with members (people and agents), a kind (`incident`, `standup` or `channel`) and an optional brain scope. It extends `chats` and `messages` with a members table, rather than building a second chat (D6) **[I]**.
- **Who speaks.** People post at any time. Auto, as the room's watchkeeper, opens it, assigns work and posts summaries. Any other agent posts only when @mentioned, by a person, by Auto or by another agent. Without this rule every agent answers every message.
- **What a mentioned agent reads:** the room's brain scope and the message that mentioned it, not the whole transcript.
- **Clearance follows the least-privileged member.** Everyone in a room sees every message, so an agent writes for the member with the least access. If a contractor is in the room, an agent with access to a database posts its conclusion, not the rows.
- **Tenancy.** A room belongs to one workspace. Every member must belong to it, and every query is scoped to it.
- **Where it shows.** Studio's chat lists a person's rooms. Automatos Go shows a room and posts to it.
- **What a room leaves behind.** When it closes, Auto writes the outcome to the room's board ticket, if it has one, and a draft summary built from the room's messages, brain entries and grants.

### 4.7 Approvals bound to a change (Wave 3)

- **A proposal carries a hash.** A ticket can hold options, each a structured change. The board computes a hash of each option. When a person approves one, the grant records its hash.
- **The same for every kind of grant.** The hash becomes part of `approval_grants`, for board tasks, Playbook runs and tool calls alike. Socials moves onto it, in the same pull request if that is small enough.
- **Fetched once.** `GET /api/v1/grants/{id}` returns a grant and its hash to a server key holding a new scope, `grants:read`, which reads grants and nothing else. A grant is spent when it is fetched, and is never returned twice.
- **Approve from the phone.** Automatos Go shows the option, its diff and its hash, and asks for a passkey.
- **The approver's signature travels with the grant.** `automatos-enterprise` proposes that a grant is signed by the approver and capped by an allow-list the customer holds (D-011 **[E]**). D-011 proposes a DSSE envelope over the hash, the Executor the grant is for, its kind and its expiry, verified with Ed25519. The board stores the approver's signed envelope, and the fetch returns it with the grant. The board never holds a key that signs for a person. D-011 starts with keys issued to approvers, with signing by passkey on the phone next; which one the first build uses is settled before Wave 3 starts **[?]**.

### 4.8 Brain scopes (Wave 4)

- **Scopes.** Memory gains a scope beside the workspace's own: an incident first, later a service or a control. A finding is written to a scope, and only members of the scope's room read it.
- **Entry kinds.** Each entry is marked as a hypothesis, a finding, a decision or evidence.
- **Retiring an entry.** A finding that names the hypothesis it replaces retires it, so the next reader does not chase it.
- **Promotion.** When a scope closes, Auto proposes lessons for the workspace's brain, and a person accepts each one.

### 4.9 Docs (each with the wave that changes the behaviour)

- The manifest's schema and a page for module authors: `docs/modules/`.
- Settings → Modules, and team rooms, in the user docs.
- Auto's skill: how to answer "why can't I see this module?", and how rooms work.

---

## 5. User stories and waves

Every story ships with the test that fails without it. CI is the gate.

### Wave 1 — The module host

- **US-101: A module is described by a manifest.** As a maintainer, I want every module described the same way, so that the host can check it before it is switched on.
  - [ ] `automatos-module/v1` has a schema. Unknown fields, a page outside `/m/<id>/`, an API outside `/api/m/<id>/` and an id that clashes are refused.
  - [ ] A module whose `needs` the core does not meet is listed as unavailable, naming what is missing.
- **US-102: The host knows each module's state.**
  - [ ] `GET /api/modules` returns each module with installed, allowed, switched on and read-only, and the reason for each that is false.
  - [ ] Core's own entitlement provider answers "none", so in core's build every module is "not allowed".
  - [ ] In `local` and `saas` the route answers with an empty list, and no module route is reachable; a test calls each.
- **US-103: A module's routes are guarded in one place.**
  - [ ] `require_module(id)` answers 404 for a module that is off, for any reason.
  - [ ] In read-only, reads answer and writes are refused with a reason.
  - [ ] A test fails if a router under `/api/m/` is mounted without it.
- **US-104: The rail shows modules.** As a member, I want the modules that are on in my rail, so that I can find them.
  - [ ] A MODULES group appears below OPERATIONS, in the admin's order; with no module on, it is not drawn.
  - [ ] Studio's, the classic and the mobile rail read the same list.
- **US-105: One route host for module pages.**
  - [ ] `/m/<id>/...` renders the module's page when it is on; otherwise one page says why, and an admin sees the next step.
  - [ ] A test module, compiled into the test build only, proves both.
- **US-106: Settings → Modules.** As an admin, I want to see every module and turn on the ones we may use, so that I need not ask the operator for a switch.
  - [ ] Each module shows its state and next step, as in §4.5.
  - [ ] Turning a module on or off is audited and shows in the rail at once.
  - [ ] "Ask for it" files one ticket for the install's owner, and asking again files no second one.
  - [ ] A module turned off and on again shows every record it had; deleting its data is a separate step with a warning.
- **US-107: A module's actions are audited as its own.**
  - [ ] An audit entry written by a module carries its id, and the governance audit log can filter by it.

### Wave 2 — Team rooms

- **US-201: A room with people and agents.** As a workspace member, I want a room where people and agents work together, so that an incident or a standup has one place.
  - [ ] A room has members, a kind and an optional brain scope; every member belongs to the room's workspace.
  - [ ] People post at any time, and every member sees every message.
  - [ ] The migration chains onto the one head and survives a database that `create_all` built.
- **US-202: Agents speak only when asked.**
  - [ ] An agent other than the watchkeeper replies only when @mentioned; a test sends ten messages and gets no agent reply without a mention.
  - [ ] A mentioned agent receives the room's scope and the message, not the transcript.
- **US-203: Clearance follows the least-privileged member.**
  - [ ] With a viewer in the room, no agent post holds a field that viewer may not read.
- **US-204: Rooms in Studio and on the phone.**
  - [ ] Studio's chat lists a person's rooms; Automatos Go shows a room and posts to it.
- **US-205: A room leaves a record.**
  - [ ] Closing a room writes the outcome to its ticket, if it has one, and a draft summary from its messages, brain entries and grants.

### Wave 3 — Approvals bound to a change

- **US-301: A grant records what was approved.**
  - [ ] The board computes an option's hash; the same change always gives the same hash, and a change of one byte gives another.
  - [ ] A grant covers only the hash it records, for board tasks, Playbook runs and tool calls.
- **US-302: A grant is fetched once.**
  - [ ] A server key with `grants:read` reads a grant and nothing else.
  - [ ] A grant fetched once is never returned again; an expired or revoked grant is refused.
  - [ ] The fetch returns the approver's signature over the hash, and a test checks it with the approver's public key.
- **US-303: Approve from the phone.**
  - [ ] Automatos Go shows the option, its diff and its hash, and approves with a passkey.

### Wave 4 — Brain scopes

- **US-401: Scopes and entry kinds.**
  - [ ] Memory is written to and read from a scope; a reader outside the scope's room gets nothing from it.
  - [ ] Each entry is a hypothesis, a finding, a decision or evidence.
- **US-402: A confirmed finding retires a guess.**
  - [ ] A finding that names the hypothesis it replaces retires it, and a query no longer returns the retired entry unless asked.
- **US-403: Lessons are promoted with a yes.**
  - [ ] When a scope closes, Auto proposes lessons, and a person accepts each before it reaches the workspace's brain.

---

## 6. Changes that need the maintainer's yes

AGENTS.md asks for a maintainer's yes before these:

- **Permissions.** A new server-key scope (`grants:read`); room membership and clearance; a new admin page.
- **New tables.** Rooms and their members, grant hashes, memory scopes, and each module's own tables.
- **A new route family.** `/api/modules` and `/api/m/<id>/`.
- **A build change.** The enterprise images compile module code; the public images do not.

---

## 7. Decisions

All proposed, for Gerard.

| # | Decision | Recommended | Why |
|---|---|---|---|
| D1 | Is the base open core? | Yes: the host, team rooms, approvals bound to a change and brain scopes are all Apache-2.0 | Each is useful to any workspace, and none needs a module to be worth having. |
| D2 | Where module code is compiled | Into the enterprise web and API images only | The enterprise web image already exists, and the public images stay free of module code. |
| D3 | How the entitlement provider is chosen | At build time; core's own provider answers "none" | A provider chosen by a run-time setting could be switched by anyone who can change a setting. |
| D4 | On for the whole install, or per workspace | For the whole install, by an admin. Per-workspace switches can follow if a customer needs them | An enterprise install is one customer, and Socials shows a second switch can be added later. |
| D5 | Where a module's tables are created | In core's migration chain, whether or not the module is on | One Alembic head stays true, and switching a module off needs no migration. |
| D6 | Rooms: new tables, or `chats` extended | Extend `chats` with a room kind and a members table | Reuse first: one chat surface in Studio and Automatos Go. |

---

## 8. How we will know it worked

- **A module needs no change to the host.** The War Room (ENT-013) adds its screens, actions and tables without changing the rail, the route host or `GET /api/modules`. If it needs a change, the host was missing something, and this PRD is updated.
- **Rooms are used outside incidents.** At least one workspace runs a standup in a room.
- **A grant can be checked outside core.** The Executor fetches a grant once and lands only the change whose hash it carries.
- **One Studio.** There is still one frontend codebase, and the public images hold no module code; a CI check lists what each image contains.
