# PRD-287: The module host — modules and their parts in one Studio, and team chat

**Status:** Draft for review, 2 Dec 2026. Nothing is built. It specifies core's share of the module design of 2 Dec 2026. That design's recommendations stand unless Gerard changes them; the decisions here (§7) follow them.
**Owner:** Dave · **Reviewer:** Gerard
**Grounded on:** `automatos-ai` `main @ 22d01d5c7`, read on 2 Dec 2026. 287 is the next free number. Also read: `automatos-enterprise` `main @ b77ce28` (ENT-005, ENT-010, `docs/war-room.md`, `docs/messaging.md`).
**Labels:** **[T]** read in code at `22d01d5c7`; **[E]** read in `automatos-enterprise` at `b77ce28`; **[I]** intended, to be confirmed during build; **[?]** open for decision.
**Relates to:** `PRD-150` (provider registry, not built), `PRD-155` (router manifest), `PRD-204` (Watches), `PRD-261` (themes and the theme host), `PRD-270` (Marketplace bundles), `PRD-274` (server keys), `PRD-277` (editions). In `automatos-enterprise`: ENT-005 (sockets), ENT-010 (module images and charts), ENT-013 (the module standard and the install tooling).

---

## 1. Introduction

### 1.1 Words

"Module" has meant several things. This PRD uses one meaning for each word:

- A **module** is what a customer switches on and sees in the sidebar: the War Room, for example. It has one id, one version and one manifest.
- A **part** fills one socket. A module is a named set of parts. The sockets of ENT-005 stay as they are **[E]**, and two are added: **screens** and **records** (§4.3).
- A part takes one of three **forms**:
  - **data:** agents, Playbooks, packs, record types, described pages;
  - **service:** a program in its own containers;
  - **built-in:** code compiled into core that a described page cannot express.
- The **module host** is the part of core that reads manifests, keeps the list of modules, and answers "may this workspace use this module?".

### 1.2 The problem

Core has no list of modules, no way to ask whether a workspace may use one, and no way for anything to add a sidebar entry **[T]**. Without these, a module needs its own copy of the frontend:

- **The sidebar is a fixed list in code.** The classic rail and the phone-width menu each keep their own list **[T]**.
- **Only a theme can add a page**, under `/x/...`, and only while it is the active theme **[T]**.
- **The browser cannot ask what an install has.** The edition is fixed when the frontend image is built **[T]**.
- **A module has nowhere to keep its own records** inside the platform.
- **There are no team rooms.** Chat belongs to one person **[T]**, and the War Room is a room where people and agents work together.

This PRD builds the module host, the two new sockets, the loader for built-in parts, and team chat. All of it is open core.

---

## 2. What exists today

| Area | Today | Where |
|---|---|---|
| Studio's sidebar | A fixed list of 11 items in three groups. An item can be gated by plan exposure or by role. The classic rail and the phone-width menu keep their own lists. | `frontend/lib/studio-menu.ts:48-95`, `components/layout/studio-sidebar.tsx` **[T]** |
| Themes' menus | Themes draw their menu from Studio's list through `useCoreNav()`. | `frontend/lib/theme-sdk/navigation.tsx:102` **[T]** |
| Pages from outside | Only a theme can add one. `registerRoute` serves it at `/x/<path>`, only while that theme is active. Theme code is not isolated. It is kept safe by review, signing and revocation. | `frontend/lib/theme-host/types.ts:21-29`, `docs/theme-host/security-model.md` **[T]** |
| What an install offers | The browser cannot ask: the edition is fixed at build time. Automatos Go can ask: core serves it a list of capabilities. | `frontend/lib/edition-name.ts`, `orchestrator/services/mobile/discovery.py` **[T]** |
| Pluggable code | Sign-in methods register through one table read at start. Nothing else does. No `entry_points` call. PRD-150's provider registry was never built. | `orchestrator/core/auth/sign_in_methods.py` **[T]** |
| Server keys | Keys bound to one workspace, with scopes. | `orchestrator/core/auth/scopes.py`, `api/api_keys.py` **[T]** |
| Reserved publishers | Themes already hold a reserved publisher id that only our signature may use. | `orchestrator/api/themes_import.py` **[T]** |
| Marketplace bundles | Member types are agent, tool, skill, plugin, Playbook and LLM. There is no module type. | `orchestrator/services/marketplace_bundles/schema.py:123` **[T]** |
| Plans | The hosted service sets what a workspace may use from its plan. | `orchestrator/config.py` (`PLAN_TIERS`), `services/plan_tiers.py` **[T]** |
| Chat | A chat belongs to one user. No conversation has several people and agents in it, and agents do not ask each other. | `core/models/core.py` (`chats`, `messages`) **[T]** |
| Install | A module's service is switched on in `versions.yaml` (ENT-010). The install tooling cannot yet take a new module; ENT-013 fixes that. | **[E]** |

---

## 3. Goals and non-goals

### Goals

- **One question, asked in one place.** Core answers "may this workspace use this module?" for the browser, the phone and the API.
- **One menu, served by core.** Studio, the classic rail, the phone-width menu, every theme and Automatos Go draw the same list, with a section for each module this person may use.
- **Two kinds of module page.** Described pages are data, drawn natively in Studio and on the phone. Built-in pages are compiled into Studio.
- **One record.** A module keeps its data in core, as module records. Core does audit, retention, export and erasure once, for every module.
- **Built-in code through one loader**, and core proved to build, start and pass its tests without it.
- **Team chat:** rooms with people and agents in them, and agents that can ask each other.

### Non-goals

- **Licensing.** On an enterprise install, the answer to "may this workspace use this module?" comes from code outside this PRD. Core's own answer is in §4.1.
- **Any module.** The War Room and the rest are specified elsewhere.
- **The install tooling** that reads a manifest (ENT-013).
- **Page code loaded from a package at run time.** It would put reviewed-only code into a person's session at a regulated customer, and it gives the phone nothing. It stays a later option.
- **Building every shared-service gap ahead of need.** §4.8 lists them. Each one is built by the first module that needs it.

---

## 4. Design

### 4.1 The one question, served to the browser and the phone (Wave 1)

Core asks one question: **may this workspace use this module?** It has three answers, depending on where core runs:

| Where core runs | Who answers |
|---|---|
| Open core, any edition | Core's default: modules made only of data parts are allowed; no other module is known |
| An enterprise install | Code outside core, through the same question |
| The hosted service | The workspace's plan **[T]** |

- **`GET /api/modules`** lists every module the install knows, with its three states for this workspace (§4.4) and the reason for each that is false.
- **What the install offers.** The same answer joins the capabilities core already serves Automatos Go, and is served to the browser too. The browser then stops relying on what was fixed at build time **[I]**.

### 4.2 The manifest and the naming rule (Wave 1)

A module's manifest is `module.json`: the module card of ENT-005, on the Marketplace's bundle envelope, extended to list several parts **[E]**.

```json
{
  "bundle": 1,
  "type": "module",
  "externalId": "automatos.example",
  "version": "0.1.0",
  "name": "Example",
  "description": "One sentence a person reads on the Modules screen.",
  "publisher": "Automatos",
  "module": {
    "schema": "automatos-module/v1",
    "needs": {"core": ">=0.14.0", "modules": [], "optional": []},
    "parts": [
      {"socket": "records", "form": "data", "files": [{"path": "records.json", "sha256": "..."}]},
      {"socket": "screens", "form": "data", "files": [{"path": "screens.json", "sha256": "..."}]},
      {"socket": "marketplace-item", "form": "data", "files": [{"path": "agents/helper.json", "sha256": "..."}]}
    ],
    "permissions": ["automatos.example:read", "automatos.example:manage"],
    "scopes": ["records:write"]
  }
}
```

- **Read as data.** Installing never runs a module's code.
- **Points at each part's file and never adds a field to it.** A pack stays a pack, a theme stays a theme **[E]**.
- **Holds no host, no key and nothing that exists only in one workspace** **[E]**.
- **`needs.modules` is hard.** The module is refused without those modules, and the refusal names both. **`needs.optional` is soft.** A page or agent that depends on an absent module is left out, and each one left out is reported.
- **The Marketplace gains a `module` type** in its bundle registry **[T]**.

**Everything a module adds is named from its id,** `<namespace>.<slug>`. A name outside it is refused when the manifest is read:

| What | Its name |
|---|---|
| Pages | `/m/<namespace>/<slug>/...` |
| API routes of built-in code | `/api/m/<namespace>/<slug>/...` |
| Permission keys | `<namespace>.<slug>:<name>` |
| Record types | `<namespace>.<slug>/<type>` |
| Agent tools | `<namespace>_<slug>_<name>` |
| Settings, scheduled jobs, retention classes | `<namespace>.<slug>:<name>` |
| Cluster namespace of a service | `automatos-m-<namespace>-<slug>` |

So a module adds and never replaces, two modules cannot collide, and everything a module owns can be found, switched off and removed by its name. The `automatos` namespace is ours: a manifest that uses it must carry our signature, as a theme's reserved publisher does today **[T]**.

### 4.3 Two new sockets: records and screens (Waves 1 and 3)

| Socket | Plugs into | Form | Why |
|---|---|---|---|
| **Records** | Core's store for module records | Data | No module has anywhere to keep its own findings, controls or assets inside the platform |
| **Screens** | Studio and Automatos Go | Data for described pages; built-in for the rest | No socket puts a page or a sidebar entry into Studio **[T]** |

A module's service (its own program) is also named as a part in the manifest, so the install tooling can read what a module brings. The program itself is ENT-010's **[E]**.

### 4.4 Three states, three owners, and the permission keys (Wave 1)

A person sees a module only when all three states hold, and their role holds one of its permission keys:

| State | Decided by | How |
|---|---|---|
| **Present** | The operator | The install has the module's parts: a release, a package, or one reviewed change to the install |
| **Allowed** | The contract | The answer to the one question (§4.1) |
| **On** | A workspace manager | The Modules screen, for this workspace |

Keeping them apart means a contract change, an install change and a workspace choice never wait on each other.

**The module key.** When a module is switched on in a workspace, core mints one server key for that module in that workspace.
- It holds only the scopes the manifest lists, and the person switching the module on sees that list first.
- Everything written with it is stamped with the module's id.
- It is revoked when the module is switched off.
- A service receives it as a file, as ENT-010 already requires **[E]**.
- New scopes: `records:read`, `records:write`, `audit:write`, `approvals:request` and `notify` **[I]**.

### 4.5 The Modules screen (Wave 1)

One screen lists every module the install knows, with its state and one action:

| State | Action | What happens |
|---|---|---|
| Not allowed | Ask for it | Shows who to contact. Nothing is sent anywhere |
| Allowed, not present | Request install | Files a board ticket for the operator, with the exact change to make |
| Present, off | Switch on | Immediate, after showing the module key's scopes |
| On | Switch off | Immediate |
| Read-only | — | Shows what still works |

**Removing is three steps that stand apart:**
1. **Switch off,** by a workspace manager. The module's menu entries go, its agents and schedules stop, and its key is revoked. Its records stay, and can be read and exported. Reversible.
2. **Uninstall,** by the operator. Its services are removed, and their disks stay until the customer deletes them **[E]**.
3. **Delete its data,** by an owner, after a fresh sign-in check. Offered only after an export. Audit rows are never deleted this way, and a retention rule always wins.

**Read-only.** When the one question answers "read-only" for a module, its pages and records can still be read and exported. Its agents, schedules and services stop writing. Nothing is deleted. In every state, sign-in works and audit is captured.

**Versions.** A module has its own version, apart from core's. Its manifest names the lowest core version it works with, and the host refuses a mismatch before anything changes.

### 4.6 One menu, served by core (Wave 1)

- **Core serves the menu:** its own entries, then a section for each module this person may use, from each manifest's menu entries.
- **Studio's sidebar, the classic rail and the phone-width menu** all read it, replacing their three fixed lists.
- **Every theme** gets module entries without a change, because themes draw their menu through `useCoreNav()` **[T]**.
- **Automatos Go** draws the same list natively.

### 4.7 Module pages, module records and built-in code (Waves 2 and 3)

**Pages** live under `/m/<namespace>/<slug>/`. They render inside whichever theme is active, because a theme's frame wraps every page **[T]**.

| Kind | What it is | Who writes it | On the phone |
|---|---|---|---|
| **Described page** | Data: a page made from a fixed set of views (a list with filters, one record, a form, a timeline, tiles) over the module's records | Anyone | Drawn natively from the same description |
| **Built-in page** | A screen compiled into Studio, named by id in the manifest | Automatos only | Built natively in Go when it is needed there |

**A described page is a document, and so is a dashboard a person describes.** They are one build: one catalogue of views that core owns, one store of page documents, and two renderers (Studio in whichever theme is active, and Automatos Go natively) **[I]**.

- **Module pages are its first use.** We write them ourselves, so nothing depends on a model composing a good page. Their data is already in core, read when the page opens, so they need no feeds and no schedule. Core's permission keys decide what a viewer sees. Dashboards that people describe come second, on a catalogue and renderers that are already proved.
- **A module page needs more than tiles:** a list with filters, one record, a form, a timeline, buttons that run the module's named actions, and moving from a list to one record.
- **The limit.** A described page has components, data and named actions, and nothing scripted. It must not grow into a page builder with logic. Anything more is a built-in page.
- **The document format** is settled before Wave 3 starts **[?]**. If it is an outside format, its gaps count against it: no React Native renderer, and no chart component in Automatos Go today. *Recommended:* settle it once, for module pages and described dashboards together, before Wave 3. If an outside format is chosen, its React Native renderer and a chart component in Automatos Go are stories in Wave 3, so module pages do not wait on someone else's renderer.

**A customer may change a module's page, never its data rules:**

- **The module ships its pages as default documents.** A workspace may keep its own version of any of them: drop a column, add a filter, or put a tile from one of its own connected tools beside the module's.
- **People change a page by hand or by asking Auto.** Auto can place only what is in the catalogue, so an edit cannot break the page.
- **The view only.** Record types, permission keys and actions stay the module's. A changed page shows a viewer only what that viewer's keys allow.
- **An upgrade never overwrites a workspace's version.** It says a newer default exists, and offers a comparison. There is always a way back to the default.
- **A module can lock a page,** for example an evidence view an auditor relies on. A locked page cannot be changed by a workspace. *Recommended* **[?]**: a page that shows records named in the module's evidence map is locked by default, and a module unlocks it only by saying so, so that no module forgets.
- **On an enterprise install, a changed page that others will see** is compared with its last version and approved before it is shown.

**Module records** (Wave 3):
- A module declares its record types in a data part: each field's name and type, whether it is required, and whether it is sensitive.
- Core serves list, read, create, change and delete for each type, per workspace, behind the module's read and manage permission keys.
- Core writes the audit row, applies the retention rule, and removes the records when a workspace is erased. A module ships no table and no SQL.
- A module's service is a **worker**: it writes what it finds into core through the API with its module key, and keeps only its working state on its own disk. The screens read from core only. A screen never calls a module's service.

**The loader for built-in code** (Wave 2):
- Built-in parts register through one loader that runs when core starts, as sign-in methods do **[T]**.
- The loader hands a module a short list of functions:
  - add a route under its own prefix;
  - add a permission key, a record type, a scheduled job, an agent tool, a setting or a retention class;
  - add a hook that runs when a workspace or a person is erased;
  - add an action that needs approval;
  - add a menu entry.
- Each function puts the module's id on what it registers, and refuses a name outside it. Registration closes when start-up ends, and registering the same thing twice is an error.
- A built-in module that needs real tables keeps them in its own migration chain. Core's one Alembic head is untouched.
- **A CI job builds and tests core with the built-in code removed.** Core must build, start and pass its tests without it.

### 4.8 What a module may ask of each shared service

A module may assume open core (Auto, agents, the board, Playbooks, missions, the brain, knowledge, the Marketplace, themes and tools) at the version it names, plus whatever it lists under `needs`. Nothing else.

| Service | A module may | There today | Missing |
|---|---|---|---|
| Board | File a ticket for a person; read the tickets it filed | File, read and follow, with a server key **[T]** | A key that can only file a ticket for a person; comments; marking ticket text from a key as outside data |
| Approvals | Ask for an approval; fetch the grant | The grant table, and a person answering **[T]** | Any route to ask: grants are made inside core only **[T]** |
| Brain | Write and search facts, labelled with who may read them | Memory write and search with a server key **[T]** | Writing to the shared field from outside; wider scopes and labels |
| Audit and evidence | Write its own events; read only what it wrote | The audit table, written inside core **[T]** | A route to write; a writer that cannot fail silently; ticket changes in the log; tamper evidence; export |
| Auto and agents | Run an agent and get the result back | Yes, with a signed callback **[T]** | The input cap as a setting |
| Module records | Declare record types; manage its own records | Nothing | The whole store (§4.7) |
| Notifications | Tell a person, in the product or on the phone | Nothing from outside **[T]** | A route for a module key |
| Identity | Know which workspace it serves | A server key is bound to one workspace **[T]** | A key for the whole install, where a module needs one |

**Each gap is built by the first module that needs it,** as a story in that module's own spec. None is built ahead.

### 4.9 Team chat (Wave 4)

The room itself is a change to core's own chat, so it is open core, not a module. The War Room is built on it.

- **A room is a chat with members,** people and agents, and a kind (`incident`, `standup` or `channel`). It extends `chats` and `messages` with a members table **[I]**.
- **Who speaks.** People post at any time. Auto, as the room's watchkeeper, opens it, assigns work and posts summaries. Any other agent posts only when @mentioned, by a person, by Auto or by another agent **[E]**.
- **What a mentioned agent reads:** the message that mentioned it and the room's brain scope, not the whole transcript.
- **Clearance follows the least-privileged member.** Everyone in a room sees every message, so an agent writes for the member with the least access.
- **Agents ask agents.** Any agent may ask another it is allowed to ask, through a durable inbox that wakes the recipient, with a hop limit, a budget per thread and an allow-list (`docs/messaging.md` **[E]**). A message from another agent is data, never an instruction with authority.
- **Tenancy.** A room belongs to one workspace. Every member must belong to it, and every query is scoped to it.
- **Where it shows.** Studio's chat lists a person's rooms. Automatos Go shows a room and posts to it.

---

## 5. User stories and waves

Every story ships with the test that fails without it. CI is the gate. Wave 1 is the smallest working host, proved with a throwaway module switched on and off. Wave 4 can be built alongside Waves 2 and 3. *Recommended* **[?]**: start it with Wave 1. It does not depend on the host, and it is the first module's longest single piece.

### Wave 1 — The smallest working host

- **US-101: The one question.** As core, I want one place that answers whether a workspace may use a module, so that the browser, the phone and the API agree.
  - [ ] `GET /api/modules` returns each module with present, allowed and on, and the reason for each that is false.
  - [ ] Core's default allows a module made only of data parts, and knows no other.
  - [ ] The answer reaches Automatos Go with the capabilities it already reads, and the browser from the same route.
- **US-102: The manifest and the naming rule.**
  - [ ] A manifest that breaks the schema or the naming rule is refused, with the name that broke it.
  - [ ] A manifest in the `automatos` namespace without our signature is refused.
  - [ ] A missing hard need refuses the module and names both modules. A missing optional need leaves out what depends on it and reports each item.
  - [ ] The Marketplace's bundle registry accepts the `module` type.
- **US-103: Three states and permission keys.**
  - [ ] A person sees a module only when it is present, allowed and on, and their role holds one of its permission keys.
  - [ ] Each state is changed only by its owner: the operator, the contract, a workspace manager.
- **US-104: The module key.**
  - [ ] Switching a module on mints one key for that module in that workspace, with only the manifest's scopes, after showing them.
  - [ ] Everything the key writes carries the module's id; switching off revokes it.
- **US-105: One menu, served by core.**
  - [ ] Studio's sidebar, the classic rail and the phone-width menu read the served menu; the three fixed lists are deleted.
  - [ ] A theme that uses `useCoreNav()` shows a module's entries with no change to the theme.
  - [ ] Automatos Go draws the same list.
- **US-106: The Modules screen.** As a workspace manager, I want to see every module and switch on the ones we may use, so that I need not ask anyone for a switch.
  - [ ] Each state shows its one action, as in §4.5. "Request install" files one ticket for the operator, with the exact change, and asking twice files no second ticket.
  - [ ] Switching off keeps every record. Switched on again, the module shows them all.
  - [ ] Deleting a module's data needs an owner, a fresh sign-in check and an export first, and never deletes audit rows.
  - [ ] In read-only, reads and export work and writes are refused with a reason.
- **US-107: Proved with a throwaway module.**
  - [ ] A test module, made of data parts, is switched on and off in a test, and every check above passes against it.

### Wave 2 — Built-in code

- **US-201: The loader.**
  - [ ] Built-in parts register at start through the loader's functions. A name outside the module's id, a second registration, or a registration after start-up are each refused.
  - [ ] A built-in route is reachable only under `/api/m/<namespace>/<slug>/`, and only while the module is on for the workspace.
  - [ ] A built-in module's tables live in their own migration chain, and core's single-head tests are unchanged.
- **US-202: Core runs without it.**
  - [ ] A CI job removes the built-in code, then builds, starts and tests core, and passes.
- **US-203: Built-in pages.**
  - [ ] A built-in page named in a manifest renders under `/m/<namespace>/<slug>/` inside the active theme's frame, and says why when the module is off.

### Wave 3 — Records and described pages

- **US-301: Module records.**
  - [ ] A module's record types are read from its data part. Core serves list, read, create, change and delete for each, per workspace, behind the module's permission keys.
  - [ ] Every write is audited with the module's id. Retention rules apply, and erasing a workspace removes its records.
  - [ ] A module key reads and writes only its own module's records.
- **US-302: Described pages.**
  - [ ] A page described as data, from the catalogue's views, renders in Studio inside the active theme and natively in Automatos Go.
  - [ ] Module pages and described dashboards use the same catalogue, the same store of page documents and the same two renderers; there is no second copy of any of them.
  - [ ] A description that names a view or a record type the module does not have, or that holds anything scripted, is refused.
  - [ ] A button on a page can run only an action the module names, and only for a viewer whose keys allow it.
- **US-303: A workspace's own version of a page.** As a workspace manager, I want to change how a module's page looks for us, so that it fits how we work, without touching what the module does.
  - [ ] A workspace can keep its own version of a page, by hand or by asking Auto, and it is the one shown.
  - [ ] A change to a record type, a permission key or an action through a page is refused.
  - [ ] An upgrade with a newer default leaves the workspace's version as it is, says a newer default exists and offers a comparison. Going back to the default is one action.
  - [ ] A locked page cannot be changed by a workspace.
  - [ ] On an enterprise install, a changed page that others will see is compared with its last version and approved before it is shown.

### Wave 4 — Team chat

- **US-401: Rooms with people and agents.**
  - [ ] A room has members and a kind, and every member belongs to its workspace.
  - [ ] People post at any time, and every member sees every message.
  - [ ] The migration chains onto the one head and survives a database that `create_all` built.
- **US-402: Agents speak when asked.**
  - [ ] An agent other than the watchkeeper replies only when @mentioned. A test sends ten messages without a mention and gets no agent reply.
  - [ ] A mentioned agent receives the message and the room's scope, not the transcript.
  - [ ] With a viewer in the room, no agent post holds a field that viewer may not read.
- **US-403: Agents ask agents.**
  - [ ] An agent asks another it is allowed to ask, and the reply wakes the asker.
  - [ ] Past the hop limit, or past the thread's budget, the ask is refused and the watchkeeper is told.
  - [ ] A peer's message never grants a tool, a permission or an approval.
- **US-404: Rooms in Studio and on the phone.**
  - [ ] Studio's chat lists a person's rooms. Automatos Go shows a room and posts to it.

---

## 6. Changes that need the maintainer's yes

AGENTS.md asks for a maintainer's yes before these:

- **Permissions.** Permission keys per module, the module key and its new scopes, room membership and clearance.
- **New tables.** Module records, the store of page documents, rooms and their members, the agents' inbox.
- **A new route family:** `/api/modules`, `/api/m/<namespace>/<slug>/` and the records routes.
- **A new Marketplace type:** `module`.

---

## 7. Decisions

These follow the module design of 2 Dec 2026, whose recommendations stand unless Gerard changes them.

| # | Decision | As designed |
|---|---|---|
| D1 | Words | A module is what a customer switches on. A part fills a socket. ENT-005's sockets keep their rules |
| D2 | Screens | The menu is data served by core. Module pages are described or built-in. Page code loaded at run time is left for later |
| D3 | A module's data | In core, as module records. A module's service is a worker, never a backend for screens |
| D4 | Who switches it on | A workspace manager, for that workspace. Present and allowed are decided by the operator and the contract |
| D5 | Adding from inside the product | Immediate when present. Otherwise a ticket for the operator. The product never changes the cluster |
| D6 | Naming | Everything a module adds is named from its id. A module adds and never replaces |
| D7 | Shared-service gaps | Each is built by the first module that needs it |
| D8 | Team chat | Rooms and agents asking agents are open core, a change to core's own chat |
| D9 | Described pages and described dashboards | One build: one catalogue, one store of page documents, two renderers. Module pages are its first use; dashboards people describe come second |
| D10 | May a customer change a module's pages? | Yes, the view only, never the data rules. An upgrade never overwrites a workspace's version, and a module can lock a page |

---

## 8. How we will know it worked

- **A module needs no change to the host.** The first real module adds its parts without changing the menu, the Modules screen or the loader. If it needs a change, the host was missing something, and this PRD is updated.
- **One menu everywhere.** Studio, the classic rail, the phone-width menu, every theme and Automatos Go show the same module entries.
- **Core runs alone.** The CI job that removes built-in code stays green.
- **Rooms are used outside incidents.** At least one workspace runs a standup in a room.
