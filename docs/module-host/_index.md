# Module host

<details>
<summary>Relevant source files</summary>

- [orchestrator/services/module_host/manifest.py](../../orchestrator/services/module_host/manifest.py)
- [orchestrator/services/module_host/ids.py](../../orchestrator/services/module_host/ids.py)
- [orchestrator/services/module_host/signature.py](../../orchestrator/services/module_host/signature.py)
- [orchestrator/services/module_host/signer.py](../../orchestrator/services/module_host/signer.py)
- [orchestrator/services/module_host/packages.py](../../orchestrator/services/module_host/packages.py)
- [orchestrator/services/module_host/presence.py](../../orchestrator/services/module_host/presence.py)
- [orchestrator/services/module_host/entitlement.py](../../orchestrator/services/module_host/entitlement.py)
- [orchestrator/services/module_host/states.py](../../orchestrator/services/module_host/states.py)
- [orchestrator/services/module_host/rows.py](../../orchestrator/services/module_host/rows.py)
- [orchestrator/services/module_host/switching.py](../../orchestrator/services/module_host/switching.py)
- [orchestrator/services/module_host/module_keys.py](../../orchestrator/services/module_host/module_keys.py)
- [orchestrator/services/module_host/install_request.py](../../orchestrator/services/module_host/install_request.py)
- [orchestrator/services/module_host/built_in/loader.py](../../orchestrator/services/module_host/built_in/loader.py)
- [orchestrator/services/module_host/built_in/host.py](../../orchestrator/services/module_host/built_in/host.py)
- [orchestrator/services/module_host/built_in/gate.py](../../orchestrator/services/module_host/built_in/gate.py)
- [orchestrator/services/module_host/built_in/tables.py](../../orchestrator/services/module_host/built_in/tables.py)
- [orchestrator/services/module_host/built_in/tools.py](../../orchestrator/services/module_host/built_in/tools.py)
- [frontend/lib/modules/built-in-pages.ts](../../frontend/lib/modules/built-in-pages.ts)
- [orchestrator/core/auth/module_key_gate.py](../../orchestrator/core/auth/module_key_gate.py)
- [orchestrator/api/modules.py](../../orchestrator/api/modules.py)
- [orchestrator/api/module_packages.py](../../orchestrator/api/module_packages.py)
- [orchestrator/services/core_menu/entries.py](../../orchestrator/services/core_menu/entries.py)
- [orchestrator/api/menu.py](../../orchestrator/api/menu.py)
- [frontend/components/settings/sections/modules/](../../frontend/components/settings/sections/modules/)
- [frontend/components/settings/modules/](../../frontend/components/settings/modules/)
- [frontend/lib/menu/](../../frontend/lib/menu/)

</details>

A **module** is something a workspace switches on and then sees in its menu. It has one id, one version and one manifest. The module host is the part of Automatos that reads manifests, keeps the list of modules an install knows, and answers one question: may this workspace use this module?

The requirement is [PRD-288](../PRDS/PRD-288-MODULES.md). This page describes what its first three waves built.

## What works today, and what does not

| | |
|---|---|
| Works | An operator adds a module's package. Every workspace sees it under Settings → Modules, with its state. A workspace manager switches it on and off. A module that is on gets a section in the menu and a page of its own, and a server key if its manifest asks for one. |
| Works | Core can load built-in code: routes, pages, job handlers and tables of a module's own, compiled into the install (see [Built-in code](#built-in-code)). No built-in module ships in core. |
| Works | A module made only of data parts keeps records (see [Records](#records)) and ships pages described in JSON (see [Described pages](#described-pages)). A workspace manager can keep the workspace's own version of such a page (see [A workspace's own version of a page](#a-workspaces-own-version-of-a-page)). |
| Not yet | A module's agents, Playbooks and packs are stored and listed, not installed into the workspace. Automatos Go does not draw a described page. A page cannot show data from a connected tool, and an action cannot run an agent or a Playbook. |

## Three states

A person sees a module only when all three hold, and their role holds one of the module's permission keys.

| State | Who decides | How |
|---|---|---|
| **Present** | The operator | The install holds every file the manifest lists, the operator has confirmed any service the module brings, and the module has no built-in part |
| **Allowed** | The contract | Open core allows a module made only of data parts, and one the operator names in `MODULES_ALLOWED`. The hosted service answers from the workspace's plan. The Modules screen says why a module is allowed |
| **On** | A workspace manager | Settings → Modules, for that workspace |

Settings → Modules shows one word for each module, and one action:

| Word | Action | What happens |
|---|---|---|
| Not allowed | Ask for it | Shows who to contact (`MODULES_CONTACT`). Nothing is sent |
| Not present | Request install | Files one board ticket for the operator, saying what is missing |
| Off | Switch on | Shows what the module's key may do, asks for a fresh sign-in check, then switches it on |
| On | Switch off | Removes its menu section and revokes its key. Deletes nothing |
| Read-only | None | Its pages can be read. Its key cannot write |

The list groups the modules in three cards: in this workspace (On, Read-only), ready to switch on (Off), and not available here yet (Not allowed, Not present). Under each name is one line: a key whose access changed, an open install request, or the reason the module cannot be used here; otherwise its publisher. A module's name opens it in place, at `/settings/modules?open=<id>`: its description, what its state means here (why it is allowed, the reason a state is false), its facts (publisher, version, whether its package was reviewed, its key's prefix) and, for a workspace manager, each copy with a newer default and its records. Workspace editors and viewers read the list and an opened module, with no action. The operator adds a module's package in the card "For the whole install" below the list.

## The manifest

A manifest is `module.json`, on the Marketplace's bundle envelope with the type `module`.

```json
{
  "bundle": 1,
  "type": "module",
  "externalId": "5f0c2a9e7b414d6f8a3e1c0b9d2f4a67",
  "version": "0.1.0",
  "name": "Example",
  "description": "One sentence a person reads on the Modules screen.",
  "category": "operations",
  "icon": "box",
  "tags": [],
  "publisher": {"name": "Example Ltd"},
  "module": {
    "schema": "automatos-module/v1",
    "id": "example.orders",
    "needs": {"core": ">=0.14.0", "modules": [], "optional": []},
    "parts": [
      {"socket": "records", "form": "data", "files": [{"path": "records.json", "sha256": "<sha256 of the file's text>"}]}
    ],
    "permissions": ["example.orders:read", "example.orders:manage"],
    "scopes": ["tasks:write"]
  }
}
```

- **The id** is `<namespace>.<slug>`. The namespace is a lower-case letter, then up to 19 letters or digits. The slug is a lower-case letter, then up to 29 letters, digits or hyphens; it does not end in a hyphen and never has two in a row.
- **Everything a module adds is named from its id.** Its page is `/m/<namespace>/<slug>`. Each permission key is `<id>:<name>`. A name outside the id is refused, and the refusal says which name.
- **A part** fills one socket and has one form: `data`, `service` or `built-in`. A data part lists its files, each with the sha256 of its text. A service part names its chart and its images.
- **`needs.modules`** are modules this one cannot work without. The install must know them before it takes this package, and each must be on in a workspace before this one is switched on there.
- **`needs.optional`** are modules a part may wait for. A part that names one in its own `needs` is left out while that module is absent, and the module's row says so.
- **`needs.core`** is `>=X.Y.Z`. A development build has no release version to compare: the package is accepted and its row says the version is unknown.
- **`scopes`** are what the module's server key may do. Only scopes a server key can already be given are accepted.

### Permission keys

A role holds a module's permission key by the key's name:

| Name | Held by |
|---|---|
| `read` | Viewer, editor, admin, owner |
| `write` | Editor, admin, owner |
| `manage`, and any other name | Admin, owner |

A module that lists no permission key is visible to no one.

### The signature

The `automatos` namespace takes only packages that carry a signature one of the install's trusted signing keys verifies. Any other namespace may be unsigned, and its row then says "Not reviewed". A signature that does not verify is always refused.

The signature travels beside the manifest:

```json
{"form": "automatos-module-signature/v1", "algorithm": "ed25519", "keyId": "ed25519:…", "signature": "<base64>"}
```

It is an Ed25519 signature over the canonical JSON of `{form, id, version, digest}`, where the digest is the sha256 of the manifest's canonical bytes. The digest covers every file, because the manifest lists each file's sha256.

Automatos signs a module with one of two workflows: **Sign a release's modules**, which a module release asks to run and which signs every module of the release in one approved run, or **Sign a module**, run by hand for a one-off. See [Signing a module](signing-a-module.md).

A signing key that is revoked after a package was added stops counting. The module's row then says "Not reviewed", and a module in the `automatos` namespace is no longer present: it is hidden and its key is refused.

## Adding a module (the operator)

A package is the manifest and the text of the files it lists. A system admin adds it, after a fresh sign-in check:

```http
PUT /api/modules/example.orders/package

{
  "manifest": { … the module.json above … },
  "files": {"records.json": "{\"types\": []}"},
  "signature": null,
  "services_confirmed": false
}
```

- The answer is the module's row. A refusal is a 422 whose `detail` says what to change. Nothing is stored when a package is refused.
- **A manifest with no files** makes the module known and not present. Workspaces then see it and can ask for it.
- **`services_confirmed`** says the operator has installed the module's services. Automatos never changes the cluster itself.
- Sending a package again replaces the one the install holds.
- `DELETE /api/modules/example.orders/package` removes it. In every workspace the module is switched off and its key is revoked. Each workspace's own row for the module stays.
- A package may hold up to `MODULE_PACKAGE_MAX_BYTES` (2 MiB unless set).

## The module key

Switching a module on mints one server key for that module in that workspace, when its manifest lists scopes.

- It holds exactly the manifest's scopes. The person switching the module on sees them first, and the secret is shown once.
- It is refused when its module is not present, allowed and on in that workspace. While the module is read-only, it can read and cannot write.
- Each write it makes leaves an audit row that names the module. A board ticket it files is tagged `module:<id>`.
- Switching the module off revokes it. It cannot be revoked from the API keys screen.
- A minted key is never widened. After an upgrade changes the manifest's scopes, the key keeps the scopes it was minted with, and the module's row says to switch it off and on again. A key that holds a scope the manifest no longer lists is refused until then.

## Routes

| Route | Who |
|---|---|
| `GET /api/modules`, `GET /api/modules/{id}` | Any member |
| `POST /api/modules/{id}/on` | A workspace manager, after a fresh sign-in check |
| `POST /api/modules/{id}/off` | A workspace manager |
| `POST /api/modules/{id}/install-request` | A workspace manager |
| `PUT /api/modules/{id}/package`, `DELETE /api/modules/{id}/package` | A system admin, after a fresh sign-in check |
| `GET /api/menu` | Any member |

A server key reaches none of them.

## The menu

Core serves one menu at `GET /api/menu`: its own entries, then a section for each module the caller may see. Studio's sidebar, the classic rail, the classic phone menu and every theme (through `useCoreNav()`) draw it. See [Navigation & Layout](../frontend-architecture/navigation-layout.md).

Two of core's entries, Agent Management and Knowledge Base, carry sub-entries in an optional `children` field (PRD-291 §4.10). A module's entries carry none: the manifest has no field for them, and a module already has one entry for each page in its menu.

The discovery document at `/.well-known/automatos.json` lists the capabilities `menu` and `modules`. It never says which modules an install has.

## Built-in code

A built-in part is code compiled into the install: routes and screens that data cannot express. Core loads the packages the `BUILT_IN_MODULES` setting names. It is empty by default, and core ships no built-in module.

```python
MODULE_ID = "example.orders"

def register(host):
    host.add_routes(router)                       # served under /api/m/example/orders/
    host.add_page("overview")                     # a screen this build ships
    host.add_job("sweep", sweep, max_attempts=3)  # the job kind example.orders:sweep
    host.add_tables(metadata, MIGRATIONS)         # its own tables and their chain
    host.add_tool("lookup", description="...", parameters={...}, handler=lookup, permission="read")
```

- **The loader runs once, while the app starts,** and then closes. A package that cannot be loaded stops the app from starting, with the package named.
- **Everything is named from the module's id.** A name outside it, the same thing registered twice, and anything registered after the loader closed are each refused.
- **Routes** are served only under `/api/m/<namespace>/<slug>/`, and answer only while the module is present, allowed and on in the caller's workspace: 404 otherwise. While the module is read-only, reads answer and writes are refused. A server key reaches no built-in route, and a route answers for one workspace at a time.
- **Each route names the permission key it needs** with `host.permission("read")`. These stop the app from starting: a route with no key, a route that changes something (any method but GET or HEAD) and names only the `read` key, and a route that declares OPTIONS.
- **Pages.** A built-in `screens` part of the manifest lists its pages, each `{id, path, label, menu}`. The page at `/m/<namespace>/<slug>/<path>` draws the screen the build ships for that id, inside whichever theme is active. A page whose `menu` is true has an entry in the module's section of the menu. The pages of a part that is left out have no entry and do not draw. Screens are compiled in through one file, `frontend/lib/modules/built-in-pages.ts`, which is committed empty and written again before a build from a `frontend/ee/<name>/pages.ts` file when one exists.
- **Tables.** A module's tables are on metadata of their own, named `m_<namespace>__<slug>__<name>`, with their own migration folder and their own version table, `m_<namespace>__<slug>__version`. The step of a deploy that runs core's migrations runs each loaded module's chain after them, one chain at a time across the install. Core's own migrations and their one head are untouched.
- **Tools.** A built-in module may register up to `MODULE_MAX_TOOLS` (20) tools via `host.add_tool(...)`, named `m_<namespace>__<slug>__<name>` (at most 64 characters) and stored in `ActionRegistry`. Each tool is offered only while the module is present, allowed and on in the workspace and only to an agent that works with the module, runs with the asking person's permission keys and `ctx.records` reach (including transaction-free `wait_for_field` capped at `MODULE_RECORD_WAIT_MAX_SECONDS`), returns data under `module_data`, and in a room's later run runs only when its permission level is `read`.
- **Present.** A module with a built-in part is present when its package is loaded on this install and every page its manifest names is one the build registered.
- **Allowed.** Open core's default allows only a module made of data parts, and a module the operator names in `MODULES_ALLOWED`. A module with built-in parts is also allowed by the hosted plan that lists it, or by the code that answers the question on an enterprise install, which registers its answer through `services.module_host.entitlement.register_provider` from its own `register`. The provider answers first, then a plan with a list, which answers alone; `MODULES_ALLOWED` widens only core's default.

**Built-in code is trusted code.** It runs inside the app with the app's own rights: its process, its settings and its database. The checks above (the prefix, the gates, the table names) catch mistakes; they are not a sandbox, and a module's migration can do anything core's own can. Only load a package you would let change core. A screen is a file anyone can fetch, so it holds no secret: everything it shows comes through the module's gated routes.

**Where the setting goes.** Set `BUILT_IN_MODULES` where the app and the migration step both read it: under `config:` in the Helm chart's values (the API pods and the migration Job both get it), or in `envs/api.local` with Docker Compose.

Core is tested without built-in code: nothing loads it unless the setting names it, a test fails when a file of core imports the built-in folder, and the jobs that test core delete that folder first.

## Records

A module made of data parts can keep records. It ships no table and no SQL: every module's records live in one table, `module_records`, with the module's id and the type's name on each row.

### Declaring types

A `records` data part's files each declare types and actions:

```json
{
  "format": "automatos-records/v1",
  "types": [
    {
      "name": "incident", "label": "Incident", "title": "summary",
      "keys": {"read": "read", "change": "manage"},
      "keep_days": 30, "remove_after_days": 730,
      "fields": [
        {"name": "summary", "label": "Summary", "type": "text", "required": true},
        {"name": "status", "label": "Status", "type": "choice", "choices": ["open", "closed"], "required": true},
        {"name": "reporter", "label": "Reporter", "type": "text", "sensitive": true}
      ]
    }
  ],
  "actions": [
    {"name": "close", "label": "Close", "type": "incident", "set": {"status": "closed"}, "confirm": "Close this incident?"}
  ]
}
```

- **Names.** A type, a field and an action are each named by a lower-case letter, then up to 31 lower-case letters, digits or underscores. Each name is used once in the module, across all its records files. A label is 1 to 60 characters.
- **`title`** names a `text` field of the type: what a list and a link show for one record.
- **`keys`** names the permission key a role must hold to read the type and to change it. The defaults are `read` and `manage`. Each must be a name the manifest's `permissions` lists.
- **`evidence`** is false when left out. A page that shows an evidence type is locked unless it says otherwise.
- **Caps.** 30 types and 30 actions in a module, 40 fields in a type.
- **An action** is a declared change to one record: it names a type, the fields it sets, optionally the key it needs (the type's change key when left out) and a sentence to confirm. It does nothing else.
- **A records file that breaks a rule** is refused when the package's files are added. The refusal names the file and the name that broke the rule.

| Field type | Holds |
|---|---|
| `text` | Up to 500 characters |
| `long_text` | Up to 20,000 characters |
| `number` | A number |
| `boolean` | True or false |
| `date` | `YYYY-MM-DD` |
| `datetime` | ISO 8601 with an offset, kept in UTC |
| `choice` | One of its `choices`: 1 to 50, each 1 to 60 characters |
| `record` | The id of a record of the type its `of` names, in the same module and workspace |
| `maker` | Who made the record. Core fills it when the record is made, and nobody sets it (see below) |
| `room` | The room the record was made in. Core fills it during a room turn, leaves it empty elsewhere, and nobody sets it (see below) |

A field is optional unless it says `required`. A field marked `sensitive` is covered below.

#### Fields the module writes, defaults, and who made a record

Two optional attributes of a field, and the `maker` field type:

```json
{"name": "state", "label": "State", "type": "choice", "choices": ["new", "answered"], "required": true,
 "written_by": "module", "default": "new"},
{"name": "answer", "label": "Answer", "type": "long_text", "written_by": "module"},
{"name": "made_by", "label": "Made by", "type": "maker"}
```

- **`"written_by": "module"`** (the only value it takes): only the module's own key (scope `records:write`) writes the field. A create or a change by anyone else, a person through the routes or an agent through `platform_create_module_record` and `platform_change_module_record`, whose data names the field (a null included) is refused with a 422 naming the field. A declared action's `set` may name the field: running the action stays under the action's key. Which agents use the record tools at all: any agent lists and reads a module's records, as the person who asked; the module's own agents, the workspace's Auto, and any agent set to work with the module on its Tools tab (`configuration.modules`, PRD-297 US-101) create and change them, also as the person who asked.
- **`"default": <value>`**: core writes it when a create leaves the field out (absent or null), whoever creates the record. It must fit the field, or the package is refused naming the field. A field that is `required` and `written_by` the module must have a default, or the package is refused. When a change meets a record stored without a required field that has a default (an upgrade added it), the change writes the default too.
- **A `maker` field** is filled on create from whoever makes the record, and data that names it, on a create or a change, from anyone (the module's key included), is refused naming the field. It is never `required`, never `written_by` and never has a `default` (the package is refused otherwise); it may be `sensitive`. An action never sets it. Its stored value:

  ```json
  {"by": "person" | "agent" | "module", "person": <user id or null>, "agent": <agent id or null>, "module": <module id or null>}
  ```

  A person: `by` `person` and their id. An agent's tool call: `by` `agent`, the agent's id and the id of the person it acted for. The module's key: `by` `module` and the module's id. Every other slot is null.
- **Reading a maker value.** The routes and the record tools serve it as stored, plus `names: {"person": <display name or null>, "agent": <name or null>}`: a person's display name (never their username) while they are active in the workspace, and the name of an agent of the workspace. Otherwise the name is null and the ids remain. A described page shows it as plain text: "Kube for Ana Silva", "Ana Silva" or "the module". A form has no input for a `maker` field or a field the module writes.
- **A maker field is not a filter or a sort.** The export carries the value as stored (ids, no names), and so does the audit row of a create (`details.maker`).
- **A `room` field** (PRD-297 US-103) is filled on create with the room's id when the record is made during a room turn, and left absent elsewhere. Data naming it on a create or a change, from anyone (the module's key included), is refused naming the field. Like `maker`, it is never `required`, never `written_by`, has no `default`, cannot be set by a declared action, is not a filter or sort, and has no form input. The routes and record tools serve `{"member": true, "title": <room title>}` to an active member of that room and `{"member": false, "title": null}` to anyone else (a described page shows the room's title to a member and "A room" to anyone else); a page button with `"open": {"room": {"field": f}}` accepts a `room` field and opens it for a member via `/opens`.
- `GET /records` and the export list each field's `written_by` (`"module"` or null).

### What is checked, and what an upgrade does

- **A record is checked when it is written,** against the type as the installed package declares it: no field the type lacks, no field the writer may not write, every required field present, every value of its field's type, and at most `MODULE_RECORD_MAX_BYTES` as JSON.
- **An upgrade never rewrites a record.** A read serves the fields the installed version declares whose stored values still fit. What no longer fits is kept and not served. A record stored before a `maker` field existed reads without it.
- **Switching a module off keeps every record.** Switched on again, the module shows them all.
- **Erasing a workspace** removes its records, and the workspace's own export holds them. A workspace move leaves a module's records behind, as it leaves which modules are on.

### Who may read and change

| Caller | Read | Change (make, change, delete, run an action) |
|---|---|---|
| A member | The module is present, allowed and on here (read-only counts), and their role holds the type's read key | The module is on and not read-only, and their role holds the type's change key. For an action, the action's key |
| A workspace manager (owner or admin) | Also when the module is switched off, not present or not allowed: the records are the workspace's | As a member |
| The module's own key | Scope `records:read`, its own module's records only, in its own workspace | Scope `records:write`. The key's gate refuses it while the module is not on, and refuses its writes while the module is read-only |
| Any other server key | Refused | Refused |

- **A sensitive field's value** is served to a caller who may change the type, to a manager's export and to the module's own key. For anyone else it is left out of the record and named in its `withheld` list.
- **A caller who may change a type but not read it** gets the record back with its data withheld: the record's id, type and times, and every field named in `withheld`.
- **Every write leaves an audit row** in the same transaction: who (a person, or the module by its key), the module's id, the type, the record's id, what was done and the names of the fields it changed. Never a field's value, except the maker value a create wrote, which holds only ids. A write whose audit row cannot be written does not happen.
- **A refusal** is a 404 for a module, a type, an action or a record that is not there; a 403 with a sentence when the role or key does not allow it; a 409 with the reason while the module's state forbids the write; a 422 naming the field when the data breaks the type.

### Keeping and removing

- A record younger than its type's `keep_days` cannot be deleted: not one at a time, not by deleting the module's data. The refusal names the rule and the day it ends. Erasing the whole workspace still removes it.
- A record older than its type's `remove_after_days` is removed by a daily job. It leaves one audit row for each workspace, module and type, saying how many.
- Both are 1 to 36,500 days. When both are set, `remove_after_days` is not less than `keep_days`.

### Routes

All under `/api/modules/{module_id}`.

| Route | What it does |
|---|---|
| `GET /records` | The module's types and actions as this caller may use them, whether anything may be written (`writable`, with a `reason`) and when the records were last exported |
| `GET /records/{type}` | A page of records: `limit` (1 to 100, 25 when left out), `cursor`, `sort` (a `text`, `number`, `date` or `datetime` field, or `created_at`), `order`, and filters as `where.<field>=<value>` on `choice`, `boolean`, `record` and `text` fields |
| `GET /records/{type}/count` | `{count}`, with the same filters |
| `POST /records/{type}` | Makes a record from `{data}` |
| `GET /records/{type}/{record_id}` | One record |
| `PATCH /records/{type}/{record_id}` | Changes the fields in `{data}`; a null removes an optional field. The whole record is checked again |
| `DELETE /records/{type}/{record_id}` | Removes it |
| `POST /records/{type}/{record_id}/actions/{action}` | Runs a declared action on the record |
| `POST /records-export` | Body `{cursor?}`. The module's records in this workspace, for a manager, at most 500 at a time in a fixed order; `cursor` continues, and a cursor from another export is refused. The last page marks the export as taken |
| `DELETE /records` | Deletes every record of the module in this workspace |

### Export, and deleting a module's data

- **The export** answers `{module, version, exported_at, types, records, next_cursor}`. It holds every record as it is stored, sensitive values included. The server remembers when an export started, and a cursor from another export is refused. The answer with no `next_cursor` marks the export as taken.
- **`DELETE /records`** is for the workspace's owner, who has just signed in again, and who has taken an export that finished after the newest change to any of the module's records here. Otherwise it is refused with the reason.
- It works in any state of the module. It deletes records only: never an audit row, and never a record its type's `keep_days` still holds. The answer is `{deleted, kept}`.
- Settings → Modules offers the export in the side column of an opened module, and, to the owner, the delete after an export, at the foot of that column: its confirm lists what is deleted and has a box to tick.

### What the module's own key may do

The key's scopes are the manifest's `scopes`. Two of them concern records:

| Scope | Allows |
|---|---|
| `records:read` | Reading the module's own records, in its own workspace |
| `records:write` | Making, changing and deleting them, and running its actions |

## Described pages

A module can ship pages as data. A `screens` part of form `data` lists its pages as a built-in part does, and each page names a document, one of the part's files:

```json
{"socket": "screens", "form": "data",
 "files": [{"path": "pages/incidents.json", "sha256": "…"}],
 "pages": [{"id": "incidents", "path": "", "label": "Incidents", "menu": true, "document": "pages/incidents.json"}]}
```

A page document is one [A2UI 1.0](https://a2ui.org) `createSurface` message on core's catalogue, the same form a dashboard has ([Dashboards](../dashboards/_index.md)):

```json
{
  "version": "1.0",
  "createSurface": {
    "catalogId": "https://automatos.app/a2ui/catalogs/pages/v1/catalog.json",
    "components": [
      {"id": "root", "component": "Stack", "children": ["counts", "open"]},
      {"id": "counts", "component": "Tiles", "tiles": [
        {"label": "Open", "type": "incident", "where": {"status": "open"}},
        {"label": "All", "type": "incident"}]},
      {"id": "open", "component": "RecordList", "type": "incident",
       "columns": ["summary", "status"], "filters": ["status"], "open": "incident", "create": "new-incident"}
    ],
    "metadata": {"extensions": {"app_automatos_page": {"locked": false}}}
  }
}
```

- **The message** has `version` `"1.0"` and `createSurface` only, and is at most 64 KiB. `createSurface` holds `catalogId`, `components` and, optionally, `metadata`. It never holds `dataModel`, `theme` or `sendDataModel`: a stored page is layout, never data.
- **`surfaceId` is core's.** A module need not write one; core sets it whenever it reads, checks or serves the page, to `module_<namespace>_<slug>__<page id>`, each hyphen an underscore (the page `new-incident` of `acme.incidents` is `module_acme_incidents__new_incident`).
- **The components are a flat list** of 1 to 40. Each has an `id` (a lower-case letter, then lower-case letters, digits or underscores, never a hyphen, used once) and a `component` from the catalogue. A container names its `children` by id, never by a template. Exactly one component has the id `root`, and every other one is a child of exactly one container: no loop, nothing left over.
- **`metadata.extensions.app_automatos_page`** may say `{"locked": true}` or `{"locked": false}`, and nothing else. A module's page declares no feed and binds nothing: every value is written in the page.
- **`document`** is the path of one of the part's files. Every file of the part is the document of exactly one page. Ids and paths follow the same rules as a built-in page's, once in the manifest across both kinds. A module may have both kinds, in different parts.
- **The row, the menu and presence** treat a described page as a built-in one. A data part is present when its files are stored.
- **`open`, `create` and `then`, and a Button's `open_page`,** name a page of the same module by its id (page ids keep their hyphens). The record a page shows is named by `?record=<id>` on the page's own address.

### The catalogue

The catalogue is `https://automatos.app/a2ui/catalogs/pages/v1/catalog.json`, served as an A2UI catalog document at `GET /api/dashboards/catalogue`. Core owns it, and a page may use nothing else. A module's page may use every component; `Tiles`, `RecordList`, `Record`, `RecordForm`, `Timeline` and `Button` are for a module's page only. `Stat`, `Chart` and `Table` take the values written in the page ([Dashboards](../dashboards/_index.md) lists their properties).

| Component | Properties | What it draws |
|---|---|---|
| `Stack` | `children` (1 to 20) | Its children, top to bottom |
| `Columns` | `children` (2 to 4) | Its children side by side; one under another on a narrow screen |
| `Heading` | `text` (1 to 120 characters) | A heading |
| `Text` | `text` (1 to 2,000) | A paragraph |
| `Tiles` | `tiles` (1 to 8), each `{label, type, where?}` | One count for each tile: how many records of the type match |
| `RecordList` | `type`, `columns` (1 to 8 fields), `filters?` (up to 6 `choice` or `boolean` fields), `where?`, `of?`, `sort?` (`{by, order}`), `open?`, `create?` | A table of the type's records with its filters and a pager. A row opens the page `open` for that record. A button opens the page `create` |
| `Record` | `type`, `fields` (1 to 40) | The fields of the record the address names |
| `RecordForm` | `type`, `fields` (1 to 40), `then?` | A form. It makes a record when the address names none, and changes the one it names. After saving it opens the page `then` |
| `Timeline` | `type`, `at`, `title`, `body?`, `of?` | The type's records as dated entries, newest first |
| `Button` | `label`, `action` | Sends one event, `{"event": {"name": …, "context": {…}}}`: `record_action` with `{"action": <an action the module declares>}` runs it on the record the address names, after its sentence to confirm; `open_page` with `{"page": <page id>}` opens a page; `open_room` or `open_ticket` with `{"field": <a field of the record shown>}` opens the room or board ticket whose id that field holds |

`where` maps a field of the type to the value it must equal. `of` names a `record` field of the type: only the records whose field is the record the address names are shown.

### What is refused

- A key the message, `createSurface` or a component does not take, at any depth, including `@catalogId`, `@accessibility` and `@checks`. There are no expressions, no function calls, no templates, no addresses outside the module and no HTML. Text is plain text.
- A page that names a type, a field, an action or a page the module does not have; a filter on a field that is not `choice` or `boolean`; a `sort` on a field that cannot be ordered; a `where` value that does not fit its field; a filter, `where`, `sort`, `of` or timeline `at` on a sensitive field; a room or ticket Button on a page that shows no record, or naming a field of the wrong kind.
- These are checked when `PUT /api/modules/{module_id}/package` arrives with every file the manifest lists, and again whenever a workspace saves a version. The refusal is one sentence that names the file (or "the document"), the component by its id and what broke. A package with no files yet is checked when they come.

### The old form, `automatos-page/v1`

Before PRD-300 a page document was `{"format": "automatos-page/v1", "components": [...], "locked"?}`. Pages in it never stop showing:

- **A package that ships it** is taken when its files arrive until the end of the day `MODULE_PAGES_V1_UNTIL` (UTC; 2027-03-31 unless the install sets another). After that day, an install or an update with a page in the old form is refused with a sentence that names the file, the old form and the date, and says to release the module with its pages in A2UI. A package stored before the day is still read after it.
- **When it is read,** core converts it with one converter: each component id has its hyphens made underscores (and so does each id in `children`); a page's own id keeps its hyphens; `"locked"` moves to `metadata.extensions.app_automatos_page`; a Button's `"action": "close"` becomes the event `record_action` with `{"action": "close"}`, `"open": "<page id>"` becomes `open_page` with `{"page": "<page id>"}`, and `"open": {"room": {"field": f}}` or `{"ticket": {"field": f}}` becomes `open_room` or `open_ticket` with `{"field": f}`. Everything else keeps its name and value.
- **Its size.** The old form had no cap of its own, so a page in it, and any version or package page stored before, is read whatever its size. The 64 KiB cap holds for what is saved, or shipped in A2UI, from now on.
- **The default's digest** is the digest of the file as the package ships it, in whichever form, so a version a workspace saved before the move is not out of date because of it.
- **A workspace's versions** saved in the old form were converted in the database when this release was installed; one the conversion could not read is left as it was, and the page shows the default with `stale` saying why. A version is never saved in the old form: a save in it is refused with a sentence that says the page format is A2UI now.

### How the page is drawn

The page at `/m/<namespace>/<slug>/<path>` reads `GET /api/modules/{module_id}/pages/{page_id}` and draws its message with the same A2UI renderer as a dashboard, inside `MainLayout`, so inside whichever theme is active. It uses the shared components and theme tokens only, and adds no theme slot. The records it shows are read by the viewer's own keys. Nothing is read from the browser's own storage at page load.

- **One catalogue in the browser.** A module's page draws with an instance of core's catalogue that holds all thirteen components (a dashboard's holds its seven). `Stack`, `Columns`, `Heading` and `Text` have one implementation each, shared with the dashboards; on a module's page they keep the look a module's page has always had. The six record components draw what they always drew. Each part is wrapped in an element marked `dp-<component id>`.
- **In the browser only.** The renderer is loaded after the page's first render in the browser; until then the page shows its loading look. Nothing of the renderer runs on the server.
- **Refused whole.** An answer the browser cannot read (a document in the old form, or on another catalogue) is refused with one plain sentence, and so is a message the renderer refuses (a component or a property the catalogue does not have): half a page is never drawn.
- **A Button raises its event and the page acts on it.** `open_page` opens the module's page by its id, keeping the record the address names; `open_room` and `open_ticket` open what `GET …/pages/{page_id}/opens` says that button opens for this viewer and record, and a button it leaves out is not drawn; `record_action` asks first with the action's sentence, then runs it through `POST …/records/{type}/{record_id}/actions/{action}`. Every address is built from the module's own pages, the record id and the server's answer, never from text in the page. Any other event shows one plain sentence and does nothing.
- **The editor edits the message.** "Change this page" works on a copy of the page's message: moving and removing a part are the dashboards' own edits; the columns, filters and sort of a list, the tiles of a `Tiles` and the words of a heading or a paragraph are changed in place. The version it saves is that message, without the lock.

**Automatos Go does not draw described pages yet.** Discovery lists the capabilities `module_records` and `module_pages`, and the routes answer a phone's sign-in as they answer a browser's. Drawing the page natively is Go's own work.

## A workspace's own version of a page

The document a module ships is the page's **default**. A workspace may keep its own version of a page, and then that one is shown.

| Route | What it does |
|---|---|
| `GET /api/modules/{module_id}/pages/{page_id}` | The page as this caller sees it: its document (one A2UI message), `source` (`default` or `workspace`), `locked`, `can_change`, `needs_approval`, `default_digest`, `newer_default`, `stale`, `waiting` and `catalogue` (the catalogue's id) |
| `PUT /api/modules/{module_id}/pages/{page_id}/version` | Saves the workspace's version from `{document, note?}` |
| `DELETE /api/modules/{module_id}/pages/{page_id}/version` | Back to the default, in one action. A version that was waiting goes too |
| `GET /api/modules/{module_id}/pages/{page_id}/compare?against=default` | The workspace's version beside the default, with the changes by component id. `against=waiting` puts what is shown beside the version that waits |
| `POST /api/modules/{module_id}/pages/{page_id}/versions/{version_id}/approve`, and `/refuse` | Answers a version that waits |

- **Who reads a page:** a caller who may use the module.
- **Who changes a page:** a workspace manager, while the module is on and not read-only and the page is not locked.
- **By hand.** A manager sees "Change this page" on a page that can be changed: the columns and filters of a list, the tiles, the order of the page's parts, adding a part from the catalogue and removing one. Then save, compare with the default, or go back to the default.
- **By asking Auto.** Auto has two tools: one reads a page (its document, the catalogue, and the module's types and actions), one saves a workspace's version. The second is for a workspace manager, asks before it saves, and runs the same checks as the route, so Auto can place only what is in the catalogue.
- **A version is a page document and nothing else:** one A2UI message, its surface id core's. It has nowhere to put a record type, a permission key or an action. A request that tries is refused as a document with a key the format does not have.
- **Every save is a new row.** The last one is shown and the earlier ones are kept.
- **An upgrade never overwrites a version.** Each version remembers the digest of the default it was made from. When the installed default's digest differs, `newer_default` is true: the page says so and offers the comparison. When a version no longer fits the module after an upgrade (it names a field the type lost), the default is shown, `stale` says why, and the version is kept.
- **Locked pages.** A page is locked when its default document says `{"locked": true}` in `metadata.extensions.app_automatos_page`, or when it says nothing and shows a record type marked `evidence`. A module unlocks such a page only by saying `{"locked": false}` there. A locked page has no workspace version: saving one is refused, and so is a version that says either.
- **Approval on an enterprise install.** Where the edition says page changes need approval, a saved version waits. Until another manager approves it, everyone sees what was shown before. The person who saved it cannot approve it. Refusing drops it. There a page is changed only by a signed-in person: a call with no person behind it is refused. A version with no recorded author (the person's account was removed) can be refused or saved again, but not approved. The approver sees it beside what is shown now. The approval is answered on the page itself, not in the Command Center's approvals. On the other editions a saved version is shown at once and `needs_approval` is false.

## Settings

| Setting | What it does |
|---|---|
| `BUILT_IN_MODULES` | The built-in packages this install loads, separated by commas. Empty by default |
| `MODULE_PACKAGE_MAX_BYTES` | The most a package may hold: its manifest and its files together |
| `MODULE_PAGES_V1_UNTIL` | The last day (UTC, `YYYY-MM-DD`) a package whose files arrive may ship a page in the old form, `automatos-page/v1`. 2027-03-31 by default |
| `MODULES_CONTACT` | The sentence shown under "Ask for it" |
| `MODULES_ALLOWED` | The ids of modules the install allows although they have a service or built-in part, separated by commas. Empty by default. An entry that is not a module id is ignored, with one warning in the log |
| `MODULE_RECORD_MAX_BYTES` | The most one record may hold, as JSON. 64 KiB by default |
| `MODULE_RECORD_RETENTION_INTERVAL_SECONDS` | How often the job runs that removes records older than their type's `remove_after_days`. One day by default |
