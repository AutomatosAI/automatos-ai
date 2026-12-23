# PRD-300: Dashboards you describe — pages in A2UI 1.0, and tiles fed by the tools a workspace has connected

**Status:** Waves 1, 2 and 2b are merged (core #1863, #1873, #1875, #1876), off by default (`DASHBOARDS_ENABLED`). Where the build differs from the design below, §11 says how and why. Editing in place (§6, decisions D23 to D26, given by the owner on 11 Dec 2026) is built in three parts on one branch: a width on each part, with the date styles, the starting points, Auto's rules and the comparison's words; the editor in place; and the "Tell Auto" bar. It is not merged, none of its tests has been run and nobody has seen it in a browser. Decisions G1 to G5 (§8) are the owner's, given on 10 Dec 2026, and G9 to G15 are the owner's answers to the design round's questions, given on 11 Dec 2026. Decisions D1 to D15 each carry a recommendation, and the recommendation stands unless the owner changes it.
**Owner:** Gerard · **Reviewer:** Dave
**Grounded on:** `automatos-ai` `main @ 9e2a4ed4f`, read on 10 Dec 2026. Also read: the A2UI project (`a2ui-project/a2ui`, Apache-2.0) at its tag `python/a2ui-core/v0.9.0` and at `bc32224`: the 1.0 specification, the basic catalog and the Python and TypeScript libraries.
**Labels:** **[T]** read in code at `9e2a4ed4f`; **[A]** read in the A2UI repository; **[I]** intended, to be confirmed during build; **[?]** open for decision.
**Relates to:** `PRD-288` (the module host: described pages, this PRD answers its D33), `PRD-286` (tools in one place), `PRD-292` (Command Center), `PRD-295` (in-boundary connectors). Product card: IDEA-030 "Dashboards you describe".
**Type:** Extension, with one new part. Page documents, their versions, compare, approval, Auto's page tools, the scheduler and the tool executor all exist. Feeds are new.

---

## 1. Introduction

A workspace sees itself through the screens core ships. The Command Center's Summary is nine widgets fixed in code, and a module's pages show that module's records. The apps a workspace has connected have no screen at all: an agent can reach a shop's orders, but a person who wants this week's orders asks in chat each time.

This PRD adds dashboards. A person says what they want to see. Auto composes a page from a fixed catalogue of components. Feeds fill it: core's own numbers, a module's records, and read-only actions of the connected apps, run on a timer. No model runs when a dashboard is opened, and no value from a connected app reaches a model.

A dashboard is a page document, as a module's described page is. The owner has decided that page documents use A2UI 1.0, Google's open format for agent-composed interfaces (G2). So this PRD also sets how core stores, checks and serves A2UI, and how the pages modules already ship move to it.

Wave 1 is the server side, switched off by default. The screens follow a design round (G4).

---

## 2. What exists today

| Area | Today | Where |
|---|---|---|
| A page as a document | A module ships pages in `automatos-page/v1`: a flat list of 1 to 40 components, one `root`, children by id | `orchestrator/services/described_pages/catalogue.py:25-59` **[T]** |
| The catalogue | `automatos-catalogue/v1`, ten components. Every data component reads the page's own module's records | `catalogue.py:137-187` **[T]** |
| The check | Shape, tree and meaning, each refusal a sentence | `described_pages/shape.py`, `tree.py`, `meaning.py`, `document.py` **[T]** |
| Stored versions | `page_documents`: `owner_kind`, `owner_id`, `page_id`, `document`, `status`. The only owner kind in code is `module`. No column points at a module | `core/models/module_host.py:129-152` **[T]** |
| A workspace's own version | Save, compare, back to default; another manager approves where the edition asks | `services/module_host/module_pages.py`, `core/editions.py:224` **[T]** |
| Auto and pages | Two tools: read a page (with the catalogue in words), change a page (a manager, after a confirmation) | `modules/tools/discovery/actions_module_pages.py`, `handlers_module_pages.py` **[T]** |
| Drawing a page | A hand-written parser and one React component per catalogue entry, on shared components and theme tokens | `frontend/lib/described-pages/`, `frontend/components/described-pages/` **[T]** |
| The Command Center Summary | Nine widgets fixed in code; the layout is kept in the browser | `frontend/components/activity/widgets/command-centre-dashboard.tsx:62-77` **[T]** |
| Core's own numbers | Routes under `/api/activity/*` (any member) and `/api/kpi/*` (owner or admin) | `api/activity.py`, `api/kpi_api.py:37-42` **[T]** |
| What a connected action returns | `composio_actions_cache` holds each action's output schema: in the row's metadata (`output_parameters`) for every action, in `response_schema` for none (counted 16 Dec 2026). Read through `ComposioActionCache.output_schema` | `core/models/composio_cache.py:86-116`, `api/tools.py:385` **[T]** |
| Running an action with no model | `ComposioToolExecutor.execute(action, params, agent_id, workspace_id, app_name, skip_validation)`. The platform's own callers pass `agent_id=0` and `skip_validation=True` | `core/composio/tool_executor.py:390`, `services/socials_results.py:100-110` **[T]** |
| Whether an action only reads | The provider marks each action (read-only, create, update, delete) and core stores the marks with the action cache. The marks are the provider's best effort. Core's own word lists read the name for other purposes | `core/composio/catalog_records.py`, `composio_actions_cache.tags`; `modules/tools/discovery/send_words.py` **[T]** |
| Timed work | A job kind with a handler, an interval trigger, a leader and a queue | `core/jobs/registry.py:54`, `core/jobs/schedules.py:72, 154`, `services/model_catalog_scheduler.py` **[T]** |
| A2UI | Not used anywhere in core | `orchestrator/requirements.in`, `frontend/package.json` **[T]** |

What A2UI 1.0 gives **[A]**:

- A page is a **surface**. A `createSurface` message may carry the surface's whole component list and its data in one message (new in 1.0). Components are a flat list with ids, one `root`, children by id: the shape core's pages already have.
- **Data is separate from layout.** A property may be a literal or a binding, `{"@path": "/feeds/orders/data/value"}`. An `updateDataModel` message changes the data and leaves the layout alone.
- **A catalogue is the host's.** It is a JSON Schema document with a `catalogId`. The agent may place only what the catalogue lists. 1.0 has no theme: the host styles everything.
- The basic catalog has no number tile, chart or table.
- The Python library `a2ui-core` loads a catalogue and checks messages against it. Its only requirements are `babel`, `jsonschema`, `pydantic`, `referencing` and `regex`. The specification is 1.0 and stable; the libraries are still 0.x and release about weekly.

---

## 3. What is missing

| # | Fact | Where |
|---|---|---|
| M1 | Every page belongs to a module. A workspace cannot have a page of its own | `module_pages.py:258-268` **[T]** |
| M2 | The catalogue has no component for a figure, a chart or a table of anything but module records | `catalogue.py:137-187` **[T]** |
| M3 | Nothing runs a connected action on a timer and keeps the answer for a page. `tool_execution_logs` keeps no output | `modules/tools/execution/telemetry.py:180-205` **[T]** |
| M4 | No route says what a connected action returns | §2 **[T]** |
| M5 | Auto can change an existing module page. It cannot make a page | `actions_module_pages.py` **[T]** |
| M6 | Pages are stored in a format only core reads | §2 **[T]** |

---

## 4. Goals and non-goals

### Goals

- **Page documents are A2UI 1.0.** Stored, checked and served as A2UI messages, on a catalogue core owns.
- **A workspace has dashboards of its own,** with versions, compare and approval as a module's pages have.
- **Feeds fill the tiles** from three kinds of source: core's own numbers, a module's records, and read-only actions of connected apps.
- **Auto composes a dashboard** from a sentence, and can place only what the catalogue lists.
- **No model runs at view time, and no value from a connected app reaches a model.**
- **Off by default.** Nothing changes for an install that does not switch it on.

### Non-goals (this PRD)

- A tile that changes anything. Dashboards only show.
- Pages for a workspace's own customers.
- A dashboard written as code, or any script, expression or HTML in a document.

---

## 5. Design

### 5.1 A page document is one A2UI 1.0 message

A page is stored as one `createSurface` message that carries its components:

```json
{"version": "1.0",
 "createSurface": {
   "surfaceId": "dashboard_6f1c0d2ab4e84c57a0d39b2f5e7a1c44",
   "catalogId": "https://automatos.app/a2ui/catalogs/pages/v1/catalog.json",
   "components": [
     {"id": "root", "component": "Stack", "children": ["title", "figures", "by_day"]},
     {"id": "title", "component": "Heading", "text": "Shop this week"},
     {"id": "figures", "component": "Columns", "children": ["orders", "tasks"]},
     {"id": "orders", "component": "Stat", "label": "Orders this week", "feed": "orders_week",
      "value": {"@path": "/feeds/orders_week/data/value"},
      "change": {"@path": "/feeds/orders_week/data/change"}, "changeLabel": "on last week", "good": "up"},
     {"id": "tasks", "component": "Stat", "label": "Tasks on the board", "feed": "board",
      "value": {"@path": "/feeds/board/data/value"}},
     {"id": "by_day", "component": "Chart", "label": "Orders by day", "kind": "bar", "feed": "orders_by_day",
      "series": [{"label": "Orders", "points": {"@path": "/feeds/orders_by_day/data/points"}}]}
   ],
   "metadata": {"extensions": {"app_automatos_feeds": {
     "orders_week": {"source": {"kind": "tool", "app": "SHOPIFY", "action": "SHOPIFY_LIST_ORDERS",
                                "params": {"created_at_min": {"time": "start_of_week", "offset_days": -7}}},
                     "every": 3600,
                     "shape": {"kind": "count", "rows": "/orders",
                               "compare": {"field": "/created_at", "bucket": "week"}}},
     "orders_by_day": {"source": {"kind": "tool", "app": "SHOPIFY", "action": "SHOPIFY_LIST_ORDERS",
                                  "params": {"created_at_min": {"time": "start_of_day", "offset_days": -13}}},
                       "every": 3600,
                       "shape": {"kind": "series", "rows": "/orders",
                                 "x": {"field": "/created_at", "bucket": "day"}, "y": {"agg": "count"}}},
     "board": {"source": {"kind": "automatos", "read": "board.stats", "params": {"period": "7d"}},
               "shape": {"kind": "value", "field": "/total_tasks"}}
   }}}
 }}
```

- **The stored document holds layout and feed definitions, never data.** A stored document has no `dataModel`. Data is added when the page is read (§5.8).
- **Core sets `surfaceId`.** A caller's value is replaced, so a document cannot name another page's surface.
- **`catalogId` is core's catalogue.** A document naming any other is refused. A component's `@catalogId` is refused: one catalogue per page.
- **Feed definitions travel in the surface's extensions,** under `app_automatos_feeds`. A2UI reserves `metadata.extensions` for a host's own data, and a renderer must ignore a key it does not know **[A]**. So a document is still one valid A2UI message, and a feed's definition is versioned, compared and approved with the layout it feeds.
- **A module's page keeps its `locked` flag** in the same place: `app_automatos_page: {"locked": true}`.
- No `theme` (1.0 forbids it), no `sendDataModel`, no function call.

### 5.2 The catalogue

`https://automatos.app/a2ui/catalogs/pages/v1/catalog.json` is an identifier, not an address anyone fetches. Core owns the catalogue and builds the A2UI catalog document from one table in code, as the words and the check come from one table today (`catalogue.py`).

| Component | Properties | What it draws |
|---|---|---|
| `Stack` | `children` (1 to 20) | Its children, top to bottom |
| `Columns` | `children` (2 to 4) | Its children side by side, equal widths; one under another on a narrow screen |
| `Heading` | `text` (1 to 120) | A heading |
| `Text` | `text` (1 to 2,000) | A paragraph |
| `Stat` | `label`, `value`; optional `change`, `changeLabel`, `good` (`up`, `down` or `none`), `trend` (up to 31 points), `format`, `feed` | One figure and its label, the change against the period before, and its recent course as a small line under it (`trend`, 14 Dec 2026) |
| `Chart` | `label`, `kind` (one of fifteen: `bar`, `line`, `area`, `parts`, `bar-horizontal`, `bar-stacked`, `bar-line`, `area-stacked`, `pie`, `donut`, `treemap`, `funnel`, `radar`, `scatter`, `heatmap`), `series` (1 to 5 of `{label, points}`; each kind takes its own number, below); optional `format`, `feed`, `colourEachBar` | A chart. `points` is a list of `{x, y}`, each point with an optional `group` (a heatmap's row, a stack's segment) and `label` (a scatter point's name) |
| `Table` | `label`, `columns` (1 to 8 of `{key, label, format?}`), `rows`; optional `limit` (1 to 50), `feed` | Rows and columns, with how many rows there are in all |
| `Tiles`, `RecordList`, `Record`, `RecordForm`, `Timeline`, `Button` | As `automatos-catalogue/v1` has them | A module's records. Only on a module's page |

- **`text`, `value`, `change`, `trend`, `points` and `rows` take a literal or a binding** (`{"@path": …}`), and so do a `List`'s `items` and a `Progress`'s `value` and `of` (Wave 2b). Nothing else binds.
- **A chart's kind says how many series it takes and which data it draws** (14 Dec 2026; one table in code, `chart_kinds.py`, held to the browser's `chart-kinds.ts` by the contract file `orchestrator/contracts/a2ui-chart-kinds.json`). `bar`, `line`, `area`, `parts` and `bar-horizontal` take 1 to 5 series of points; `bar-stacked` and `area-stacked` take 2 to 5, or one series bound to a `grid` shape whose points carry their `group`; `bar-line` takes 2 to 5, the last drawn as the line, on one axis; `pie`, `donut`, `treemap` and `funnel` take one; `radar` takes 1 to 3; `scatter` takes 1 to 3 series of pairs of numbers (a `pairs` shape); `heatmap` takes one series of a `grid` shape. `radar`, `bar-line` and the stacked kinds measure one thing: a chart has one scale and never a second axis. The four kinds a page could hold before keep their rules exactly, so every saved page stays valid.
- **A `Progress` takes an optional `ring`** (14 Dec 2026), true or false and never a binding: true draws the share of the target as a ring, false or left out as the bar. It is chosen per tile.
- **`format`** is `{style, currency?, digits?, compact?}`, where `style` is `number`, `currency`, `percent` or `duration`. Formatting is the component's own work.
- **`feed`** names the feed whose state the tile's frame shows: its source, when it was refreshed, and a failure in words.
- **The catalogue has no functions.** A2UI lets a catalogue list functions a document may call. Core's lists none, so a document that calls one is refused, and the rule that nothing is run in a page still holds.
- **Ids** are a lower-case letter, then up to 31 lower-case letters, digits or underscores. A2UI does not allow a hyphen in an id **[A]**.
- **A `Button`'s `action`** is A2UI's own `Action`: an event with a name from a closed list (`record_action`, `open_page`, `open_room`, `open_ticket`) and the names it needs in its context.

### 5.3 The check

One gate, in this order. A refusal is a sentence that names the thing that is wrong, as today.

1. The document is at most 64 KiB and is one message with `version` `"1.0"` and `createSurface`, with only the keys §5.1 lists.
2. **Core's own rules, from the catalogue's table.** Every component is one the catalogue lists, with only its own properties, each within its caps. Ids follow core's pattern, each once, at most 40 components. One `root`, every child there, each other component the child of exactly one container, no loop, nothing left over.
3. **It is valid A2UI 1.0 on core's catalogue.** Core asks `a2ui-core`: the catalogue loads as a 1.0 catalog, and the message passes a fresh `MessageProcessor`. Core's own rules come first, so the sentence a person reads is core's; the library is the proof that what core accepts is A2UI 1.0.
4. **What it names exists.** On a dashboard: every binding points under `/feeds/<key>/` for a feed the document declares, every `feed` names one, every feed definition is good (§5.5), and no record component is used. On a module's page: the types, fields, actions and pages are the module's (today's rules, unchanged).

### 5.4 A dashboard

- **Table `dashboards`:** `id`, `workspace_id`, `title` (1 to 120), `described_as` (the sentence it was made from, optional), `audience` (`managers` or `workspace`), `made_by_auto`, `created_by`, `updated_by`, `created_at`, `updated_at`.
- **Its versions are rows of `page_documents`** with `owner_kind` `dashboard`, `owner_id` the dashboard's id and `page_id` `main`. No change to that table. Every save is a new row; the last one is shown and the earlier ones are kept.
- **Who makes and changes one:** a workspace manager (`workspace:manage`), as a module's page. No new permission key for a member. Since 15 Dec 2026 also a server key holding `dashboards:write`, and an agent on the workspace's own work (§5.9, G17).
- **Who opens one:** a manager always. Anyone else in the workspace (`members:read`) when its audience is `workspace`. A dashboard a caller may not open answers 404.
- **Approval.** Where the edition says page changes need approval (`page_changes_need_approval`), a saved version waits until another manager approves it. Until then everyone sees what was shown before, and the waiting version's tool feeds do not run. The person who saved it cannot approve it.
- **A dashboard whose first version still waits** has nothing to show, so only managers see it listed.
- **A server key reads and builds dashboards** with `dashboards:read` and `dashboards:write` (G17, 15 Dec 2026; until then every route refused one). Deleting one and deciding a version that waits stay a person's.
- **Audit rows:** made, version saved, version waiting, approved, refused, title or audience changed, deleted, refresh asked, feed tried. The hourly limit on trial runs counts the last of these.

### 5.5 Feeds

A feed is `{source, shape, every?}` under a key (a lower-case letter, then up to 31 lower-case letters, digits or underscores). A dashboard has at most 12.

| Source kind | Definition | When it is read | As whom |
|---|---|---|---|
| `automatos` | `{kind, read, params?}`: one of core's named reads | When the page is opened | The viewer. A viewer without the read's permission gets the state `not_yours` |
| `module` | `{kind, module, type, where?}`: the records of a module's type | When the page is opened | The viewer, by the module's own record rules |
| `tool` | `{kind, app, action, params?}`: an action of a connected app | On a timer, every `every` seconds; the answer is stored | The workspace's connection |

- **Core's named reads** are a closed list in code: `activity.stats`, `board.stats`, `needs_you`, `schedule`, `agent_reports`, `cost.tracker`, `agent.performance`, `playbook.metrics`, `deliverables.recent`. Each calls what its route calls and asks for the permission its route asks for **[I]**.
- **`deliverables.recent`** (G9) takes `period` and answers how many Deliverables were made in the workspace in that period, how many in the period of the same length before it, the difference, and the latest five, newest first. It calls what the Deliverables page's list route calls, so it counts what that page lists, and any member may use it, as that route allows.
- **Only a tool feed is stored.** The other two are read with the viewer's own access each time, so nothing one person may not see is kept for another.
- **A tool feed must only read.** Core reads two things the action cache holds, both the provider's words. **The provider's mark:** the provider marks each action with what it does, and core stores the marks (`composio_actions_cache.tags`). An action marked as one that creates, changes or deletes (`createHint`, `updateHint`, `destructiveHint`) is refused whatever its name or its other marks say. **The name,** word by word: after the app's own name it must begin with a read word (get, list, fetch, search, find, retrieve, read, lookup, count, or gets, lists, fetches, searches, finds, retrieves, reads, counts), and it must hold no verb that changes or sends something (a closed list: create, update, delete, remove, replace, upsert, send, insert, write, modify, edit, patch, cancel, archive, merge, upload, invite, approve, publish, purchase, buy, pay, add, set, mark, move, rename; a verb with a version written onto it, such as `DELETEV1`, counts as the verb). `GET_OR_CREATE` is refused for its verb. `MARK_NOTIFICATIONS_AS_READ` is refused though it holds the word read: it does not begin with one. A noun does not refuse a name: `LIST_ORDERS` and `LIST_CHARGES` read. The lists core's send rules use (`send_words.py`) hold such nouns on purpose, so this rule has its own list of verbs.
- **The provider's read mark (14 Dec 2026, the maintainer's decision, §7 row 11).** After its app's name, an action's name begins with a read word; or the provider marks it read-only (`readOnlyHint`, read without regard to case or surrounding spaces) and its name ends with one (a read word, or `query` on this path only); never a name with a word that changes, sends or does something. On a self-hosted install a calendar app's main reads (`…_EVENTS_LIST`, `…_EVENTS_GET`, `…_FREE_BUSY_QUERY`) carry the mark and were refused because the read word is not first. The checks keep their order: a change mark refuses, then a change verb anywhere in the name, then the name must begin with a read word, or carry the read mark, hold none of a second closed list of words that say an action does something (`ACT_WORDS`: execute, run, export, sync, test and others, a versioned form such as `TESTV2` included) among its own words, and end with a read word. The mark alone is never enough: a closed list of verbs leaks (a glued `DELETEUSER`, a `DELETE1`, a verb on no list such as `FULFILL`), so the mark's path asks for a read word last too, with its own sentence. Everything the first two refuse stays refused, a row with no marks is judged by its name alone, and a name that begins with a read word is judged as before (`LIST_POSTS`, `GET_RUN` still read). The sources list, the save check, the trial and the timer all pass the cached row's marks (`connected.may_run`, `tool_allowed.tool_problem`).
- **A read-only report (16 Dec 2026, the maintainer's decision, §7 row 12).** On the read mark's path only, a name may also end with `report` or `reports`, and in such a name `run` is not a word that does something: `…_RUN_REPORT` and `…_BATCH_RUN_REPORTS` ask for figures and change nothing. A change mark or a change verb still refuses first, the read mark is still needed, and every other word of `ACT_WORDS` still refuses: a report that is generated, exported or downloaded may leave a file behind each time the timer asks. A first word that says a report is made, kept or sent (save, email, request and others) refuses it too.
- **A named read (22 Dec 2026, the maintainer's decision, §7 row 13).** An action that reads, but whose name the rule cannot tell from, may be named in `NAMED_READS` (`read_rule.py`). The first is `TWITTER_USER_LOOKUP_ME`, an X account's own profile with its follower and post counts: no read word comes first and its last word is `me`. A named read still meets the first two checks, so a change mark or a change verb refuses it as any other.
- **The action must also** be off the Composio deny list, belong to an app the workspace has connected, be in the action cache, and take the given parameters by its cached input schema. All of this, and the read rule, is checked when a version is saved and again before every run.
- **A parameter may be a time word:** `{"time": "now" | "start_of_day" | "start_of_week" | "start_of_month", "offset_days"?: n, "as"?: "iso" | "date" | "unix"}`, resolved at each run. A week starts on Monday. Times are UTC (G12): the sentences core writes about a feed say so ("the start of this week (Monday, 00:00 UTC)"), and Auto is told so, so a label Auto writes does not promise a local week.
- **`every`** is 300 to 86,400 seconds, 3,600 when left out. Only a tool feed has one.

### 5.6 Shapes

A shape turns an answer into the small data a tile binds to. It is a closed list, with no expression. `rows` is a JSON Pointer to a list in the answer; `field` is a JSON Pointer inside one row.

| Shape | Gives |
|---|---|
| `value` `{field}` | `{value}`: one value of the answer |
| `count` `{rows, where?, compare?, trend?}` | `{value}`: how many rows |
| `sum`, `avg`, `min`, `max` `{rows, field, where?, compare?, trend?}` | `{value}` |
| `series` `{rows, x: {field, bucket?}, y: {agg, field?}, where?}` | `{points: [{x, y}]}`, in order of `x`. `bucket` is `hour`, `day`, `week` or `month` |
| `top` `{rows, by, y: {agg, field?}, limit, where?}` | `{rows: [{key, value}]}`, largest first |
| `table` `{rows, columns: [{key, field}], sort?, limit, where?}` | `{rows: [...], total}` |
| `pairs` `{rows, x: {field}, y: {field}, label?, where?}` (14 Dec 2026) | `{points: [{x, y, label?}], total}`: each row whose `x` and `y` are both numbers is one point, in the answer's order, the first 500 kept; `total` is how many rows had two numbers. A scatter reads it |
| `grid` `{rows, x: {field, bucket?}, group: {field, bucket?}, y: {agg, field?}, where?}` (14 Dec 2026) | `{points: [{x, group, y}], total}`: `y` aggregated for each column `x` and row `group`, the newest 31 columns and the 12 largest rows kept; `total` is how many rows there are in all. A heatmap reads it, and stacked bars or areas from one feed. Beside the four dated buckets, a grid takes two cyclic ones, `weekday` (`Mon` to `Sun`) and `hour_of_day` (`00:00` to `23:00`), in UTC, so a heatmap shows when things happen; a `series` and a `compare` take only the dated four |

- **`where`** is up to five tests of a field: `is` a value, or `after` or `before` a time word.
- **`compare`** `{field, bucket}` sets the current bucket up to now against the same length of time from the start of the bucket before, never past its end (22 Dec 2026: Monday at 09:00 compares with last Monday from 00:00 to 09:00, not with the whole of last week), and gives `{value, previous, change}`.
- **`trend`** `{field, bucket}` (14 Dec 2026) gives the figure's course beside it, `{value, trend: [{x, y}]}`: 12 buckets ending with the one that holds now, each aggregated as the figure is. A `Stat` binds its `trend` to `/feeds/<its own feed>/data/trend`; a trend bound to another feed, or to a shape with no `trend`, is refused.
- **A chart's kind is checked against the shape its series bind to** (14 Dec 2026): a scatter reads a `pairs` shape, a heatmap a `grid` shape, the other kinds a `series` shape (stacked bars or areas also one `grid`), and the series of a kind that measures one thing must count the same thing or aggregate the same field. A `top` shape is still drawn as a `Table`. Only the new kinds and properties are checked, so a saved page is never refused for them.
- A number written as text (`"12.50"`) counts as a number, and (22 Dec 2026) so does a figure as people write it: thousands grouped by commas or spaces, one currency sign or common code before or after, a percent sign after (`"12%"` is 12), an accounting negative (`"(300)"`). Text that could be read two ways is not (a leading 0 in a grouped figure, or a currency figure with a point and exactly three digits after it). A `where` `is` test compares plain numbers only. A date is ISO 8601 text or seconds since 1970.
- **Numbers that say they're not whole** (22 Dec 2026): a row whose field is there but is not a number is not counted by `sum`, `avg`, `min` or `max` (or a `y` of theirs), and the tile says how many; a `series` with a dated bucket and a `grid` with dated columns leave out rows dated after now, and say how many, only when those rows would push the real points past the buckets they keep (rows ahead that fit, such as renewals, are drawn). Either makes the state `partial`, with its sentence.
- **Only the shaped data is stored,** at most 64 KiB. The answer itself is never stored.
- **One call for each run, and no paging** (D10). When an answer looks cut off (its row count equals a limit parameter, or it carries a next-page marker, up to three objects down), the feed's state is `partial` and the tile says so. A figure over exactly a common page size (10, 20, 25, 30, 50 or 100 rows) with no limit parameter is `partial` too, and its tile says it may cover only the first page (22 Dec 2026).

### 5.7 The timer

- One job kind, `dashboards.feeds`, ticks every `DASHBOARD_FEEDS_TICK_SECONDS`. It runs the tool feeds of shown versions that are due. A tick claims at most 20 feeds (`2 × DASHBOARD_FEEDS_AT_ONCE`), and at most 10 of one workspace (its oldest due), so one workspace's many feeds never fill every tick while another's wait. Since 22 Dec 2026 (the dashboards review, package 4) the claimed feeds run at once, at most `DASHBOARD_FEEDS_AT_ONCE` (10) in all and `DASHBOARD_FEEDS_AT_ONCE_PER_WORKSPACE` (5) of one workspace, each within a deadline of `DASHBOARD_FEED_TIMEOUT_SECONDS` plus 5 seconds; they used to run one workspace at a time, one after another.
- **Before each run:** the switch is on, the edition lets core call Composio (`composio_disabled_reason`), the workspace may spend in the background (`background_allowed`), and the read rule of §5.5 still holds.
- **The run:** the executor with `agent_id=0` and `skip_validation=True`, inside `DASHBOARD_FEED_TIMEOUT_SECONDS`. Then the shape, then the stored row.
- **A feed is claimed before it runs:** its next run time is moved on first, in its own short transaction, so two ticks that overlap never run it twice. Since 22 Dec 2026 the claim moves it to a lease longer than the tick's runs can take however its feeds fall among workspaces (193 seconds at the defaults) and the run's outcome sets the claim's time plus the interval, so a process that stops mid-tick leaves its feeds due again when the lease ends, not an interval later; the claim used to move it on by the whole interval. A claim that finds a row out of line with the shown version commits first and realigns that dashboard in a transaction of its own, taking the dashboard's row, then its versions, then its feed rows, the order every writer of a dashboard uses.
- **Table `dashboard_feed_values`:** `dashboard_id`, `feed_key`, `workspace_id`, `definition_digest`, `status`, `data`, `error`, `fetched_at`, `duration_ms`, `failures`, `next_run_at`. One row for each tool feed of a shown version. A changed definition has a new digest, so a tile never shows the old definition's figure.
- **A failure** keeps the last good data, sets the state `failed` with a sentence a person can read, and tries again later. The provider's own error text goes to the server log only. Since 22 Dec 2026 a failed run backs off (the interval times 2^(failures − 1), at most 32 intervals and a day, and, for a live (datasource) feed only, never sooner than its source's `Retry-After`; a rate-limited tool feed backs off by its interval like any failure), and after `DASHBOARD_FEED_STOP_AFTER_FAILURES` (8) failures in a row a tool feed stops until a refresh, `unavailable` with a sentence, and its dashboard's managers are told once; it used to try again at every interval. An answer larger than `DASHBOARD_FEED_MAX_ANSWER_BYTES` is a failed run and is never shaped.
- **Limits:** at most `DASHBOARD_TOOL_FEEDS_PER_WORKSPACE` tool feeds across a workspace's shown dashboards. Saving a version that goes past it is refused.
- **Alert rules on live feeds** (PRD-308 §5.4). Since 23 Dec 2026 (the dashboards review, package 5): an empty answer is clean and a gap (2 failed runs in a row, or more than 3 of the feed's real cadence with no good run) restarts the pending time; a handoff is owed from the fire itself, a failure is told to the managers, and it is retried a bounded number of times on runs that still breach; a watched source that stays down raises a "no data" alert after `DASHBOARD_ALERT_NO_DATA_AFTER_FAILURES` (3) failed runs; a later incident posts into its room; the alerts page refreshes, loads past a page and counts firing alerts on the server. The detail is in `docs/dashboards/_index.md`, "Alerts on live feeds".

- **Keys, agents and datasources** (23 Dec 2026). A version a server key or an agent saved is approved by a manager other than the people behind it (the key's maker, `sdk_api_keys.minted_by_user_id`; everyone behind the agent's work), and one that names nobody known is refused or saved again. Showing a dashboard to the whole workspace waits for approval where changes need it and is never a key's. An agent's save on a ticket, a Playbook run, a Mission or a schedule always waits for a person's yes on a card; only a manager's own chat saves at once. An agent reads and tries dashboards only on work a manager asked for, with its own apps, and there reads only a dashboard shown to the whole workspace, or its own. The people behind an agent's version are those its work's rows record, the makers of the keys that worded or changed that work, and whoever said yes on its card; a Playbook edit keeps the key entries the server wrote in its changelog. Keys and agents have their own share of the hour's trials (`DASHBOARD_FEED_TRIES_PER_MAKER_PER_HOUR`, `DASHBOARD_FEED_TRIES_KEPT_FOR_PEOPLE`), a datasource's outline read is a trial, and a run they try is told without counts or times. A datasource's credential is sent only to the servers it was bound for (`telemetry_credential_servers`), and a cluster datasource reads only the namespaces its workspace may read when it runs (`TELEMETRY_PROXY_NAMESPACES_CACHE_SECONDS`). The detail is in `docs/dashboards/_index.md`, "Who may make, change and open one", "Keys and agents" and "Live feeds (telemetry)".

### 5.8 Reading a dashboard

`GET /api/dashboards/{id}` answers the dashboard's record and `messages`: a list holding the stored `createSurface` with a `dataModel` added, `{"feeds": {<key>: state}}`. A feed's state is:

```json
{"status": "ok", "source": {"kind": "tool", "app": "Shopify", "name": "List orders"},
 "fetched_at": "2026-12-10T21:02:00Z", "every": 3600, "error": null, "data": {"value": 186, "previous": 172, "change": 14}}
```

`status` is `ok`, `pending` (no answer yet), `partial`, `stale` (older than three intervals), `failed`, `not_connected`, `unavailable` (the install does not allow the source, or the workspace's background work is paused) or `not_yours`.

`GET /api/dashboards/{id}/data` answers only `updateDataModel` messages, for a refresh. The answers are A2UI 1.0 messages as they are, so any A2UI 1.0 renderer with core's catalogue can draw them.

### 5.9 Auto composes

Four platform tools, in the three-file pattern:

| Tool | Does | Who |
|---|---|---|
| `platform_list_dashboard_sources` | Core's named reads, the record types of modules, and the connected apps. With `app`: that app's read actions, each with what it takes and the paths of the fields it answers With one action named whole, a parameter that names one of the workspace's own things (a GA4 property) comes with its `choices`: ids and names from the app's own listing, read once as a trial (§7 row 14, 22 Dec 2026). | A manager |
| `platform_try_dashboard_feed` | Runs one feed definition once and answers the **outline** of what came back and of the shaped data: keys, types and lengths, no values | A manager |
| `platform_read_dashboard` | The dashboards the person may open, or one dashboard's document; and, one part a call (`part`), the guide: the page's rules, the rules of feeds, layout and choice, the components in words and a worked example | The person driving Auto |
| `platform_save_dashboard` | Makes a dashboard or saves a version, through the same checks as the routes | A manager, after a confirmation; never on a question |

- **Auto never sees a value from a connected app** (D7). The trial answers structure only, and of an answer's keys only those core knows from outside the answer: for a tool feed, the property names of the action's stored output schema (`ComposioActionCache.output_schema`, at any depth); for a module feed, the type's declared fields and the names of the record list core writes; for the shaped data, the keys its shape writes. Any other key is counted, never shown, because a key can itself be a customer's name, address or id. When an action's stored output schema names nothing, no key of its answer is shown and the trial says so. The person sees the figures on the draft. `POST /api/dashboards/feeds/try` answers the same outline beside the data.
- A refusal comes back as a sentence, and Auto corrects the document: A2UI's own prompt, generate, validate loop.
- At most `DASHBOARD_FEED_TRIES_PER_HOUR` trials for each workspace.

**A dashboard turn starts at once, finds the app's actions and drafts what it can (14 Dec 2026).** On a self-hosted install a dashboard turn spent about 32 s before its first model call, ran the connected-apps search to its 20 s bound for no tool, and ended with no draft: a search for "events" matched no action's name, Auto said the calendar app had no action that lists events, and it stopped to ask whether to go on. Now:
- A typed turn Auto answers from the Dashboards page (dashboards on, no `agentId`, not spoken, the sanitised page context naming the Dashboards page by its key or an open dashboard's route: `api/chat_dashboards_model.dashboards_page_turn`) skips the connected-apps search and the classifier's model call: its lane runs only the tiers that cost no model call, as a spoken turn's can (`SpokenAutoBrain`), and passes `skip_composio=True`, with one info line. No permission is asked: the skip only removes tools. A spoken turn keeps its own rules; ordinary chat and a chosen agent are unchanged.
- `platform_list_dashboard_sources` with `app` and `search` matches each word in the action's name, display name or description, without regard to case, a plural matching its singular and the reverse; the actions that match every word come first, then those that match some (`about_search` says so). A search that matches nothing answers every read action, paged as before, with a sentence that says so, never an empty list. Each listed action carries its description as one short line (120 characters); the action a search names whole is answered as before, with its schemas.
- The guide's rules part and the draft tool's description tell Auto to draft the tiles that work and say in one sentence which tile was left out and why, never to stop and ask whether to go on (a draft saves nothing), and that an app's actions are known only from `platform_list_dashboard_sources` with that app: a search that matched nothing never means the app lacks the action.

**A server key and an agent build dashboards (15 Dec 2026, G17).** Everything the page does can be done through the API, MCP and the command line.
- *Who.* A server key with the scope, on its own turn; an agent on a board ticket, a schedule, a Mission or a Playbook, known from marks only the server writes. A widget visitor, a channel's message, a check-in and a room's turn make none. A call that carries a person is judged on the person.
- *What is live.* A save, a change of title or audience and going back are shown on the call, with no card: a key's, and an agent's when an owner, an admin or a key holding `dashboards:write` asked for the work it is on. On anyone else's work an agent's save waits for a person's yes. An owner or admin decides such a card, never an editor. Where the edition asks for approval (§5.4) the version waits; any manager may approve it, and a key or an agent approves none. A delete waits for a person whoever asks, and whatever the autonomy setting.
- *What it sees.* Each feed's status, its error and the keys its data holds, never a value or a count (D7).
- *The tools.* Five join: `platform_update_dashboard`, `platform_read_dashboard_history`, `platform_restore_dashboard_version`, `platform_refresh_dashboard`, `platform_delete_dashboard`. For a key or an agent, which have no screen, the draft tool checks and the change tool saves. `platform_show_dashboard_tile` draws in a person's own chat and stays a person's. An agent that runs as a Claude Code session has them when its owner turns on its Dashboards tool group.
- *The record.* The act's audit row names the key or the agent, and the history and the record read its name from there.

**Tiles only some people may see (G13).** Auto is told which of core's named reads only a workspace owner or admin may use. When a draft holds a tile on one of them, Auto says so in one sentence of its closing words: those tiles show their figures only to owners and admins, and anyone else who opens the dashboard is told the figure is not theirs to see. Auto still drafts the tile: the manager decides.

### 5.10 Routes

All under `/api/dashboards`. All answer 404 while `DASHBOARDS_ENABLED` is off. Since 15 Dec 2026 (G17) a server key holding `dashboards:read` may call the reads and one holding `dashboards:write` the rest, but for `DELETE`, `/approve` and `/refuse`.

| Route | Does | Who |
|---|---|---|
| `GET /api/dashboards` | The dashboards the caller may open | `members:read` |
| `POST /api/dashboards` | Makes one from `{title, document, described_as?, audience?, note?}` | `workspace:manage` |
| `GET /api/dashboards/{id}`, `GET …/data` | §5.8 | `members:read`, by audience |
| `PUT /api/dashboards/{id}/version` | Saves a version from `{document, note?}` | `workspace:manage` |
| `PATCH /api/dashboards/{id}` | Title and audience | `workspace:manage` |
| `DELETE /api/dashboards/{id}` | Deletes it, its versions and its stored feed data | `workspace:manage` |
| `GET …/versions`, `GET …/compare?against=previous\|waiting` | History, and two versions side by side | `workspace:manage` |
| `POST …/versions/{version_id}/approve`, `/refuse` | Answers a version that waits | `workspace:manage`, not its author |
| `POST …/refresh` | Runs its tool feeds now, at most once a minute | `workspace:manage` |
| `GET /api/dashboards/sources` | What a dashboard can read (M4) | `workspace:manage` |
| `POST /api/dashboards/feeds/try` | One trial run; answers the shaped data to the person | `workspace:manage` |
| `GET /api/dashboards/catalogue` | The A2UI catalogue document | `members:read` |

### 5.11 Settings

| Setting | Default | What it does |
|---|---|---|
| `DASHBOARDS_ENABLED` | off | Dashboards exist. Off: every route answers 404 and the job does nothing |
| `DASHBOARD_FEEDS_TICK_SECONDS` | 60 | How often the job looks for feeds that are due |
| `DASHBOARD_FEED_MIN_SECONDS` | 300 | The shortest `every` a feed may ask for |
| `DASHBOARD_FEED_TIMEOUT_SECONDS` | 30 | The longest one run may take |
| `DASHBOARD_TOOL_FEEDS_PER_WORKSPACE` | 50 | The most tool feeds a workspace's shown dashboards may hold |
| `DASHBOARD_FEED_TRIES_PER_HOUR` | 60 | The most trial runs a workspace may make in an hour |

`GET /api/workspaces/current` gains `dashboards` (true when the switch is on), as it has `rooms`.

#### A model for dashboards (13 Dec 2026)

Building a dashboard is the hardest thing Auto is asked to write, and on a small model those turns fail often. The owner decided (multiple choice, 13 Dec 2026):

- **A setting in Settings > Auto: "Model for dashboards",** default "Same as Auto". Stored in the workspace's settings beside Auto's other settings (`settings.orchestrator.dashboards_model = {provider, model_id}`), no migration; on `GET`/`PUT /api/workspaces/current/orchestrator` it is `dashboards_model`, the pair or null, with its default, whether it is stored and its reset (`services/dashboards_model_setting.py`). Saved by owners and admins, held to the checks a save of Auto's model runs.
- **Sentences sent from the Dashboards page run on it:** a turn to Auto whose page context says the Dashboards page, driven by an owner or admin (the page key comes from the client, so it alone never moves a turn), moves onto it through the spoken model's mechanism (`runtime_on`), in Auto's seat, keeping Auto's thinking level; a model that cannot be used leaves the turn on Auto's, said once at info (`api/chat_dashboards_model.py`). A spoken turn and a lean request's model keep their precedence.
- **The same approval rules as Auto's model. No picker in the chat box:** a dashboard asked for in ordinary chat stays on Auto's model.

### 5.12 Module pages move to A2UI (Wave 2)

- Wave 1 builds the converter from `automatos-page/v1` to §5.1's form, and proves it on a page of every component. Ids swap hyphens for underscores, and a `Button`'s `action` or `open` becomes an A2UI `Action`. Everything else keeps its name.
- The move itself is one change across the server and the browser (D4), because the browser reads the document. It lands in Wave 2:
  - stored versions are converted by a migration;
  - a module package that still ships `automatos-page/v1` is converted when it is read, until the modules are released again, with a date after which it is refused;
  - `services/described_pages/` and the old format are deleted.

### 5.13 What the screens need from the server (Wave 2)

Everything here is behind `DASHBOARDS_ENABLED` like the rest, and keeps §5.10's order on every route: the switch, then the workspace permission or a server key's scope (G17).

**Answers that gain a field**

- **Names.** A dashboard's record gains `created_by_name` and `updated_by_name`, and a version in the history gains `saved_by_name`: the person's display name in the workspace, or null. An id of a person is never answered.
- **`can_approve`** on each item of the list and on a dashboard read: true when a version waits, changes need approval, and the caller is a manager who did not save it.
- **A feed's state gains three facts:**
  - `took_ms`: how long a tool feed's last run took, or null;
  - `tried_at`: when a tool feed last ran, whether or not the run worked (a new column on `dashboard_feed_values`), or null;
  - `describe`: `{asks: [<sentence>, …], shows: <sentence>}`, written by core from the feed's definition: its parameters with a time word in words, and its shape. Every screen, and later the phone, then says the same thing about a tile.
- **`refreshed_at`** on a dashboard read and on `/data`: the latest `fetched_at` of its tool feeds, or null when it has none.
- **Refresh** answers `{dashboard, feeds, next_tick_seconds}`. Inside a minute it is refused with 429, a `Retry-After` header and the seconds in its sentence.
- **`POST /api/dashboards` takes `made_by_auto`**, a boolean, false when left out: what the person's client says of a draft Auto composed. It is a label on the record and grants nothing.

**New routes**

| Route | Does | Who |
|---|---|---|
| `POST /api/dashboards/draft` | `{document, dashboard_id?}`: checks a document that is not saved and answers it with its feeds' data, storing nothing | `workspace:manage` |
| `GET /api/dashboards/starters` | The starting points a first visit offers | `workspace:manage` |
| `GET /api/dashboards/{id}/versions/{version_id}` | One version of the history, with its document | `workspace:manage` |
| `POST /api/dashboards/{id}/versions/{version_id}/restore` | `{note?}`: saves a new version that holds an older version's document | `workspace:manage` |

- **A draft** goes through the checks a save runs (§5.3, the feeds' structure, and whether the workspace may have each feed), not the note and not the workspace's limit of tool feeds. Then each feed is read once. A tool feed runs through the trial path: it counts as a trial, writes the trial's audit row, and past `DASHBOARD_FEED_TRIES_PER_HOUR` answers the state `unavailable` with a sentence while the draft still answers. The other two kinds are read as the caller. The answer is `{document, messages}` as a read gives them. With `dashboard_id` the surface id is that dashboard's; without it, a fixed draft id.
- **Starting points** are a closed table in code. Each is `{key, title, described_as, apps: [{app, label, connected}], ready, document}`. One is about the agents' work and reads only core's numbers: it carries a `document`, held to the checks by a test. It also shows Deliverables: how many were made in the last seven days against the seven before, and the latest five (G9). The others name the apps they need and carry no document: the browser hands `described_as` to Auto. `ready` is true when every app a starting point needs is connected.
- **Going back** is for a version whose status is `replaced`. It saves through the same act as any save: the same checks, the same approval, and an audit row that names the version it came from. A version of any other status answers 409 with a sentence.

**Opened.** A dashboard read (`GET /api/dashboards/{id}`, never `/data`) writes an audit row "opened" for the person, at most one for each person, dashboard and UTC day. §9's measure needs it.

**Auto hands over a draft.** A fifth tool, `platform_draft_dashboard` `{document, title, described_as?, dashboard_id?}`:

- runs a draft's checks, stores nothing and runs no feed;
- answers a refusal as a sentence, so Auto corrects the document and tries again;
- puts `{"dashboard_draft": {title, described_as, document, dashboard_id}}` on the turn's `tool-data` frame, so the screen draws the draft and the person sees its figures. Auto does not.

Auto's rules change with it: compose, try each feed, hand over a draft. `platform_save_dashboard` is for when the person says to save, and for a surface that cannot show a draft. The draft tool is a manager's, is refused on a how-to question, and is refused in a room as the save tool is.

**The menu and the page.** A menu entry `dashboards` ("Dashboards", `/dashboards`), placed after the Command Center's entry, served only while the switch is on. `/dashboards` joins the host-owned routes of the theme contract, in both lists. The page manifest gains the page key `dashboards`, so Auto knows the person is on that page.

### 5.14 The renderer in Studio (Wave 2)

- **The A2UI project's React renderer draws a page:** `@a2ui/react` and `@a2ui/web_core`, both 0.17.0 and pinned exactly (G6). The web app's `zod` moves from 4 to `^3.25.76`, the version both ask for, so core's catalogue and the libraries share one copy. No source file imported `zod` before this.
- **Core's catalogue in TypeScript** (`frontend/lib/a2ui/`): one component API for each component of §5.2, its schema built from the library's own common schemas, and one React implementation for each; then one catalog with core's catalog id, protocol `1.0` and no functions.
- **One file holds the two catalogues together.** `orchestrator/contracts/a2ui-pages-catalogue.json` lists each component with its properties, which are required and which bind. A backend test holds the file to the catalogue's table, and a frontend test holds the TypeScript catalogue to the file.
- **Drawing.** The `createSurface` message a read answers, with its `dataModel`, goes to the library's message processor, which holds core's catalogue. `/data`'s `updateDataModel` message refreshes it. The browser adds nothing to a message and sends nothing back: a dashboard has no action.
- **A tile's frame is core's own.** It reads the feed's state at `/feeds/<key>` for the source line, the time and the state in words. The components draw with the app's tokens, so an installed theme restyles every dashboard.
- **A message the library refuses draws one sentence,** never part of a page.
- **Drawn in the browser only.** The library's host elements need a DOM, so the surface is not rendered on the server.

---

## 6. Waves and user stories

### Wave 1 — The server side, off by default

**US-101 The catalogue is an A2UI 1.0 catalog.**
Done when: the catalog document is built from one table; a test loads it with `a2ui-core` as a 1.0 catalog; every component of §5.2 is in it with its caps; it lists no functions.

**US-102 A page document is checked as A2UI 1.0.**
Done when: §5.3's steps 1 to 3 hold; tests refuse a wrong version, a foreign catalogue, a `dataModel`, a `theme`, a function call, an unknown component, an unknown property, a missing `root`, a loop, an orphan and a hyphen in an id, each with its sentence; a good document comes back with core's `surfaceId`.

**US-103 A page in the old format converts.**
Done when: a v1 page holding each of the ten components converts to a document US-102 accepts; ids, the four `Button` forms and `locked` are covered by tests.

**US-104 Shapes.**
Done when: each shape of §5.6 is a pure function with tests for its ordinary case, an empty answer, a missing field, text that holds a number, `where`, `compare`, a bucket of each size and the 64 KiB cap; a shape with an unknown key is refused; an outline holds no value.

**US-105 Time words and the cut-off mark.**
Done when: each time word resolves for a fixed clock in each `as`; a parameter object that is not a time word is left alone; the cut-off test is true for a row count that equals a limit parameter and for each next-page marker.

**US-106 The switch.**
Done when: `DASHBOARDS_ENABLED` is in `config.py` and the config surface; with it off every route answers 404; the workspace answer has `dashboards`.

**US-107 A dashboard is made, listed, read, changed and deleted.**
Done when: the two tables exist by one migration that is safe to run twice; the routes of §5.10 for these acts work for a manager; a viewer reads a `workspace` dashboard and gets 404 for a `managers` one; another workspace's dashboard answers 404; a server key is refused; each act writes its audit row.

**US-108 Versions, compare and approval.**
Done when: a save adds a row and shows it; history lists them; compare names what changed; where the edition asks, a save waits, its author cannot approve it, another manager can, and a refusal drops it.

**US-109 A feed is checked when a version is saved.**
Done when: a definition with an unknown source kind, an unknown read, an action that is not connected, denied, not in the cache, not a read by its name or its mark, or with parameters its schema refuses is refused with a sentence; a binding to an undeclared feed is refused; the workspace limit is kept.

**US-110 Core's numbers and module records at view time.**
Done when: each named read answers through its route's own code with the viewer's access; a viewer without the permission gets `not_yours`; a `module` feed counts and lists with the viewer's record access.

**US-111 Tool feeds on a timer.**
Done when: the job runs only due feeds of shown versions; each gate of §5.7 stops a run and sets its state; a good run stores shaped data and the next run time; a failure keeps the last data; a waiting version's feeds do not run; a changed definition starts from `pending`.

**US-112 Sources and a trial run.**
Done when: `GET /api/dashboards/sources` answers the three kinds, and an app's read actions with both schemas; a trial runs through the same gates, stores nothing, and keeps the hourly limit.

**US-113 Auto's four tools.**
Done when: each is registered in the three-file pattern; the save tool asks for a confirmation, is a manager's, and is refused on a question; the trial tool's answer holds no value from the answer; the catalogue Auto is given is the A2UI catalog document with the rules and one example that US-102 accepts.

**US-114 The docs page.**
Done when: `docs/dashboards/_index.md` says what a dashboard document is, the catalogue, feeds, shapes, the routes and the settings, and `docs/module-host/_index.md` says pages move to A2UI in Wave 2.

### Wave 2 — The screens, and module pages on A2UI

Two pull requests. The first holds US-201 to US-219: what the screens need from the server, then the screens, which are built from the design handoff. The second holds US-220 and US-221: the move of a module's pages (§5.12).

**US-201 Names, who may approve, and a feed's facts.**
Done when: the record, the list, the history and a feed's state answer the fields of §5.13; `tried_at` is a column added by one migration that is safe to run twice; `describe` has a test for each shape and for a time word; refresh answers the seconds, and its refusal carries `Retry-After`.

**US-202 A draft.**
Done when: `POST /api/dashboards/draft` refuses what a save refuses, with the same sentences; answers `messages` with a state for every feed; stores no row; counts each tool feed as a trial; and past the hourly limit answers `unavailable` for that feed, not a refusal of the draft.

**US-203 Starting points.**
Done when: the route answers the table; the one about the agents' work carries a document that a test holds to the page check and the feeds' check; an app that is not connected makes its starting point not `ready`.

**US-204 One version, and going back.**
Done when: a manager reads one version's document; going back to a `replaced` version saves a new version through the checks and, where the edition asks, waits; any other status answers 409; the audit row names the version it came from.

**US-205 Opened.**
Done when: a read writes one "opened" row for a person, a dashboard and a day, a second read that day writes none, and `/data` never writes one.

**US-206 Auto hands over a draft.**
Done when: `platform_draft_dashboard` is registered in the three-file pattern with its utterances; a document a save would refuse is refused with the same sentence; a good one stores nothing and puts the draft on the `tool-data` frame; Auto's rules say draft first; the tool is a manager's, refused on a how-to question and in a room.

**US-207 The menu entry, the route and the page key.**
Done when: the menu serves `dashboards` only while the switch is on; a theme package that claims `/dashboards` is refused, and the two lists of host-owned routes are equal; the page manifest and its generated file hold `dashboards`.

**US-208 Core's catalogue in the browser.**
Done when: the two libraries are in `package.json` and the lock at 0.17.0, with `zod` at `^3.25.76`; the TypeScript catalogue has every component of §5.2 that a dashboard may hold; the contract file is held to both catalogues by its two tests; a test draws the worked example of the docs page from its stored message and reads a figure in a tile.

**US-209 The data layer.**
Done when: `api-client` has a method for every route of §5.10 and §5.13, each in the route manifest; every answer is read by a parser that refuses what it does not know; the hooks keep their keys by workspace and put a write's answer in the cache; the workspace answer's `dashboards` reaches the provider; formats, relative times, the tile states and the edits of a document are pure functions with tests.

**US-210 Tiles.**
Done when: `Stat`, `Chart` in its four kinds, `Table`, `Heading`, `Text`, `Columns` and `Stack` draw as the handoff shows; a tile's frame shows its label, its source line and each state of §5.8 in words, in both forms where the handoff draws two; a state never rests on colour alone; columns of four fall to two and to one.

**US-211 The Dashboards page.**
Done when: a manager sees the description box and the workspace's dashboards; a first visit offers the starting points, and only the one about the agents when nothing is connected; a person who is not a manager sees only what is shared, with no way to make or change one; with the switch off the page is not found.

**US-212 A dashboard, open.**
Done when: the bar shows the title, who made it, the sentence it was described with, who can see it and when it was refreshed; a manager changes who can see it, asks for a refresh (and cannot ask again inside a minute) and deletes it after a confirmation; the page reads `/data` on a timer while it is open; a person who is not a manager gets no action.

**US-213 Describing, and the draft.**
Done when: a sentence goes to Auto as a chat turn from the page; the page shows what Auto is doing; the draft on the `tool-data` frame is drawn with real figures from `POST /api/dashboards/draft`; "Save this dashboard" makes it (marked as made by Auto) and "Discard" drops it with nothing stored; what Auto left out is said in one note; a starting point with a document opens as a draft, and one without hands its sentence to Auto; a draft that arrives in a chat elsewhere is offered as a card that opens it.

**US-214 Changing by saying.**
Done when: with a dashboard open, a sentence about the dashboard or about one selected tile goes to Auto with the dashboard's id; the draft that comes back is shown against the dashboard; saving it saves a version.

**US-215 Changing by hand.**
Done when: the editor (in place since D24: "Editing in place", below), moves and removes parts, adds a heading, a paragraph and a row, and changes a tile's label, chart kind, table length, good direction and refresh time; a tile's source is not editable there; "Save this version" with its note saves, and the two outcomes (shown, or waiting) are said.

**US-216 How a tile is made.**
Done when: the sheet shows the source, what it asks for, what it shows, how often it refreshes, when and how long the last run took, who can see it and who made and changed the dashboard, for each of the three kinds of source, with the line that no AI model reads the figure.

**US-217 History, compare, approval and going back.**
Done when: history lists the versions with who saved each, the note and the state in words; two versions compare under "What changed"; the author of a waiting change and another manager each see their own notice, and only the other can approve; a version shown before can be shown again after a confirmation.

**US-218 The components page.**
Done when: `/dashboards/components` shows every component a dashboard may hold with sample content, and each tile state on a `Stat` and a `Chart`.

**US-219 The docs.**
Done when: `docs/dashboards/_index.md` describes the screens, the draft, the new routes and fields, the fifth tool and the renderer, and no longer says that no screen draws a dashboard.

**US-220 A module's pages are A2UI on the server.**
Done when: one migration converts every stored version of a module's page with §5.12's converter and is safe to run twice; a module package that ships `automatos-page/v1` is converted when it is read until the date in `MODULE_PAGES_V1_UNTIL`, and refused at install after it; the page routes answer A2UI messages; Auto's two page tools read and write A2UI; `services/described_pages/` is deleted, with the version store moved to where both kinds of page use it.

**US-221 A module's pages are drawn by the same renderer.**
Done when: the six record components have React implementations in core's catalogue; a module's page draws from its stored message; the page editor edits the A2UI document; the old format's browser code is deleted; every test of a module's page holds on the new format.

### Wave 2b — Three more components

The design round proposed three components the catalogue does not have. The owner asked for all three (G14). They are added to core's catalogue, so a module's page may hold them too. Each story is the server's entry, the contract file, the React implementation, the editor's form for it, the components page and Auto's rules.

**US-230 `List`.**
A queue to scan: each row has a title, an optional second line, an optional status in words and an optional time at the row's end. Parts: `label`, `items` (1 to 50, or a binding), each `{title, second?, status?, time?}`; `limit?`; `tones?`; `feed?`. A `table` shape whose columns are keyed `title`, `second`, `status` and `time` feeds it, so no new shape is needed **[I]**. `tones` says which status words are good, a warning or bad (D22): up to 12 `{status, tone}`, the tone one of `good`, `warn` or `bad`, each status word once, written in the document and never a binding. An item whose status is one of those words, trimmed and in any case, takes its tone, whether the items are written in the document or read from a feed; any other status is drawn as today.
Done when: a dashboard with a `List` passes the checks, draws with its states as a `Table` does, says "Showing n of m" when the feed holds more than it shows, and Auto composes one from a sentence that asks for a list; a `List` with `tones` draws a status that matches a word in its tone, with the word still written, and the neutral chip for any other status; a binding in `tones`, a tone not of the three or a status word listed twice is refused; Auto gives `tones` only to a status word whose meaning is plain; a manager changes the status colours in the editor; "How this is made" says which words are marked and as what.

**US-231 `Progress`.**
A figure against a target, with the share reached. Parts: `label`, `value`, `of` (a number or a binding), `unit?`, `format?`, `feed?`.
Done when: a dashboard with a `Progress` passes the checks; it draws the figure, "of" the target, the share as a bar and as a percentage in words a screen reader hears; a target of zero or a missing value draws no bar and says why; the editor has a field for the target (D21).

**US-232 `Section`.**
A titled group that holds tiles, so a heading and its tiles move, fold and are removed as one, and a screen reader hears a group. Parts: `title` (1 to 60 characters), `children` (1 to 20 ids).
Done when: a `Section` holds any component a `Stack` may hold except another `Section`; the editor moves and removes it with its children after a confirmation that names how many tiles go with it; a narrow screen never splits its title from its first row.

**US-233 The docs and the worked example.**
Done when: `docs/dashboards/_index.md` and the components page describe the three, and Auto's worked example or rules show when each is the better choice than a `Table`, a `Stat` or a `Heading`.

### Editing in place (11 Dec 2026)

The owner tried a dashboard and did not want to change it through the side panel. A dashboard is changed as the Command Center's Customize changes its widgets: a tile is dragged to its place, its width and a chart's kind are picked on the tile, and there are fewer controls (D23 to D26). It is built in two parts. The first gives each part a width, adds two date styles, rewrites the starting point and tells Auto; the second is the editor in place.

**The width property (D23).** `Stat`, `Chart`, `Table`, `List`, `Progress`, `Section`, `Heading`, `Text` and `Columns` take an optional `width`: one of `quarter`, `third`, `half`, `two-thirds` and `full`, which take 3, 4, 6, 8 and 12 of 12 columns. Left out, it is `full`, so a dashboard saved before draws as it did. It is written once in core's catalogue (`catalogue.py`), so the catalog document, Auto's words and the check come from one place, and it is never a binding. On a dashboard, the root `Stack` and a `Section` place their children in order on a grid of 12 columns, gap 16, each spanning its width; a row that is full starts the next. A child of a `Columns` keeps the row's equal width whatever width it carries, and a module's page ignores width. A narrow dashboard falls by the steps a row falls by (`columns-rule.ts`): below 848 px a `quarter` takes a half; below 632 px a `third` and `two-thirds` take the whole width; below 416 px every part does.

**The conversion rule.** A dashboard laid out with `Columns` keeps drawing. When it is edited, `flattenRows` (in the browser; the server never converts a stored version) replaces each `Columns` directly under the root or a `Section`, in its place, by its children, each given a width by how many the row held (2: `half`, 3: `third`, 4: `quarter`) unless it had one; the `Columns` is removed. Every rule of the editor's other changes holds: ids, the caps of 20 children in one place, one parent for each part.

**The date styles (D26).** A `format` takes two more styles, `date` and `datetime`. The value is a time written in ISO 8601, drawn in the reader's own time zone and language: `date` as its day ("7 Dec", with the year when it is not this year), `datetime` as its day and hours and minutes ("7 Dec, 09:00"). A day with no time stays that day in every time zone. A value that is not such a time, a number among them, is drawn as written.

**The starting point (D26).** The one with a document, the agents' week, has no title `Heading` (the page draws the title) and no `Columns`: its four figures are a `quarter` each, the chart of tasks done by each agent and the table of the latest Deliverables a `half` each, and the table's `made` column is `datetime`. The other three are sentences for Auto (D17), which Auto's rules now lay out by width.

**The editor in place (D24).** "Change this dashboard" makes the open dashboard itself editable; there is no panel beside it. It starts from the change held for this dashboard, else from the shown version, taken through `flattenRows`; taking the rows apart is not a change, so the band shows only from the first real change, and a row that had to stay is said in one line. Each part is drawn where it stands, on the same grid, in a dashed frame with its controls over its top edge, in the look of the Command Center's Customize:
- on the left, a drag handle, Ask Auto, More and Remove (a section after the question that says how many tiles go with it);
- on the right, its width (Quarter, Third, Half, 2/3, Full; the current one pressed) and, on a `Chart`, its kind (Bars, Lines, Area, Parts of a whole). A part of a row that had to stay has no width chips: the row gives its parts the same width. The chips wrap where the part is narrow, and the frame keeps room for them, so they never cover the part;
- its title (a tile's label, a section's title, a heading's words) is changed where it is drawn: a click opens a field, Enter or leaving the field keeps it, Escape leaves it as it was;
- "More" opens the less common fields: a figure's direction that is good, a table's rows shown, a list's items shown and its status colours, a figure's target, how often a source from a connected app refreshes (with how many tiles share it), a paragraph's words, "Add to this section" on a section, what the tile shows with the line that Ask Auto changes it, and Move up and Move down. On a narrow screen it is a sheet from the bottom;
- "Ask Auto" attaches the part to the "Tell Auto" bar (D25), which stays under the editor: it is the bar's `attachTile`, the one way a tile is asked about, as the tile menu's "Ask Auto about this tile" is.

A part is moved by dragging its handle (the browser's own drag and drop, as the Command Center's): over another part a line shows where it lands, before or after it; over a section's body the section is marked and the part goes in at its end; a part dragged out of a section lands beside the part it is dropped on. Each drop is `moveTo`, and a refused one says its sentence on the part for a few seconds. Where the dashboard is narrower than 416 px (every part the whole width) there is no handle, and More's Move up and Move down move a part. "Add to this dashboard" stays at the end of the dashboard. Everything around the editor keeps its behaviour: the band with "Save this version", its note and the sentence on approval, the changed parts marked, Discard and Cancel asking first when something changed.

**The "Tell Auto" bar (the third part).** The owner's design for changing a dashboard by saying, handed over on 11 Dec 2026, is a set of frames: the bar's anatomy (its parts, sizes and theme roles), its interactions, and its states (at rest, typing, Auto working, answered, no change, an error, a change kept, a phone 390 px wide, and a new dashboard before and while Auto drafts it). In words: the dashboard is one large panel; one composer, the bar, is pinned to the bottom of the page, centred, at most 840 px wide, over a fade of the page's surface, and the dashboard scrolls under it. Above the bar, in order: the save band, "Earlier" when opened, the answer card for the latest exchange (the person's words in one muted line, then Auto's), and the example chips. The bar holds the tiles attached (a chip each, with a button that detaches it), the field (one to six lines), and a footer with "Earlier · N", "Attach a tile", the hint and Send, which is Stop while Auto works. Colours are the theme's roles (accent for a change, success for a new tile, danger for one leaving, warning for a change kept and not saved), never a colour value. The bar replaces the box "What should change?" and the panel a tile's "Change" opened; every behaviour they had stays (the turn continued across sentences, the draft held in Data's store, Stop, Auto's note and its Open Tools, the band, the held draft, approval). Only managers see it.

- **Stacked sentences (A2).** Each sentence's exchange keeps what was held before it. The draft that comes back is open until Keep (it joins the changes kept and not saved) or Undo (what was held before it is put back, earlier kept changes stay, and the sentence goes back in the field, selected). Sending while a change is open keeps it first. Stop applies nothing. All of it is state in the browser over the turn and the holding store; there is no new route.
- **Marks (A3).** While Auto works, the attached tiles shimmer, or the whole surface when none is attached. After the answer, the tiles are marked by comparing the document before the sentence with the one after (the comparison that marks "Changed, not saved"): changed, new, and leaving (drawn faded in its old place until Keep or Undo). With reduced motion the shimmer is a still hatch, with a "Changing" tag in words.
- **Attaching (A4).** A tile's menu "Ask Auto about this tile", or "Attach a tile" and a click on a tile; several may be attached. The sentence names the attached tiles by their labels.
- **Example chips (A5).** Built in the browser, never asked of Auto: for an attached tile, the common changes for its kind; otherwise an idea for each connected app the dashboard does not read yet and for each kind of tile it holds; for a new dashboard, ideas from the connected apps. The row's label says where they come from; choosing one fills the field without sending.
- **Earlier (A6).** Only the latest exchange shows, on the card, a polite live region. "Earlier · N" lists the others for this unsaved version, newest first, with what became of each (kept, undone, stopped, no change, failed); choosing one puts its sentence back in the field. Save and Discard clear it.
- **Changing by hand and by saying together.** A sentence sent while the dashboard is changed by hand leaves the editor first, keeping the change made by hand as the unsaved change, and starts from it: Auto's answer is drawn on the dashboard with the bar's marks, and Undo goes back to the change made by hand.
- **Errors (A7).** A turn that never reached the server: "I could not be reached, so nothing changed." A turn the chat ended with the code `provider_failed`: "The AI provider declined this request, so nothing changed. Try rewording it.", with the turn's own sentence under it. The sentence stays in the field and "Try again" sends it again.

**The page at rest (owner's decision, 12 Dec 2026).** At rest a dashboard's page is its tiles and nothing else: the title, then the tiles across the whole width the page has, wider when the side menu is hidden (the 12-column grid and its widths stay). The bar that was always on top of the tiles is gone. Beside the title a manager has Edit (a pencil) and everyone has "⋯": who made it, who can see it, when it was refreshed and the sentence it was described with, then, for a manager, Refresh, History, who can see it, the components and Delete. Edit turns on editing: the frames of the editor in place and the "Tell Auto" bar, with its chips and Auto's answer docked above it, never over the tiles (the page keeps room under the last tile while editing). Done ends editing, asking first when something is not saved; Save this version and Discard end it too. Outside editing there is no bar, no chip and no answer card. A tile's "Ask Auto about this tile" turns editing on with the tile attached, and its Remove does too, with the tile removed. Each saved dashboard the person may open is a sub-entry under Dashboards in the side menu, in Studio's and in the classic one, and a manager also gets "New dashboard" at the end (`/dashboards/new`, the box and the bar); the list follows a save, a rename and a delete. The page's own list of cards is gone: `/dashboards` opens the first dashboard. With no dashboard saved, `/dashboards` draws a starting point across the whole width with today's figures and one slim line, "This is a starting point.", with Save it and Edit it; the bar shows only after Edit it or "Describe a new dashboard".

### Auto sees the waiting change (12 Dec 2026)

On a real model the owner said "change to pie chart" in the Tell Auto bar, then "make it a bar chart, in different colours". Auto's read answered the saved version, so it told the owner its pie draft never reached the screen, and a bar chart had no colour setting. The owner decided (multiple choice, 12 Dec 2026):

- **The page sends the waiting document with each sentence** (`heldDashboard: {id, document}` on `POST /api/chat`), only from the dashboards' Tell Auto bar and only when a change waits for the open dashboard. In that turn Auto's read of that dashboard answers the waiting document, checked as a draft is and paged as a saved one, marked `unsaved: true`; a waiting document the checks refuse answers the saved version, with a sentence that it could not be read. It covers Auto's drafts and changes made by hand. Nothing is stored: it rides the turn's tool caller context only.
- **A `Chart` takes `colourEachBar`,** off by default: on, each bar of a `bar` chart with one series takes the next of the theme's chart colours, as the parts of a whole do; ignored on other kinds, so switching the kind away and back keeps it. Auto can set it, and the owner can in Edit.
- **An object parameter sent as JSON text is read as the object** for every platform action, not only the promoted ones: `platform_try_dashboard_feed` was refused for a `feed` sent as text.

### A change tool (13 Dec 2026)

On the VPS, on a small model, the owner said "change the chart to a line chart". Auto had to write the whole document again (about 1,850 output tokens) into `platform_draft_dashboard`; the text was not valid JSON, the draft was refused, the same retry was skipped as a repeat, and nothing reached the page. The owner decided (multiple choice, 13 Dec 2026): a change tool. `platform_change_dashboard` takes the dashboard, the tile (its id or its label) and the change in flat parameters (`kind`, `width`, `label`, `colour_each_bar`, `remove`, `move_to`), mirroring the Edit controls. The server makes it with the page's own edits, on the latest draft handed over earlier in the turn, else the change waiting on the screen, else the saved version; runs the draft's checks; and hands the result to the page as a draft, exactly as a draft arrives. Several changes in one reply stack. Only adding a new tile, or a new dashboard, still needs a written document. The model stays.

### More chart kinds (14 Dec 2026)

The owner decided (G16) that a chart may be any of eleven more kinds, in one pull request: a pie and a donut, each with the list of its parts' labels, values and shares beside it so it reads without colour; bars across; stacked bars; stacked areas; bars with a line; a radar; a funnel; a scatter; a heatmap; and a treemap. A `Stat` may show its trend as a small line under its figure, and a `Progress` may draw its share as a ring, chosen per tile. This supersedes the earlier rule "never a pie".

- **The catalogue (§5.2).** `kind` is one of fifteen; the four a saved page holds stay first and unchanged. A point may carry `group` and `label`. A `Stat` takes `trend`, a `Progress` takes `ring`. All are optional, so every saved page reads and draws as before.
- **The data (§5.6).** Two shapes, `pairs` for a scatter and `grid` for a heatmap (and stacked bars or areas from one feed), and a `trend` key on the number shapes. The grid takes the day of the week and the hour of the day (D27).
- **The checks.** Each kind's number of series is checked where its points are written in the page; a chart's series are checked against the shapes they bind to, and the series of a kind that measures one thing must measure the same thing, because a chart has one scale and never a second axis. A figure's trend comes from its own feed. No new rule touches `bar`, `line`, `area` or `parts`.
- **Auto.** The guide gains a part of its own, `charts`: when each kind fits, how many series it takes, which shape feeds it, the one scale, and the colours in order. The change tool switches a chart's kind where its data fits, and turns a ring and a trend line on or off (`ring`, `trend`); the tile tool lays out a `pairs` shape as a scatter and a `grid` shape as a heatmap (or stacked bars or areas).
- **Drawing.** One renderer per kind, sharing the mark constants of the bars, lines and areas, which keep their look exactly (D28). Colours are the theme's chart tokens in order, never repeated: past five parts the smallest fold into "Other", and every share is of the true whole (D29). Each chart has hover on every mark, a text alternative, a legend for two or more series, a small gap of the card's colour between stacked segments and between slices, and "Show the figures" in the tile's menu, which swaps the chart for a table of its points in place (D30). A heatmap is one chart token at five strengths over the card. The theme's chart tokens are not changed (D31).
- **Changing by hand.** The frame's kind chips are a select of the fifteen kinds in four groups (Bars; Lines and areas; Parts of a whole; Spread and pattern). Every kind is offered: one the chart's data does not fit is refused with a sentence on the part, in a person's words (what the chart needs, and to ask Auto to change where the tile reads from). The change tool refuses the same switches, by the same rules, with sentences written for Auto, which name its feeds and shapes. A switch keeps the chart's data, and is allowed, only where the data is of the new kind's family (points; pairs, a scatter only; a grid, a heatmap or one-series stacked bars or areas) and the number of series is in the new kind's range. More has "How the share is drawn: Bar / Ring" on a `Progress`, and "Trend line: Shown / Hidden" on a `Stat` whose source gives a trend; where it gives none, More says Auto adds one, as a tile's source is not changed by hand.
- **The components page** shows a sample of every new kind laid out by width, a figure with its trend line, a target drawn as a ring, a pie and a heatmap in states 1 to 6, and the figures a chart cannot draw, each saying why. The samples are made-up shops, products and figures.

### Chart cards in Auto's chat (13 Dec 2026)

The owner decided: Auto answers with ONE dashboard tile drawn in the chat with real figures, by the dashboards' own renderer. The card offers "Add to a dashboard" (an existing one, or a new one); the tile joins as an unsaved change the person then saves, never a silent save. The card is saved with the message, layout and feed definition only, never figures. Workspace owners and admins only, as dashboards are.

As built (backend): a new tool, `platform_show_dashboard_tile`, takes the label, the one feed and flat values (`kind`, `target`, `currency`, `described_as`); the server lays the tile out from the feed's shape (`services/dashboards/one_tile.py`), runs the draft's checks, tries the feed once (a trial of the hour, under the existing `DASHBOARD_FEED_TRIES_PER_HOUR`), and hands the one-tile document over as the reply's part `dashboard_card@1` `{title, described_as, document}`: one per reply, at most 16 KiB, checked again where the part is built. The draft tool was not reused: a one-tile document is still a whole document for a small model to write, and its frame means "open on the Dashboards page". The tool is refused in a room and never offered to a server key; it is not refused on a question (it answers one) and is not on the Dashboards page's manifest (that page drafts). See [Dashboards: A tile in the chat](../dashboards/_index.md#a-tile-in-the-chat).

---

### Wave 3 — The phone

A native renderer and a chart component in Automatos Go, and the discovery capability. Not specified here.

---

## 7. Changes that need the maintainer's yes

| # | Change | State |
|---|---|---|
| 1 | A new Python requirement, `a2ui-core==0.9.0`. It brings one package the lock does not have, `babel`; the lock already holds `jsonschema`, `pydantic`, `referencing` and `regex` at versions it accepts | Follows from G2 |
| 2 | Two new tables. No existing row is changed | For this review |
| 3 | A new kind of automatic call to a third party: a tool feed runs a connected app's read action with no agent and no person at that moment | For this review |
| 4 | Wave 2, second pull request: a migration that rewrites stored page versions into the new format | Follows from G8 |
| 5 | Wave 2: two new browser dependencies, `@a2ui/react` and `@a2ui/web_core` 0.17.0 (Apache-2.0, 0.x releases, pinned exactly). They bring the Lit library, a signals library and a Markdown library. The web app's `zod` moves from 4 to `^3.25.76` | Follows from G6 |
| 6 | Wave 2: one new column, `dashboard_feed_values.tried_at` | For this review |
| 7 | Wave 2: an audit row each time a person opens a dashboard, at most one a day for each person and dashboard | For this review |
| 8 | Wave 2: `/dashboards` joins the host-owned routes of the theme contract | For this review |
| 9 | Wave 2: a fifth tool for Auto, `platform_draft_dashboard`, which stores nothing and runs no feed | For this review |
| 10 | Wave 2: one more named read, `deliverables.recent`. It reads only, with the reader's own access, through the Deliverables page's own list route | Follows from G9 |
| 11 | The read rule (§5.5): an action whose name does not begin with a read word is let through when the provider marks it read-only (`readOnlyHint`), its name ends with a read word (or `query`), and it has no change mark, no change verb in its name and no word that says it does something (`ACT_WORDS`). Until then a mark could only refuse | Given by the maintainer, 14 Dec 2026 |
| 12 | The read rule (§5.5): a report an app marks read-only may feed a tile. On the read mark's path a name may end with `report` or `reports`, and there alone `run` is no act word; a report marked or named as making, changing, exporting or downloading something stays refused | Given by the maintainer, 16 Dec 2026 |
| 13 | The read rule (§5.5): an action that reads but whose name the rule cannot tell from may be named in `NAMED_READS`. The first is X's `TWITTER_USER_LOOKUP_ME` (the account's own profile and its figures). A change mark or a change verb still refuses a named read first | Given by the maintainer, 22 Dec 2026 |
| 14 | A parameter's choices (§5.9): for a parameter that names one of the workspace's own things (a GA4 property), the sources answer for one action gives the ids and names the app's own listing action answers now, read once as a trial. The one exception to D7: ids and names, never a figure. Which listing answers which parameter is declared (`CHOICE_SOURCES`) | Given by the maintainer, 22 Dec 2026 |

No permission key is added or changed. No money is spent: a Composio call is not metered in core, and the job runs only where background work is allowed.

---

## 8. Decisions

### Given by the owner, 10 Dec 2026

| # | Decision |
|---|---|
| G1 | Wave 1 is dashboards in Studio with tool feeds: saved dashboards, `Stat`, `Chart` and `Table`, fed by core's numbers, module records and connected apps, composed by Auto, off by default, no phone work |
| G2 | Page documents are A2UI 1.0, with Google's messages and libraries. This answers `PRD-288` D33 |
| G3 | Dashboards is a new menu entry beside the Command Center. The Command Center Summary stays as it is |
| G4 | The screens are built from a design handoff |
| G5 | The parts with no screen are built first |
| G6 | Studio draws a page with the A2UI project's React renderer, `@a2ui/react`, not with a renderer of core's own |
| G7 | Describing a dashboard gives a draft first: the person sees it with real figures, and nothing is stored and no timer runs until they save it |
| G8 | A module's pages move to A2UI in a pull request of their own, after the screens |

### Given by the owner, 11 Dec 2026

The design round ended with questions. These are the owner's answers.

| # | Decision |
|---|---|
| G9 | Dashboards get a source for Deliverables: a count in a period and the latest few, read with the reader's own access. The starting point about the agents' work shows it |
| G10 | Changing who can see a dashboard is saved at once, as built. |
| G11 | The served menu and every sentence say "Command Center". The menu's label changes in a pull request of its own |
| G12 | "This week" stays Monday 00:00 UTC, and the product says so wherever it describes a time |
| G13 | While drafting, Auto says in one sentence when a tile shows its figures only to owners and admins |
| G14 | `List`, `Progress` and `Section` are all added to the catalogue, in the next wave (Wave 2b) |
| G15 | The warning colour for words and icons is a token a theme sets. Studio already has it (`--warn-ink`, one of the status tokens a theme may paint). A change of its own gives it a Tailwind class and values under Classic. The dashboard screens use it |

### Given by the owner, 14 Dec 2026

| # | Decision |
|---|---|
| G16 | A chart may be any of these kinds, built in one pull request: a pie and a donut (each with the list of label, value and share beside it, so it reads without colour), bars across, stacked bars, stacked areas, bars with a line, a radar, a funnel, a scatter, a heatmap and a treemap. A `Stat` may show a trend line; a `Progress` may be drawn as a ring, chosen per tile. This supersedes the earlier rule "never a pie" |

### Given by the owner, 15 Dec 2026

| # | Decision |
|---|---|
| G17 | Dashboards are managed through the API, MCP and the command line too, by a server key and by an agent. Their saves go live straight away; an agent's when an owner, an admin or a key holding `dashboards:write` asked for the work it is on, else a person is asked first. Deleting one asks a person. This supersedes the earlier rule that a dashboard is made and read by a person alone |

### Recommendations

| # | Decision | Recommendation |
|---|---|---|
| D1 | The stored form | One `createSurface` message with its components and no data (§5.1) |
| D2 | The catalogue | Core's own, built from one table. The four layout names stay; `Stat`, `Chart` and `Table` are added; no functions |
| D3 | Checking | Google's `a2ui-core`, pinned to one version. The renderer in Studio and the one on the phone are chosen in their own waves |
| D4 | When module pages move | In Wave 2, with the browser, as one change. Wave 1 builds and proves the converter. The other way is to move them in Wave 1 on today's renderer |
| D5 | Who makes a dashboard | A workspace manager. The audience is managers, or everyone in the workspace |
| D6 | Read-only | By the action's name (it begins with a read word, or the provider marks it read-only and it ends with one, `query` or `report`; and it holds no verb of a closed list) and the provider's mark (never one that creates, changes or deletes), and the deny list, at save and at every run (§5.5) |
| D7 | Values and models | No value from a connected app reaches a model, and no key of an answer that core does not know from outside the answer. Auto sees structure only |
| D8 | What is stored | Only a tool feed's shaped data. Core's numbers and module records are read at view time as the viewer |
| D9 | Which tools a feed can run **[?]** | Composio actions in Wave 1. MCP servers and partner packs have no way to run without an agent today, so a feed over them is its own step. On an install where Composio is off, a tool feed answers `unavailable` until then |
| D10 | Paging **[?]** | One call for each run. A likely cut-off answer is marked `partial` |
| D11 | Audit | A row for each act on a dashboard. A run's facts are kept on the feed's row. A row for every run comes with D9 |
| D12 | Refresh on demand | A manager, at most once a minute for a dashboard |
| D13 | Components | `Stat`, `Chart` and `Table` now. A list, a progress figure and a titled section wait for the design handoff |
| D14 | `Columns` | 2 to 4 children. A module's page that has 2 or 3 stays valid |
| D15 | Moving a workspace to another install | Its dashboards stay behind, as a module's pages do: their tool feeds run on this install's connections |
| D16 | Who says a dashboard was made by Auto | The person's client, on the save of a draft (`made_by_auto`). It is a label and grants nothing. The other way is a proof the server signs when Auto hands the draft over |
| D17 | Starting points | A closed table in code. The one about the agents' work is a ready document; the others are a sentence handed to Auto, so no action name of an app is written into core |
| D18 | The "opened" record | An audit row, at most one a day for each person and dashboard |
| D19 | How long a package in the old page format is still read | Until `MODULE_PAGES_V1_UNTIL`, 31 Mar 2027 unless the setting says otherwise **[?]** |
| D20 | Going back | Only to a version that was shown before. It saves a new version, so the history keeps every step |
| D21 | Where a `Progress` target a manager types is kept | In the document, as the literal `of`. It is then versioned, compared and approved with the page, and needs no new table. A target that should move by itself binds to a feed. Decided by the owner, 11 Dec 2026: in the document, as built. |
| D22 | What makes a `List` row's status stand out | Decided by the owner, 11 Dec 2026: Auto maps status words to tones. The `List` carries `tones`, which status words are good, a warning or bad; every item takes the tone of its status word, whether its items are written in the document or read from a feed. The map is in the document, so it is versioned, compared and approved with the dashboard, and a manager can change it in the editor. A feed never decides a tone: an item has no tone of its own, and no field of a feed's data gives one |
| D23 | How a dashboard is laid out | Decided by the owner, 11 Dec 2026: an ordered list of parts on a grid of 12 columns, each part with a width (`quarter`, `third`, `half`, `two-thirds` or `full`; `full` when left out). A dashboard laid out with `Columns` keeps drawing and is converted when it is edited. `Columns` stays in the catalogue for a module's page |
| D24 | Where a dashboard is changed | Decided by the owner, 11 Dec 2026: in place, as the Command Center's Customize: drag a tile to move it, its width and a chart's kind picked on the tile. The second part of "Editing in place" (§6) |
| D25 | Telling Auto to change a dashboard | Decided by the owner, 11 Dec 2026: a composer bar at the bottom of the dashboard, designed on its own |
| D26 | The title drawn twice and the raw "Made" dates | Decided by the owner, 11 Dec 2026: fixed with the rest. The starting point repeats no title as a `Heading`, Auto is told never to, and a column of times takes the `date` or `datetime` style |
| D27 | A heatmap across the week | The lead's ruling on the plan's open question, 14 Dec 2026, made on the owner's standing rule that a recommendation stands unless the owner questions it; open for the owner to change: the `grid` shape takes the two cyclic buckets, the day of the week and the hour of the day. A `series` does not |
| D28 | The look of the charts a page already has | The lead's ruling on the plan's open question, 14 Dec 2026, made on the owner's standing rule that a recommendation stands unless the owner questions it; open for the owner to change: unchanged. Bars, lines and areas keep their marks exactly (bar thickness, grid, area wash, ends), from the owner's own design; the new kinds use the same mark constants, shared, so every chart reads as one family |
| D29 | The parts of a whole past five | The lead's ruling on the plan's open question, 14 Dec 2026, made on the owner's standing rule that a recommendation stands unless the owner questions it; open for the owner to change: the smallest fold into "Other" and every share is of the true whole, for parts, pie and donut alike. The parts chart used to share out only the five it drew, a wrong figure |
| D30 | A table of a chart's figures anyone can open | The lead's ruling on the plan's open question, 14 Dec 2026, made on the owner's standing rule that a recommendation stands unless the owner questions it; open for the owner to change: "Show the figures" in the tile's menu swaps the chart for a table of its points, in place, reusing the table view |
| D31 | The theme's chart tokens | The lead's ruling on the plan's open question, 14 Dec 2026, made on the owner's standing rule that a recommendation stands unless the owner questions it; open for the owner to change: not changed here. Under Classic, `--chart-3` equals the success colour and `--chart-5` the warning colour; that is the theme owner's to decide |

---

## 9. How we will know it worked

- A dashboard made through the API with one feed of each kind reads back as A2UI 1.0 messages that `a2ui-core` accepts, with a figure in each tile's data.
- Every refusal in §5.3 and §5.5 has a test and a sentence.
- With the switch off, no route answers and the job does nothing.
- Auto, given the catalogue and one example, saves a dashboard that passes the check on its first or second try. This is measured on the models Auto uses after Wave 1 is merged, with prompts kept outside the repository.

---

## 10. Not checked

- **How complete the stored output schemas are.** Answered 16 Dec 2026: every action has one in its row's metadata, and of 4,000 read-only actions sampled 258 name no field of their answer. A trial shows Auto only the keys that schema names, so Auto can compose a tool feed only for an action whose stored output schema names its fields; for any other action Auto sees types and counts alone. A person trying a feed through the route sees the data.
- **`a2ui-core` was read, not run.** CI is its first run against core's catalogue. Its default protocol version is 0.9, so the catalogue and every message state 1.0.
- **The React library was read, not run.** `@a2ui/react` 0.17.0 takes React 18 and asks for `zod` 3, so the web app's `zod` moves back from 4 (§5.14). Its type check and CI's tests are its first run in this app. Four of its last seven minor releases had a breaking change, so it is pinned exactly.
- **Whether each of core's named reads can be called outside its route** as §5.5 intends.
- **How well the name and the mark tell a read from a change.** Both are the provider's words, and the provider gives its marks on a best-effort basis. Whether the action cache rows of a real install hold the marks was not confirmed before this pull request; a row with none is judged by its name alone. Manager-only authoring and, where the edition asks, a second manager's approval remain the other checks.
- **How long one tick takes.** Answered 22 Dec 2026 (the dashboards review, package 4): a tick runs its claimed feeds at once, within `DASHBOARD_FEEDS_AT_ONCE` and `DASHBOARD_FEEDS_AT_ONCE_PER_WORKSPACE`, each within its deadline, so a slow app delays only its own feed. The timeout stops the wait, not the call: a call the provider's SDK does not give up keeps its worker thread until the SDK returns.
- **The app stores' rule on a screen drawn from a document.** It follows the phone skin's own reasoning and was not checked against the stores' text.
- **Wave 2's tests have run on CI only.** Every backend and browser test it adds or changes was written and traced by hand; on a developer's machine only the type check and the linter ran.
- **Nobody has seen Wave 2's screens in a browser.** They were built from the design and checked by the type check and the linter only.
- **Nothing in Wave 2 was run with a real model.** Whether Auto drafts a dashboard with `platform_draft_dashboard`, says the closing sentence about tiles only owners and admins may see, and uses the time words as its rules say, has not been tried.
- **A named read runs once for each tile that uses it** (a known cost). `view_reads.automatos_outcome` runs the read again for every feed, so opening the agents' starting point runs `agent.performance` three times and `deliverables.recent` three times (two calls of the Deliverables list each). The fix it wants: one run of a read with the same parameters for each view, shared by the feeds that use it.
- **No test of the move of a module's pages to A2UI ran before CI** (US-220, US-221). Every backend and browser test that pull request adds or changes was traced by hand; CI is their first run.
- **The migration that converts a module's stored page versions (`prd300_w2_module_pages_a2ui_20261211`) has never run against a real database.** Its test runs it on CI's database, in a transaction that is rolled back.
- **Nobody has seen a module's page drawn by the new renderer in a browser.** The browser lane's spec was traced by hand against it; the lane's first run is CI's.
- **No test of Wave 2b has been run** (US-230 to US-233). Every backend and browser test it adds or changes was traced by hand; CI is their first run, and the first run of the A2UI libraries' checks on a `List`, a `Progress` and a `Section`.
- **Nobody has seen a `List`, a `Progress` or a `Section` in a browser,** on a dashboard, on a module's page, in the editor or on the components page. They were built from the design and checked by the type check and the linter only. Nor has Auto been asked, with a real model, for a list, a target or a group of tiles.
- **No test of the "Tell Auto" bar has been run, and nobody has seen it in a browser.** Every browser test it adds or changes was traced by hand; CI is their first run. Whether a real provider's refusal reaches the browser as `provider_failed`, and how the shimmer and the dock look in each theme, have not been tried.
- **The dashboards review's package 5 (alerts) has run on CI only** (23 Dec 2026). Its backend and browser tests were traced by hand; nobody has seen the alerts page's "Load more" or its "No data" mark in a browser, and no alert has fired against a real Prometheus or Loki with it.

- **The keys, agents and datasources changes of 23 Dec 2026 have run on CI only.** Their backend tests, and the two migrations (`prd300_credential_servers_20261223`, `prd300_key_minted_by_20261223`), were traced by hand; CI is their first run. No approval of a key's or an agent's version, no agent's save waiting on its card, no widening, and no credential sent to a real Prometheus or Loki has been tried in a browser or against a live server. A key made before 23 Dec 2026 names nobody as its maker, so a version it saves where changes need approval can only be refused or saved again; and an address stored before then that does not read as a server is not written to `telemetry_credential_servers`, so that datasource's runs are refused until its credential is entered again.

---

## 11. Built differently

Where Wave 1 was built otherwise than the design above, and the build stands. Each line says what and why. Wave 2's lines follow Wave 1's, under their own heading.

- **A container's `children` is an array of `ComponentId` references, not A2UI's `ChildList`.** The Format builder chose it because `ChildList` also admits a template, and a stored page lists its children by id. It stands for Wave 1. A2UI's guide for catalog authors says a list of children uses `ChildList`; the A2UI Python library recognises an array of `ComponentId` references as a child list as well (`catalog/reference_map.py`, "An array of ComponentId (or ChildList) refs declared directly"), so its integrity checks run. A page document is the same either way, so the catalog can change to `ChildList` later without touching a stored page. It is looked at again when the renderer for Studio is chosen.
- **An outline shows only keys core knows from outside the answer** (§5.9, D7). A key of a field name's form can still be data (a name, a domain, a handle, a user id), so the form alone is not enough. The outline of an answer shows a key only when it is named by the action's stored output schema, the module type's declared fields, or the shape; others are counted (`"…": "N more keys"`), and an object with no such key is a count and the outline of one value. The form is still checked on top. A structure core writes itself (a named read's declared outline, a schema from the action cache) keeps the form rule (`outline_of_core_structure`). The limit: Auto can compose a tool feed only for an action whose stored output schema names its fields. **Open for the owner [?]:** whether a key that repeats across the items of a list may be shown without a schema; that loosens D7 and is not built.
- **`agent_reports` takes no parameters** as a named read: it always reads the most recent reports across the workspace, since its route's `agent_ids` is free text and a read's parameters are closed lists. It stands.
- **Making a dashboard writes one audit row, "made",** naming its first version and whether it waits, not a second "version saved" row (§5.4): one act, one row.
- **`described_as` is at most 2,000 characters** (§5.4 gives no cap): as long as a page's `Text` may be.
- **Through the service, a change of a dashboard the caller may not change answers 404**, the same as one they may not open, so nobody learns a dashboard exists by trying to change it. Through the routes, the permission check answers 403 first for an editor or a viewer, as a module's page does. Auto's tools reach the service directly, so they see the 404.
- **A trial whose definition fails its checks is refused (422) and is not counted** against `DASHBOARD_FEED_TRIES_PER_HOUR`; only a trial that runs writes the "feed tried" row. The count is read under a lock on the workspace that is held until the "feed tried" row is committed, so two trials at the same moment never both take the last place. The limit of tool feeds at a save is counted under a lock of its own in the same way.
- **Every act that writes a dashboard locks the dashboard's row first** (§5.4): a change, a save, a decision on the version that waits, a refresh and a delete, each until its transaction ends. `page_documents` has no column that points at `dashboards`, so a delete removes a dashboard's versions by owner id; without the lock, a save that had already found the dashboard could store a version after the delete, a row nothing reads. With it the two take turns, and the save that waited answers 404. The lock is `FOR NO KEY UPDATE`, so the timer can still add a feed row that points at the dashboard.
- **Auto's trial does not run an `automatos` feed** (§5.9). A core read runs as the person reading, through their request, and a tool call from a chat has none: the trial answers the outline the read declares, and the read runs as the viewer when the dashboard is opened. A tool feed and a module feed run as designed.
- **`platform_read_dashboard` gives the guide in parts, read one a call, and an index of them with the list and with one dashboard** (12 Dec 2026), so Auto reads all of it before it makes its first dashboard. A chat turn keeps 2,000 tokens of one tool's answer, and the guide given whole beside the list (the A2UI catalog document, the catalogue in words, 30 rules and the worked example, about 19,000 tokens) reached the model as the list and the start of the catalog document: on a real model every feed Auto tried was refused on its form, and Auto said the rules it could read were cut off. The cut is not raised. The parts are `page`, `rules`, `components` and `example`, each one answer that fits; the A2UI catalog document is no longer given to Auto (US-113 asked for it: its words say the same, and the browser and the save checks still use it); and a list, a long document or an app's read actions come in whole pages with the `offset` that reads on. The sources with no app (core's reads, the modules' record types, the connected apps) are paged the same way. A feed with a source's key beside `source` is refused with a sentence that says the key belongs inside `source` and shows the form, and a shape's key, a key of a part of a shape or a shape's kind beside `shape` is told it belongs inside `shape` (the keys are read from the shape checker's own lists), and the trial's `feed` describes the three forms, `every` in whole seconds and field paths that start with `/`. The worked example's `Stat` and `Table` read one tool feed (a `table` shape gives the rows and how many there are in all); the `Chart` reads the `automatos` feed.
- **`platform_try_dashboard_feed` is labelled a write**, not a read: it calls a connected app and writes an audit row, so the lanes that run only reads never run it.
- **The read rule refuses some real reads** (§5.5). The rule was measured on 6,720 action names of 29 apps, taken from the provider's public pages on 10 Dec 2026. Of the 3,272 names with a read word whose description says they read, 236 do not begin with a read word (mostly GitHub's namespaced names such as `GITHUB_ACTIONS_GET_...`, Google Calendar's `..._EVENTS_LIST` style, `HUBSPOT_BATCH_READ_...`, `GMAIL_SETTINGS_GET_IMAP`), and 68 use a verb of the closed list as a thing (`GITLAB_LIST_MERGE_REQUESTS` and 27 more GitLab actions, `XERO_LIST_PURCHASE_ORDERS`, `XERO_LIST_PAYROLL_PAY_RUNS`, `SLACK_LIST_PENDING_WORKSPACE_INVITE_REQUESTS`, `MAILCHIMP_LIST_MERGE_FIELDS`). A read that is not named as one (a report that is "run", a "query") is refused, as before. They stand: a feed refuses what it cannot tell is a read. **Open for the owner [?]:** whether to let any of these through where the provider marks the action `readOnlyHint`. That widens what a feed may run, and is to be decided once a real install's rows have been looked at. Decided 14 Dec 2026 after a real install's rows were read (§5.5, §7 row 11): a marked name that ends with a read word and holds no change verb or act word.
- **`services/described_pages/labels.py` stays where it is, unchanged** (Wave 2, US-220). The rest of the old page format's package is deleted, but a module author's tool outside this repository runs core files by their path, standard library only, and this is one of them (`tests/test_prd290_signed_bytes_and_key_kinds.py` lists those files). Its one rule, what a label a person reads may hold, is used by the manifest's pages, a module's rooms and the A2UI catalogue's labels. The package keeps `labels.py` and an `__init__.py` that says why.
- **A module's default page digest is the digest of the file as the package ships it, in whichever format** (Wave 2, US-220), computed as before: the sha256 of the file's canonical JSON. The migration rewrites no stored `default_digest`, so a version a workspace saved before the move is not out of date because of it, and a module that ships the same old-format file keeps the same digest.
- **A package stored before `MODULE_PAGES_V1_UNTIL` is still read after that day** (Wave 2, US-220): a page it ships in `automatos-page/v1` is converted whenever it is read. Only a package whose files arrive after the day is refused.

### Wave 2

Where Wave 2's screens were built otherwise than the design above or the design round's screens, and the build stands.

- **While Auto works on a draft, the page shows one status line and placeholder tiles,** not tiles filling one at a time: a draft arrives whole, in one answer, so there is nothing to draw a tile at a time.
- **The note of what Auto left out carries one fixed action, Open Tools,** not "Connect" with an app's name: the draft does not name the app it could not use.
- **A `Chart` of parts of a whole with more than five parts draws the five largest,** and says how many it shows of how many. Replaced on 14 Dec 2026 (D29): the smallest fold into "Other", and every share is of the true whole.
- **No token was added for the warning colour of words and icons.** The tiles use the existing variable a theme may paint (`--warn-ink`), and the text colour where a theme sets none (G15 gives it a Tailwind class in a change of its own).
- **There is no way to withdraw a change that waits for approval.** Its author can save another version, which replaces it, or a manager can refuse it.
- **The agents' starting point says "Your agents, the last 7 days"** and its Deliverables figure "on the 7 days before". Its figures read the last seven days up to now (`period: "7d"`), and "this week" means from Monday 00:00 UTC (G12), so the page does not call them "this week".
- **The agents' starting point reads Deliverables through three feeds of one read** (the count, its change and the latest five), because a `value` shape gives one value. Opening it calls the Deliverables list six times.
- **The slim box on an open dashboard says "Send",** not "Build", and the quick buttons of a tile's panel send whole sentences.
- **After a save on the Dashboards page, its outcome shows above the tiles of the dashboard it opens,** not in the bar.
- **A draft that cannot be saved keeps its band with Discard only.** Stop during a first turn drops a draft that arrived in it, and the page goes back to what was there before. Discard, or a save, while Auto is still working stops that turn, and what Auto would have handed back is not drawn.
- **A dashboard counts as made by Auto when the draft held came from a chat with Auto;** a starting point opened as it is counts as made by the person.
- **When a part changes inside a `Columns`, the `Columns` is marked changed too.**
- **The editor of a dashboard is not a dialog over it,** so the page shows each change marked and the part whose More is open outlined. It was first built as a panel beside the dashboard; since D24 the dashboard itself is edited in place ("Editing in place", §6 and below). Its note and "Save this version" are the draft's band; the strip over the editing dashboard has Cancel only. Text fields keep a change when they lose focus or on Enter.
- **A change made by hand draws with the shown version's figures.** The draft route is asked only when a change from Auto brings sources the shown version does not have, because each tool feed of a draft counts as a trial.
- **"Good direction" is offered on a `Stat` only,** the one component that has it.
- **Compare is offered on the version that waits, and on the shown one when an older one was replaced,** since the route compares only with the previous version or the waiting one. Its sentences are general ("a figure: its label changed"), and the two versions are drawn without figures: a stored version holds none.
- **The history shows what the server answers.** It does not say who approved or refused a version, or whether Auto made it; a version's number is its place in the list.
- **"Add a row" adds a row of two to four new paragraphs,** because a tile needs a source and only Auto gives one. Removing a part drops the definition of any source no other part reads.
- **The width of a dashboard is measured in the browser,** not by a container query, which the app's Tailwind has no plugin for. Until it is measured (the first paint), rows draw at their widest and a line, bar or area chart draws no marks; its text alternative is always there.
- **Figures that are out of date are drawn quieter.** The legend draws the dash-dot and long-dash lines as dashed. A module's source is named by its module's slug. Each tile is a stop of the Tab key.
- **Refresh waits the PRD's minute after a press,** not `next_tick_seconds`, which is the timer's tick and not the limit; a refusal uses the seconds the server gives (`Retry-After`). Tiles say "Refreshing" until the server's `refreshed_at` passes the press, for at most two ticks and five seconds.
- **The bar of a dashboard a person made names them;** one Auto made says "Made by Auto". A card's time says "today at 16:20".
- **A version that waits for approval does not change who changed the dashboard last, or when.** Only a version that is shown moves `updated_by` and `updated_at`: at once where no approval is needed, on approval where it is.
- **A tile whose stored source no longer passes its check** (for example after the shortest interval of a workspace is raised) is one failed tile that says the check's sentence and "Source no longer allowed", and the rest of the dashboard draws. Its "How this is made" has no timer line and says nothing is read for it until its source is changed.
- **"Opened" is written once a UTC day even when two reads come at the same moment:** the second read does not wait for the first and writes nothing, under a lock on the person and the dashboard held until the first read is committed.
- **A name takes two queries per answer** (who is active in the workspace, then their names), as the room roster finds people. `can_approve` is false when the version that waits names no author.
- **A module's page read as it was stored has no size cap of its own** (Wave 2, US-220; §5.3 step 1 says 64 KiB). The old format had none (a package's size and a request's body bounded it), so a 64 KiB cap on reading a version or a package page it took would stop that page showing. A save, Auto's change and a package that arrives with a page in A2UI are still held to 64 KiB; a workspace's stored version, a waiting version being approved, a stored package's page and a page shipped in the old format are read at the size they were taken at.
- **A stored version still in the old format is converted when it is read, and a write in the old format is refused** (Wave 2, US-220, beyond §5.12's migration and package reads): a row the migration did not reach, or one restored from a backup, keeps showing; `PUT …/version` and Auto's change answer that the page format is A2UI now (422).
- **The migration converts only an old-format version that holds nothing but `format`, `components` and `locked`** (Wave 2, US-220). The old format's check took no other key, so a row with one more was written by hand; it is left as it is, counted in the log line, and converted when it is read.
- **A package with a page in the old format is refused after `MODULE_PAGES_V1_UNTIL` when its files arrive, at an update as well as at an install** (Wave 2, US-220; US-220 says "at install"), and the day itself is the last day it is taken (UTC).
- **A module's page has the surface id `module_<namespace>_<slug>__<page id>`, each hyphen an underscore** (Wave 2, US-220; §5.1 names only a dashboard's): a kind, then the owner, as a dashboard's `dashboard_<hex>`. One function makes it, and the migration carries a copy a test holds equal.
- **The meaning check of a module's page lives in the module host (`module_host/page_meaning.py`), not in `a2ui_pages`** (Wave 2, US-220), because it needs the module's declared types. Its sentences are the old ones, except that a refusal of a `Button`'s target names the property `action`, where the old format said `open` or `open.room.field`.
- **The old format's browser folders keep their names** (Wave 2, US-221; US-221 says the old format's browser code is deleted). `components/described-pages/` and `lib/described-pages/` now hold the module page's host, its readers and its editor on the A2UI message; the old parser, edits, tree and the four layout components are deleted. Other code imports from those folders, and the browser lane starts on changes under them.
- **A `Button` raises its A2UI action and the page's host acts on it** (Wave 2, US-221; §5.14 says the browser sends nothing back, which holds for a dashboard). `PageSurface` gained an optional `onAction`; the host acts on the four events only, builds every address from the module's ids and the record's id, and says a sentence for any other event. A record action's confirmation is now asked by the host, not by the button.
- **`Stack`, `Columns`, `Heading` and `Text` have one implementation each, drawn in a module page's look when the surface says so** (Wave 2, US-221): a gap of 24 between parts, columns side by side from the window's `md` width, the page's own heading and paragraph styles.
- **Five refusals of a page's structure are checked by the server only** (Wave 2, US-221): an id off the grammar, a child named twice, two components with one id, the root named as a child and more than 40 components. The browser's reader checks only what it reads, and the server refuses all five on every read and write.
- **The browser lane's module ships its pages in the old format, and one page in A2UI** (Wave 2, US-221), so the lane shows a package in the old format drawing after the move.
- **A test helper of PRD-288 (`tests/helpers_prd288_w3_page_versions.py`) now builds A2UI pages** (Wave 2, US-220): its packages shipped the old format, which every test using it would see refused after `MODULE_PAGES_V1_UNTIL`.
- **The migration reads each stored document as the database driver gives it** (Wave 2, US-220): a `jsonb` value arrives as data, so a document stored as a JSON string stays a string and is left as it is, never decoded into an object.
- **`orchestrator/config.py` grew past 800 lines** with the one setting `MODULE_PAGES_V1_UNTIL` (Wave 2, US-220). The code-shape check warns on it and does not fail.

### Wave 2b

Where Wave 2b was built otherwise than the stories above or the design round's frame of the three, and the build stands.

- **A `List` may have no items** (US-230 says 1 to 50): `items` is up to 50, as a `Table` may have no rows, so a queue that is empty today is a `List` that says so rather than a refused page.
- **Each of a `List` item's four parts is a table cell's value:** text of up to 500 characters, a number, true or false. The `title` is required, and may be empty text, as a cell may. An item takes no other key, so an item has no tone of its own: the `List`'s `tones` say what a status word means (D22).
- **A `List`'s status word in `tones` is compared trimmed and lower-cased** (`str.lower` on the server, `toLowerCase` in the browser), so the server's check for a word listed twice and the browser's match agree on plain ASCII (the server also takes a byte order mark from a word's ends, as the browser's `trim` does); it shows something and holds no control character, as a label does.
- **A `Section`'s `title` must show something** (a letter, a digit, a punctuation mark or a symbol) and holds no control character, as a label does, beyond US-232's 1 to 60 characters.
- **A `Section` inside a `Section` is refused as a problem of the tree** (code `tree`), checked after the tree's other rules, and the sentence names both. The tree's sentence on a component left over now offers "a Stack, Columns or Section".
- **A `Progress`'s `unit` is plain text of 1 to 16 characters** (US-231 gives no cap), and `of` is required: a `Progress` with no target is refused, and a target of zero is accepted for the browser to say why it draws no bar.
- **Auto is told how a `List` and a `Progress` bind** (a `List`'s `items` to a `table` shape's rows keyed `title`, `second`, `status` and `time`; a `Progress`'s `of` to a number or another feed's value) beside the four rules of choice, and the worked example is unchanged (US-233 allows either).
- **A `List`'s status keeps the neutral outline chip's shape and edge,** not the design's warning chip: a status whose word its `tones` holds takes that tone's ink (`success`, the theme's warning ink, `destructive`, the tokens a `Stat`'s change and a tile's warning use), and any other status keeps the neutral ink (D22).
- **The components page's `List` of orders colours three of its status words, not two** (one of each tone, beside a word with no colour), so the three tones and the neutral chip are all on the page. A comparison names a changed `tones` as "status colours" in the browser's table of words (`SETTING_WORDS`): the server names changed properties and the browser words them.
- **A `List`'s time is drawn in words** when it reads as a date (its day, taken in UTC for a date alone) or a date and time (its moment); any other value is drawn as its text. A `Table` gives dates no words, so the `List` has its own.
- **A `Progress`'s bar is a `progressbar` in `primary` on `secondary`,** not an image in `chart-1`, so a screen reader hears its share in words ("82 per cent"); nothing changes colour by how far it is.
- **A `Progress` reads a figure or a target that a source sends as text** when the text is a plain number ("1250.00"), as a `Stat` shows it. Other text, true or false, draws no bar and says the figure, or the target, is not a number; a share too large to write draws no bar and says so.
- **A `Progress` says its target is set on the tile by a manager on a dashboard only,** when the page holds the target as a number. A module's page binds nothing and no manager sets its target there, so the line is left out.
- **A `Section`'s title is drawn as the dashboard's heading** (serif, 20), not in mono capitals, and a `Section` does not fold: the open dashboard has nowhere to keep that choice, and no frame draws the control (US-232 says it folds). It folded in the editor's list, which went with the panel (D24).
- **A new `Section` holds one paragraph,** because it needs at least one part; "Add to this section" adds a heading, a paragraph or a row, because only Auto gives a tile a source.
- **A `List` and a `Progress` are not added by hand, and a `Progress` has no field for its unit or its format,** as a `Table` and a `Stat` have none: the editor gives each what its sibling has, and a `Progress` the field for its target (D21).
- **A part moves into or out of a `Section` only from a `Stack`,** with Move up and Move down, or by dragging it (D24). Move up and Move down keep a row's tile in its row; dragged, a tile may leave a row that had to stay (`flattenRows`), as `moveTo` allows while the row keeps two parts.

### More chart kinds

Where the chart kinds of 14 Dec 2026 were built otherwise than the plan, and the build stands.

- **The bars, lines and areas keep their look** (D28). The plan proposed thinner bars, a solid grid and a lighter area wash; that is not built. The one behaviour of an existing chart that changes is `colourEachBar` past five bars, which now draws one colour rather than starting the colours again, because a colour used twice says two bars are the same thing.
- **The parts chart is named "Divided bar" in the kind chooser,** since "Parts of a whole" now names the group that holds it, the pie, the donut, the treemap and the funnel. Its text alternative still says "parts of a whole".
- **The kind chooser is the app's select** (`components/ui/select.tsx`), with its kinds in four labelled groups, at the frame's chip height and a fixed 132 px, the room the frame counts for it; the fifteen chips it replaces did not fit a frame. It offers every kind and lets Data's edit refuse one that does not fit, because an option that cannot be chosen cannot say why.
- **Edit and Auto refuse a switch with different sentences.** Both come from one table and the same rules, but a person in Edit never reads "feed", "shape" or a key's name (`labels.ts`' own rule) and cannot change where a tile reads from, so the page says what the chart needs and to ask Auto; the server's sentences, which the change tool gives Auto, name the feed and the shape it needs. The contract file holds the two to each other on everything but these sentences.
- **A chart's data family is read from the feed each series binds to;** a series written into the page, or one whose feed the page does not declare, is of its own kind's family (a scatter's pairs, a one-series stacked chart's grid). A chart of points with one series is refused stacked bars or areas, which need two series or a grid.
- **The trend line is offered in More only where the figure's own source has a trend;** turning it on binds `trend` to that source's `/data/trend`, and off leaves `trend` out, so off again is the page as it was. A ring on is `ring: true`; off leaves it out.
- **A comparison names the new settings** in the browser's table of words: `ring` as "ring or bar", `trend` as "trend line", and `colourEachBar` as "colours of its bars", which it named "how it shows its figures" before.
- **The components page names each chart state by a line of text over its pie and heatmap,** not a heading, so the twelve states keep one heading each per sample of a `Stat` and a `Chart`, and of a `List` and a `Progress`.

### Editing in place

Where the first part of editing in place was built otherwise than the section above, and the build stands.

- **A part's width falls by all three of a row's steps,** not only to the whole width on a narrow screen: a `quarter` takes a half below 848 px, a `third` and `two-thirds` the whole width below 632 px, and every part the whole width below 416 px, so four quarter figures taken from a row fall exactly as the row did. A `half` stays a half down to 416 px.
- **A `Stack` takes no width,** the root or one nested anywhere: it always spans the whole width of the place it is in.
- **`setWidth` to `full` takes the key away** rather than writing `full`, so a part that was never given a width and one set back to full are the same document. Auto's worked example leaves it out; both are accepted, and a dashboard's comparison reads `full` and no width as the same, on the server and in the browser's marks.
- **`flattenRows` keeps a row where its children would put more than 20 parts in one place** and answers the dashboard with every other row taken apart, and a sentence that says a row was kept. The cap of 20 holds, and nothing is lost.
- **On a dashboard, the comparison says a part moved by the property `place`** (a module's page's comparison does not: its history has no word for it), for a part that went to another container or out of order among the parts its container kept (the longest run of them kept in order stays put), so dragging one tile names that tile only; the container's `children` is still named as before. The browser words `width` as "width" and `place` as "place on the dashboard".
- **The date styles reuse the `List`'s time code** (`format.ts` now holds the two time patterns the `List` used and the day in UTC for a day alone), a time with no zone is read as UTC, the platform's own time, and "this year" is decided in the zone the day is written in, and a value a date style cannot read is drawn as written: text as it is, a number or true or false as its digits or word, anything else as nothing.

Where the editor in place (the second part) was built otherwise than the section above, and the build stands.

- **The frame hangs on each part's place on the grid** (`GridSlot`), so every part has one wherever it sits: under the root, in a section or in a row that had to stay. A tile, a section and a heading draw their title through one hook (`tiles/part-editing.tsx`), so the tiles never import the editor.
- **What is open in the editor (More, a drag) is held by the editor, not by the part.** Each change redraws the surface, which draws its parts anew, so More stays open across a change made in it.
- **The frame keeps room over the part for as many lines as its chips take at its measured width** (one to three), rather than letting the chips cover the part's top.
- **Dragging is off where the dashboard is measured narrower than 416 px,** the step where every part takes the whole width; until it is measured, the handle shows.
- **A part dropped on itself changes nothing;** a part dropped on a tile of a row that had to stay lands beside the row, never in it.
- **More has no "Say it to Auto":** the frame's Ask Auto, joined to the bar, replaced it. More says what the tile shows and that Ask Auto changes it.
- **A table's columns are not offered in More:** no edit of them exists, by hand or otherwise, so More has its rows shown only.
- **The words that only the panel's list used are gone from `labels.ts`.**

- **The bar's refusal is the code `provider_failed` only.** That code also covers a provider's credit, key and server failures, so the card says the provider declined and puts the turn's own sentence under it; a turn the server refused before it began (no sentence of its own) or that never reached it is "could not be reached"; any other failure is said in the turn's own words.
- **A failure puts back what was held before the sentence,** as Stop does, so "nothing changed" is true; before the bar, a failed turn kept a draft that had arrived.
- **A change kept and not saved is drawn with the warning role** ("Changed, not saved", "Added, not saved"), not the information role: the design gives the open change the accent and the kept one the warning.
- **The tile menu has no "Change":** it holds "How this is made", "Ask Auto about this tile" and "Remove". The frame's controls do what "Change" opened, once Edit is on; the design's "Rename", "Width" and "Chart kind" in the menu are those controls.
- **Discard asks first** with its own question, in the band docked above the bar.
- **A new dashboard's page at rest is its box** (`/dashboards/new`; the Dashboards page with no dashboard saved draws a starting point instead, as decided on 12 Dec 2026); the new dashboard being described, with the bar, takes the page once a sentence is sent, a draft is held, or an answer is still shown. A new dashboard's first draft is open until Keep, and the band docks only then. Tiles are not attached on a new dashboard: a draft there has no dashboard for the sentence to name.
- **A leaving tile is drawn back only where its place is still there,** is not a row and has room (20 parts), with the figures the shown version read.
- **The dock is `sticky` at the bottom of the page's column,** not fixed to the window, so it takes its own height in the flow: that is the padding under the last tiles.
- **Joining the editor and the bar keeps one unsaved document at a time.** The editor holds its change in the page and the bar holds its in Data's store, so a sentence sent while editing leaves the editor first rather than drawing Auto's answer inside it. For the same reason, while editing, the editor closes while Auto works on a sentence and opens again once Auto's change is kept or undone, it keeps a change Auto answered and that was not kept yet (editing starts from it), the bar's "Attach a tile" is not offered while editing (each frame has its Ask Auto), and a version saved from the editor clears the bar's sentences as a save from the bar does.
