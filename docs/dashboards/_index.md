# Dashboards

<details>
<summary>Relevant source files</summary>

- [orchestrator/services/a2ui_pages/catalogue.py](../../orchestrator/services/a2ui_pages/catalogue.py)
- [orchestrator/services/a2ui_pages/document.py](../../orchestrator/services/a2ui_pages/document.py)
- [orchestrator/services/a2ui_pages/library.py](../../orchestrator/services/a2ui_pages/library.py)
- [orchestrator/services/dashboards/feeds/definition.py](../../orchestrator/services/dashboards/feeds/definition.py)
- [orchestrator/services/dashboards/feeds/reads.py](../../orchestrator/services/dashboards/feeds/reads.py)
- [orchestrator/services/dashboards/feeds/read_rule.py](../../orchestrator/services/dashboards/feeds/read_rule.py)
- [orchestrator/services/dashboards/feeds/allowed.py](../../orchestrator/services/dashboards/feeds/allowed.py)
- [orchestrator/services/dashboards/feeds/sources.py](../../orchestrator/services/dashboards/feeds/sources.py)
- [orchestrator/services/dashboards/shapes/](../../orchestrator/services/dashboards/shapes/)
- [orchestrator/services/dashboards/access.py](../../orchestrator/services/dashboards/access.py)
- [orchestrator/services/dashboards/checks.py](../../orchestrator/services/dashboards/checks.py)
- [orchestrator/services/dashboards/versions.py](../../orchestrator/services/dashboards/versions.py)
- [orchestrator/services/dashboards/records.py](../../orchestrator/services/dashboards/records.py)
- [orchestrator/services/dashboards/feed_states.py](../../orchestrator/services/dashboards/feed_states.py)
- [orchestrator/services/dashboards/feed_run.py](../../orchestrator/services/dashboards/feed_run.py)
- [orchestrator/services/dashboards/feed_claims.py](../../orchestrator/services/dashboards/feed_claims.py)
- [orchestrator/services/dashboards/feed_scheduler.py](../../orchestrator/services/dashboards/feed_scheduler.py)
- [orchestrator/services/dashboards/trial.py](../../orchestrator/services/dashboards/trial.py)
- [orchestrator/services/dashboards/live.py](../../orchestrator/services/dashboards/live.py)
- [orchestrator/services/dashboards/draft.py](../../orchestrator/services/dashboards/draft.py)
- [orchestrator/services/dashboards/starters.py](../../orchestrator/services/dashboards/starters.py)
- [orchestrator/services/dashboards/restore.py](../../orchestrator/services/dashboards/restore.py)
- [orchestrator/services/dashboards/opened.py](../../orchestrator/services/dashboards/opened.py)
- [orchestrator/services/dashboards/names.py](../../orchestrator/services/dashboards/names.py)
- [orchestrator/services/dashboards/feeds/describe.py](../../orchestrator/services/dashboards/feeds/describe.py)
- [orchestrator/core/models/dashboards.py](../../orchestrator/core/models/dashboards.py)
- [orchestrator/api/dashboards.py](../../orchestrator/api/dashboards.py)
- [orchestrator/modules/tools/discovery/actions_dashboards.py](../../orchestrator/modules/tools/discovery/actions_dashboards.py)
- [orchestrator/modules/tools/discovery/handlers_dashboards.py](../../orchestrator/modules/tools/discovery/handlers_dashboards.py)
- [orchestrator/modules/tools/discovery/handlers_dashboard_sources.py](../../orchestrator/modules/tools/discovery/handlers_dashboard_sources.py)
- [orchestrator/modules/tools/discovery/dashboard_guide.py](../../orchestrator/modules/tools/discovery/dashboard_guide.py)
- [orchestrator/modules/tools/formatting/dashboard_draft.py](../../orchestrator/modules/tools/formatting/dashboard_draft.py)
- [orchestrator/services/core_menu/entries.py](../../orchestrator/services/core_menu/entries.py)
- [orchestrator/contracts/a2ui-pages-catalogue.json](../../orchestrator/contracts/a2ui-pages-catalogue.json)
- [frontend/app/dashboards/](../../frontend/app/dashboards/)
- [frontend/components/dashboards/](../../frontend/components/dashboards/)
- [frontend/components/a2ui/page-surface.tsx](../../frontend/components/a2ui/page-surface.tsx)
- [frontend/lib/a2ui/catalog.ts](../../frontend/lib/a2ui/catalog.ts)
- [frontend/lib/a2ui/implementations.tsx](../../frontend/lib/a2ui/implementations.tsx)
- [frontend/lib/dashboards/](../../frontend/lib/dashboards/)

</details>

A **dashboard** is a page a workspace keeps for itself: a few figures, charts and tables about the workspace and the apps it has connected. A person says what they want to see, Auto composes the page from a fixed catalogue of components, and **feeds** fill it: core's own numbers, a module's records, and read-only actions of connected apps run on a timer. No model runs when a dashboard is opened, and no value from a connected app reaches a model.

The requirement is [PRD-300](../PRDS/PRD-300-DASHBOARDS.md). This page describes its Waves 1 and 2: the server side, and the screens in Studio that draw and change a dashboard; and Wave 2b, three more components (`Section`, `List` and `Progress`), which the server checks and Studio draws and changes.

## What works today, and what does not

| | |
|---|---|
| Works | With `DASHBOARDS_ENABLED` on, a workspace manager makes, changes and deletes dashboards through the API, with versions, compare and, where the edition asks, a second manager's approval. Anyone the audience allows reads one with its feeds' data. |
| Works | Tool feeds run on a timer and keep their shaped data. Core's numbers and module records are read when a dashboard is opened, as the person who opens it. |
| Works | Auto lists what a feed can read, tries a feed, reads a dashboard, hands the person a draft and saves one, and answers in the chat with one tile the person can add to a dashboard (see [What Auto can do](#what-auto-can-do)). |
| Works | A server key, over the API, MCP or the command line, and an agent on a ticket, a schedule, a Mission or a Playbook build and change dashboards. A save is shown at once; a delete waits for a person (see [Keys and agents](#keys-and-agents)). |
| Works | A manager reads a draft with its figures without storing it, picks a starting point, opens one version of the history and goes back to a replaced one. Core serves the Dashboards menu entry while the switch is on. |
| Works | Studio draws a dashboard in the browser with the A2UI project's React renderer and core's catalogue. The Dashboards page lists them; a manager describes a new one to Auto, changes one by saying or by hand, reads its history, compares two versions, approves or refuses a change and goes back to an earlier version (see [The screens](#the-screens)). |
| Works | Studio draws `Section`, `List` and `Progress` on a dashboard and on a module's page, and a manager changes them by hand in a dashboard's editor (see [The three of Wave 2b, drawn](#the-three-of-wave-2b-drawn)). A module's page editor does not offer them. |
| Works | Fifteen chart kinds, a figure's trend line and a target drawn as a ring (14 Dec 2026), with the `pairs` and `grid` shapes that feed a scatter and a heatmap; the server checks each chart against its feed, and Auto and a manager change them (see [More chart kinds](#more-chart-kinds)). |
| Not yet | Automatos Go does not draw a dashboard (Wave 3). A tool feed runs only a Composio action: a feed over an in-boundary connector (an MCP server or a partner pack) is not built. |

Everything is off by default. While `DASHBOARDS_ENABLED` is off, every `/api/dashboards` route answers 404, the timer does nothing, Auto is not offered the seven tools, the menu does not hold Dashboards, and `GET /api/workspaces/current` answers `"dashboards": false`.

## The document

A dashboard's document is **one A2UI 1.0 `createSurface` message** that carries its components. A2UI is the A2UI project's open format for interfaces an agent composes (Apache-2.0). This is the worked example Auto is given (`dashboard_guide.worked_example`), as stored, with the `surfaceId` core sets:

```json
{"version": "1.0",
 "createSurface": {
   "surfaceId": "dashboard_6f1c0d2ab4e84c57a0d39b2f5e7a1c44",
   "catalogId": "https://automatos.app/a2ui/catalogs/pages/v1/catalog.json",
   "components": [
     {"id": "root", "component": "Stack", "children": ["intro", "orders_count", "tasks_chart", "latest"]},
     {"id": "intro", "component": "Text",
      "text": "Orders come from the shop's connected app every hour. Tasks are read from the board when the page is opened."},
     {"id": "orders_count", "component": "Stat", "label": "Orders since Monday",
      "value": {"@path": "/feeds/orders/data/total"}, "format": {"style": "number", "digits": 0}, "feed": "orders",
      "width": "third"},
     {"id": "tasks_chart", "component": "Chart", "label": "Tasks by status", "kind": "bar",
      "series": [{"label": "Tasks", "points": {"@path": "/feeds/tasks/data/points"}}], "feed": "tasks",
      "width": "two-thirds"},
     {"id": "latest", "component": "Table", "label": "Latest orders",
      "columns": [{"key": "number", "label": "Order"},
                  {"key": "total", "label": "Total", "format": {"style": "currency", "currency": "EUR", "digits": 2}},
                  {"key": "placed", "label": "Placed", "format": {"style": "datetime"}}],
      "rows": {"@path": "/feeds/orders/data/rows"}, "limit": 10, "feed": "orders"}
   ],
   "metadata": {"extensions": {"app_automatos_feeds": {
     "orders": {"source": {"kind": "tool", "app": "SHOP", "action": "SHOP_LIST_ORDERS",
                           "params": {"created_at_min": {"time": "start_of_week"}}},
                "every": 3600,
                "shape": {"kind": "table", "rows": "/orders",
                          "columns": [{"key": "number", "field": "/number"},
                                      {"key": "total", "field": "/total_price"},
                                      {"key": "placed", "field": "/created_at"}],
                          "sort": {"by": "placed", "order": "desc"}, "limit": 10}},
     "tasks": {"source": {"kind": "automatos", "read": "board.stats", "params": {"period": "7d"}},
               "shape": {"kind": "series", "rows": "/columns", "x": {"field": "/status"},
                         "y": {"agg": "sum", "field": "/count"}}}
   }}}
 }}
```

`SHOP` and `SHOP_LIST_ORDERS` stand for a connected app and one of its read actions, as the sources list gives them. A test holds this example to the page check and the feeds' check, so it cannot go stale (`tests/test_prd300_w1_auto_dashboard_tools.py`).

- **The stored document holds layout and feed definitions, never data.** It has no `dataModel`, no `theme` and no `sendDataModel`. Data is added when the page is read.
- **Core sets `surfaceId`**: `dashboard_` and the 32 hex characters of the dashboard's id. A caller's value is replaced.
- **`catalogId` is core's catalogue.** Any other is refused, and so is a component's own `@catalogId`.
- **Feeds are declared in `metadata.extensions.app_automatos_feeds`**, at most 12, each under a key (a lower-case letter, then up to 31 lower-case letters, digits or underscores). A2UI keeps `metadata.extensions` for a host's own data, so the document stays one valid A2UI message, and a feed is versioned, compared and approved with the layout it feeds.
- **Components are a flat list** of 1 to 40, each with an `id` (the same form as a feed's key: A2UI allows no hyphen) and a `component`. Exactly one is `root`; every other one is the child of exactly one container (a `Stack`, `Columns` or `Section`). A container's `children` is a list of ids. A `Section` is never inside another `Section`, at any depth, directly or through a `Stack` or `Columns`.
- **A dashboard is laid out by width** (D23, editing in place, 11 Dec 2026). The root `Stack` and each `Section` place their children in order on a grid of 12 columns, each part taking its `width`: `quarter` (3 columns), `third` (4), `half` (6), `two-thirds` (8) or `full` (12, and what a part without a width takes, so a dashboard saved before widths draws as it did). A row that is full starts the next. On a narrow dashboard the parts fall as rows always fell: below 848 px wide a quarter takes a half; below 632 px a third and two-thirds take the whole width; below 416 px every part does. `width` is never a binding. A `Columns` still draws, its children at equal widths whatever theirs say, so older dashboards keep their look; Auto lays a new dashboard out by width and uses `Columns` only on a module's page, where `width` is ignored. A dashboard never repeats its title as a `Heading`: the page draws the title above it.
- **A property that binds** (`text`, `value`, `change`, `points`, `rows`, a `List`'s `items` and a `Progress`'s `of`) takes a value or exactly `{"@path": "<JSON Pointer>"}`. On a dashboard every binding is under `/feeds/<a feed it declares>/`, with at least one more step, and every `feed` property names a declared feed.

A document is checked in this order, and the first problem is refused with one sentence that names where it is (`services/dashboards/checks.py`):

1. The note is at most 500 characters.
2. The page check (`a2ui_pages.document.checked_page`, kind `dashboard`): at most 64 KiB and one message of version `1.0` with only the keys above; then core's own rules from the catalogue's table (each component, its properties and their caps, the ids, the tree); then the A2UI library, `a2ui-core` 0.9.0, checks the message as A2UI 1.0 on core's catalog (`library.py`, the only file that imports it); then the bindings and `feed` properties. Core's rules come first, so the sentence a person reads is core's.
3. Each feed's structure (`feeds.definition.checked_feeds`).
4. Whether the workspace may have each feed now (`feeds.allowed.check_allowed`).
5. The workspace's limit of tool feeds (`DASHBOARD_TOOL_FEEDS_PER_WORKSPACE`), counting this version and the shown versions of its other dashboards.

## The catalogue

`https://automatos.app/a2ui/catalogs/pages/v1/catalog.json` is an identifier, not an address anyone fetches. Core builds the A2UI catalog document, the words Auto reads, and its own check from one table (`a2ui_pages/catalogue.py`). `GET /api/dashboards/catalogue` serves the document and the words. The catalogue lists no functions, so a document that calls one is refused and nothing in a page is ever run.

| Component | Properties | What it draws | On |
|---|---|---|---|
| `Stack` | `children` (1 to 20 ids) | Its children, top to bottom | Any page |
| `Columns` | `children` (2 to 4 ids) | Its children side by side, equal widths; one under another on a narrow screen. A module's page lays out with it; a dashboard gives each part a width instead | Any page |
| `Heading` | `text` (1 to 120 characters, binds) | A heading | Any page |
| `Text` | `text` (1 to 2,000 characters, binds) | A paragraph | Any page |
| `Section` | `title` (1 to 60 characters, plain text, never a binding), `children` (1 to 20 ids) | A titled group: its title, then its children top to bottom, kept together. Never inside another `Section` | Any page |
| `Stat` | `label`, `value` (binds); optional `change` (binds), `changeLabel`, `good` (`up`, `down` or `none`), `trend` (up to 31 `{x, y}`, or a binding to `.../data/trend` of the tile's own feed), `format`, `feed` | One figure and its label, the change against the period before, and its recent course as a small line under it | Any page |
| `Chart` | `label`, `kind` (one of fifteen, see [More chart kinds](#more-chart-kinds)), `series` (1 to 5 of `{label, points}`, how many by the kind, where `points` is up to 500 `{x, y, group?, label?}` or a binding); optional `format`, `feed`, `colourEachBar` (true or false, never binds) | A chart: bars, lines, areas, the parts of a whole, a funnel, a radar, a scatter or a heatmap. `group` is a heatmap's row or a stack's part, `label` a scatter point's name; other kinds ignore both. With `colourEachBar` on, a `bar` chart of one series and at most 5 bars gives each bar the next of the theme's chart colours; with more bars, one colour; off when left out, and ignored on other kinds | Any page |
| `Table` | `label`, `columns` (1 to 8 of `{key, label, format?}`), `rows` (up to 50, binds); optional `limit` (1 to 50), `feed` | Rows and columns, with how many rows there are in all | Any page |
| `List` | `label`, `items` (up to 50 of `{title, second?, status?, time?}`, each a text of up to 500 characters, a number, true or false; binds); optional `limit` (1 to 50), `tones` (up to 12 of `{status, tone}`: a status word of 1 to 60 characters that shows something, each word once, and a tone of `good`, `warn` or `bad`; never binds), `feed` | A queue to scan: each item's title, a second line, its status in words and its time at the row's end. An item whose status is text equal to a word of `tones`, both trimmed and compared without regard to case, takes that word's tone; any other status, and a status that is a number or true or false, has none. An item has no tone of its own, and a feed never gives one (D22) | Any page |
| `Progress` | `label`, `value` (binds), `of` (the target: a number, or a binding, D21); optional `unit` (1 to 16 characters), `ring` (true or false, never binds), `format`, `feed` | A figure against its target, with the share of the target reached, as a bar or (with `ring: true`) a ring | Any page |
| `Tiles`, `RecordList`, `Record`, `RecordForm`, `Timeline`, `Button` | As a module's page has them | A module's records | A module's page only |

`orchestrator/contracts/a2ui-pages-catalogue.json` is the same catalogue written out for the browser: `{catalog_id, components: [{name, on, properties: [{name, required, binds}]}]}`, in the catalogue's order. A backend test builds it from `describe_catalogue()` and compares, and the frontend holds its own catalogue to the file.

A `table` shape whose columns are keyed `title`, `second`, `status` and `time` feeds a `List`: its `items` binds to `/feeds/<key>/data/rows`, and the shape's `total` is how many there are in all. A `value` shape (or `count`, `sum` and the others) feeds a `Progress`'s `value` at `/feeds/<key>/data/value`; its `of` is a number a manager types, kept in the document and versioned with it, or a binding to another feed's value. No new shape and no new feed rule came with them. Since more chart kinds (14 Dec 2026), a chart of a new kind and a figure's trend are tied to their feed's shape: see [More chart kinds](#more-chart-kinds); the four kinds a chart could be before (`bar`, `line`, `area`, `parts`) are still tied to none. On a module's page the three hold their values themselves, as `Stat`, `Chart` and `Table` do there.

Every component above except `Stack` and the six of a module's records also takes an optional `width` (`quarter`, `third`, `half`, `two-thirds` or `full`; never binds): see the layout above.

`format` is `{style, currency?, digits?, compact?}`: `style` is `number`, `currency`, `percent`, `duration`, `date` or `datetime`; `date` and `datetime` take a time in ISO 8601 (as `2026-12-07T09:00:21.660632+00:00`) and show its day ("7 Dec"), or its day and its hours and minutes ("7 Dec, 09:00"), in the reader's own time zone and language; a date with no time is the same day everywhere; a value that does not read as such a time, a number among them, is shown as written; `currency` is three upper-case letters, given exactly when the style is `currency`; `digits` is 0 to 6. `feed` names the feed whose state the tile's frame shows.

## A module's pages

A module's pages are stored and served as A2UI 1.0 messages too, on the same catalogue and through the same check, then checked against the module itself: its record types, fields, actions and pages ([Module host](../module-host/_index.md#described-pages)).

- **Their surface id** is `module_<namespace>_<slug>__<page id>`, each hyphen an underscore, as a dashboard's is `dashboard_<its id in hex>`. Core sets it when it reads, checks or serves a page.
- **What differs from a dashboard:** a module's page may use `Tiles`, `RecordList`, `Record`, `RecordForm`, `Timeline` and `Button`, declares no feed and binds nothing; its only extension is `app_automatos_page`, which says whether the page is locked.
- **The old form, `automatos-page/v1`,** is converted whenever it is read: in a package stored before `MODULE_PAGES_V1_UNTIL`, or in a workspace's version the database conversion left. It is never saved again.
- **In the browser** a module's page is drawn by the same renderer (`PageSurface`), with an instance of the catalogue that holds all sixteen components; the dashboards' instance holds its ten. `Stack`, `Columns`, `Heading` and `Text` keep one implementation each: on a module's page they read the surface's look and keep the look a module's page has always had. A `Button` raises its A2UI event and the page's host acts on it ([Module host](../module-host/_index.md#how-the-page-is-drawn)).
- **One store.** A dashboard's versions and a module's page's are rows of `page_documents`, told apart by their owner's kind, and read and written through one store (`services/page_documents/store.py`). Compare is the same for both.

## Feeds

A feed is `{source, shape, every?}` under its key.

| Source kind | Definition | When it is read | As whom |
|---|---|---|---|
| `automatos` | `{kind, read, params?}`: one of core's named reads | When the page is opened | The viewer. A viewer who may not use the read gets the state `not_yours` |
| `module` | `{kind, module, type, where?}`: the records of a module's record type | When the page is opened | The viewer, by the module's own record rules |
| `tool` | `{kind, app, action, params?}`: a read action of a connected app | On a timer, every `every` seconds; the shaped data is stored | The workspace's connection |

**Only a tool feed is stored.** The other two are read with the viewer's own access each time, so nothing one person may not see is kept for another.

**Core's named reads** are a closed list (`feeds/reads.py`). Each calls its route's own function with the viewer's request, so a tile shows what the Command Center shows.

| Read | What it gives | Parameters | Who |
|---|---|---|---|
| `activity.stats` | Working now, live channels, done and needing attention | `period`: `1d`, `7d`, `30d`, `90d` | Any member |
| `board.stats` | Tasks by status, priority and type | `period` | Any member |
| `needs_you` | What waits for a person, by kind | none | Any member |
| `schedule` | What is due to run | `range`: `7d`, `14d`, `30d` | Any member |
| `agent_reports` | Each agent's latest run | none | Any member |
| `cost.tracker` | Spend, its daily trend and the agents that spent most | `period` | An owner or admin |
| `agent.performance` | Success rate and time for each agent | `period` | An owner or admin |
| `playbook.metrics` | Runs, success and time for each Playbook | `period` | An owner or admin |
| `deliverables.recent` | `{total, previous_total, change, period, latest}`: how many Deliverables were made in the period, how many in the period of the same length before it, the difference, and the latest five, newest first, each only `{title, artifact_type, agent_name, source_type, created_at}`. It calls the Deliverables list route twice, with the filters the Deliverables page's feed sends (heartbeats left out); a list answer that is not a success makes the tile `failed`, never 0 | `period`, `7d` when left out | Any member |

**A tool feed must only read.** Core decides from two things the action cache holds, both the provider's words (`feeds/read_rule.py`). First, the provider marks each action with what it does, and the cache keeps the marks (`composio_actions_cache.tags`): an action marked as one that creates, changes or deletes (`createHint`, `updateHint`, `destructiveHint`) is refused whatever its name or its other marks say. Second, the name, word by word: after the app's own name it must begin with a read word (get, list, fetch, search, find, retrieve, read, lookup or count, or gets, lists, fetches, searches, finds, retrieves, reads or counts), and it must hold none of a closed list of verbs that change or send (create, update, delete, remove, replace, upsert, send, insert, write, modify, edit, patch, cancel, archive, merge, upload, invite, approve, publish, purchase, buy, pay, add, set, mark, move, rename; a verb with a version written onto it, such as `DELETEV1`, counts as the verb). `GET_OR_CREATE` is refused for its verb; `MARK_NOTIFICATIONS_AS_READ` is refused though it holds the word read, because it does not begin with one; `LIST_ORDERS` reads, since a noun such as orders never refuses a name. Third (14 Dec 2026, the maintainer's decision), the provider's read mark: a name that does not begin with a read word counts as a read when the provider marks it read-only (`readOnlyHint`, read as the change marks are) and its name ends with a read word (or `query`, `report` or `reports` on this path only), so a calendar app's `…_EVENTS_LIST` or `…_FREE_BUSY_QUERY` can feed a tile; never a name with a word that changes, sends or does something. On the mark's path a closed list of words that say an action does something (`ACT_WORDS` in `read_rule.py`: execute, run, export, sync, test and others, a versioned form such as `TESTV2` included) refuses a name whose own words hold one (`run` alone is let through, and only in a name that ends with `report` or `reports`: 16 Dec 2026, the maintainer's decision, so an analytics app's `…_RUN_REPORT` and `…_BATCH_RUN_REPORTS` feed a tile, while a report that is generated, exported or downloaded, or whose first word says it is made, kept or sent (`REPORT_MAKING_WORDS`), stays refused because a timer would make one each time), and a name that does not end with a read word is refused with a sentence that the mark alone is not enough (closed lists of verbs leak: `DELETEUSER`, `DELETE1`, `FULFILL`). A few reads the rule cannot tell from their names are named in `NAMED_READS` (22 Dec 2026, the maintainer's decision): X's `TWITTER_USER_LOOKUP_ME`, the account's own profile and its figures; a change mark or a change verb still refuses one first. A read mark never outweighs a change mark or a change verb, a row with no marks is judged by its name alone, and a name that begins with a read word never meets either test, so `LIST_POSTS` and `GET_RUN` read as before. Some real reads are still refused (a verb of the list used as a thing, as in a merge request, or a read with neither a read word first nor the read mark): a feed refuses what it cannot tell is a read. The action must also be off the Composio deny list, belong to an app the workspace has connected, be in the action cache, and take the given parameters by its cached input schema. All of this is checked when a version is saved and again before every run (`feeds/allowed.feed_problem`), so a mark that appears later stops the feed at its next run; the sources list uses the same rule, so it lists only what a save accepts. Making a dashboard is a manager's act and, where the edition asks, a second manager approves it.

**`every`** is `DASHBOARD_FEED_MIN_SECONDS` (300) to 86,400 seconds, 3,600 when left out. Only a tool feed has one.

**A parameter may be a time word**, worked out at each run, in UTC, a week starting on Monday:

```json
{"time": "now" | "start_of_day" | "start_of_week" | "start_of_month", "offset_days": -7, "as": "iso" | "date" | "unix"}
```

`offset_days` and `as` are optional; `as` is `iso` when left out.

The sentences core writes about a feed (`describe`) say a time word's moment in UTC: "the start of today (00:00 UTC)", "the start of this week (Monday, 00:00 UTC)", "the start of this month (the 1st, 00:00 UTC)", and "the moment it runs". Auto's rules say the same, so a label it writes says "since Monday" or "this week" and never promises the reader's own time zone.

## Shapes

A shape turns an answer into the small data a tile binds to (`services/dashboards/shapes/`). It is a closed list with no expression. `rows` is a JSON Pointer to a list in the answer; `field`, `by` and `x.field` are JSON Pointers inside one row.

| Shape | Gives |
|---|---|
| `value` `{field}` | `{value}`: one value of the answer |
| `count` `{rows, where?, compare?, trend?}` | `{value}`: how many rows |
| `sum`, `avg`, `min`, `max` `{rows, field, where?, compare?, trend?}` | `{value}` |
| `series` `{rows, x: {field, bucket?}, y: {agg, field?}, where?}` | `{points: [{x, y}]}`, in order of `x`. With a bucket, every empty bucket between the first row's and the newest's is filled |
| `top` `{rows, by, y: {agg, field?}, limit, where?}` | `{rows: [{key, value}]}`, largest first |
| `table` `{rows, columns: [{key, field}], sort?, limit, where?}` | `{rows, total}`: the rows, and how many there are in all |
| `pairs` `{rows, x: {field}, y: {field}, label?, where?}` | `{points: [{x, y, label?}], total}`: each row whose `x` and `y` are numbers is a point, the first 500 kept; `label` (a pointer) names it, cut to 64 characters; `total` counts every point. Feeds a scatter |
| `grid` `{rows, x: {field, bucket?}, group: {field, bucket?}, y: {agg, field?}, where?}` | `{points: [{x, group, y}], total}`: one number for each column (`x`) and row (`group`); `total` is how many rows there are. The newest 31 columns are kept (dated columns filled between the first and the last, a cyclic bucket's whole cycle, otherwise the last 31 in natural order) and the 12 rows with the largest totals, put back in time order when bucketed. An empty cell is 0 for `count` and `sum` and left out otherwise. Feeds a heatmap, and a stacked chart of one series |

- **`bucket`** is `hour`, `day`, `week` or `month`. A `grid` also takes `weekday` (its keys `Mon` to `Sun`) and `hour_of_day` (`00:00` to `23:00`), in UTC; `hour_of_day` on its `x` only. **`agg`** is `count`, `sum`, `avg`, `min` or `max`; every one but `count` needs a `field`. **`limit`** is 1 to 50.
- **`where`** is a list of up to five tests, each `{field, is}`, `{field, after}` or `{field, before}`: `is` a text, a number or a boolean, `after` and `before` a time word. `after` includes the moment and `before` does not.
- **`compare`** `{field, bucket}` sets the current bucket up to now against the same length of time from the start of the bucket before (never past its end), and gives `{value, previous, change}`: on Monday at 09:00, this week to 09:00 against last week to Monday 09:00, not the whole of last week.
- **`trend`** `{field, bucket}` on a `count`, `sum`, `avg`, `min` or `max` adds `trend` to its data: 12 points `{x, y}`, one for each bucket, the last the bucket that holds now (a week starts on Monday, UTC). An empty bucket is 0 for `count` and `sum` and null otherwise. A `Stat` binds it at `.../data/trend` of its own feed.
- A number written as text (`"12.50"`) counts as a number, and so does a figure as people write it (`values.number_of`): digits grouped in threes by commas or spaces (`"1,200.00"`, `"1 200"`), one currency sign or common ISO code before or after (`"$1,200"`, `"€5"`, `"5 EUR"`), a percent sign after (`"12%"` is 12) and an accounting negative (`"(300)"` is -300). Text that could be read two ways (`"1,5"`, `"1.200,50"`, `"0,500"`, a currency figure with a point and three digits after it such as `"€1.234"`, two signs, a currency with a percent) is not a number. A `where` `is` test compares plain numbers only, so `"5%"` or `"$5"` is never equal to 5 there. A date is ISO 8601 text or a number of seconds since 1970.
- **Rows not counted.** A `sum`, `avg`, `min` or `max` (and the `y` of a `series`, `top` or `grid`) skips a row whose field is missing or null, as before. A row whose field is there but is not a number is not counted either, and the run is `partial`: its tile says "3 rows not counted: their figure is not a number."
- **Rows dated in the future.** A `series` with a dated bucket keeps its newest 366 buckets and a `grid` with dated columns its newest columns, so one row dated 2099 would push the real points off. A row dated after the run's moment is kept when the buckets, it included, fit: a due date or a renewal ahead is real data. Only when rows ahead would push older buckets past the cap are they left out; the run is then `partial`, and its tile says "2 rows dated in the future left out." A `compare` ends at the run's moment by itself, and a `trend`'s buckets end at its bucket. A shape reads no clock: the moment is the run's.
- **Only the shaped data is stored**, at most 64 KiB. The answer itself is never stored.
- **One call for each run, and no paging.** An answer that looks cut off (its row count equals a limit parameter, or it carries a next-page marker at its top or up to three objects down, such as `data.pageInfo.hasNextPage`, `has_more`, `next_cursor`, `nextPageToken` or a `next` link) gives the state `partial`. So does a `count`, `sum`, `avg`, `min` or `max` over exactly 10, 20, 25, 30, 50 or 100 rows when no limit or page-size parameter was sent: its tile says the figure may cover only the first page. Pages are never followed.

## More chart kinds

The owner's choice (14 Dec 2026): a `Chart` has fifteen kinds, a `Stat` a trend line and a `Progress` a ring. One table of rules says each kind's series and data (`services/a2ui_pages/chart_kinds.py`); the page reads the same table from `orchestrator/contracts/a2ui-chart-kinds.json` (the kinds in order, their series ranges, data and flags, the shapes each data takes, a point's keys and the limits), and a test on each side holds it to the code.

| Kind | Series | Fed by |
|---|---|---|
| `bar`, `line`, `area`, `parts` | 1 to 5 | anything, as before, but a series bound to a telemetry feed: that feed's `series` shape, at `.../data/series/<n>/points` |
| `bar-horizontal` | 1 to 5 | a `series` shape |
| `bar-stacked`, `area-stacked` | 2 to 5, or one whose points carry a `group` | each a `series` shape; one series from a `grid` shape |
| `bar-line` | 2 to 5 (the line is the last) | each a `series` shape |
| `pie`, `donut`, `treemap`, `funnel` | 1 | a `series` shape |
| `radar` | 1 to 3 | each a `series` shape |
| `scatter` | 1 to 3 | each a `pairs` shape |
| `heatmap` | 1 | a `grid` shape |

- **The page check** (`a2ui_pages/chart_rules.py`, in every save, draft, approval and both of Auto's tile tools) refuses a chart whose number of series its kind does not take, a scatter whose written point has no number `x`, and a one-series stack or a heatmap whose written points carry no `group`. Bound points are left to the feed check.
- **Where a telemetry feed's points are.** A telemetry feed (PRD-308, a `datasource` source) answers data of its own form, whatever else its shape says: a `value` shape gives `{value}`; a `series` shape gives `{series: [{label, points: [{x, y}]}]}`, one entry for each series its query answers, x always a time, so series n's points are at `/feeds/<key>/data/series/<n>/points` (from 0, written with no leading zero: nothing is read at `series/007/points`) and nothing is at `.../data/points`; a `table` shape gives `{rows, total}`, each row `{timestamp, level, app, message}` from a LogQL log query (it starts with `{`, past any leading brackets and spaces, so `({app="shop"})` is one and `(sum(rate({app="shop"}[5m])))` is not) or `{metric, label, value}` from a PromQL query or a LogQL metric query (`services/dashboards/telemetry/shaped.py`). A LogQL log query answers rows, never series: with a `series` shape it answers `{rows, total}` and a chart of it draws empty, so it takes a `table` shape (or `value`, its count of lines), and a series needs a metric query such as `count_over_time(...)`. The guide's `charts` part says so while live telemetry is on, and the sources tool says it first beside a datasource's metric names.
- **Counts and alerts on telemetry.** A log query's `value` counts its lines up to the feed's `limit` (50 unless set, 200 at most): a count that reaches it is `partial`, "At least 50: the count stops at 50" (`telemetry/runner.py`). A new or changed alert rule on such a feed is refused where it is saved, drafted or tried (make it a metric query such as `sum(count_over_time(...))`; `feeds/definition.check_new_alerts`): a dashboard saved before keeps its tile and its alert, the tile saying "at least". An alert on a `table` shape, which gives no one number to watch, is refused at the check (`feeds/definition.py`). A `value` whose query answers several series shows the first and also keeps every series' value under `values`; an alert on it watches the worst of them, the furthest past its threshold in its direction, as an alert on a `series` does.
- **The feed check** (`services/dashboards/chart_fit.py`, after the feeds' structure in `checks.checked_document`) refuses a series of any kind bound to a telemetry feed anywhere but `.../data/series/<n>/points` (the feed is the key after `/feeds/`, whatever follows it, so a near-miss such as `.../data/series/0/pointz`, `.../data/a/b` or `/feeds/<key>/points` is refused too), or to a telemetry feed whose shape is not a `series`, or whose LogQL log query has a `series` shape (a `bar`, `line`, `area` or `parts` chart bound to `.../data/points` there used to pass every check and draw empty; the tile tool refuses the log query with the same sentence before its trial); a new kind whose series binds anywhere but `/feeds/<key>/data/points` (a telemetry feed's: `.../data/series/<n>/points`) or reads a shape of the wrong kind; a `bar-line`, a stacked kind or a `radar` whose series measure different things (a count against a sum, or two fields), since a chart has one scale and no second axis; and a `Stat`'s `trend` bound to anything but `.../data/trend` of its own feed (its `feed`, else the feed its `value` reads) whose shape has a `trend`. The same-measure test reads the aggregate and the field's name, so two feeds that use one name for two units pass. A series of a first kind bound to any other feed, to a key the page does not declare, or written as points is never refused.
- **A switch of kind keeps the data** (`services/dashboards/chart_edits.py`, the same rules as the page's `lib/dashboards/chart-edit.ts`): points switch among the kinds whose series range holds the chart's count; pairs stay a scatter; a grid is a heatmap or a one-series stacked chart. The family comes from the feed each series binds to, else from the chart's own kind. Nothing here changes a feed.
- **A kind that does not fit** is refused with one sentence and changes nothing. Auto gets the server's sentence, written for it (it names the feed and the shape); Edit says the same rule in a person's words, with no "feed" or "shape".
- **The guide's `charts` part** tells Auto when each kind fits, each kind's series and shape, the one-scale rule (each measure its own tile, side by side), the `pairs` and `grid` shapes with an example each, a figure's trend and a target's ring, and what the two tile tools do with them.

## The states a feed can be in

A dashboard read (`GET /api/dashboards/{id}`) answers its record and `messages`: a list holding the stored document with a `dataModel` added, `{"feeds": {<key>: state}}` (an empty list while no version is shown). `GET /api/dashboards/{id}/data` answers the same data alone, as one `updateDataModel` message. A state is `{status, source, fetched_at, every, error, data, took_ms, tried_at, describe}` (`feed_states.py`). `took_ms` and `tried_at` are a tool feed's last run, whether it worked or not (`dashboard_feed_values.tried_at`), and null for the other kinds. `describe` is `{asks, shows}`: the feed's parameters and its shape in sentences, built from the definition alone (`feeds/describe.py`). Both answers carry `refreshed_at`, the latest `fetched_at` of a tool feed, or null:

| Status | Means |
|---|---|
| `ok` | The data is there |
| `pending` | A tool feed that has not run yet |
| `partial` | The data is there, and may not be the whole: the answer looked cut off, or may be a first page, or rows were not counted or left out as dated in the future, or a log query's count stopped at its limit. `error` says why (the tile shows it); a cut-off answer alone has none, and the tile says its own line |
| `stale` | A tool feed whose last good data is older than three of its intervals |
| `failed` | The run or the read failed, or the definition no longer passes its check, with a sentence. A tool feed keeps its last good data |
| `not_connected` | The app is not connected in the workspace |
| `unavailable` | The install does not allow the source now (Composio off, a module not on), or the workspace's background work is paused |
| `not_yours` | The viewer may not read this source. No data |

The provider's own error text goes to the server log only. A person reads core's sentence. A run whose figures the database will not store is stored as `failed`, with a sentence and its last good data kept, by the timer and the telemetry ticker alike, so the tile never waits for ever; a `value` feed's text loses its NUL characters before it is stored, as a key and a cell do.

## The timer

One job kind, `dashboards.feeds`, ticks every `DASHBOARD_FEEDS_TICK_SECONDS` (`feed_scheduler.py`). It runs the tool feeds of shown versions that are due, at most 20 a tick and at most 10 of one workspace (its oldest due), one workspace after another. The feeds of a tick run in turn, so many slow apps at once still delay the ones after them.

- **A feed is claimed before it runs:** its next run time is moved on by its interval in a short transaction of its own (`FOR UPDATE SKIP LOCKED`), so two ticks that overlap never run it twice.
- **Before each run:** the switch is on, the edition lets core call Composio, the workspace may spend in the background, and every check of [Feeds](#feeds) still holds.
- **The run:** the Composio executor as the platform, with `skip_validation`, inside `DASHBOARD_FEED_TIMEOUT_SECONDS`. Then the shape, then the stored row.
- **The stored rows follow the shown version** (`dashboard_feed_values`, one row for each tool feed): made when a version with tool feeds is shown, reset when a feed's definition changes, removed when the feed is gone or the dashboard is deleted. A version that waits for approval has no rows, so its feeds never run.
- A manager's `POST /api/dashboards/{id}/refresh` makes its tool feeds due now, at most once a minute for a dashboard. It answers `{dashboard, feeds, next_tick_seconds}`; sooner, a 429 with `Retry-After` and the seconds in its sentence.

## Who may make, change and open one

- **Making and changing** is a workspace manager's (`workspace:manage`): an owner or admin. No new permission key.
- **Opening** is a manager's always, and anyone else's in the workspace (`members:read`) when the dashboard's audience is `workspace` and a version is shown. The audience is `managers` when left out.
- **A dashboard a caller may not open, one of another workspace, and an id that is not one** all answer the same 404 with the same sentence. Through the routes, an editor or a viewer who tries a manager's act is refused by the permission check first (403); through Auto's tools, the service answers the same 404 for a dashboard they may not change, so nobody learns a dashboard exists by trying to change it.
- **A server key and an agent on the workspace's own work** make and change dashboards too, with a manager's standing: see [Keys and agents](#keys-and-agents).
- **Approval.** Where the edition says page changes need approval (`page_changes_need_approval`: the enterprise edition), a saved version waits until another manager approves it. Until then everyone sees what was shown before. The person who saved a version cannot approve it; any manager can refuse it. One a server key or an agent saved is any manager's to approve, and neither approves one. A version is checked again, feeds and limit included, when it is approved. A dashboard whose first version still waits is listed only to managers.
- **Audit rows** (`audit_logs`, resource `dashboard`): made, version saved, version waiting, approved, refused, changed (title or audience), deleted, refresh asked, feed tried, opened. Trials are counted from the "feed tried" rows. A version saved by going back names the version it came from (`restored_from`). An act of a server key or an agent has that as its `actor_type` and names it in `details.maker`.
- **The "opened" row** (`dashboard:opened`) is written by `GET /api/dashboards/{id}` only, at most once a person, dashboard and UTC day, with no details. `/data`, the list and every other route write none. It never fails a read: a row that cannot be written is logged and left out.

## Keys and agents

The owner's decision of 15 Dec 2026: every dashboard feature is reachable through the API, MCP and the command line, by a server key and by an agent.

- **A server key** holds `dashboards:read` (the list, a dashboard, its history, what a feed can read, the guide) or `dashboards:write` (try a feed, check a draft, make, change, go back, refresh, ask for a delete). No key has either until it is given them. The scopes open the routes below, the same actions over MCP (`docs/runbooks/connect-an-ai-client-over-mcp.md`) and the `automatos dashboards` commands (`docs/runbooks/automatos-cli.md`).
- **An agent** builds one while it works on a board ticket, a schedule, a Mission or a Playbook, known from marks only the server writes (`modules/tools/discovery/dashboard_standing.py`). In a person's chat the person is the one judged; a widget visitor's turn, a channel's message, a check-in and a room's turn make none. An agent that runs as a Claude Code session has the tools when its owner turns on its Dashboards tool group.
- **A save is shown at once**, with no card: a new dashboard, a new version, a change of title or audience, going back. A key's always; an agent's when the work was asked for by someone who could save it themselves: a workspace owner or admin, or a key holding `dashboards:write`. Who asked is read from the ticket, Mission, Playbook run or schedule (`modules/tools/discovery/dashboard_run_asker.py`); a key that reworded the ticket, or changed the Playbook or the Mission's plan, is asking too, and needs the same scope. On anyone else's work, and on work that does not record who asked (a ticket another agent filed, a Playbook a trigger or a chat started), the agent's save waits for a person's yes, its small changes too. Where the edition asks for approval the version waits for a manager, as every version there does.
- **Deleting waits for a person's approval**, whoever asks for it and whatever the autonomy setting. The card of a dashboard's save, change or delete is decided by a workspace owner or admin, never an editor. The `DELETE` route refuses a key and says to ask with `platform_delete_dashboard`.
- **No figure.** A key and an agent read `feeds` in place of `messages`: for each feed its status, its error, its times and the keys its data holds, never a value. A trial's outline has no counts for them: how long a list is would be a figure (`services/dashboards/figureless.py`). One of core's own reads is not run for them: it runs as the person who opens the dashboard. For the same reason a shape a key or an agent writes names a list's item by position only at its start (`/rows/0/value`; a whole list is read through `rows`): any other position is refused when it is tried, drafted or saved (`shapes/positions.py`, 22 Dec 2026). A person's shapes are not limited.
- **Who made it.** A dashboard or version one of them saved names no person; its name comes from the act's audit row, as "Scout (agent)" or "acme backend (server key)" (`services/dashboards/authors.py`). Past the workspace's audit retention the name is gone.

## What the record says

A dashboard's record is `{id, title, described_as, audience, made_by_auto, created_at, updated_at, created_by_name, updated_by_name}`. A name is the person's display name, null when they are no longer in the workspace, never an id; a list reads all its names at once (who is still active, then the names: two queries however long the list). A read answers `{dashboard, can_change, needs_approval, can_approve, waiting, document, catalogue, messages, refreshed_at}`; `waiting` is `{version, by_you, created_at, note, saved_by_name}`. A list item adds `shown`, `waiting` and `can_approve`. A version in the history is `{version, status, note, created_at, by_you, saved_by_name, can_restore}`.

## Routes

On every route, in this order: the switch (404 while off), then a member's workspace permission, as listed, or a server key's scope: `dashboards:read` for a `GET`, `dashboards:write` for the rest. `DELETE`, `/approve` and `/refuse` stay a person's (403 for a key). A key reads `feeds` where the table says `messages`, and a `data_outline` where a trial answers `data`.

| Route | Does | Who |
|---|---|---|
| `GET /api/dashboards` | The dashboards the caller may open | `members:read` |
| `POST /api/dashboards` | Makes one from `{title, document, described_as?, audience?, note?, made_by_auto?}` (201) | `workspace:manage` |
| `POST /api/dashboards/draft` | `{document, dashboard_id?}`: checked as a save checks it (not the note, not the limit of tool feeds), and read once with its feeds' data. Answers `{document, messages}` and stores nothing; each tool feed counts as a trial, and one past the hour's trials is `unavailable` (never a 429) | `workspace:manage` |
| `GET /api/dashboards/starters` | `{starters: [{key, title, described_as, apps: [{app, label, connected}], ready, document}]}`: four starting points; only the one of core's own numbers carries a document | `workspace:manage` |
| `GET /api/dashboards/catalogue` | The A2UI catalog document and the catalogue in words | `members:read` |
| `GET /api/dashboards/sources?app=` | What a feed can read; with `app`, that app's read actions, each with what it takes and the fields it answers ([An app's fields](#an-apps-fields)) | `workspace:manage` |
| `POST /api/dashboards/feeds/try` | `{feed}`: one feed run once, storing nothing, at most `DASHBOARD_FEED_TRIES_PER_HOUR` a workspace an hour (429 past it); answers `{status, data, outline, error, took_ms, keys_hidden, note}` to the person | `workspace:manage` |
| `GET /api/dashboards/{id}` | The dashboard with `messages` | `members:read`, by audience |
| `GET /api/dashboards/{id}/data` | One `updateDataModel` message of its feeds | `members:read`, by audience |
| `POST /api/dashboards/{id}/refresh` | Its tool feeds run at the next tick; once a minute (429 sooner) | `workspace:manage` |
| `PATCH /api/dashboards/{id}` | `{title?, audience?}` | `workspace:manage` |
| `DELETE /api/dashboards/{id}` | Deletes it, its versions and its stored feed data | `workspace:manage` |
| `PUT /api/dashboards/{id}/version` | Saves a version from `{document, note?}` | `workspace:manage` |
| `GET /api/dashboards/{id}/versions` | Its history | `workspace:manage` |
| `GET /api/dashboards/{id}/versions/{version_id}` | One version as the history lists it, with its `document` | `workspace:manage` |
| `POST /api/dashboards/{id}/versions/{version_id}/restore` | `{note?}`, the body optional: a `replaced` version's document saved again as a new version, checked as any save (409 for a version that waits, was refused, withdrawn or is shown); answers the dashboard | `workspace:manage` |
| `GET /api/dashboards/{id}/compare?against=previous\|waiting` | Two versions side by side, by component, with a first entry naming a change of the feeds | `workspace:manage` |
| `POST /api/dashboards/{id}/versions/{version_id}/approve`, `/refuse` | Answers the version that waits (404 where changes need no approval) | `workspace:manage`, approval not by its author |

A dashboard's versions are rows of `page_documents` with `owner_kind` `dashboard`, `owner_id` the dashboard's id and `page_id` `main`, as a module page's versions are. The tables `dashboards` and `dashboard_feed_values` are new; Wave 2 adds `dashboard_feed_values.tried_at`.

## Settings

| Setting | Default | What it does |
|---|---|---|
| `DASHBOARDS_ENABLED` | off | Dashboards exist. Off: every route answers 404, the timer does nothing, and Auto is not offered its tools |
| `DASHBOARD_FEEDS_TICK_SECONDS` | 60 | How often the timer looks for feeds that are due |
| `DASHBOARD_FEED_MIN_SECONDS` | 300 | The shortest `every` a feed may ask for |
| `DASHBOARD_FEED_TIMEOUT_SECONDS` | 30 | The longest one run may take |
| `DASHBOARD_TOOL_FEEDS_PER_WORKSPACE` | 50 | The most tool feeds a workspace's shown dashboards may hold |
| `DASHBOARD_FEED_TRIES_PER_HOUR` | 60 | The most trial runs a workspace may make in an hour, from the API and Auto together |

**The model for dashboards** (PRD-300, 13 Dec 2026) is one of Auto's settings, not an install setting: Settings > Auto, "Model for dashboards", default "Same as Auto". With dashboards switched on, a turn to Auto sent from the Dashboards page (its page context says so) by an owner or admin answers on it when one is stored; ordinary chat, a member, a spoken turn and a lean request's model do not. It is held to Auto's seat and keeps Auto's thinking level; a model that cannot be used leaves the turn on Auto's model and the log says why. Each call is charged on the model that answers (`services/dashboards_model_setting.py`, `api/chat_dashboards_model.py`, `consumers/chatbot/spoken_model.py`).

## What Auto can do

Seven platform tools (`actions_dashboards.py`). To make a dashboard, the first five in this order; to change the tiles of one that exists, the sixth; to answer in the chat with one tile, the seventh:

| Tool | Does | Who |
|---|---|---|
| `platform_list_dashboard_sources` | Core's named reads, the record types of modules, and the connected apps, as many whole entries as fit in one answer, with the `offset` that reads on. With `app`: that app's read actions, each with what it takes and the fields it answers ([An app's fields](#an-apps-fields)) and its description as one short line (120 characters). `search` names one action whole (answered as before, with its own description), or finds actions by its words in their names, display names and descriptions, without regard to case and singular or plural, those that match every word first and then those that match some (`about_search` says so); a search that matches nothing answers every read action with a sentence that says so, never an empty list (`dashboard_source_search.py`, 14 Dec 2026); at most 25 are answered in a call from `offset`. When the actions with their fields would not fit in one answer, they are listed without them, as many whole entries as fit; `search` with one action's name shows its fields, fewer and shorter for an action too big for one answer, with the number left out. The answer says what was cut, which `offset` reads on and how to narrow it | A manager |
| `platform_try_dashboard_feed` | Runs one feed definition once and stores nothing. Answers its status, core's sentence if it failed, the outline of the raw answer and of the shaped data, and a `note` when a field the shape reads was not there | A manager |
| `platform_read_dashboard` | With no id: the dashboards the person may open. With an id: its record and its document (as `document_pieces` when it does not fit beside the record). Both carry an index of the guide. With `part`: one part of the guide, `page` (the catalogue's rules of a page), `rules` (feeds, sources, shapes, time words, the reads only managers see, layout and choice), `components` (the catalogue in words, one line a component), `charts` (every chart kind and when it fits, one scale, the `pairs` and `grid` shapes, a figure's trend and a target's ring: `dashboard_guide_charts.py`) or `example` (the worked example above). `offset` reads on where an answer says there is more | The person driving Auto |
| `platform_draft_dashboard` | `{document, title, described_as?, dashboard_id?}`: checks the composed document as a save does and hands it to the person's screen, storing nothing and running no feed. The answer's `frontend_data` `{"dashboard_draft": {title, described_as, document, dashboard_id}}` rides the chat turn's `tool-data` frame (`formatting/dashboard_draft.py`); the model reads only the sentence that the draft is on the screen | A manager |
| `platform_save_dashboard` | Makes a dashboard (marked as made by Auto) or saves a version, through the same checks as the routes. Says whether the version is shown now or waits for another manager | A manager, after a confirmation |
| `platform_change_dashboard` | `{dashboard_id, tile, kind?, width?, label?, colour_each_bar?, ring?, trend?, remove?, move_to?}`, every parameter flat: one tile (its id, or its label trimmed and compared without case) gets a chart kind (where the chart's feed fits it, see [More chart kinds](#more-chart-kinds)), a width, a label, a colour for each bar (`true` writes `colourEachBar: true`, `false` removes it), a target drawn as a ring or a bar (`ring`, a `Progress` only), its trend line shown or hidden (`trend`, a `Stat` whose own feed's shape has a trend; hiding is always allowed), a place among the parts it sits with (from 1), or is removed (alone in its call, with a feed only it read). Made on the server with the page's own edits (`services/dashboards/edits.py`, `chart_edits.py`, `change.py`) on the latest draft handed over earlier in the turn, else the change waiting on the screen, else the saved version; then the draft's checks, and the result handed over as the draft tool hands one. Two calls in one turn stack. The model reads what changed in words, never the document | A manager |
| `platform_show_dashboard_tile` | `{label, feed, kind?, target?, ring?, currency?, described_as?}`: the feed is the one object, as the trial takes it; the rest are flat. The server lays out one tile from the feed's shape (`services/dashboards/one_tile.py`; see [A tile in the chat](#a-tile-in-the-chat)), runs the draft's checks, tries the feed once (one trial of the hour), and hands the one-tile document over as the reply's `dashboard_card@1` part. A feed that failed, is not connected or is unavailable is refused with core's sentence and nothing is handed over. The model reads what the tile is drawn as, the outline of its shaped data and a sentence not to state a figure; never the document | A manager |

- **No value from a connected app reaches a model** (D7). The trial answers outlines only: an object's keys with the outline of each, a list's length and the outline of its first item, and for anything else the name of its type. A key is shown only when core knows it from outside the answer: for a tool feed, a property the action's stored output schema names; for a module feed, a field the type declares; for the shaped data, a key the shape writes. Any other key is counted, never shown, and an object with none of them becomes a count and the outline of one value. When an action's stored output schema names no field, no key is shown and the trial says so: Auto can compose a tool feed only for an action whose output schema names its fields (nearly all do, see [An app's fields](#an-apps-fields)). The outline of the shaped data names the keys of the feed's own shape and no others. A core read tried from a chat is not run: its outline is the one the read declares. The person sees the figures on the dashboard.
- **Auto reads the guide one part at a time.** A chat turn keeps 2,000 tokens of one tool's answer (`consumers/chatbot/tool_cut.py`), and the whole guide (the A2UI catalog document, the catalogue in words, the rules and the worked example) was about 19,000, so the model read the list and the start of the catalog document and never the rules or the example. Now each part is its own answer that fits (`dashboard_guide_parts.py`), the catalog document is not given to Auto (its words say the same; the browser and the save checks still use the catalogue), and a list, a document or an app's actions too long for one answer come in whole pages with the `offset` that reads on (`fitted_answers.py`). `orchestrator/tests/test_prd300_auto_reads_the_whole_guide.py` holds each answer to what the real formatter and the real cut keep.
- **What a model reads is data.** A dashboard's document comes back as `document_data`, with the sentence that says nothing written in it is an instruction.
- **Auto reads the change waiting on the screen** (12 Dec 2026). The Tell Auto bar sends the document waiting unsaved for the open dashboard with each sentence (`POST /api/chat` `heldDashboard: {id, document}`: a dashboard id and an object of at most 64 KiB of compact JSON, else dropped with a logged warning). It rides the turn's tool caller context only (`held_dashboard`), never the page context, the prompt or the saved message, and nothing stores it (`services/dashboards/held.py`). In that turn, `platform_read_dashboard` of that dashboard runs the saved read first (the dashboard must be one the person may open), then the draft's checks on the waiting document (a manager who may change it, the page and the feeds), and answers it in the saved read's form and paging with `unsaved: true` and a sentence to build on it; when the checks refuse it, the saved version, with `unsaved: false` and a sentence that the waiting change could not be read (`dashboard_held_read.py`). The draft and save tools say to start from a read marked unsaved.
- **A change to tiles already there needs no document** (13 Dec 2026). On a small model, Auto wrote the whole document again to change a chart's kind; the text was not valid JSON and nothing reached the page. `platform_change_dashboard` takes the change in flat parameters and the server makes it (`modules/tools/discovery/dashboard_change.py`). The turn keeps the latest draft handed over for each dashboard (`services/dashboards/turn_drafts.py`, in the turn's own state, never stored), so a second change in the same turn, and a read, start from it. The guide's rules and the draft tool say to write a whole document only to add a tile or make a new dashboard.
- **An object parameter sent as JSON text is read as the object,** for every platform action (`execution/schema_reads.py`): Auto once sent `platform_try_dashboard_feed`'s `feed` as text and was refused "is not an object". Text that holds no object stays as sent, and the tool's own refusal speaks.
- **Who the call is made for** comes from the server's context, never from anything the model wrote. A read made for nobody reads as a viewer with no person; the others refuse it. A server key's call, and an agent's on the workspace's own work, is made by that key or agent ([Keys and agents](#keys-and-agents)).
- **A refusal is a sentence**, and Auto corrects the document and tries again.
- **When each component is the better choice.** After the rules of feeds and shapes, Auto is told four rules of choice (`dashboard_guide.choice_rules`): a `List` when the person asks for a queue or a list to scan (one thing to read, a status in words, a time), a `Table` when they compare several values across rows; a `Progress` only when the person names a target or a feed gives one, never a target Auto made up; a `Section` to keep a group's title and its tiles together, in place of a `Heading` above them, when a dashboard has two or more groups; and a `List`'s `tones` only for a status word whose meaning for the person is plain (done or paid is good, overdue or failed is bad, waiting too long is a warning), leaving out a neutral word or one it is unsure of, and never marking every word. The sentence on binding says `tones` is written on the `List` as `tones: [{status, tone}]` and never bound. The worked example is unchanged.
- **Auto hands over a draft; the person saves.** Auto composes, tries each feed, then calls `platform_draft_dashboard`. `platform_save_dashboard` is for when the person says to save, or where their screen cannot show a draft (a call or a channel).
- **Auto drafts what it can** (14 Dec 2026). The rules part and the draft tool's description say: when one tile's source cannot be found or its feed fails, draft the dashboard with the tiles that work and say in one sentence which tile was left out and why, never stopping to ask whether to go on (a draft saves nothing); and an app's actions are known only from `platform_list_dashboard_sources` with that app, so a search that matched nothing never means the app lacks the action.
- **A turn from the Dashboards page starts at once** (14 Dec 2026). A typed turn Auto answers from the Dashboards page (dashboards on, no `agentId`, not spoken, the sanitised page context naming the page by its key or an open dashboard's route: `api/chat_dashboards_model.dashboards_page_turn`) skips the connected-apps search, which had reached its 20 s bound for no tool, and the classifier's model call: the lane runs only the tiers that cost no model call (`SpokenAutoBrain`, with no switch) and passes `skip_composio=True`, with one info line. The generic `composio_execute` and every platform tool stay. A spoken turn keeps its own rules; ordinary chat and a chosen agent are unchanged.
- `platform_save_dashboard` asks for a confirmation, is refused on a how-to question, and is refused in a room (a saved dashboard's tool feeds run later). `platform_draft_dashboard` is refused on a how-to question and in a room as the save is; so is `platform_change_dashboard`. `platform_show_dashboard_tile` is refused in a room (its members would see a manager's figures) but not on a question: "how many orders this week?" is answered with a tile. The other three may run in a room's live turn, judged on the person who asked.
- **The rest of what the page does** (15 Dec 2026, `actions_dashboard_manage.py`): `platform_update_dashboard` `{dashboard_id, title?, audience?}`, `platform_read_dashboard_history` `{dashboard_id, version?, against?, offset?}`, `platform_restore_dashboard_version` `{dashboard_id, version, note?}`, `platform_refresh_dashboard` `{dashboard_id}` and `platform_delete_dashboard` `{dashboard_id}`. Each is a manager's. In a chat the change of title or audience, going back and the delete ask for a confirmation, as a save does; someone who could not make the change is refused before anyone is asked. Approving a version is not a tool.
- **For a key or an agent three tools act without a screen** (`dashboard_maker_tools.py`): the draft is a check that tries each feed and stores nothing, the small change is saved as a new version, and a read adds how each feed is doing. The tile in the chat is a person's alone.
- While `DASHBOARDS_ENABLED` is off the twelve tools are not offered (`available`), and a call of one is refused with a sentence.
- **Reading the guide spends no calls** (15 Dec 2026). The chat stops a reply after eight calls to one tool, and every platform action goes through `platform_execute`. `platform_read_dashboard` is not counted (`consumers/chatbot/calls_counted.py`): the guide alone is five reads. The same read is never run twice in a reply, and the reply's limits of steps and cost still hold.
- **What Auto says it did** (15 Dec 2026). A done `platform_draft_dashboard` or `platform_change_dashboard` backs "added", "changed", "updated", "replaced", "removed" and "moved", and a draft or a tile in the chat backs "created" (`consumers/chatbot/claims_backed.py`). Neither backs "saved": a draft is on the screen, unsaved.

### An app's fields

What a maker needs to write a feed on a connected app is which parameters the action takes and where its figures are. The catalogue sync stores both for every action, in the row's metadata (`composio_actions_cache.metadata`, keys `input_parameters` and `output_parameters`); the columns `parameters` and `response_schema` are filled for few apps or none. The model reads them in one place, `ComposioActionCache.input_schema` and `output_schema`: the column when it describes something, else the metadata. A catalogue schema is followed through its references and alternatives within fixed bounds (`schema_walk.py`, `NODES_MAX`), so one that refers to itself or fans out ends. Until 16 Dec 2026 only the columns were read, so a maker was told that nearly every action named no fields.

The route, Auto's tool, a server key and the command line all get the same listing (`services/dashboards/feeds/action_fields.py`), which is paths to copy into a shape rather than a JSON Schema:

- `input`: `{name: {type, required?, what?, allowed?, from?, to?, default?, example?, fields?}}`.
- `output`: `rows`, each list's pointer with its rows' fields (`{"/rows": {"/dimensionValues/0/value": "text"}}`), `fields`, the pointers of the fields outside any list, and `fields_left_out`, how many more there are. Pointers start where a feed's shape reads: inside the app's own envelope (`{data, successful, error}`).

**A field that is not there is said** (`shapes/unread.py`, `feeds/unread_said.py`). A shape that asks an app's answer for a field no row holds used to run as a success with empty tiles. Now:

- The stored schema says the app has no such field: the run fails, on a trial and on the timer alike, with the closest names the schema does have.
- Otherwise (the schema names the field, or does not say): the run stands, and a trial, and the draft's check, carry a `note` that says which field was not in this answer.
- A field that is there in a form the shape cannot use (a sum of text, a day that is no date, a cell that holds an object) gives the note too, and the run stands.
- A list with no rows says nothing: there is nothing to compare.
- A server key and an agent get a note written from the schema alone (`declared_note`): which fields of the shape the app does not list. What was or was not in an answer could tell them how long a list is, and they are told no count.

Both sentences hold field names from the shape and the schema only, never a value from the app.

### A tile in the chat

The owner's decision (13 Dec 2026): Auto answers with ONE dashboard tile drawn in the chat with real figures, by the dashboards' own renderer; the card offers "Add to a dashboard" (an existing one or a new one), and the tile joins as an unsaved change the person then saves, never a silent save; the card is saved with the message, layout and feed definition only, never figures; workspace owners and admins only, as dashboards are.

- **What Auto writes.** `platform_show_dashboard_tile` takes the label (1 to 60 characters) and the feed, and optionally a chart's `kind` (a series, pairs or grid shape only), a `target` (above 0, a figure's shape only), `ring` (true or false, with a target only), a `currency` (three upper-case letters; not on a table shape) and the person's sentence. The guide's rules carry one sentence on it (`dashboard_guide.TILE_RULE`); the tile needs no other part of the guide.
- **How the server lays it out** (`one_tile.py`). The tile's id and the feed's key are the label as a key (lower-case letters, digits and underscores, at most 32; `t_` before a digit; `tile` when nothing is left or it would be `root`). The document is the root `Stack` with the one tile and the one feed, with no `width` and no data model. By the shape: a value, count, sum, avg, min or max is a `Stat` on `.../data/value` (and `change` with `compare`, `trend` on `.../data/trend` with `trend`), formatted as a whole number or the currency, or a `Progress` with the target as `of` (and `ring: true` when asked); a series is a `Chart` of the kind, any kind of one series of points (bar when left out; stacked bars or areas and bars and a line compare two or more series, so one tile refuses them); a pairs shape is a scatter; a grid shape a heatmap (when left out), stacked bars or stacked areas; a top is a `Table` of two columns, the last part of `by` in words and the agg (Count, Total, Average, Lowest, Highest); a table whose columns are keyed only `title`, `second`, `status` and `time` (and `title` among them) is a `List`; any other table is a `Table` of its columns in words, a `time`, `date` or `*_at` column as a datetime. A telemetry feed (`datasource`) is laid out from its shape's kind alone: a value is a `Stat` or `Progress` with no change or trend and a number format without fixed digits (a rate such as 0.03 a second is never shown as 0); a series is a line, area or bar `Chart` of `.../data/series/0/points` (a LogQL log query with a series shape is refused); a table is a `Table` of the query's known columns. A trial that answers more than one series is refused with the count; one that answers none is handed over, and Auto is told the tile is empty and to have the person check the metric name and labels.
- **The part** (the contract with the web chat): `{"type": "dashboard_card@1", "title", "described_as", "document"}`. `title` is 1 to 120 characters; `described_as` a text of at most 2,000 characters, or null; `document` the checked one-tile document (surface `dashboard_draft`). One card per reply, the last tile the turn showed, at most 16 KiB of compact JSON. The tool's answer carries it as `frontend_data.dashboard_card`; the turn's parts read it from there (`consumers/chatbot/turn_parts.py`) and check it again (`modules/tools/execution/dashboard_card.py`: one tile and one feed, no `dataModel` or `updateDataModel` anywhere, plain JSON with no NUL, under the cap), else it is dropped with a logged warning. It goes out live once on the `turn_parts` frame (never to a widget visitor) and is saved after the text part. The `tool-data` frame does not carry it, and the model reads the answer without it (`formatting/dashboard_draft.py`).
- **Checks.** Before the trial: the manager check, the draft's checks (`check_draft`: the catalogue, the feed, whether the workspace may have it now), the title and the sentence as a new dashboard's, and the card through the part's own check (`card_part`): a card the reply could not save (over 16 KiB, for a feed with long parameters or `where` tests) is refused with a sentence to narrow the feed or draft a dashboard, before any trial and before the model is told a tile is drawn. What is handed over is the part's own copy. Each time the card is drawn, its figures come from `POST /api/dashboards/draft`, which runs the draft's checks again as the person viewing. Chats are personal and workspace-scoped, so a saved card is only read in the workspace it was made in.
- **Cost.** The tool's trial and each read of a card's tool feed count against the workspace's `DASHBOARD_FEED_TRIES_PER_HOUR`, shared with trials and drafts; no new setting.


## The screens

Every screen calls the routes above through the app's one API client, and only a person's own browser draws the figures: nothing a screen draws is sent to Auto.

### The Dashboards page

**The page at rest (owner's decision, 12 Dec 2026).** The dashboards a person may open are sub-entries under Dashboards in the side menu, Studio's and the classic one, each going to its own page (`/dashboards/{id}`); a manager also gets "New dashboard" at the end. The sub-entries come from the list route, so they follow a save, a rename and a delete. `/dashboards` opens the first of them; there is no list of cards. With none saved, a manager gets a starting point drawn across the whole width with today's figures and one slim line, "This is a starting point.", with Save it, Edit it and "Describe a new dashboard"; anyone else is told that no dashboard has been shared yet.

"New dashboard" (`/dashboards/new`) gives a manager the box "What do you want to see?". Build (or Enter) sends the sentence to Auto in a chat; one line says what Auto is doing, with placeholder tiles under it. The draft Auto hands back (`platform_draft_dashboard`) takes the place of the list: a band with Discard and "Save this dashboard", a slim box that continues the same chat, Auto's closing words, and the draft's tiles with their figures. When no draft comes back, Auto's words are shown with the line that no draft was made.

The starting point drawn on a first visit is the first one offered (`GET /api/dashboards/starters`) whose apps are connected; Edit it opens its document as a draft, with the bar, and Save it saves it as it is. When none can be drawn, the starting points stand there as cards: one press opens a starting point's document as a draft, or hands its sentence to Auto, and saves nothing. A starting point that needs an app that is not connected says so and offers "Connect" with the app's name, which opens that app's page in Tools. With nothing connected, only the starting points that need no app are offered.

A dashboard Auto drafts in an ordinary chat comes as a card under the reply, "Dashboard draft", with "Open the draft". It is drawn for a manager only, and only while the workspace is the one the chat made it in; it holds no figure.

**A tile in the chat (owner's decision, 13 Dec 2026).** A tile Auto shows in an ordinary chat (`platform_show_dashboard_tile`) is drawn under the reply by the dashboards' own renderer, with its figures, in the web chat and in a theme's chat (the reply's cards). It is read from the reply's saved part (`dashboard_card@1`), so it is there again after a reload; the browser keeps a part only when it is one tile with one feed, within the part's limits, and drops any other.

- **When it reads its figures** (`card-reads.ts`, one rule): a card whose feed is a core or module read reads when it comes into view. A card that reads a connected app reads on view for 24 hours after the reply; after that it shows "Show the figures", and one press is one read. Figures are kept for 5 minutes; nothing reads on a timer or when the window gets focus, and a failed read is tried again only on "Try again".
- **Who sees it.** A workspace owner or admin while dashboards are on. Anyone else, or a workspace with dashboards off, gets one line saying so, and no route is called. A read-only chat draws none.
- **"Add to a dashboard".** The menu lists the dashboards that show a version, then "New dashboard". For a dashboard, the tile is added at the end of the change held for it, else of its shown version: its feed is reused when the dashboard already has the same one (blank thresholds, `null`, none or levels all null, count as none, and a null level as one left out), else the tile and the feed take free names; a `Stat` or `Progress` is a third wide, a `Chart`, `Table` or `List` a half. The result is held as that dashboard's unsaved change and the dashboard opens in editing, where the person saves it: nothing is saved by the card. When a draft is already held for another dashboard or a new one, it asks before replacing it. "New dashboard" holds the tile as a new draft, as "Open the draft" does.

`/dashboards/components` shows every component a dashboard may hold, the three of Wave 2b among them, with sample content and each state a tile can be in (on a `Stat` and a `Chart`, then on a `List` and a `Progress`), for a person who makes themes. Like `/dashboards`, it is the app's normal not-found while the workspace has dashboards off.

### The draft

A draft is held in the browser, for the workspace, until it is saved or discarded: it survives moving between the app's pages, and closing or reloading the tab while one is held asks first. Discarding or saving one while Auto is still working on it stops Auto's turn. It is never stored on the server. Its figures come from `POST /api/dashboards/draft`, so each of its tool feeds counts as a trial. Saving a new one makes the dashboard (`POST /api/dashboards`, marked as made by Auto when Auto drafted it); saving a change to an open one saves a version (`PUT /api/dashboards/{id}/version`) with an optional note. Either way the screen says whether the version is shown now or waits for another manager, and a refusal is the server's sentence, with the draft kept.

### An open dashboard

`/dashboards/{id}` draws the title and the tiles, across the whole width the page has. An id the server answers 404 for is the app's normal not-found. Beside the title, "⋯" says who made it, who can see it, and when it was refreshed, or that it is read as the page opens when it has no source from a connected app, and the sentence it was described with. The figures are read again every minute while the page is open (`GET /api/dashboards/{id}/data`). A manager whose dashboard's first version still waits sees that nothing is shown yet.

A manager also has Edit beside the title, and "⋯" also holds Refresh (for a dashboard with a source from a connected app; then not pressable for the seconds the server gives), History, who can see it, the components, and Delete, after its confirmation. Anyone else gets the words and no control. Edit turns on editing: the frames below and the "Tell Auto" bar. Done turns it off, asking first when something is not saved; saving a version or Discard turns it off too. Outside editing there is no bar, no chip and no answer card.

Each tile has a menu. "How this is made" opens a sheet: the tile's label, its source, what it asks for and what it shows (the server's `describe`), how often it refreshes, who can see it, who made it, and the line that the figure comes straight from its source and no AI model reads it. A manager's menu also has "Ask Auto about this tile", which turns editing on and attaches the tile to the "Tell Auto" bar, and Remove, which turns editing on with the tile removed. A tile whose source is not plainly working says so in a sentence, with at most one action for a manager (Refresh, Open Tools or Connect the app).

**Changing by saying.** While editing, the "Tell Auto" bar is pinned to the bottom of the page, with Auto's answer docked above it, never over the tiles. The sentence goes to Auto with the dashboard's title and id (and the labels of the tiles attached to the bar), never a figure. The change that comes back, or a tile removed from its menu, is drawn in place of the shown version as an unsaved change: the band ("Draft. Nothing is saved yet.", Discard, "Save this version") and each part that differs marked "Changed, not saved".

**Changing by hand.** Edit makes the open dashboard itself editable, as the Command Center's Customize does. It starts from the change held for this dashboard, else from the shown version, with any rows of an older dashboard taken apart by width (that alone is not a change). Each part sits where it is drawn, in a dashed frame: a drag handle, Ask Auto (which attaches the part to the "Tell Auto" bar, which stays under the editor), More and Remove on its left; its width (Quarter, Third, Half, 2/3, Full) and, on a chart, its kind on its right: a select of the fifteen kinds in four groups (Bars; Lines and areas; Parts of a whole; Spread and pattern), every kind offered, a kind the chart's data does not fit refused on the part with a sentence (see [More chart kinds](#more-chart-kinds)). A click on a tile's label, a section's title or a heading changes it where it stands (Enter keeps it, Escape does not). Dragging a part by its handle shows a line where it lands, before or after another part; dropped on a section's body it goes in at the end; a refused move says why on the part for a few seconds. On a dashboard narrower than 416 px there is no handle. More holds the rest: a figure's direction that is good (Up, Down, Neither), its trend line (Shown or Hidden, where its own feed has a trend; otherwise a line that says Ask Auto adds one), a table's rows shown, a figure's target, how a target's share is drawn (Bar or Ring), a paragraph's words, how often a source from a connected app refreshes (with how many tiles share that source), Move up and Move down; on a narrow screen it is a sheet from the bottom. "Add to this dashboard", at the end, adds a heading, a paragraph, a row of two, three or four, or a section. A tile's source is never changed by hand: More says what the tile shows, in the server's words, and that Ask Auto changes it. A sentence sent to the bar while editing leaves the editor, keeping the change made by hand as the unsaved change, and starts from it. An edit that cannot be made is refused with a sentence and changes nothing. From the first change the page shows the band, with the figures it already has (the draft route is not asked) and the changed parts marked. "Save this version" saves it with an optional note and, where approval is on, says another manager must approve it. Done drops the change, after asking when something was changed.

### The three of Wave 2b, drawn

- **A `List`** sits in a tile's frame with every state a `Table` has, in the `Table`'s words. Each row has its title, the second line quieter under it, the status as a small chip in words and the time at the row's end. A status whose word the `List`'s `tones` holds (trimmed, in any case, the whole word) is drawn in that tone's ink, by meaning as a `Stat`'s change is: `success` for good, the theme's warning ink for warn, `destructive` for bad. Any other status, and a status that is a number or true or false, keeps the neutral chip. The chip keeps its shape and edge, and the word is always written in full, so nothing rests on the colour (D22). A time written as a day ("2026-12-08") reads as the dashboards write a day, one written as a day and a time reads as they write a moment, and anything else as its text. `limit` and "Showing n of m" work as a `Table`'s do. A list written into the page with no items says there is nothing to show.
- **A `Progress`** sits in a tile's frame with every state a `Stat` has. It draws the figure (formatted as a `Stat`'s), "of" the target and the unit beside it, a bar (`role="progressbar"`, named in words such as "82 per cent") in the `primary` colour, and the share in figures under it, with "the target is set on the tile by a manager" when the page holds the target as a number. A share over 100 fills the bar and says the real share. With no figure, no target, or a target of zero or less, there is no bar, and a sentence says why.
- **A `Section`** is a `section` element named by its title, drawn as the dashboard's heading over a rule, with its parts under it as a `Stack` draws them. It does not fold on the open dashboard.
- **In the editor** a `List` changes as a `Table` does (its label, how many items it shows, how often its source refreshes, moved, removed), and has its "Status colours": a row for each word with its colour (Good, Needs attention or Bad) and a button that removes it, then a row that adds one; a word that shows nothing, a word already listed (in any case) and a thirteenth word are refused. "How this is made" for a `List` with `tones` says which words are marked and as what, and that the marks are part of the dashboard; a comparison of two versions says a list's "status colours" changed. A `Progress` changes as a `Stat` does, with a field for its target: a number typed is kept in the page as `of` (D21) and replaces a target bound to a source; anything that is not a number is refused. Neither is added by hand, as no tile is. "Add to this dashboard" adds a section with its title and one paragraph; a section's title is changed where it is drawn, and its More holds "Add to this section" (a heading, a paragraph or a row). A part is dragged into a section by dropping it on the section's body, and out by dropping it beside a part outside; Move up and Move down take a part into a section next to it and out of the top or the bottom of one; a section moves and is removed with everything in it, after a question that says how many tiles go with it. The editor never puts a section inside a section.

**A change that waits.** Where approval is on, the manager who saved a change sees that it waits, with its note and Compare. A manager the read says may approve it (`can_approve`) sees the note, who saved it and when, Compare, Refuse and Approve; the screen then says the outcome. Anyone else sees no notice. A dashboard with nothing shown yet gets the same notices.

**History.** History opens a sheet with every version, newest first: its number (the oldest is 1), its state, who saved it ("You" for the person reading), when, and its note. Compare is on the version that waits and on the version shown now when one was shown before it, the two comparisons the compare route answers. "Show this version again" is on a version the history marks as one that can be (`can_restore`), and asks first; the version is saved as a new version, with the same two outcomes as any save.

**What changed.** A comparison names both versions ("Version 4, waiting for approval, against version 3, shown now.") and says the changes under Sources, Changed, Added and Removed, "Nothing." under each group with none. "Show the two versions" draws each version's document from the one-version route. A stored version holds no figures, so its tiles show how it is laid out, not what it shows.

### How the browser draws a dashboard

A dashboard is drawn by the A2UI project's React renderer, `@a2ui/react` 0.17.0 (`components/a2ui/page-surface.tsx`). It is given the read's `messages` once and each `/data` message as it comes, as an `updateDataModel` for the same surface. The catalogue is core's: its id, A2UI protocol 1.0, a React implementation for each component (`lib/a2ui/implementations.tsx`) and no functions, so a page that calls one is refused and nothing in a page runs (`lib/a2ui/catalog.ts`). A frontend test holds the catalogue to `orchestrator/contracts/a2ui-pages-catalogue.json`. The library checks each message strictly (no unknown component, no missing root, no orphan, no dangling child); a message it refuses is never half drawn, and the page shows one sentence instead. The renderer needs a DOM, so it is loaded in the browser only, and a server render draws no tile.

**Chart kinds, drawn** (14 Dec 2026, `components/dashboards/tiles/chart-*.tsx`). Bars, lines and areas keep the marks they had; every new kind uses the same mark constants (`chart-marks.ts`). Colours are theme tokens by meaning only (`chart-colours.ts`): series and parts take `chart-1` to `chart-5` in order and are never cycled; what goes past the fifth folds into "Other (N more)" in the quiet ink. A pie, a donut and the parts of a whole draw at most five parts (a treemap 12, a funnel 8 stages), and every share is of the whole, Other included: the parts chart used to share out only the five it drew. A heatmap is `chart-1` at five alpha steps over the card, with its scale; a funnel's stages run from full `chart-1` down to a floor that stays readable, the first darkest. `colourEachBar` colours at most five bars, then draws one colour. A chart box is at least `CHART_HEIGHT` tall, so tiles side by side line up; bars across take 28 px a row, at most 12; a heatmap keeps the newest columns that fit, and says how many it shows. A chart that draws fewer of a telemetry feed's series than its query answered says "Showing 1 of 3 series" (when its kind has no note of its own), under the chart and under "Show the figures", whose table holds the drawn series only: a chat card is checked with one series at its trial, and the query may answer more later. It says so only when every series of the chart is bound to the tile's own feed; a chart with a series from another feed, or one written into the page, says nothing, since the count would not be that feed's. The server keeps at most 20 series of an answer (`_shape_prometheus_range` in `telemetry/adapters.py`, mirrored by `TELEMETRY_SERIES_MOST` in `chart-notes.ts`), so a list of 20 reads "Showing 1 of 20 or more series". A part of a whole (parts, pie, donut, treemap) or a funnel draws only values above zero: one that holds values at zero or below draws the rest and says under it how many it does not draw ("2 values at zero or below are not drawn: a part needs a value above zero"; a funnel past eight stages says its cut first), and "Show the figures" still lists every value, those not drawn last and with no share. A `Stat`'s trend is a small line in `chart-1` under the figure, its last point a dot; a ring is 88 px. Every kind has a text alternative, and "Show the figures" in the tile's menu swaps the chart for a table of its points in place.

## The menu, the page and its route

- Core's menu holds **Dashboards** (`id` `dashboards`, `href` `/dashboards`) straight after Command Center while `DASHBOARDS_ENABLED` is on, in every edition (`services/core_menu/entries.py`); off, it is not served.
- The browser adds the saved dashboards under it as sub-entries, and "New dashboard" for a manager, from the list route (`frontend/components/layout/nav-sub-entries/dashboard-entries.ts`); core's served menu does not hold them. A theme's own chrome, which reads the menu through the theme SDK, does not get them.
- `/dashboards` is a host-owned route (`services/themes/contract.py`): a theme cannot replace it.
- The page manifest has the key `dashboards` at `/dashboards`, listing eleven tools (`contracts/page-manifest.json`): not the tile tool, as the Dashboards page cannot draw a reply's card (Auto drafts there).

## Built differently from the PRD

- **A container's `children` is an array of `ComponentId` references, not A2UI's `ChildList`.** `ChildList` also admits a template, and a stored page lists its children by id. It stands for Wave 1. A2UI's guide for catalog authors says a list of children uses `ChildList`; the A2UI Python library recognises an array of `ComponentId` references as a child list as well (`catalog/reference_map.py`, "An array of ComponentId (or ChildList) refs declared directly"), so its integrity checks run. A page document is the same either way, so the catalog can change to `ChildList` later without touching a stored page. It is looked at again when the renderer for Studio is chosen.
- **An outline hides keys that look like data.** An object with a key that is not a field name's form becomes a count and the outline of one value. It stands: it is what keeps a name or an address used as a key away from a model.
- **`agent_reports` takes no parameters** as a named read: it always reads the most recent reports across the workspace. It stands.
- **A `List` may have no items** (PRD-300 US-230 says 1 to 50), as a `Table` may have no rows, and a `Section`'s title must show something, as a label does. PRD-300 §11 (Wave 2b) lists the rest.
