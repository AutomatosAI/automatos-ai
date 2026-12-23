# `lib/menu`: the served menu in the browser

Core serves one menu at `GET /api/menu` (`automatos-menu/v1`, built in `orchestrator/services/core_menu/`). This
folder reads it (`parse.ts`), keeps the last one per workspace on the device (`keep.ts`), holds it for every reader
(`store.ts`) and says which entry a path belongs to (`active.ts`). Studio's sidebar, the classic rail, the classic
phone menu and the theme SDK's `useCoreNav()` all read it; none keeps a list of its own.

## Sub-entries: `children` (PRD-291 §4.10)

An entry may carry `children`, its sub-entries, one level only:

```ts
interface MenuChild {
  readonly id: string                // '<entry id>/<slug>'
  readonly label: string
  readonly href: string              // a path inside the app
  readonly match: readonly string[]  // the prefixes it is active on, read by the entry's rule
}

interface MenuEntry {
  // ...the nine fields as before...
  readonly children?: readonly MenuChild[]  // absent when the entry has none; never an empty list
}
```

- The server adds the key only to an entry that has sub-entries, so every other entry is served as before and the
  schema name is unchanged. A sub-entry has no gate of its own; it is served with its entry.
- The parser holds each sub-entry to an entry's rules (non-empty id, string label, an internal `href`, `match` a list
  of internal paths). One bad sub-entry refuses the whole document, as one bad entry does. An empty list is read as
  none. A menu kept on the device before this field existed still reads.
- Modules have none: a module's section already has one entry per page in its menu, and its manifest has no field
  for sub-entries.

| Entry | Sub-entry id | Label | Address |
|---|---|---|---|
| `cmd` (Command Centre, PRD-292 §4.3) | `cmd/summary` | Summary | `/command-center` |
| | `cmd/board` | Board | `/command-center/board` |
| | `cmd/calendar` | Calendar | `/command-center/calendar` |
| | `cmd/activity` | Activity | `/command-center/activity` |
| | `cmd/watchlist` | Watchlist | `/command-center/watchlist` |
| | `cmd/questions` | Questions | `/command-center/questions` |
| | `cmd/governance` | Governance | `/command-center/governance` |
| `agents` (Agent Management) | `agents/roster` | Roster | `/agents` |
| | `agents/org-chart` | Org Chart | `/agents/org-chart` |
| | `agents/skills` | Skills | `/agents/skills` |
| `kb` (Knowledge Base) | `kb/documents` | Documents | `/documents` |
| | `kb/database` | Database | `/documents/database` |
| | `kb/codegraph` | CodeGraph | `/documents/codegraph` |
| | `kb/knowledge-graph` | Knowledge Graph | `/documents/knowledge-graph` |
| | `kb/memory` | Memory | `/documents/memory` |

Each sub-entry's `match` is its own address. The three entries keep their own `href` and `match` (`/command-center`
and `/activity`, `/agents`, `/documents`).

## Counts beside sub-entries (PRD-292 §4.4)

Core's own menus (Studio's sidebar and its rail's small menu, the classic rail expanded and folded, the classic phone
menu) draw a count beside three of Command Centre's sub-entries. It is a core decoration keyed by sub-entry id, not a
field of the served menu: the document and the theme SDK carry no count, so themes show none.

| Sub-entry id | Counts | Read by |
|---|---|---|
| `cmd/summary` | the Needs-you total, the number Summary's Needs you list counts | `useNeedsYou()` `.total` |
| `cmd/questions` | the open questions | `useQuestions()` `.grants.length` |
| `cmd/watchlist` | the live watches | `useWatches()` `.total` |

- The same hooks the page reads, so the menu and the page share one cached response. Zero, loading or a failed read
  draws nothing. Board has no count: the Needs-you total is not Board's.
- The count is a small muted pill after the label, in each menu's look (`SubEntryLook.count`); the link's name says it
  in words ("Summary, 16 waiting").
- The reads run only while Command Centre's sub-entries are on screen: its group open in an open menu, or its small
  menu open on a folded rail. Elsewhere nothing is read. The open questions are read only for a workspace role that
  can answer them (owner, admin, editor); for anyone else Questions has no count.
- The code: `components/layout/nav-sub-entries/counts.ts` (the ids and the rules), `use-sub-entry-counts.ts` (the
  hook), `sub-entry-counts.tsx` (where the reads run, and the pill).

## The menu's names everywhere (`pages.ts`, PRD-315 8.1 and 8.2)

`menuPages(menu)` is the menu as one flat list: each entry, its sub-entries, and the few pages inside an entry that are
a tab or an address of their own (`PAGES_OFF_THE_MENU`: Playbooks, Missions, Blogs, Templates, Explorer). ⌘K searches
it (`hooks/use-global-search.ts`), so a page is found once it is in the menu, under the name the menu gives it, and a
page the person is not served is never listed. `menuPageName(menu, pathname, tab)` is the name of one address, which
the browser tab says (`lib/page-title.ts`, `components/layout/page-title.tsx`).

## Which one is active (`active.ts`)

```ts
resolveActiveEntryId(menu: MenuDocument, pathname: string): string | null      // unchanged
resolveActiveChildId(menu: MenuDocument, pathname: string): string | null
activeMenuIds(menu: MenuDocument, pathname: string): { entryId: string | null; childId: string | null }
```

`resolveActiveChildId` looks only inside the active entry and takes the sub-entry whose `match` is the longest prefix
of the path, by the same rule as entries (equal, or past it at a `/`). Null when the entry has no sub-entries or none
matches. So `/agents`, `/agents/new` and `/agents/12` give `agents/roster`, `/agents/org-chart` gives
`agents/org-chart`, `/documents` gives `kb/documents`.

The entry is drawn as holding the active page (no fill); the sub-entry is the active page (the fill,
`aria-current="page"`).

```ts
const childId = resolveActiveChildId(menu, '/documents/database') // 'kb/database'
```

A sidebar takes both at once:

```tsx
const { entryId, childId } = activeMenuIds(menu, pathname)
const entryIsPage = entry.id === entryId && childId === null   // the fill on the entry itself
const entryHoldsPage = entry.id === entryId && childId !== null // open it; no fill
const childIsPage = (child: MenuChild) => child.id === childId  // the fill on the sub-entry
```

## Does the chrome on screen draw sub-entries? (`useSubEntriesDrawn`)

```ts
import { useSubEntriesDrawn } from '@/components/theme-host/use-sub-entries-drawn'
const drawn: boolean = useSubEntriesDrawn()
```

A page that has a sub-entry for each of its tabs leaves out its own tab row when this is true, and keeps it when it is
false. Call it from a component that `MainLayout` draws (the page body).

It asks the same rule `MainLayout` and the frame slot draw by, so it cannot disagree with what is on screen.
A theme's frame is on screen when the theme host has an active frame (not loading, failed or in safe mode) and
either the window is at least the theme's minimum width or the Studio desktop shell applies (Studio's style, which
every installed theme has, at 1024 px and wider). So a theme whose minimum width is 1280 px has its frame on screen
in a window of 1100 px.

- True where the core's own chrome is drawn: no theme, a phone or tablet below 1024 px (and below the theme's
  minimum width), a theme whose frame failed, safe mode.
- Under a theme's frame, true only when the theme's `engines.sdk` range starts at 1.8.0 or later; otherwise false,
  so the page keeps its tab row and stays reachable. That includes the window between 1024 px and the theme's
  minimum width.
- While nothing is drawn yet (the width or the theme is not known, or the host is loading the theme) it gives the
  frame's answer. `MainLayout` draws no page body in that state, so a body never sees a row appear and then go.

The rules are pure. `lib/theme-host/chrome-on-screen.ts` says which chrome is on screen: `shellMount(layout,
studioDesktop)` is `MainLayout`'s choice, `frameSlotDraws(host)` the frame slot's, and `chromeOnScreen(layout,
studioDesktop, host)` the two together. `lib/theme-host/sub-entries.ts` holds `SUB_ENTRIES_SDK = '1.8.0'` and
`subEntriesDrawn(chrome, sdkRange)`.

## The theme SDK (1.8.0)

- `CoreNavItem.children?: readonly CoreNavChild[]`, where `CoreNavChild` is `{ id, label, href }` (no `match`).
- `resolveActiveNavChildId(pathname): string | null`, beside `resolveActiveNavId`, backed by `resolveActiveChildId`.

A frame built for SDK 1.8.0 or later draws each item's `children` under it and marks the one
`resolveActiveNavChildId` names. A theme that asks for an earlier range still loads, and the pages keep their tab rows
under its frame.
