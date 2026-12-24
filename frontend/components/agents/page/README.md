# The agent page

PRD-291. One page shows, edits and creates an agent, in both styles and at every width. This file is the
contract for the code that fills its tabs and its head. The shell (the list, the head, the tab row, the
cannot-run band, Save and the leave question) is built; each tab is its own component in `tabs/`.

## Addresses

`lib/agents/agent-address.ts`:

| Export | What it is |
|---|---|
| `AGENT_PAGE_TABS` | `['general', 'persona', 'capabilities', 'model', 'tools', 'heartbeat', 'activity']` |
| `type AgentPageTab` | one of those |
| `DEFAULT_AGENT_TAB` | `'general'` |
| `agentHref(id: number \| string, tab?: AgentPageTab): string` | `/agents/12`, `/agents/12/heartbeat` (General has no tab segment) |
| `ROSTER_HREF`, `NEW_AGENT_HREF` | `/agents`, `/agents/new` |
| `parseAgentId(segment): number \| null` | the agent's number, or null (the page says the agent does not exist) |
| `parseAgentTab(segments): AgentPageTab` | the tab; anything unknown is General |
| `agentSegmentOf(pathname): string \| null` | the agent segment of a path under `/agents/` |
| `isAgentPageTab(value)` | type guard |
| `legacyAgentHref(searchParams): string \| null` | where an old `/agents?agent=<id>[&panel=reports][&tab=heartbeat]` or `?agent_id=<id>` link goes; `app/agents/page.tsx` replaces the address with it |

The page is drawn by `app/agents/[agentId]/layout.tsx`, not by the tab's page, so it stays mounted while
the person moves between tabs. Another agent is another segment: the page starts afresh for it.

## Where things are

```
agent-page.tsx            AgentPage (the open agent), NewAgentPage; the mounting of the tabs
agent-page-frame.tsx      the frame both addresses share: AgentDraftProvider, AgentLeaveGuard, the list, the switcher
agent-draft.tsx           the shared draft and leave guard with the agent's tabs, rule and words
agent-page-context.tsx    AgentPageProvider, useAgentPage()
agent-page-types.ts       PageAgent, asPageAgent(), asPageAgents()
agent-page-copy.ts        the shell's own words (AGENT_TAB_LABELS, …); the generic ones are shared
agent-page-states.tsx     loading, not found, failed
agent-head.tsx            the head (StatusPill is exported for reuse)
agent-head-actions.tsx    AgentStatusControl, AgentHeadActions; their parts are in head-actions/
agent-tab-row.tsx         the tab row and its unsaved marks
agent-list*.tsx/.ts       the list, its rows, its pure search and order
agent-switcher.tsx        the list at 768 to 1279 (a switcher) and below 768 (a back arrow)
cannot-run-band.tsx       the band; cannot-run-model.ts holds the reasons, the fixes and the status word
use-agent-page-data.ts    the reads (existing hooks only)
draft/                    the settings part (General, Model and Tools)
category-icon.tsx         a category's icon, for General's Category list and the New agent form's tiles
tabs/                     one file per tab (`<id>-tab.tsx`, its parts in `<id>/`), and tab-registry.ts
new-agent-form.tsx        NewAgentForm; its parts are in new-agent/
```

The generic parts the page is built on live in `components/shared/page/` (PRD-293 US-401), for any page:

```
columns.tsx               how a tab is laid out: TAB_BODY_CLASS, TabBody, TabColumns, TabPair, TileGrid, READABLE_CLASS
page-parts.tsx            SECTION_HEADING, ReadOnlyValue (a viewer's value), LoadFailed (a read with Retry)
page-copy.ts              the shared words (Save, Discard, the leave question, read-only, Retry, joinWords, …)
read-only-line.tsx        ReadOnlyLine ("You have read-only access.")
draft/                    the registry, the Save bar, the leave guard and its decision
```

## Laying out a tab

PRD-291 §4.9a (D30). The shell draws every tab in one box, `TAB_BODY_CLASS`: the page's padding, as wide as
the area beside the agent list, up to 1,600 pixels. Inside it a tab arranges itself with the parts in
`components/shared/page/columns.tsx`. The rules:

- **Main and side, from the tab's own width.** What the person edits is in the main column; what they read or
  do once (facts, the last result, Share, Delete) is in the side column. The two sit side by side when the tab
  has room for both and stack when it has not. The sidebar may be open or closed and the agent list shown or
  hidden, so the window's width says nothing about the tab's.
- **No viewport breakpoint classes inside a tab's body** (`sm:`, `md:`, `lg:`, `xl:`, `2xl:`) to arrange
  columns or grids: a `sm:grid-cols-3` inside a 22rem side column is three crushed columns. Use these parts,
  `flex-wrap`, or an auto-fit / auto-fill grid.
- **A paragraph or a hint keeps to `READABLE_CLASS`,** however wide its column.
- **Stacked order is document order:** main first, then side, each in today's order. Nothing uses CSS `order`.
- **No width cap of a tab's own.** The tab body has one; a tab adds none. Two caps exist: a main drawn alone
  (`side={null}`) is at most 48rem, and Persona's custom prompt is at most 60rem.
- These parts draw no colour; colour stays with the sections, by the semantic tokens.

```ts
import { READABLE_CLASS, TabColumns, TabPair, TileGrid } from '@/components/shared/page/columns'
```

| Export | What it is |
|---|---|
| `TAB_BODY_CLASS` | The box every tab is drawn in. The shell's (open agent, New agent form, loading); a tab never uses it. |
| `TabBody({ children, padding?, className?, testId? })` | That box as a component. `padding` (a CSS length) replaces the agent page's padding. |
| `TabColumns({ main, side, sideAt?, sideWidth?, sideBasis?, gap?, cardGap?, testId? })` | The main and side columns. `side={null}` when the tab has nothing for the side: the main alone, up to 48rem, with no side area, and the main stays mounted. Test ids: container `tab-columns` (or `testId`), areas `tab-main` and `tab-side` (absent with `side={null}`). |
| `TabPair({ children, of?, testId? })` | Two or more equal areas side by side, stacked otherwise. `of="section"` (default): each at least 26rem. `of="field"`: two fields of one form, each at least 15rem. Test id `tab-pair`. |
| `TileGrid({ children, tile?, as?, className?, testId? })` | Tiles that fill the width: as many equal columns as fit at the tile's minimum. Test id `tile-grid`. |
| `READABLE_CLASS` | `max-w-prose` (65 characters): put it on a paragraph or a hint, not on a text field (a field fills its column). |

Types: `TabColumnsProps`, `TabPairProps`, `TileGridProps`, `TabSideWidth` (`'narrow' \| 'wide'`), `TileSize`
(`'xsmall' \| 'small' \| 'medium' \| 'large'`).

**`TabColumns`.** Pass the sections themselves (a fragment), not one wrapper around them: each column stacks
what it is given with the tab's section gap (`gap-10`), the same gap as between the two columns when they
stack. `sideAt` is `'end'` by default (main on the left and first; stacked, main on top) or `'start'` (side on
the left and first; stacked, side on top). `sideWidth` is `'narrow'` by default (a 22rem side, for facts and
actions) or `'wide'` (28rem, for rows with a description and a switch).

**Sizes of a page's own.** The defaults are the agent page's. Another page passes CSS lengths: `sideBasis`
(the side's basis, replacing `sideWidth`), `gap` (between the columns, across and stacked) and `cardGap`
(between the cards inside each column; `gap` when left out). The main still keeps 55% of the container and the
side still wraps under it below that.

```tsx
<TabColumns
  main={<AboutFields canEdit={canEdit} />}
  side={<><FactsSection agent={agent} />{canEdit && <DeleteSection />}</>}
/>
```

**Nothing for the side.** Pass `side={null}` when a tab has nothing for the side at the moment (the Model tab's
notices; a heartbeat that is off and has never run). The same container is drawn with only the main area, held
to a card's width (`max-w-[48rem]`), and no `tab-side` element. Do not branch between `TabColumns` and another
wrapper, or the main remounts: its typed text, its focus and its reads are lost each time the side comes or
goes. Always render `TabColumns` in the same place and change only `side`.

```tsx
<TabColumns main={<MainCard />} side={hasSide ? <SideCard /> : null} />
```

How it decides, for reading the result in a browser: the main never takes less than 55% of the tab, so the
columns stand side by side from a tab about 870 pixels wide (narrow side) or 1,085 (wide side), counted inside
the tab body's padding. Below that the side wraps under the main and takes the full width. Neither column sizes
itself from its content, so a long word or a wide table inside cannot push the columns apart; give such content
`min-w-0` / `break-words` / `overflow-x-auto` inside its section.

**`TabPair`.** Use it for two sections of the same weight that read well beside each other (Activity's Recent
activity and Reports; Asks and Replies in rooms). Each child is one area. The pair stands side by side from a
tab about 865 pixels wide and stacks, in document order, below. Its gap is `gap-8` for sections and `gap-5` with `of="field"`.

**`TileGrid`.** Use it for a list of like things: personas, apps, skills, a row of numbers. `tile` is the
smallest a tile may be: `'xsmall'` 10rem (a picker of short labels inside a side column), `'small'` 15rem (a number, a short chip), `'medium'` 20rem (the default: a card with a
name and a line), `'large'` 24rem (a card with a description and controls). The grid fills its width with as
many equal columns as fit, and one column when the area is narrower than a tile. `as="ul"` when the children
are `<li>`; `className` is merged (so `gap-4` replaces the default `gap-3`). A tile's own content should carry
`min-w-0` where it holds long text, so it truncates or wraps inside the tile.

### Which sections go where (§4.9a)

| Tab | Main | Side |
|---|---|---|
| General | Name, job title, description, category, tags | Facts; Share to Marketplace; Rooms; Delete |
| Persona | The way of choosing across the top; the agent's persona, then the others in a card, as tiles; a custom persona's text at a readable width | none |
| Capabilities | Skills, in columns, with a filter (D31) | Plugins from the Marketplace, on the left |
| Model | The model and the thinking level; where it runs, a session's folder, the profiles | The five settings, or a session's tools |
| Tools | The agent's apps as tiles that fill the width, then the other apps, the modules and the telemetry sources | none |
| Heartbeat | The schedule, where it reports, what it is asked | The last result and Run now |
| Activity | The numbers in one row; Recent activity beside Reports; Asks beside Replies in rooms | none |
| New agent | The fields | The category and, where session mode is on, the runtime |

"On the left" (the plugins) is `sideAt="start"`. A tab with no side column draws no `TabColumns`: it uses
`TabPair` and `TileGrid` directly. Every field, switch and action is kept (D6): only where it sits changes.

### What is open and what is folded (PRD-315 6.4, 6.5)

Persona, Capabilities and Tools show what the agent has first; the rest is in a closed card with a count. Model
keeps the model and the thinking level open; each other choice is a closed card whose line says its value. The
cards are the shared ones (`components/shared/fold/`): `SettingsCard`, `useCardState`, `OpenCloseAll`, `ShowMore`.

| Tab | Always open | Cards that start closed | Kept in this browser as |
|---|---|---|---|
| Persona | The way of choosing, the agent's persona, the custom text | Other personas | `agent.persona` |
| Capabilities | The skills and plugins that are on | Other skills, Other plugins | `agent.capabilities` |
| Model | Model and Thinking (a session's CLI and model) | Runtime, Workspace folder, Profiles, Temperature, Max output tokens, Advanced, What a session can use | `agent.model` |
| Tools | The apps the agent has, and the connected ones added in this visit | Other connected apps, Modules, Telemetry Datasources | `agent.tools` |

- **What the agent has is what was last saved.** A row switched on or off keeps its place until Save, so nothing
  moves under the person's hand.
- **A filter searches every row,** and a match inside a closed card is shown.
- **A closed card keeps its fields mounted** and says "Unsaved" when it holds an edit.
- **A warning is never hidden.** The session tools start open when a session cannot use something or the read
  failed; a folder the host refuses is said on the closed card.
- **Open all and Close all** are drawn when a tab has more than one card.

## A tab

A tab is the default export of `tabs/<id>-tab.tsx`, registered in `tabs/tab-registry.ts`
(`AGENT_TAB_COMPONENTS`). It receives one prop:

```ts
export interface AgentTabProps {
  readonly active: boolean   // true while this tab is the open one
}
```

**Mounting rule.** A tab's component is mounted the first time the person opens the tab and then stays
mounted, hidden, while another tab is open, until the page shows another agent. So a tab may keep its own
state (a form, a filter, an expanded row) across tab switches without losing it. A tab that was never
opened is not mounted and has no unsaved changes. A hidden tab may pause a poll while `active` is false.

Each tab stays under 400 lines; its helpers are files in `tabs/<id>/` beside it.

## Reading the agent: `useAgentPage()`

```ts
import { useAgentPage } from '../agent-page-context'

interface AgentPageContextValue {
  readonly agentId: number
  readonly agent: PageAgent              // agent-page-types.ts; `raw` holds the whole API record
  readonly canEdit: boolean              // false for a workspace viewer
  readonly tab: AgentPageTab             // the tab the address names
  readonly cannotRun: readonly CannotRunReason[]
  readonly status: AgentStatusView       // { word: 'Active' | 'Paused' | 'Error', tone }
  refetch(): void                        // reads the agent and its model_config again
  navigate(href: string): void           // the guarded navigation (see Links)
}
```

`agent` is `GET /api/agents/{id}` (read by `useAgent` each time the page is opened, when the agents are
invalidated, on `refetch()`, and when the window regains focus with a stale one; it is not polled), checked by
`asPageAgent`, with the list's `unavailable` sentence added. After a tab saves through a call of its own, call `refetch()` or let the
mutation's own invalidation do it.

**Read-only.** `canEdit` is the workspace's `canEdit` (`components/workspace-provider.tsx`, PRD-195): false
when the person's workspace role is `viewer`. A viewer opens every tab and changes nothing: fields read as
text, switches read On or Off, and there is no Save, status control, Pin, Share or Delete. The shell already
hides Save and the bar and shows "You have read-only access."; each tab draws its own fields read-only.

```tsx
const { canEdit } = useAgentPage()
return canEdit ? <Input value={value} onChange={…} /> : <ReadOnlyValue label={label} value={value} />   // @/components/shared/page/page-parts
```

## The settings shared by General, Model and Tools: `useSettingsDraft()`

General, Model and Tools write one payload, so their fields live in one page-level form, saved as one part
by the page's Save (the agent's update, `PUT /api/agents/{id}`, then its model_config,
`PUT /api/agents/{id}/model-config`, each only when one of its fields changed). Do not save these fields
from a tab.

```ts
import { useSettingsDraft } from '../draft/settings-draft'

interface SettingsForm {
  readonly name: string
  readonly description: string
  readonly job_title: string
  readonly tags: readonly string[]
  readonly agent_type: string                 // the category id (AGENT_CATEGORIES); Save maps it to the stored type
  readonly model_config: AgentModelConfig     // { provider, model_id, temperature, max_tokens, top_p, frequency_penalty, presence_penalty, … }
  readonly assigned_tools: readonly number[]  // the Tools picker's ticked ids
  readonly runtime_fields: RuntimeFields      // components/agents/runtime-section.tsx
}

interface SettingsDraft {
  readonly form: SettingsForm                 // as the person has it now
  readonly saved: SettingsForm                // as last loaded or saved
  readonly dirtyFields: readonly SettingsField[]  // keyof SettingsForm, to mark a field "Changed"
  readonly dirtyTabs: readonly AgentPageTab[]
  setField<K extends SettingsField>(key: K, value: SettingsForm[K]): void
  setRuntimeField<K extends keyof RuntimeFields>(key: K, value: RuntimeFields[K]): void   // the Model tab's runtime and session fields
  setModelConfig(key: string, value: unknown): void                                      // AgentModelField's onFieldChange
  updateToolIds: ToolIdsUpdate                                                           // AgentToolsPicker's onChange
}
```

Which tab each field marks is `SETTINGS_FIELD_TABS` (`draft/settings-draft-model.ts`): name, description,
job title, tags and category mark General; `model_config` and `runtime_fields` mark Model;
`assigned_tools` marks Tools. A field changed back to its saved value is no longer dirty.

```tsx
const { form, setField, setRuntimeField, setModelConfig } = useSettingsDraft()
<Input value={form.job_title} onChange={(e) => setField('job_title', e.target.value)} />
<RuntimeChoice value={form.runtime_fields.runtime} onChange={(runtime) => setRuntimeField('runtime', runtime)} canEdit={canEdit} />
<ApiModelShape config={form.model_config} canEdit={canEdit} onChange={setModelConfig} />   // AgentModelField
```

A blank name is refused by Save ("Agent name is required"); General should also say so beside the field.
The values nothing reads (priority level, auto start, resource limits, logging level and the rest of the old
Resources tab) are not in the form and are never sent.

## A tab's own part: `useDraftPart()`

A tab that saves through its own calls (Persona, Capabilities, Heartbeat) registers a part. The page's one Save runs every
dirty part, one after another, does not stop at a failure, leaves a failed part dirty, and names it:
"Persona was not saved." (with the server's own sentence when it refused the change, a 4xx).

```ts
import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import { DraftRefusal } from '@/components/shared/page/draft/draft-model'

interface DraftPart {
  readonly id: string                                   // unique on the page
  readonly area: string | readonly string[]             // the tab(s) its changes are on; a list for a part spanning tabs
  readonly label: string                                // named in "<label> was not saved."
  readonly dirty: boolean
  save(): Promise<void>       // reject when it failed; on success, make `dirty` false
  discard(): void             // back to what was last loaded or saved
}
```

```tsx
const [saved, setSaved] = useState(loaded)
const [draft, setDraft] = useState(loaded)
useDraftPart({
  id: 'persona', area: 'persona', label: 'Persona',
  dirty: !samePersona(draft, saved),
  save: async () => {
    if (draft.mode === 'custom' && !draft.prompt.trim()) throw new DraftRefusal('A custom persona needs a prompt')
    await apiClient.request(`/api/agents/${agentId}/persona`, { method: 'PUT', body: payloadOf(draft) })
    setSaved(draft)
  },
  discard: () => setDraft(saved),
})
```

Register the part only once the tab's own read has answered (a part that cannot load must not save
defaults over the agent's settings).

Capabilities registers two parts, one for each list, so a save that fails names the list it failed for. Its
plugins are saved first and the agent's skills read again before the skills are saved, because turning a plugin
on also attaches the skills it brings (`tabs/capabilities/use-capabilities.ts`). A skills save sends the added
skills in one call and each removed skill in its own; the ones that fail stay switched, for the next Save.

`useDraft()` reads the page as a whole: `{ dirty, dirtyAreas, dirtyLabels, saving, failure,
saveAll(): Promise<boolean>, discardAll() }`. On the agent page the areas are its tabs (`AGENT_DRAFT_AREAS`,
`agent-draft.tsx`): `dirtyAreas` are tab ids, `dirtyLabels` their names.

## Links

Use an ordinary link for a move the person clicks: every in-app link on the page and in the app's chrome is
guarded already. With unsaved changes, a link that leaves this agent asks once (Save, Discard or Stay);
a link to another of this agent's tabs never asks.

```tsx
import Link from 'next/link'
import { agentHref } from '@/lib/agents/agent-address'
<Link href={agentHref(agentId, 'heartbeat')}>Open Heartbeat</Link>
```

For a move made from code, use `navigate(href)` from `useAgentPage()` (or `useLeaveNavigate()` outside an
open agent), never `router.push`, so the question is asked:

```ts
const { navigate } = useAgentPage()
onDeleted = () => navigate(ROSTER_HREF)
```

The browser's Back button and closing or reloading the tab are guarded too.

## The head's controls: `agent-head-actions.tsx`

Two components, both without props; they read `useAgentPage()`.

| Export | Placed | Holds |
|---|---|---|
| `AgentStatusControl()` | beside the name, only when `canEdit` (a viewer gets the head's read-only `StatusPill`) | the status, offering Active and Paused (D9) |
| `AgentHeadActions()` | on the right, before Save | Chat (`/chat?agent=<id>`); Pin to Chat or Unpin from Chat, for an editor |

Save is the head's own. The status word comes from `status` (Error while the agent cannot run).

## The New agent form: `new-agent-form.tsx`

```ts
export interface NewAgentFormProps {
  readonly canEdit: boolean   // false for a viewer
}
export function NewAgentForm(props: NewAgentFormProps): JSX.Element
```

It is drawn at `/agents/new` in place of the open agent, inside the page's `DraftProvider` and `LeaveGuard`
but outside any open agent: `useDraftPart` and `useLeaveNavigate` work, `useAgentPage` and
`useSettingsDraft` do not. After creating, send the person to `agentHref(newId)` with `useLeaveNavigate()`
(once the form's own part is clean, so nothing is asked).

## Why an agent cannot run

`cannotRun` carries both reads: today's (the list's `unavailable`, the AI credit or the CLI host) and
PRD-287 §4.7's (`GET /api/models/agents/cannot-run`). Each reason is `{ source, code, message, fixes }`; the
band under the head draws them on every tab. A tab that needs to know only whether the agent can run reads
`cannotRun.length > 0` or `status.tone === 'error'`.
