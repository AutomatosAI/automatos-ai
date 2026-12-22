/**
 * PRD-292 §4.1 (US-101, US-102) — the Command Center's seven sections and their addresses. Summary is the page
 * itself, `/command-center`; each other section is `/command-center/<section>`, the address the menu's sub-entries
 * point at (`orchestrator/services/core_menu/entries.py`). Both styles read their section from the address; nothing
 * holds it in state.
 *
 * The sections were tabs read from `?tab=`. Those links are stored (rows, notifications, chat) and live on in
 * phones and browsers, so an old link is replaced with its section's address before anything is drawn
 * (`legacyCommandCenterHref`), for good. Every link the frontend builds into a section is built here
 * (`commandCenterHref`).
 */

/** What the menu calls the page the sections are in: each section's head says it over its own name (PRD-315 8.1). */
export const COMMAND_CENTER_NAME = 'Command Center'

/** The page, which is also the Summary section. */
export const COMMAND_CENTER_HREF = '/command-center'

/** The sections, in the order the page and the menu list them (PRD-292 D1: the same seven in both styles). */
export const COMMAND_CENTER_SECTIONS = [
  'summary', 'board', 'calendar', 'activity', 'watchlist', 'questions', 'governance',
] as const

export type CommandCenterSection = (typeof COMMAND_CENTER_SECTIONS)[number]

/** The section `/command-center` shows, and the one an unknown address ends on. */
export const DEFAULT_COMMAND_CENTER_SECTION: CommandCenterSection = 'summary'

export const COMMAND_CENTER_SECTION_LABELS: Readonly<Record<CommandCenterSection, string>> = Object.freeze({
  summary: 'Summary',
  board: 'Board',
  calendar: 'Calendar',
  activity: 'Activity',
  watchlist: 'Watchlist',
  questions: 'Questions',
  governance: 'Governance',
})

/** The query parameter old links named their tab by. */
export const LEGACY_TAB_PARAM = 'tab'
/** An old parameter nothing reads (`?tab=board&agent_id=`): an old link loses it with its `tab`. */
const LEGACY_AGENT_PARAM = 'agent_id'
/** Classic's old Feed and History tabs: their stream is the Activity section now (PRD-292 D1). */
const LEGACY_ACTIVITY_TABS: readonly string[] = ['feed', 'history']

/** An old link to one Playbook run: `?openExecution=<run id>&recipeId=<playbook id>`. */
export const OPEN_EXECUTION_PARAM = 'openExecution'
export const RECIPE_ID_PARAM = 'recipeId'
/** The live run viewer a Playbook run opens in (app/activity/execution/page.tsx), as an activity row opens it. */
export const EXECUTION_VIEWER_HREF = '/activity/execution'

const QUERY_OR_HASH = /[?#]/
const TRAILING_SLASHES = /\/+$/
const UNDER_THE_PAGE = `${COMMAND_CENTER_HREF}/`

type QueryValue = string | number | null | undefined
type ReadableParams = Pick<URLSearchParams, 'get' | 'toString'>

function isSection(value: string): value is CommandCenterSection {
  return (COMMAND_CENTER_SECTIONS as readonly string[]).includes(value)
}

/** The section's address: `/command-center` for Summary, `/command-center/<section>` for the others. */
export function sectionHref(section: CommandCenterSection): string {
  return section === DEFAULT_COMMAND_CENTER_SECTION ? COMMAND_CENTER_HREF : `${UNDER_THE_PAGE}${section}`
}

/** `path?query`, or the path alone when the query is empty. */
function withQuery(path: string, params: URLSearchParams): string {
  const query = params.toString()
  return query ? `${path}?${query}` : path
}

/**
 * A link into a section, with the parameters it carries (`commandCenterHref('board', { task_id: 42 })` is
 * `/command-center/board?task_id=42`). A null or undefined value is left out.
 */
export function commandCenterHref(section: CommandCenterSection, params: Readonly<Record<string, QueryValue>> = {}): string {
  const query = new URLSearchParams()
  Object.entries(params).forEach(([name, value]) => {
    if (value !== null && value !== undefined) query.set(name, String(value))
  })
  return withQuery(sectionHref(section), query)
}

/** Where the address stands: the section it shows, and whether it must be replaced with `/command-center`. */
export interface SectionOfPath {
  readonly section: CommandCenterSection
  readonly replace: boolean
}

/**
 * The section a pathname shows. `/command-center` is Summary; `/command-center/<section>` is that section (a query,
 * a hash and a trailing slash are ignored). Any other address under `/command-center` (an unknown section, a deeper
 * path, `/command-center/summary`) shows Summary and must be replaced, so the page is never the 404 and the address
 * never lies. A path outside the page shows Summary and is left alone.
 */
export function sectionFromPath(pathname: string | null | undefined): SectionOfPath {
  const path = (pathname ?? '').split(QUERY_OR_HASH)[0].replace(TRAILING_SLASHES, '')
  if (!path.startsWith(UNDER_THE_PAGE)) return { section: DEFAULT_COMMAND_CENTER_SECTION, replace: false }
  const segment = path.slice(UNDER_THE_PAGE.length)
  if (isSection(segment) && segment !== DEFAULT_COMMAND_CENTER_SECTION) return { section: segment, replace: false }
  return { section: DEFAULT_COMMAND_CENTER_SECTION, replace: true }
}

/**
 * Where an address that names no section goes (`/command-center/nowhere`, `/command-center/summary`), its query kept
 * (`?task_id=3`, `?suggestion=…`), or null when the address stands.
 */
export function unknownSectionHref(pathname: string | null | undefined, params: ReadableParams | null | undefined): string | null {
  if (!sectionFromPath(pathname).replace) return null
  return withQuery(COMMAND_CENTER_HREF, new URLSearchParams(params?.toString() ?? ''))
}

/** The section an old `?tab=` value named: a section, Feed or History (Activity), else Summary. */
function sectionOfLegacyTab(tab: string): CommandCenterSection {
  if (isSection(tab)) return tab
  return LEGACY_ACTIVITY_TABS.includes(tab) ? 'activity' : DEFAULT_COMMAND_CENTER_SECTION
}

/**
 * Where an old `/command-center?tab=…` link goes now, or null when it carries no `tab`. `?tab=<section>` goes to
 * that section's address, `feed` and `history` to Activity, `summary` and anything unknown to `/command-center`.
 * Every other parameter rides along (`task_id`, `question`, `suggestion`, `report`); `tab` and the `agent_id` nothing
 * reads do not, so the new address is never sent on again.
 */
export function legacyCommandCenterHref(params: ReadableParams | null | undefined): string | null {
  if (!params) return null
  const tab = params.get(LEGACY_TAB_PARAM)
  if (tab === null) return null
  const rest = new URLSearchParams(params.toString())
  rest.delete(LEGACY_TAB_PARAM)
  rest.delete(LEGACY_AGENT_PARAM)
  return withQuery(sectionHref(sectionOfLegacyTab(tab)), rest)
}

/**
 * Where an old link to one Playbook run goes now (`?openExecution=<run>&recipeId=<playbook>`, which Classic's Feed
 * opened in place), or null when it names no run: the live run viewer, where every activity row opens a run.
 */
export function openExecutionHref(params: ReadableParams | null | undefined): string | null {
  const run = params?.get(OPEN_EXECUTION_PARAM)
  if (!run) return null
  const playbook = params?.get(RECIPE_ID_PARAM)
  const query = new URLSearchParams({ id: run })
  if (playbook) query.set(RECIPE_ID_PARAM, playbook)
  return withQuery(EXECUTION_VIEWER_HREF, query)
}
