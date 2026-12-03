/**
 * PRD-291 §4.1 — the agent page's addresses.
 *
 * | Address              | Shows                                   |
 * |----------------------|-----------------------------------------|
 * | `/agents`            | the Roster                              |
 * | `/agents/new`        | the New agent form                      |
 * | `/agents/org-chart`  | Org Chart (Wave 2, §4.10)               |
 * | `/agents/skills`     | Skills (Wave 2, §4.10)                  |
 * | `/agents/<id>`       | the agent, on General                   |
 * | `/agents/<id>/<tab>` | the agent on that tab; an unknown tab shows General |
 *
 * `<id>` is the agent's number (D10). An old link, `/agents?agent=<id>`, is sent to the page:
 * with `panel=reports` to Activity, with `tab=<a page tab>` (the run detail sends `tab=heartbeat`)
 * to that tab. Global search sent `agent_id=<id>`, which the Roster never read: it opens the agent too.
 */

export const AGENT_PAGE_TABS = ['general', 'persona', 'capabilities', 'model', 'tools', 'heartbeat', 'activity'] as const
export type AgentPageTab = (typeof AGENT_PAGE_TABS)[number]

/** The tab `/agents/<id>` shows, and the one an unknown tab falls back to. */
export const DEFAULT_AGENT_TAB: AgentPageTab = 'general'

export const ROSTER_HREF = '/agents'
/** The segment under `/agents` that is the New agent form, never an agent. */
export const NEW_AGENT_SEGMENT = 'new'
export const NEW_AGENT_HREF = `${ROSTER_HREF}/${NEW_AGENT_SEGMENT}`
/** Agent Management's Org Chart and Skills pages (PRD-291 §4.10): segments under `/agents` that are never an agent. */
export const ORG_CHART_SEGMENT = 'org-chart'
export const SKILLS_SEGMENT = 'skills'
export const ORG_CHART_HREF = `${ROSTER_HREF}/${ORG_CHART_SEGMENT}`
export const SKILLS_HREF = `${ROSTER_HREF}/${SKILLS_SEGMENT}`
/** Every segment under `/agents` that is a page of its own, not an agent (Next's static folders beside `[agentId]`). */
export const RESERVED_AGENT_SEGMENTS: readonly string[] = [NEW_AGENT_SEGMENT, ORG_CHART_SEGMENT, SKILLS_SEGMENT]

/** The old query parameters an agent link carried before the page had an address. */
export const LEGACY_AGENT_PARAM = 'agent'
export const LEGACY_SEARCH_AGENT_PARAM = 'agent_id'
export const LEGACY_PANEL_PARAM = 'panel'
export const LEGACY_TAB_PARAM = 'tab'
/** `panel=reports` opened Details on its Reports tab; the reports are on Activity now. */
export const LEGACY_REPORTS_PANEL = 'reports'

/** An agent's number: a positive whole number with no sign, no leading zero and no spaces. */
const AGENT_ID_PATTERN = /^[1-9]\d*$/
const AGENT_PATH_PATTERN = /^\/agents\/([^/?#]+)/

export function isAgentPageTab(value: unknown): value is AgentPageTab {
  return typeof value === 'string' && (AGENT_PAGE_TABS as readonly string[]).includes(value)
}

/** `/agents/<id>` for General (or no tab), `/agents/<id>/<tab>` for any other tab. */
export function agentHref(id: number | string, tab?: AgentPageTab): string {
  const base = `${ROSTER_HREF}/${encodeURIComponent(String(id))}`
  return tab && tab !== DEFAULT_AGENT_TAB ? `${base}/${tab}` : base
}

/** The agent's number from the address's segment, or null when it is not one (the page says "not found"). */
export function parseAgentId(segment: string | null | undefined): number | null {
  if (typeof segment !== 'string' || !AGENT_ID_PATTERN.test(segment)) return null
  const id = Number(segment)
  return Number.isSafeInteger(id) ? id : null
}

/**
 * The tab from the segments after the agent's number (Next's `[[...tab]]`): one known tab, else General.
 * No segment, an unknown tab and more than one segment all show General.
 */
export function parseAgentTab(segments: string | readonly string[] | null | undefined): AgentPageTab {
  const list = typeof segments === 'string' ? [segments] : segments ?? []
  if (list.length !== 1) return DEFAULT_AGENT_TAB
  const [tab] = list
  return isAgentPageTab(tab) ? tab : DEFAULT_AGENT_TAB
}

/**
 * The agent segment of a path under `/agents/` (`'12'` for `/agents/12/model`), or null for the Roster,
 * the New agent form, Org Chart, Skills and any other page. Two paths with the same segment show the same agent.
 */
export function agentSegmentOf(pathname: string): string | null {
  const match = AGENT_PATH_PATTERN.exec(pathname)
  if (!match || RESERVED_AGENT_SEGMENTS.includes(match[1])) return null
  return match[1]
}

/** The tab an old link asked for: Activity for the reports panel, a page tab by name, else General. */
function legacyTab(params: Pick<URLSearchParams, 'get'>): AgentPageTab {
  if (params.get(LEGACY_PANEL_PARAM) === LEGACY_REPORTS_PANEL) return 'activity'
  const tab = params.get(LEGACY_TAB_PARAM)
  return isAgentPageTab(tab) ? tab : DEFAULT_AGENT_TAB
}

/**
 * Where an old `/agents?…` link goes now, or null when it names no agent (the Roster stands).
 * An id that is not a number is still sent on, so the page can say the agent does not exist.
 */
export function legacyAgentHref(params: Pick<URLSearchParams, 'get'> | null | undefined): string | null {
  if (!params) return null
  // An empty value counts as absent, so `?agent=&agent_id=5` still opens agent 5
  const id = params.get(LEGACY_AGENT_PARAM)?.trim() || params.get(LEGACY_SEARCH_AGENT_PARAM)?.trim() || ''
  if (!id) return null
  return agentHref(id, legacyTab(params))
}
