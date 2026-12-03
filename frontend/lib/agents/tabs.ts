/**
 * PRD-291 §4.10, US-204 — Agent Management's three pages, each at its own address: the Roster (`/agents`),
 * Org Chart (`/agents/org-chart`) and Skills (`/agents/skills`). They were tabs read from `?tab=`; an old
 * `?tab=` link is replaced with the page's address before anything is drawn (`legacySectionHref`).
 */
import { LEGACY_TAB_PARAM, ORG_CHART_HREF, ORG_CHART_SEGMENT, ROSTER_HREF, SKILLS_HREF, SKILLS_SEGMENT } from './agent-address'

export const AGENT_SECTIONS = ['roster', ORG_CHART_SEGMENT, SKILLS_SEGMENT] as const
export type AgentSection = (typeof AGENT_SECTIONS)[number]

/** The pages' names, as the menu's sub-entries name them (orchestrator/services/core_menu/entries.py). */
export const AGENT_SECTION_LABELS: Readonly<Record<AgentSection, string>> = {
  roster: 'Roster',
  'org-chart': 'Org Chart',
  skills: 'Skills',
}

export const AGENT_SECTION_HREFS: Readonly<Record<AgentSection, string>> = {
  roster: ROSTER_HREF,
  'org-chart': ORG_CHART_HREF,
  skills: SKILLS_HREF,
}

/** The address of the page an old `?tab=` value named; anything else (`roster`, an old `configuration`) is the Roster. */
function sectionHrefOf(tab: string): string {
  if (tab === ORG_CHART_SEGMENT) return ORG_CHART_HREF
  if (tab === SKILLS_SEGMENT) return SKILLS_HREF
  return ROSTER_HREF
}

/**
 * Where an old `/agents?tab=…` link goes now, or null when it carries no `tab` (the Roster stands). The other
 * parameters ride along; `tab` does not, so the new address is never sent on again.
 */
export function legacySectionHref(params: Pick<URLSearchParams, 'get' | 'toString'> | null | undefined): string | null {
  if (!params) return null
  const tab = params.get(LEGACY_TAB_PARAM)
  if (tab === null) return null
  const rest = new URLSearchParams(params.toString())
  rest.delete(LEGACY_TAB_PARAM)
  const query = rest.toString()
  return query ? `${sectionHrefOf(tab)}?${query}` : sectionHrefOf(tab)
}
