/**
 * The Agents page's tabs — the values `?tab=` accepts and the Studio page tabs link to (PRD-244 W0).
 * PRD-291 D2: Configuration is gone; an old `?tab=configuration` link shows the Roster.
 */
export const AGENT_TAB_VALUES = ['roster', 'org-chart', 'skills'] as const
export type AgentTab = (typeof AGENT_TAB_VALUES)[number]

export const DEFAULT_AGENT_TAB_VALUE: AgentTab = 'roster'

export const AGENT_TAB_LABELS: Readonly<Record<AgentTab, string>> = {
  roster: 'Roster',
  'org-chart': 'Org Chart',
  skills: 'Skills',
}

/** The tab `?tab=` names, or the Roster for anything else (an old `configuration` included). */
export function agentTabOf(value: string | null | undefined): AgentTab {
  return (AGENT_TAB_VALUES as readonly string[]).includes(value ?? '') ? (value as AgentTab) : DEFAULT_AGENT_TAB_VALUE
}
