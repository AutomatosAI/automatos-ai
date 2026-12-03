import type { ReactNode } from 'react'
import { ThemeSlot } from '@/components/theme-host/theme-slot'

/** The route a theme's agents page is registered on (registerPage, plan §2.6 Q3: agents). */
const AGENTS_ROUTE = '/agents'
/**
 * Links into a surface only the core page has: another tab, and an old link to one agent (`agent`, with its
 * `panel`, and global search's `agent_id`), which the core page sends on to that agent's page (PRD-290 §4.1).
 */
const CORE_AGENTS_PARAMS = ['tab', 'agent', 'panel', 'agent_id']
/** The tab a theme's agents page is: the roster, the core page's own default tab (lib/agents/tabs.ts). */
const THEME_SERVES = { tab: ['roster'] }

/**
 * PRD-261 A-04d — the Agents page through ThemeSlot. A theme that registers an /agents page draws
 * it instead at its width; a link into another tab or to one agent keeps the core page, which redirects
 * an agent link to the agent's own page. With no theme, or a theme that registers no /agents page, the
 * core page renders unchanged.
 */
export default function AgentsLayout({ children }: { children: ReactNode }) {
  return (
    <ThemeSlot page={AGENTS_ROUTE} keepCorePage={CORE_AGENTS_PARAMS} themeServes={THEME_SERVES}>
      {children}
    </ThemeSlot>
  )
}
