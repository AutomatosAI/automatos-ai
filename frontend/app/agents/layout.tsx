import type { ReactNode } from 'react'
import { ThemeSlot } from '@/components/theme-host/theme-slot'

/** The route a theme's agents page is registered on (registerPage, plan §2.6 Q3: agents). */
const AGENTS_ROUTE = '/agents'
/**
 * Old links the core page replaces with an address (PRD-291 §4.1, §4.10): `tab` (Org Chart and Skills became
 * `/agents/org-chart` and `/agents/skills`; any other value is the Roster at `/agents`), and an old link to one
 * agent (`agent`, with its `panel`, and global search's `agent_id`), sent to the agent's own page. Such a link keeps
 * the core page so it can be replaced; `tab` stays in this list while old `?tab=` links need replacing.
 */
const CORE_AGENTS_PARAMS = ['tab', 'agent', 'panel', 'agent_id']
/** The old tab a theme's agents page still is: the Roster, the page at `/agents` itself. */
const THEME_SERVES = { tab: ['roster'] }

/**
 * PRD-261 A-04d — the Agents page through ThemeSlot. A theme that registers an /agents page draws it instead
 * at its width; an old link (another tab, one agent) keeps the core page, which replaces it with the new address.
 * The match is exact on the number of segments (theme-slot.tsx, `routeMatches`), so the Roster's sibling pages,
 * `/agents/org-chart` and `/agents/skills` (PRD-291 §4.10), like `/agents/new` and an agent's page, are always the
 * core's, drawn inside the theme's frame. With no theme, or a theme that registers no /agents page, the core page
 * renders unchanged.
 */
export default function AgentsLayout({ children }: { children: ReactNode }) {
  return (
    <ThemeSlot page={AGENTS_ROUTE} keepCorePage={CORE_AGENTS_PARAMS} themeServes={THEME_SERVES}>
      {children}
    </ThemeSlot>
  )
}
