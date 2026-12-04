import type { ReactNode } from 'react'
import { ThemeSlot } from '@/components/theme-host/theme-slot'

/** The route a theme's Command Center page is registered on (registerPage, plan §2.6 Q3: command-center). */
const COMMAND_CENTER_ROUTE = '/command-center'
/**
 * Links into a surface only the core page has, on /command-center itself: an old link to another
 * section (`?tab=board`, `?tab=questions`, …), a Task on the board (task_id: BoardTab's
 * useTicketDeepLink, both bases), and an old link to one Playbook run (openExecution, recipeId).
 * The core page replaces each in place (app/command-center/page.tsx, PRD-292 §4.1): a `tab` with
 * its section's address, a run with the live run viewer. Old links are stored, so `tab` stays here
 * for good. agent_id is not listed: nothing reads it, and the core page drops it with its `tab`.
 */
const CORE_COMMAND_CENTER_PARAMS = ['tab', 'openExecution', 'recipeId', 'task_id']
/** The section a theme's page is: Summary, the core page's own section at /command-center. */
const THEME_SERVES = { tab: ['summary'] }

/**
 * PRD-261 A-04d — the Command Center through ThemeSlot. A theme that registers a /command-center
 * page draws it instead at its width; a link into another section or one of the deep links keeps
 * the core page. The other sections' addresses (/command-center/<section>, PRD-292 §4.1) have
 * more segments than the theme's page, so they always draw the core page, inside the theme's
 * frame. With no theme, or a theme that registers no /command-center page, the core page renders
 * unchanged.
 */
export default function CommandCenterLayout({ children }: { children: ReactNode }) {
  return (
    <ThemeSlot page={COMMAND_CENTER_ROUTE} keepCorePage={CORE_COMMAND_CENTER_PARAMS} themeServes={THEME_SERVES}>
      {children}
    </ThemeSlot>
  )
}
