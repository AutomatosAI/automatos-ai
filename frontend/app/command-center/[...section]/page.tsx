'use client'

import CommandCenterPage from '../page'

/**
 * PRD-292 §4.1 (US-101) — the Command Center's other sections: `/command-center/board`, `/calendar`, `/activity`,
 * `/watchlist`, `/questions` and `/governance`, beside `/command-center` (../page.tsx, Summary). The same page reads
 * its section from the address (lib/command-center/sections.ts); any other segment shows Summary and is replaced with
 * `/command-center`. One catch-all rather than six folders, so an unknown address reaches the page too, never the
 * 404 (D13). A theme's `/command-center` page never matches here (ThemeSlot's match is exact on segments,
 * ../layout.tsx), so these addresses always draw the core page, inside the theme's frame.
 */
export default function CommandCenterSectionPage() {
  return <CommandCenterPage />
}
