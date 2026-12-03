'use client'

/**
 * PRD-291 §4.10 — whether an area's entrance animation plays on this mount.
 *
 * Agent Management (Roster, Org Chart, Skills) and the Knowledge Base (its five sections) were one page each, so
 * their fade-in played once, when the person arrived. Each of their pages is now its own address and mounts again on
 * every move between them, so the fade would replay on every click of a sub-entry or a section link. This keeps it to
 * an arrival: the area last on screen is remembered here, in memory, and a page of the same area that mounts while
 * it is still on screen skips the entrance.
 *
 * - Plays: on a load, and on a move from a page of another area (or of none).
 * - Skipped: on a move between the area's own pages. Next draws the new page while the old one is still mounted, so
 *   the new page reads the old one's area before the old one's cleanup forgets it.
 *
 * The answer is fixed for the mount, so a later render never restarts the animation. Nothing is written to the
 * browser's storage; the server never sees a page on screen, so it always draws the entrance's first frame, as the
 * browser does on a load.
 */
import { useEffect, useState } from 'react'

/** The area whose page is on screen now, or null when none is. */
let areaOnScreen: string | null = null

/** True when `area`'s entrance plays on this mount; marks the area as on screen while the caller is mounted. */
export function useAreaEntrance(area: string): boolean {
  const [plays] = useState(() => areaOnScreen !== area)
  useEffect(() => {
    areaOnScreen = area
    return () => {
      if (areaOnScreen === area) areaOnScreen = null
    }
  }, [area])
  return plays
}
