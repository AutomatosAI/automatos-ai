/**
 * PRD-291 §4.10 (O2) — whether the chrome on screen draws the menu's sub-entries, so a page knows whether to keep
 * its own tab row (Agent Management's Roster, Org Chart and Skills; Knowledge Base's five sections).
 *
 * Which chrome is on screen is `chromeOnScreen` (./chrome-on-screen.ts), the rule MainLayout and the frame slot draw
 * by, so this answer and what is drawn can never disagree.
 *
 * - The core's own chrome draws them. True.
 * - A theme's frame draws them only if it was built for SDK 1.8.0 or later. The host cannot see what a frame draws
 *   (no manifest field says), so it goes by the range the theme asks for (`engines.sdk`), as the Discuss bar does for
 *   SDK 1.5.0 (lib/discussion.ts): a range whose floor is 1.8.0 or newer is taken to draw them, and the SDK's docs say
 *   such a frame must. Any other range, or none: false, and the page keeps its tab row. That includes a window wider
 *   than 1024 px but narrower than the theme's `minWidth`, where the Studio desktop shell draws the theme's frame.
 * - Nothing on screen yet (the theme's width or the theme itself is not known: the server, hydration, the host
 *   loading) gives the theme frame's answer. MainLayout and the frame slot draw no page body in that state, so no
 *   page body sees it; a reader outside them gets the answer the frame will give, and only a narrow screen (which
 *   draws the core's chrome) can change it, from "keep the row" to "drop it", never the reverse under a theme that
 *   draws sub-entries.
 */
import type { ChromeOnScreen } from './chrome-on-screen'
import { asksForSdk } from './engines'

/** The SDK whose frame draws a core nav item's `children` (CoreNavItem.children, resolveActiveNavChildId). */
export const SUB_ENTRIES_SDK = '1.8.0'

/** Whether the chrome on screen draws sub-entries: the core's chrome always; a theme's frame when it asks for 1.8.0+. */
export function subEntriesDrawn(chrome: ChromeOnScreen, sdkRange: string | null | undefined): boolean {
  if (chrome === 'core') return true
  return asksForSdk(sdkRange, SUB_ENTRIES_SDK)
}
