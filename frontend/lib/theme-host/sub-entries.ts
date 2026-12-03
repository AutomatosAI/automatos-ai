/**
 * PRD-291 §4.10 (O2) — whether the chrome on screen draws the menu's sub-entries, so a page knows whether to keep
 * its own tab row (Agent Management's Roster, Org Chart and Skills; Knowledge Base's five sections).
 *
 * - The core's own chrome draws them: no theme, a theme below its `minWidth`, a theme whose frame failed or is
 *   absent. True.
 * - A theme's frame on screen draws them only if it was built for SDK 1.8.0 or later. The host cannot see what a
 *   frame draws (no manifest field says), so it goes by the range the theme asks for (`engines.sdk`), as the Discuss
 *   bar does for SDK 1.5.0 (lib/discussion.ts): a range whose floor is 1.8.0 or newer is taken to draw them, and the
 *   SDK's docs say such a frame must. Any other range, or none: false, and the page keeps its tab row.
 * - 'pending' (a theme is installed and the width is not known yet: the server, hydration) gives the theme frame's
 *   answer. MainLayout and the frame slot draw nothing in that state, so no page body sees it; a reader outside them
 *   gets the answer the desktop frame will give, the first one the tab row is drawn with, and only a narrow screen
 *   (which falls back to the core's chrome) can change it, from "keep the row" to "drop it", never the reverse
 *   under a theme that draws sub-entries.
 */
import { asksForSdk } from './engines'
import type { ThemeLayout } from './registry-types'
import type { ThemeHostStatus } from './types'

/** The SDK whose frame draws a core nav item's `children` (CoreNavItem.children, resolveActiveNavChildId). */
export const SUB_ENTRIES_SDK = '1.8.0'

/** The theme host as far as this rule reads it: is it loading, and is a frame active. */
export interface FrameOnScreen {
  readonly status: ThemeHostStatus
  readonly frame: unknown
}

/**
 * The layout actually on screen: `layout` from useThemeLayout, corrected by the theme host. Under 'theme' the frame
 * slot draws the core's chrome when there is no host or no active frame (a failed theme, safe mode), and nothing
 * while the host loads, which reads as 'pending'.
 */
export function layoutOnScreen(layout: ThemeLayout, host: FrameOnScreen | null): ThemeLayout {
  if (layout !== 'theme') return layout
  if (host?.status === 'loading') return 'pending'
  return host === null || host.frame === null || host.frame === undefined ? 'fallback' : 'theme'
}

/** Whether the chrome on screen draws sub-entries: the core's chrome always; a theme's frame when it asks for 1.8.0+. */
export function subEntriesDrawn(layout: ThemeLayout, sdkRange: string | null | undefined): boolean {
  if (layout === 'fallback') return true
  return asksForSdk(sdkRange, SUB_ENTRIES_SDK)
}
