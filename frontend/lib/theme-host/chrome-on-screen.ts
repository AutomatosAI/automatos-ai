/**
 * PRD-291 §4.10 (O2) — which chrome the person sees: a theme's frame, the core's own, or nothing yet.
 *
 * Two components decide it, and both read their half from here so that no other reader can disagree with them:
 *
 * - MainLayout (components/layout/main-layout.tsx) mounts nothing while the theme's width is not known, the frame
 *   slot when the theme's layout is on (`layout` 'theme', from the theme's `minWidth` up) OR the Studio desktop shell
 *   applies (Studio's style, including every installed theme, at 1024 px and wider), and the core's chrome otherwise
 *   (`shellMount`).
 * - The frame slot (components/theme-host/theme-frame-slot.tsx) draws nothing while the theme host loads, the core's
 *   chrome with no host or no active frame (no theme, a failed theme, safe mode), and the theme's frame otherwise
 *   (`frameSlotDraws`).
 *
 * So a theme whose `minWidth` is above 1024 px has its frame on screen in a window between 1024 px and that width,
 * although its layout reads 'fallback' there: the Studio desktop shell mounts the frame slot. Below 1024 px the core's
 * chrome is drawn unless the theme's own `minWidth` is lower still.
 */
import type { ThemeLayout } from './registry-types'
import type { ThemeHostStatus } from './types'

/** The theme host as far as this rule reads it: is it loading, and is a frame active. */
export interface FrameHost {
  readonly status: ThemeHostStatus
  readonly frame: unknown
}

/** What MainLayout mounts: nothing, the core's chrome, or the frame slot (which may still draw the core's chrome). */
export type ShellMount = 'nothing' | 'core' | 'frame-slot'

/** What the person sees: nothing yet, the core's own chrome, or a theme's frame. */
export type ChromeOnScreen = 'nothing' | 'core' | 'frame'

/**
 * MainLayout's choice. `layout` is useThemeLayout's answer; `studioDesktop` is Studio's style (an installed theme's
 * too) at 1024 px and wider, the shell Studio draws on a desktop.
 */
export function shellMount(layout: ThemeLayout, studioDesktop: boolean): ShellMount {
  if (layout === 'pending') return 'nothing'
  return layout === 'theme' || studioDesktop ? 'frame-slot' : 'core'
}

/** The frame slot's choice, given the theme host (null outside its provider). */
export function frameSlotDraws(host: FrameHost | null): ChromeOnScreen {
  if (host?.status === 'loading') return 'nothing'
  return host === null || host.frame === null || host.frame === undefined ? 'core' : 'frame'
}

/** What the person sees: MainLayout's choice, then the frame slot's when MainLayout mounts it. */
export function chromeOnScreen(layout: ThemeLayout, studioDesktop: boolean, host: FrameHost | null): ChromeOnScreen {
  const mount = shellMount(layout, studioDesktop)
  return mount === 'frame-slot' ? frameSlotDraws(host) : mount
}
