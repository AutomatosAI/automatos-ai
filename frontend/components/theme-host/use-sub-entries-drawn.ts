'use client'

/**
 * PRD-291 §4.10 (O2) — whether the chrome on screen draws the menu's sub-entries (lib/theme-host/sub-entries.ts).
 * A page that has a sub-entry for each of its tabs drops its own tab row when this is true, and keeps it when it is
 * false (an installed theme whose frame was built before SDK 1.8.0), so no page becomes unreachable.
 *
 * It reads exactly what MainLayout reads to choose the chrome (the theme's width, Studio's style, the 1024 px line)
 * and the theme host the frame slot reads, and asks the same rule (lib/theme-host/chrome-on-screen.ts), so it says
 * true only while the core's own menu is on screen or a theme's frame that draws sub-entries is. Call it from a
 * component MainLayout draws, as the page bodies are.
 */
import { useIsTabletOrBelow } from '@/hooks/use-mobile'
import { useIsStudio, useThemeLayout } from '@/hooks/use-studio-theme'
import { chromeOnScreen } from '@/lib/theme-host/chrome-on-screen'
import { subEntriesDrawn } from '@/lib/theme-host/sub-entries'

import { useThemeHost } from './theme-host-context'

export function useSubEntriesDrawn(): boolean {
  const layout = useThemeLayout()
  const isStudio = useIsStudio()
  const tabletOrBelow = useIsTabletOrBelow()
  const host = useThemeHost()
  return subEntriesDrawn(chromeOnScreen(layout, isStudio && !tabletOrBelow, host), host?.sdkRange ?? null)
}
