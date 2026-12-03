'use client'

/**
 * PRD-291 §4.10 (O2) — whether the chrome on screen draws the menu's sub-entries (lib/theme-host/sub-entries.ts).
 * A page that has a sub-entry for each of its tabs drops its own tab row when this is true, and keeps it when it is
 * false (an installed theme whose frame was built before SDK 1.8.0), so no page becomes unreachable.
 *
 * It reads the layout and the theme's SDK range the way the Discuss bar does (components/chatbot/discussion-bar.tsx):
 * useThemeLayout for the width, and the theme host for the frame and its `engines.sdk`. Call it from a component
 * MainLayout draws, as the page bodies are.
 */
import { useThemeLayout } from '@/hooks/use-studio-theme'
import { layoutOnScreen, subEntriesDrawn } from '@/lib/theme-host/sub-entries'

import { useThemeHost } from './theme-host-context'

export function useSubEntriesDrawn(): boolean {
  const layout = useThemeLayout()
  const host = useThemeHost()
  return subEntriesDrawn(layoutOnScreen(layout, host), host?.sdkRange ?? null)
}
