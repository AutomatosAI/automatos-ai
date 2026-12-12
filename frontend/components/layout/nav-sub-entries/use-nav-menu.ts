'use client'

/**
 * PRD-300, the page at rest — the menu Studio's sidebar, the classic rail and the classic phone menu draw: the served
 * menu (`useMenuState`), with the saved dashboards as the Dashboards entry's sub-entries (./dashboard-entries.ts).
 * Needs no provider, as `useMenuState` needs none.
 */
import { useMemo } from 'react'

import { useMenuState, type MenuState } from '@/lib/menu/store'

import { withDashboardChildren } from './dashboard-entries'
import { useDashboardEntriesStore } from './dashboard-entries-store'

export function useNavMenuState(): MenuState {
  const state = useMenuState()
  const children = useDashboardEntriesStore((store) => store.children)
  return useMemo(
    () => (state.menu === null ? state : { ...state, menu: withDashboardChildren(state.menu, children) }),
    [state, children],
  )
}
