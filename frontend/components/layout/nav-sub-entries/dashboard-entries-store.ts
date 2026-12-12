/**
 * PRD-300, the page at rest — the dashboards' sub-entries the menus draw, in one small store outside React, as the
 * menu itself is (lib/menu/store.ts): a sidebar rendered on its own needs no query client to read it. The loader
 * (./dashboard-entries-loader.tsx, mounted once in the providers beside the menu's) fills it from the list this
 * person may open; tests set it directly.
 */
import { create } from 'zustand'

import type { MenuChild } from '@/lib/menu/types'

import { NO_DASHBOARD_CHILDREN } from './dashboard-entries'

interface DashboardEntriesStore {
  readonly children: readonly MenuChild[]
  readonly show: (children: readonly MenuChild[]) => void
}

export const useDashboardEntriesStore = create<DashboardEntriesStore>((set) => ({
  children: NO_DASHBOARD_CHILDREN,
  show: (children) => set({ children }),
}))
