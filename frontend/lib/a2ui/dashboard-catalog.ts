'use client'

/**
 * PRD-300 §5.14 (US-208) — the one catalogue every dashboard screen draws with: core's catalogue (./catalog.ts) with
 * the seven React implementations of ./implementations.tsx. Built once, so a surface keeps one processor while its
 * messages stay the same. Client only.
 */
import { pagesCatalog, type PagesCatalog } from './catalog'
import { DASHBOARD_IMPLEMENTATIONS } from './implementations'

export const dashboardCatalog: PagesCatalog = pagesCatalog(DASHBOARD_IMPLEMENTATIONS)
