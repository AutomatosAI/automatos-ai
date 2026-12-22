'use client'

/**
 * PRD-300 §5.2 and §5.14 (US-221): the catalogue a module's page draws with. It holds what
 * orchestrator/services/a2ui_pages/by_kind.py allows on a module's page: all sixteen components, the dashboards'
 * ten (./implementations.tsx, drawn with a module page's look; `Section`, `List` and `Progress` since Wave 2b, which
 * a module's page may hold as a dashboard may) and the six record components
 * (./record-implementations.tsx). One catalogue id, core's; the dashboards' own instance (./dashboard-catalog.ts) is
 * unchanged. Built once, so a surface keeps one processor while its messages stay the same. Client only.
 */
import { pagesCatalog, type PagesCatalog } from './catalog'
import { DASHBOARD_IMPLEMENTATIONS } from './implementations'
import { RECORD_IMPLEMENTATIONS } from './record-implementations'

export const MODULE_PAGE_IMPLEMENTATIONS = [...DASHBOARD_IMPLEMENTATIONS, ...RECORD_IMPLEMENTATIONS]

export const modulePageCatalog: PagesCatalog = pagesCatalog(MODULE_PAGE_IMPLEMENTATIONS)
