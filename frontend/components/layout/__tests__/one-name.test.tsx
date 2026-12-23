/**
 * PRD-315 package 8, "One name" — a walk over the menu and over Settings: for every entry, sub-entry and section, the
 * label, the browser tab and the ⌘K result use the same words. The menu is the served one (the fixture), with the
 * saved dashboards the browser adds and a module's pages.
 */
import { act, cleanup, render, renderHook, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const at = vi.hoisted(() => ({ pathname: '/' }))
vi.mock('next/navigation', () => ({ usePathname: () => at.pathname, useSearchParams: () => new URLSearchParams() }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspaceOptional: () => ({ workspace: { id: 'w1' } }),
  useWorkspace: () => ({ workspace: { id: 'w1' } }),
}))

import { useDashboardEntriesStore } from '../nav-sub-entries/dashboard-entries-store'
import { NO_DASHBOARD_CHILDREN, withDashboardChildren } from '../nav-sub-entries/dashboard-entries'
import { PageTitle } from '../page-title'
import { searchSettings, settingsSearchEntries } from '@/components/settings/shell/settings-search'
import { useGlobalSearch } from '@/hooks/use-global-search'
import { menuEntries } from '@/lib/menu/active'
import { CORE_MENU, MODULE_PAGES_SECTION, menuWithDashboards, menuWithModule } from '@/lib/menu/__tests__/menu-fixture'
import { resetMenu, showMenu } from '@/lib/menu/store'
import { APP_TITLE } from '@/lib/page-title'
import { SETTINGS_SECTIONS, settingsGroupsFor, settingsSectionHref } from '@/lib/settings/sections'
import type { SettingsPerson } from '@/lib/settings/sections'

const DASHBOARDS = [
  { id: 'dashboards/d-1', label: 'Weekly spend', href: '/dashboards/d-1', match: ['/dashboards/d-1'] },
  { id: 'dashboards/new', label: 'New dashboard', href: '/dashboards/new', match: ['/dashboards/new'] },
]
const SERVED = menuWithModule(menuWithDashboards(CORE_MENU), MODULE_PAGES_SECTION)
const DRAWN = withDashboardChildren(SERVED, DASHBOARDS)

interface Row {
  readonly label: string
  readonly href: string
}

const entries = menuEntries(DRAWN)
const everyRow: readonly Row[] = entries.flatMap((entry): Row[] => [entry, ...(entry.children ?? [])])
/** An entry whose address is its first sub-entry's is that sub-entry's page; Docs is another site. */
const rowsWithAPage = entries.flatMap((entry): Row[] => {
  const children = entry.children ?? []
  const sharesItsAddress = children.some((child) => child.href === entry.href)
  return entry.external ? [] : [...(sharesItsAddress ? [] : [entry]), ...children]
})

/** Everything: an install with every part, and its operator. */
const OPERATOR: SettingsPerson = {
  role: 'owner',
  isOperator: true,
  edition: { billing: true, sessionMode: true, cloudSync: true, developer: true, multiPerson: true, profileEditable: true },
  hosted: { cloudSyncOn: true },
}

async function tabAt(href: string): Promise<string> {
  at.pathname = href
  render(
    <QueryClientProvider client={new QueryClient()}>
      <PageTitle />
    </QueryClientProvider>,
  )
  await waitFor(() => expect(document.title).not.toBe(APP_TITLE))
  return document.title
}

beforeEach(() => {
  document.title = APP_TITLE
  showMenu(SERVED)
  useDashboardEntriesStore.setState({ children: DASHBOARDS })
})
afterEach(() => {
  cleanup()
  resetMenu()
  useDashboardEntriesStore.setState({ children: NO_DASHBOARD_CHILDREN })
})

describe('every row of the menu', () => {
  it.each(rowsWithAPage.map((row) => [row.label, row.href] as const))('%s (%s): the browser tab says its label', async (label, href) => {
    expect(await tabAt(href)).toBe(`${label} · Automatos`)
  })

  it.each(everyRow.map((row) => [row.label, row.href] as const))('%s (%s): ⌘K finds it by its label', (label, href) => {
    const { result } = renderHook(() => useGlobalSearch(null))
    act(() => result.current.setQuery(label))
    expect(result.current.pages).toContainEqual(expect.objectContaining({ label, path: href }))
  })
})

describe('every section of Settings', () => {
  const groups = settingsGroupsFor(OPERATOR)

  it.each(SETTINGS_SECTIONS.map((section) => [section.label, section.id] as const))(
    '%s (%s): the browser tab says its label, and ⌘K finds it',
    async (label, id) => {
      const href = settingsSectionHref(id)
      expect(await tabAt(href)).toBe(`${label} · Automatos`)
      const found = searchSettings(settingsSearchEntries(groups), label).byKind.section.map(({ entry }) => entry)
      expect(found).toContainEqual(expect.objectContaining({ label, href }))
    },
  )
})
