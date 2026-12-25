/**
 * Cross-workspace platform analytics (`/api/admin/analytics/dashboard`) require literal
 * `system_role === 'super_admin'` on the backend (`core/auth/super_admin.py`). Enterprise
 * install admins (`bootstrapAdmins`) have `system_role === 'admin'` (`isAdmin === true`,
 * `isSuperAdmin === false`), so `AdminWorkspaceSwitcher` and the Analytics Admin tab must not
 * mount or poll `/api/admin/analytics/dashboard` for them.
 */
import { QueryClient, QueryClientProvider, useQuery } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const roleRef = vi.hoisted(() => ({
  current: { systemRole: 'admin' as 'super_admin' | 'admin' | 'user', isAdmin: true, isSuperAdmin: false, isLoading: false },
}))
const requestMock = vi.hoisted(() => vi.fn())
/** The address of the page: the tab that is open is kept there (PRD-315 2.33). */
const address = vi.hoisted(() => {
  const at = { query: '', replace: vi.fn() }
  at.replace.mockImplementation((href: string) => { at.query = href.split('?')[1] ?? '' })
  return at
})

vi.mock('next/navigation', () => ({
  useRouter: () => ({ replace: address.replace }),
  useSearchParams: () => new URLSearchParams(address.query),
}))

// next/dynamic as React.lazy: the module loads when the component first renders.
vi.mock('next/dynamic', async () => {
  const React = await import('react')
  return {
    default: (load: () => Promise<React.ComponentType<Record<string, unknown>>>) => {
      const Lazy = React.lazy(async () => ({ default: await load() }))
      return function Dynamic(props: Record<string, unknown>) {
        return React.createElement(React.Suspense, { fallback: null }, React.createElement(Lazy, props))
      }
    },
  }
})
vi.mock('@/contexts/role-context', () => ({
  useSystemRole: () => roleRef.current,
}))
vi.mock('@/lib/api-client', () => ({
  apiClient: { request: requestMock },
  getAdminWorkspaceOverride: () => null,
  setAdminWorkspaceOverride: vi.fn(),
}))
vi.mock('@/components/analytics/analytics-overview', () => ({ AnalyticsOverview: () => <div>OverviewBody</div> }))
vi.mock('@/components/analytics/analytics-agents', () => ({ AnalyticsAgents: () => <div>AgentsBody</div> }))
vi.mock('@/components/analytics/analytics-workflows', () => ({ AnalyticsWorkflows: () => null }))
vi.mock('@/components/analytics/analytics-documents', () => ({ AnalyticsDocuments: () => null }))
vi.mock('@/components/analytics/analytics-costs', () => ({ AnalyticsCosts: ({ days }: { days: number }) => <div>CostsBody<span>{`${days} day range`}</span></div> }))
vi.mock('@/components/analytics/analytics-composio', () => ({ AnalyticsComposio: () => null }))
vi.mock('@/components/analytics/analytics-admin', () => ({ AnalyticsAdmin: () => <div>AdminAnalyticsBody</div> }))

import { AdminWorkspaceSwitcher } from '@/components/analytics/admin-workspace-switcher'
import { AnalyticsPage, rangeForTab } from '@/components/analytics/analytics-page'
import { analyticsRosterKey } from '@/hooks/unified-analytics/roster'
import { unifiedAnalyticsKeys } from '@/hooks/unified-analytics/shared'

function wrap(ui: React.ReactElement) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<QueryClientProvider client={client}>{ui}</QueryClientProvider>)
}

afterEach(() => {
  requestMock.mockReset()
  address.replace.mockClear()
  address.query = ''
})

describe('super-admin gating for /api/admin/analytics/dashboard', () => {
  it('AdminWorkspaceSwitcher renders nothing and does not fetch for an Enterprise install admin (system_role=admin)', () => {
    roleRef.current = { systemRole: 'admin', isAdmin: true, isSuperAdmin: false, isLoading: false }
    const { container } = wrap(<AdminWorkspaceSwitcher onWorkspaceChange={vi.fn()} />)
    expect(container.innerHTML).toBe('')
    expect(requestMock).not.toHaveBeenCalled()
  })

  it('AdminWorkspaceSwitcher renders and fetches /api/admin/analytics/dashboard for a super_admin', async () => {
    roleRef.current = { systemRole: 'super_admin', isAdmin: true, isSuperAdmin: true, isLoading: false }
    requestMock.mockResolvedValue({
      overview: { total_cost: 0, total_tokens: 0, total_requests: 0, total_workspaces: 1, daily_average: 0, projected_monthly: 0 },
      workspaces: [],
    })
    wrap(<AdminWorkspaceSwitcher onWorkspaceChange={vi.fn()} />)
    await waitFor(() => expect(requestMock).toHaveBeenCalledWith('/api/admin/analytics/dashboard?period=30d'))
  })

  it('AnalyticsPage hides Admin, Tools & Integrations tabs and switcher for an Enterprise install admin and never calls /api/admin/analytics/dashboard', () => {
    roleRef.current = { systemRole: 'admin', isAdmin: true, isSuperAdmin: false, isLoading: false }
    wrap(<AnalyticsPage />)
    expect(screen.getByText('OverviewBody')).toBeTruthy()
    expect(screen.queryByRole('tab', { name: /Admin/i })).toBeNull()
    expect(screen.queryByRole('tab', { name: /Tools & Integrations/i })).toBeNull()
    expect(requestMock).not.toHaveBeenCalled()
  })

  it('AnalyticsPage shows Admin, Tools & Integrations tabs and switcher for a super_admin, and falls back to overview if super_admin is lost', async () => {
    roleRef.current = { systemRole: 'super_admin', isAdmin: true, isSuperAdmin: true, isLoading: false }
    requestMock.mockResolvedValue({
      overview: { total_cost: 0, total_tokens: 0, total_requests: 0, total_workspaces: 1, daily_average: 0, projected_monthly: 0 },
      workspaces: [],
    })
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    const { rerender } = render(
      <QueryClientProvider client={client}>
        <AnalyticsPage />
      </QueryClientProvider>,
    )
    const toolsTab = screen.getByRole('tab', { name: /Tools & Integrations/i })
    expect(screen.getByRole('tab', { name: /Admin/i })).toBeTruthy()
    expect(toolsTab).toBeTruthy()
    await waitFor(() => expect(requestMock).toHaveBeenCalledWith('/api/admin/analytics/dashboard?period=30d'))

    // A Radix tab opens on mouse down.
    fireEvent.mouseDown(toolsTab, { button: 0 })
    expect(address.query).toBe('tab=tools')
    roleRef.current = { systemRole: 'admin', isAdmin: true, isSuperAdmin: false, isLoading: false }
    rerender(
      <QueryClientProvider client={client}>
        <AnalyticsPage />
      </QueryClientProvider>,
    )
    expect(screen.queryByRole('tab', { name: /Tools & Integrations/i })).toBeNull()
    expect(screen.getByText('OverviewBody')).toBeTruthy()
  })
})

describe('the open tab is kept in the address (PRD-315 2.33)', () => {
  const asMember = () => { roleRef.current = { systemRole: 'user', isAdmin: false, isSuperAdmin: false, isLoading: false } }

  it('opens the tab the address names', async () => {
    asMember()
    address.query = 'tab=costs'
    wrap(<AnalyticsPage />)
    expect(await screen.findByText('CostsBody')).toBeTruthy()
    expect(screen.queryByText('OverviewBody')).toBeNull()
  })

  it.each(['', 'tab=nothing', 'tab=admin', 'tab=tools'])('opens Overview for "%s"', (query) => {
    asMember()
    address.query = query
    wrap(<AnalyticsPage />)
    expect(screen.getByText('OverviewBody')).toBeTruthy()
    expect(screen.queryByText('AdminAnalyticsBody')).toBeNull()
  })

  it('writes a picked tab to the address in place, so Back leaves the page', () => {
    asMember()
    wrap(<AnalyticsPage />)
    fireEvent.mouseDown(screen.getByRole('tab', { name: /Agents/i }), { button: 0 })
    expect(address.replace).toHaveBeenCalledTimes(1)
    expect(address.replace).toHaveBeenCalledWith('/analytics?tab=agents', { scroll: false })
  })
})

describe('the time range of a tab (PRD-315 6.6)', () => {
  const offered = (tab: string) => rangeForTab(tab, '30').ranges.map(({ label }) => label)

  it('offers a day on LLM & Costs, and not on the tabs whose reads refuse one', () => {
    expect(offered('costs')).toEqual(['24 hours', '7 days', '30 days', '90 days'])
    for (const tab of ['overview', 'agents', 'workflows', 'documents', 'tools', 'admin']) {
      expect(offered(tab)).toEqual(['7 days', '30 days', '90 days'])
    }
  })

  it('is the one picked, and the shortest a tab has when it has not got that one', () => {
    expect(rangeForTab('costs', '1').value).toBe('1')
    expect(rangeForTab('overview', '1').value).toBe('7')
    expect(rangeForTab('overview', '90').value).toBe('90')
  })

  it('is handed to LLM & Costs as its days', async () => {
    roleRef.current = { systemRole: 'user', isAdmin: false, isSuperAdmin: false, isLoading: false }
    address.query = 'tab=costs'
    wrap(<AnalyticsPage />)
    expect(await screen.findByText('30 day range')).toBeTruthy()
    expect(screen.getAllByRole('combobox')).toHaveLength(1)
    expect(screen.getByRole('combobox', { name: 'Time range' })).toBeTruthy()
  })
})

describe('Refresh (PRD-315 3.3)', () => {
  it('forgets the documents read past the first batch, which a refetch leaves as they were', () => {
    roleRef.current = { systemRole: 'user', isAdmin: false, isSuperAdmin: false, isLoading: false }
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    client.setQueryData(unifiedAnalyticsKeys.moreDocuments(), { pages: [[{ id: '501' }]], pageParams: [500] })
    render(<QueryClientProvider client={client}><AnalyticsPage /></QueryClientProvider>)
    fireEvent.click(screen.getByRole('button', { name: 'Refresh' }))
    expect(client.getQueryData(unifiedAnalyticsKeys.moreDocuments())).toBeUndefined()
  })

  it('asks for a figure on screen once', async () => {
    roleRef.current = { systemRole: 'user', isAdmin: false, isSuperAdmin: false, isLoading: false }
    const readFigure = vi.fn().mockResolvedValue(7)
    function Figure() {
      const { data } = useQuery({ queryKey: unifiedAnalyticsKeys.overview(30), queryFn: readFigure })
      return <span>{`Figure ${data}`}</span>
    }
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(<QueryClientProvider client={client}><AnalyticsPage /><Figure /></QueryClientProvider>)
    await screen.findByText('Figure 7')

    fireEvent.click(screen.getByRole('button', { name: 'Refresh' }))
    await waitFor(() => expect(client.isFetching()).toBe(0))
    expect(readFigure).toHaveBeenCalledTimes(2)
  })

  it('has the agents the figures share read again', () => {
    roleRef.current = { systemRole: 'user', isAdmin: false, isSuperAdmin: false, isLoading: false }
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    client.setQueryData(analyticsRosterKey(), [])
    render(<QueryClientProvider client={client}><AnalyticsPage /></QueryClientProvider>)
    fireEvent.click(screen.getByRole('button', { name: 'Refresh' }))
    expect(client.getQueryState(analyticsRosterKey())?.isInvalidated).toBe(true)
  })
})
