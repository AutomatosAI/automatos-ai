/**
 * Cross-workspace platform analytics (`/api/admin/analytics/dashboard`) require literal
 * `system_role === 'super_admin'` on the backend (`core/auth/super_admin.py`). Enterprise
 * install admins (`bootstrapAdmins`) have `system_role === 'admin'` (`isAdmin === true`,
 * `isSuperAdmin === false`), so `AdminWorkspaceSwitcher` and the Analytics Admin tab must not
 * mount or poll `/api/admin/analytics/dashboard` for them.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const roleRef = vi.hoisted(() => ({
  current: { systemRole: 'admin' as 'super_admin' | 'admin' | 'user', isAdmin: true, isSuperAdmin: false, isLoading: false },
}))
const requestMock = vi.hoisted(() => vi.fn())

vi.mock('@/contexts/role-context', () => ({
  useSystemRole: () => roleRef.current,
}))
vi.mock('@/lib/api-client', () => ({
  apiClient: { request: requestMock },
  getAdminWorkspaceOverride: () => null,
  setAdminWorkspaceOverride: vi.fn(),
}))
vi.mock('@/components/analytics/analytics-overview', () => ({ AnalyticsOverview: () => <div>OverviewBody</div> }))
vi.mock('@/components/analytics/analytics-agents', () => ({ AnalyticsAgents: () => null }))
vi.mock('@/components/analytics/analytics-workflows', () => ({ AnalyticsWorkflows: () => null }))
vi.mock('@/components/analytics/analytics-documents', () => ({ AnalyticsDocuments: () => null }))
vi.mock('@/components/analytics/analytics-costs', () => ({ AnalyticsCosts: () => null }))
vi.mock('@/components/analytics/analytics-composio', () => ({ AnalyticsComposio: () => null }))
vi.mock('@/components/analytics/analytics-admin', () => ({ AnalyticsAdmin: () => <div>AdminAnalyticsBody</div> }))

import { AdminWorkspaceSwitcher } from '@/components/analytics/admin-workspace-switcher'
import { AnalyticsPage } from '@/components/analytics/analytics-page'

function wrap(ui: React.ReactElement) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<QueryClientProvider client={client}>{ui}</QueryClientProvider>)
}

afterEach(() => {
  requestMock.mockReset()
})

describe('super-admin gating for /api/admin/analytics/dashboard', () => {
  it('AdminWorkspaceSwitcher renders nothing and does not fetch for an Enterprise install admin (system_role=admin)', () => {
    roleRef.current = { systemRole: 'admin', isAdmin: true, isSuperAdmin: false, isLoading: false }
    const { container } = wrap(<AdminWorkspaceSwitcher />)
    expect(container.innerHTML).toBe('')
    expect(requestMock).not.toHaveBeenCalled()
  })

  it('AdminWorkspaceSwitcher renders and fetches /api/admin/analytics/dashboard for a super_admin', async () => {
    roleRef.current = { systemRole: 'super_admin', isAdmin: true, isSuperAdmin: true, isLoading: false }
    requestMock.mockResolvedValue({
      overview: { total_cost: 0, total_tokens: 0, total_requests: 0, total_workspaces: 1, daily_average: 0, projected_monthly: 0 },
      workspaces: [],
    })
    wrap(<AdminWorkspaceSwitcher />)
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

    fireEvent.click(toolsTab)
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
