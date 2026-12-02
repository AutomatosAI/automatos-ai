/**
 * Verifies role-gated background fetches on Analytics and Command Centre so
 * non-super-admins never trigger 403s on super_admin endpoints and non-admin
 * workspace members never poll /api/kpi/* every 60s.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const roleRef = vi.hoisted(() => ({
  current: { systemRole: 'admin' as 'super_admin' | 'admin' | 'user', isAdmin: true, isSuperAdmin: false, isLoading: false },
}))
const wsRef = vi.hoisted(() => ({
  current: { workspace: { id: 'ws-1', role: 'editor' as string } },
}))
const requestMock = vi.hoisted(() => vi.fn())

vi.mock('framer-motion', () => ({
  motion: { div: ({ children, className }: { children?: ReactNode; className?: string }) => <div className={className}>{children}</div> },
}))
vi.mock('@/contexts/role-context', () => ({
  useSystemRole: () => roleRef.current,
  useSystemRoleOptional: () => roleRef.current,
}))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspaceOptional: () => wsRef.current,
}))
vi.mock('@/lib/api-client', () => ({
  apiClient: {
    request: requestMock,
    getAgents: vi.fn().mockResolvedValue([]),
    getWorkflowStatsDashboard: vi.fn().mockResolvedValue(null),
    getAnalyticsOverview: vi.fn().mockResolvedValue(null),
  },
  getAdminWorkspaceOverride: () => null,
  setAdminWorkspaceOverride: vi.fn(),
}))
vi.mock('@/components/analytics/analytics-plan-usage', () => ({ AnalyticsPlanUsage: () => null }))
vi.mock('@/components/analytics/analytics-recommendations', () => ({ AnalyticsRecommendations: () => null }))
vi.mock('@/components/activity/widgets/needs-you-widget', () => ({ NeedsYouWidget: () => <div>NeedsYou</div> }))
vi.mock('@/components/activity/widgets/activity-widget', () => ({ ActivityWidget: () => <div>Activity</div> }))
vi.mock('@/components/activity/widgets/board-glance-widget', () => ({ BoardGlanceWidget: () => <div>BoardGlance</div> }))
vi.mock('@/components/activity/widgets/schedule-widget', () => ({ ScheduleWidget: () => <div>Schedule</div> }))
vi.mock('@/components/activity/widgets/agent-reports-widget', () => ({ AgentReportsWidget: () => <div>AgentReports</div> }))
vi.mock('@/components/activity/widgets/self-learning-health-widget', () => ({ SelfLearningHealthWidget: () => <div>SelfLearning</div> }))

import { AnalyticsOverview } from '@/components/analytics/analytics-overview'
import { AnalyticsAdmin } from '@/components/analytics/analytics-admin'
import { CommandCentreDashboard } from '@/components/activity/widgets/command-centre-dashboard'

function wrap(ui: React.ReactElement) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<QueryClientProvider client={client}>{ui}</QueryClientProvider>)
}

afterEach(() => {
  requestMock.mockReset()
  window.localStorage.clear()
})

describe('AnalyticsOverview heartbeat super_admin gate', () => {
  it('skips /api/heartbeat/analytics and hides Heartbeat Activity for non-super-admins', async () => {
    roleRef.current = { systemRole: 'admin', isAdmin: true, isSuperAdmin: false, isLoading: false }
    requestMock.mockResolvedValue({})
    wrap(<AnalyticsOverview days={30} />)

    await waitFor(() => expect(requestMock).toHaveBeenCalledWith('/api/channels/analytics'))
    expect(requestMock).not.toHaveBeenCalledWith('/api/heartbeat/analytics')
    expect(screen.queryByText(/Heartbeat Activity/i)).toBeNull()
  })

  it('fetches /api/heartbeat/analytics and renders Heartbeat Activity for super_admin', async () => {
    roleRef.current = { systemRole: 'super_admin', isAdmin: true, isSuperAdmin: true, isLoading: false }
    requestMock.mockResolvedValue({ today: { total_heartbeats: 3, successes: 3, errors: 0, total_tokens: 100 }, recent_events: [] })
    wrap(<AnalyticsOverview days={30} />)

    await waitFor(() => expect(requestMock).toHaveBeenCalledWith('/api/heartbeat/analytics'))
    expect(screen.getByText(/Heartbeat Activity/i)).toBeTruthy()
  })
})

describe('AnalyticsAdmin defense-in-depth super_admin gate', () => {
  it('renders nothing and never fetches /api/admin/analytics/* for non-super-admins', () => {
    roleRef.current = { systemRole: 'admin', isAdmin: true, isSuperAdmin: false, isLoading: false }
    const { container } = wrap(<AnalyticsAdmin days={30} />)
    expect(container.innerHTML).toBe('')
    expect(requestMock).not.toHaveBeenCalled()
  })
})

describe('CommandCentreDashboard KPI workspace-admin gate', () => {
  it('hides KPI widgets and does not poll /api/kpi/* for plain workspace editors/viewers', () => {
    roleRef.current = { systemRole: 'user', isAdmin: false, isSuperAdmin: false, isLoading: false }
    wsRef.current = { workspace: { id: 'ws-1', role: 'editor' } }
    wrap(<CommandCentreDashboard period="1d" />)

    expect(screen.getByText('NeedsYou')).toBeTruthy()
    expect(screen.queryByText(/Cost Tracker/i)).toBeNull()
    expect(requestMock).not.toHaveBeenCalled()
  })

  it('renders Cost Tracker and fetches /api/kpi/cost-tracker for workspace owners/admins', async () => {
    roleRef.current = { systemRole: 'user', isAdmin: false, isSuperAdmin: false, isLoading: false }
    wsRef.current = { workspace: { id: 'ws-1', role: 'admin' } }
    requestMock.mockResolvedValue({ total_cost: 0, change_pct: 0, daily_trend: [], top_agents: [], period: '1d' })
    wrap(<CommandCentreDashboard period="1d" />)

    await waitFor(() => expect(requestMock).toHaveBeenCalledWith('/api/kpi/cost-tracker?period=1d'))
    expect(screen.getByText(/Cost Tracker/i)).toBeTruthy()
  })
})
