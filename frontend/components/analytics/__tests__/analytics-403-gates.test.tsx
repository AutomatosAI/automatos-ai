/**
 * Verifies role-gated background fetches on Analytics and Command Centre so
 * non-super-admins never trigger 403s on super_admin endpoints and non-admin
 * workspace members never poll /api/kpi/* every 60s.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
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
import { AnalyticsOpenRouterCredits } from '@/components/analytics/analytics-openrouter-credits'
import { CommandCentreDashboard } from '@/components/activity/widgets/command-centre-dashboard'
import { AgentPerformanceWidget } from '@/components/activity/widgets/agent-performance-widget'
import { PlaybookMetricsWidget } from '@/components/activity/widgets/playbook-metrics-widget'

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

  it('does not re-fetch /api/channels/analytics when isSuperAdmin resolves from false to true', async () => {
    roleRef.current = { systemRole: 'user', isAdmin: false, isSuperAdmin: false, isLoading: true }
    requestMock.mockResolvedValue({})
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    const { rerender } = render(
      <QueryClientProvider client={client}>
        <AnalyticsOverview days={30} />
      </QueryClientProvider>,
    )

    await waitFor(() => expect(requestMock).toHaveBeenCalledWith('/api/channels/analytics'))
    expect(requestMock).not.toHaveBeenCalledWith('/api/heartbeat/analytics')

    roleRef.current = { systemRole: 'super_admin', isAdmin: true, isSuperAdmin: true, isLoading: false }
    rerender(
      <QueryClientProvider client={client}>
        <AnalyticsOverview days={30} />
      </QueryClientProvider>,
    )

    await waitFor(() => expect(requestMock).toHaveBeenCalledWith('/api/heartbeat/analytics'))
    const channelCalls = requestMock.mock.calls.filter(([path]) => path === '/api/channels/analytics')
    expect(channelCalls).toHaveLength(1)
  })
})

describe('AnalyticsOpenRouterCredits Sync Activity super_admin gate', () => {
  const mockOpenRouterResponses = () => {
    requestMock.mockImplementation(async (path: string) => {
      if (path === '/api/analytics/llm/openrouter/credits') {
        return { total_credits: 50, total_usage: 10 }
      }
      if (path === '/api/analytics/llm/openrouter/key-info') {
        return { limit: 50, limit_remaining: 40, usage_daily: 1, usage_weekly: 5, usage_monthly: 10, is_free_tier: false, rate_limit: {} }
      }
      return {}
    })
  }

  const OPEN = { open: true, onOpenChange: () => undefined }

  it('hides the Sync Activity button for non-super-admins', async () => {
    roleRef.current = { systemRole: 'admin', isAdmin: true, isSuperAdmin: false, isLoading: false }
    mockOpenRouterResponses()
    wrap(<AnalyticsOpenRouterCredits opening={OPEN} />)

    await waitFor(() => expect(screen.getByText('Remaining balance now')).toBeTruthy())
    expect(screen.queryByRole('button', { name: /Sync Activity/i })).toBeNull()
  })

  it('shows the Sync Activity button for super_admin', async () => {
    roleRef.current = { systemRole: 'super_admin', isAdmin: true, isSuperAdmin: true, isLoading: false }
    mockOpenRouterResponses()
    wrap(<AnalyticsOpenRouterCredits opening={OPEN} />)

    await waitFor(() => expect(screen.getByRole('button', { name: /Sync Activity/i })).toBeTruthy())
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
  it('hides KPI widgets from grid and Customize popover and does not poll /api/kpi/* for plain workspace editors/viewers', () => {
    roleRef.current = { systemRole: 'user', isAdmin: false, isSuperAdmin: false, isLoading: false }
    wsRef.current = { workspace: { id: 'ws-1', role: 'editor' } }
    wrap(<CommandCentreDashboard period="1d" />)

    expect(screen.getByText('NeedsYou')).toBeTruthy()
    expect(screen.queryByText(/Cost Tracker/i)).toBeNull()
    expect(requestMock).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole('button', { name: /Customize/i }))
    fireEvent.click(screen.getByRole('button', { name: /Widgets/i }))
    expect(screen.getByText('Show / Hide Widgets')).toBeTruthy()
    expect(screen.queryByText('Cost Tracker')).toBeNull()
    expect(screen.queryByText('Agent Performance')).toBeNull()
    expect(screen.queryByText('Playbook Metrics')).toBeNull()
  })

  it('renders Cost Tracker and fetches /api/kpi/cost-tracker for workspace owners/admins', async () => {
    roleRef.current = { systemRole: 'user', isAdmin: false, isSuperAdmin: false, isLoading: false }
    wsRef.current = { workspace: { id: 'ws-1', role: 'admin' } }
    requestMock.mockResolvedValue({ total_cost: 0, change_pct: 0, daily_trend: [], top_agents: [], period: '1d' })
    // PRD-292 D10: Cost Tracker is behind Customize by default; a layout saved before that change still shows it.
    window.localStorage.setItem(
      'automatos:command-centre-v5',
      JSON.stringify({ order: [], hidden: ['agent-performance', 'playbook-metrics', 'self-learning'] }),
    )
    wrap(<CommandCentreDashboard period="1d" />)

    await waitFor(() => expect(requestMock).toHaveBeenCalledWith('/api/kpi/cost-tracker?period=1d'))
    expect(screen.getByText(/Cost Tracker/i)).toBeTruthy()
  })

  it('AgentPerformanceWidget and PlaybookMetricsWidget with enabled=false do not fetch or show a stuck spinner', () => {
    const perf = wrap(<AgentPerformanceWidget period="1d" enabled={false} />)
    expect(perf.container.querySelector('.animate-spin')).toBeNull()
    expect(screen.getByText('No agent activity')).toBeTruthy()
    perf.unmount()

    const pb = wrap(<PlaybookMetricsWidget period="1d" enabled={false} />)
    expect(pb.container.querySelector('.animate-spin')).toBeNull()
    expect(screen.getByText('No playbook runs yet')).toBeTruthy()
    expect(requestMock).not.toHaveBeenCalled()
  })
})
