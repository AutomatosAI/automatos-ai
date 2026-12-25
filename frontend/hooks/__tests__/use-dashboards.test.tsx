/**
 * PRD-300 US-209 — the dashboard reads: keyed by workspace, asked for only while the install has dashboards on, and
 * the figures re-read on a timer only for a dashboard with a stored source.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { renderHook, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import React from 'react'

const api = vi.hoisted(() => ({
  listDashboards: vi.fn(),
  getDashboardStarters: vi.fn(),
  getDashboard: vi.fn(),
  getDashboardData: vi.fn(),
  listDashboardVersions: vi.fn(),
  compareDashboard: vi.fn(),
}))
interface Scope {
  workspace: { readonly id: string; readonly dashboards: boolean } | null
}
const scope = vi.hoisted((): Scope => ({ workspace: { id: 'ws-1', dashboards: true } }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ workspace: scope.workspace }) }))

import { DATA_EVERY_MS, useDashboard, useDashboardData } from '@/hooks/use-dashboard'
import { useDashboardCompare, useDashboardVersions } from '@/hooks/use-dashboard-history'
import { dashboardKeys, useDashboards } from '@/hooks/use-dashboards'
import { parseDashboardAnswer } from '@/lib/dashboards/parse'
import { DASHBOARD_ID, readAnswer } from '@/lib/dashboards/__tests__/fixtures'

function setup() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const wrapper = ({ children }: { children: React.ReactNode }) =>
    React.createElement(QueryClientProvider, { client }, children)
  return { client, wrapper }
}

function parsedRead(total = 42) {
  const answer = parseDashboardAnswer(readAnswer(total))
  if (answer === null) throw new Error('the fixture is not a read')
  return answer
}

afterEach(() => {
  vi.clearAllMocks()
  scope.workspace = { id: 'ws-1', dashboards: true }
})

describe('useDashboards', () => {
  it('reads the list under the workspace key', async () => {
    api.listDashboards.mockResolvedValue([])
    const { client, wrapper } = setup()
    const { result } = renderHook(() => useDashboards(), { wrapper })
    await waitFor(() => expect(result.current.isSuccess).toBe(true))
    expect(client.getQueryData(dashboardKeys.list('ws-1'))).toEqual([])
  })

  it('asks for nothing while dashboards are off', () => {
    scope.workspace = { id: 'ws-1', dashboards: false }
    const { wrapper } = setup()
    renderHook(() => useDashboards(), { wrapper })
    expect(api.listDashboards).not.toHaveBeenCalled()
  })
})

/** A read of a dashboard whose only source is the workspace's own data: nothing but a read brings its figures. */
function builtInRead(total: number) {
  const answer = parsedRead(total)
  const shown = answer.messages[0]
  const feeds = { tasks: { source: { kind: 'automatos', read: 'board.stats' }, shape: { kind: 'count' } } }
  const createSurface = { ...shown.createSurface, metadata: { extensions: { app_automatos_feeds: feeds } } }
  return { ...answer, messages: [{ ...shown, createSurface }] }
}

describe('useDashboardData', () => {
  it('re-reads the figures every minute for a dashboard with a source from a connected app', async () => {
    api.getDashboard.mockResolvedValue(parsedRead())
    api.getDashboardData.mockResolvedValue({ messages: [], refreshed_at: null, feeds: {} })
    const { wrapper } = setup()
    const { result } = renderHook(() => useDashboardData(DASHBOARD_ID), { wrapper })
    await waitFor(() => expect(api.getDashboard).toHaveBeenCalledWith(DASHBOARD_ID))
    await waitFor(() => expect(result.current.data).toBeDefined())
    expect(DATA_EVERY_MS).toBe(60_000)
  })

  it('asks for nothing for a dashboard whose sources are all read as the page opens', async () => {
    api.getDashboard.mockResolvedValue(builtInRead(42))
    const { wrapper } = setup()
    const { result } = renderHook(() => ({ read: useDashboard(DASHBOARD_ID), data: useDashboardData(DASHBOARD_ID) }), { wrapper })
    await waitFor(() => expect(result.current.read.isSuccess).toBe(true))
    expect(api.getDashboardData).not.toHaveBeenCalled()
  })

  it('shows the figures of each new read of such a dashboard, though its version is the same', async () => {
    api.getDashboard.mockResolvedValue(builtInRead(42))
    const { client, wrapper } = setup()
    const { result } = renderHook(() => useDashboardData(DASHBOARD_ID), { wrapper })
    await waitFor(() => expect(result.current.data?.feeds.orders).toEqual(builtInRead(42).feeds.orders))
    api.getDashboard.mockResolvedValue(builtInRead(57))
    await client.invalidateQueries(dashboardKeys.one('ws-1', DASHBOARD_ID))
    await waitFor(() => expect(result.current.data?.feeds.orders).toEqual(builtInRead(57).feeds.orders))
    expect(api.getDashboardData).not.toHaveBeenCalled()
  })

  it('opens such a dashboard again on the figures of its latest read, not on those kept from the last visit', async () => {
    const { client, wrapper } = setup()
    client.setQueryData(dashboardKeys.one('ws-1', DASHBOARD_ID), builtInRead(42))
    const visit = renderHook(() => useDashboardData(DASHBOARD_ID), { wrapper })
    await waitFor(() => expect(visit.result.current.data?.feeds.orders).toEqual(builtInRead(42).feeds.orders))
    visit.unmount()
    client.setQueryData(dashboardKeys.one('ws-1', DASHBOARD_ID), builtInRead(57))
    const { result } = renderHook(() => useDashboardData(DASHBOARD_ID), { wrapper })
    await waitFor(() => expect(result.current.data?.feeds.orders).toEqual(builtInRead(57).feeds.orders))
  })

  it('starts from the figures a cached read carries', async () => {
    const { client, wrapper } = setup()
    client.setQueryData(dashboardKeys.one('ws-1', DASHBOARD_ID), parsedRead(7))
    const { result } = renderHook(() => useDashboardData(DASHBOARD_ID), { wrapper })
    expect(result.current.data?.feeds.orders.data).toEqual(parsedRead(7).feeds.orders.data)
    expect(result.current.data?.messages[0].updateDataModel.path).toBe('/feeds')
    expect(api.getDashboardData).not.toHaveBeenCalled()
  })
})

describe('the history reads', () => {
  it('reads the versions, and compares only when asked', async () => {
    api.listDashboardVersions.mockResolvedValue([])
    const { wrapper } = setup()
    renderHook(() => ({ versions: useDashboardVersions(DASHBOARD_ID), compare: useDashboardCompare(DASHBOARD_ID, null) }), {
      wrapper,
    })
    await waitFor(() => expect(api.listDashboardVersions).toHaveBeenCalledWith(DASHBOARD_ID))
    expect(api.compareDashboard).not.toHaveBeenCalled()
  })
})
