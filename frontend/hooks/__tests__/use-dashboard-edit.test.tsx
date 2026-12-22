/**
 * PRD-300 US-209 — the dashboard writes put the server's answer in the cache, and a refresh asked for again inside a
 * minute (429) gives the seconds to wait instead of an error toast.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, renderHook, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import React from 'react'

const api = vi.hoisted(() => ({
  changeDashboard: vi.fn(),
  deleteDashboard: vi.fn(),
  refreshDashboard: vi.fn(),
  saveDashboardVersion: vi.fn(),
  draftDashboard: vi.fn(),
  getDashboard: vi.fn(),
}))
const toastError = vi.hoisted(() => vi.fn())

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ workspace: { id: 'ws-1', dashboards: true } }) }))
vi.mock('sonner', () => ({ toast: { error: toastError, success: vi.fn() } }))

import { useDashboardDraft } from '@/hooks/use-dashboard-draft'
import {
  useChangeDashboard,
  useDeleteDashboard,
  useRefreshDashboard,
  useSaveDashboardVersion,
} from '@/hooks/use-dashboard-edit'
import { dashboardKeys } from '@/hooks/use-dashboards'
import { parseDashboardAnswer, parseDashboardChange } from '@/lib/dashboards/parse'
import type { DashboardAnswer, DashboardListItem } from '@/lib/dashboards/types'
import { DASHBOARD_ID, RECORD, WORKED_DOCUMENT, changeAnswer, readAnswer } from '@/lib/dashboards/__tests__/fixtures'

const ONE = dashboardKeys.one('ws-1', DASHBOARD_ID)

function setup() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const wrapper = ({ children }: { children: React.ReactNode }) =>
    React.createElement(QueryClientProvider, { client }, children)
  return { client, wrapper }
}

function parsed<T>(value: T | null): T {
  if (value === null) throw new Error('the fixture is not of its shape')
  return value
}

afterEach(() => {
  vi.clearAllMocks()
})

describe('a write', () => {
  it("merges the server's answer into the cached read", async () => {
    const { client, wrapper } = setup()
    client.setQueryData(ONE, parsed(parseDashboardAnswer(readAnswer())))
    const renamed = parsed(parseDashboardChange(changeAnswer({ dashboard: { ...RECORD, title: 'Renamed' } })))
    api.changeDashboard.mockResolvedValue(renamed)
    api.getDashboard.mockReturnValue(new Promise(() => undefined))
    const { result } = renderHook(() => useChangeDashboard(DASHBOARD_ID), { wrapper })
    act(() => result.current.mutate({ title: 'Renamed' }))
    await waitFor(() => expect(result.current.isSuccess).toBe(true))
    const cached = client.getQueryData<DashboardAnswer>(ONE)
    expect(cached?.dashboard.title).toBe('Renamed')
    expect(cached?.messages).toHaveLength(1)
  })

  it('does not toast a refused save: the screen says it', async () => {
    api.saveDashboardVersion.mockRejectedValue(Object.assign(new Error('That chart has no series.'), { status: 422 }))
    const { wrapper } = setup()
    const { result } = renderHook(() => useSaveDashboardVersion(DASHBOARD_ID), { wrapper })
    act(() => result.current.mutate({ document: WORKED_DOCUMENT }))
    await waitFor(() => expect(result.current.isError).toBe(true))
    expect(toastError).not.toHaveBeenCalled()
  })

  it('takes a deleted dashboard out of the list', async () => {
    const { client, wrapper } = setup()
    const item: DashboardListItem = { ...RECORD, shown: true, waiting: null, can_approve: false }
    client.setQueryData(dashboardKeys.list('ws-1'), [item])
    api.deleteDashboard.mockResolvedValue({ deleted: DASHBOARD_ID, versions: 2 })
    const { result } = renderHook(() => useDeleteDashboard(DASHBOARD_ID), { wrapper })
    act(() => result.current.mutate())
    await waitFor(() => expect(result.current.isSuccess).toBe(true))
    expect(client.getQueryData(dashboardKeys.list('ws-1'))).toEqual([])
  })
})

describe('a refresh', () => {
  it('gives the seconds to wait from Retry-After, with no toast', async () => {
    const tooSoon = Object.assign(new Error('Refreshed less than a minute ago.'), {
      status: 429,
      headers: new Headers({ 'Retry-After': '42' }),
    })
    api.refreshDashboard.mockRejectedValue(tooSoon)
    const { wrapper } = setup()
    const { result } = renderHook(() => useRefreshDashboard(DASHBOARD_ID), { wrapper })
    act(() => result.current.mutate())
    await waitFor(() => expect(result.current.retryAfter).toBe(42))
    expect(toastError).not.toHaveBeenCalled()
  })

  it('toasts any other refusal', async () => {
    api.refreshDashboard.mockRejectedValue(Object.assign(new Error('Not found.'), { status: 404 }))
    const { wrapper } = setup()
    const { result } = renderHook(() => useRefreshDashboard(DASHBOARD_ID), { wrapper })
    act(() => result.current.mutate())
    await waitFor(() => expect(toastError).toHaveBeenCalledWith('Not found.'))
    expect(result.current.retryAfter).toBeNull()
  })
})

describe('a draft', () => {
  it("keeps the draft's figures under the workspace's draft key", async () => {
    const answer = { document: WORKED_DOCUMENT, messages: [WORKED_DOCUMENT], feeds: {} }
    api.draftDashboard.mockResolvedValue(answer)
    const { client, wrapper } = setup()
    const { result } = renderHook(() => useDashboardDraft(), { wrapper })
    act(() => result.current.mutate({ document: WORKED_DOCUMENT, dashboardId: DASHBOARD_ID }))
    await waitFor(() => expect(result.current.isSuccess).toBe(true))
    expect(api.draftDashboard).toHaveBeenCalledWith(WORKED_DOCUMENT, DASHBOARD_ID)
    expect(client.getQueryData(dashboardKeys.draft('ws-1'))).toEqual(answer)
  })
})
