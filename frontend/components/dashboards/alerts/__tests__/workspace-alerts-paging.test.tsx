/**
 * PRD-300 dashboards review, package 5, FE-18: the alerts page loads past its first page, counts firing alerts on
 * the server, and asks again while it is open; a failed refresh and a failed "Load more" each say what failed and
 * retry that.
 */
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  get: vi.fn().mockResolvedValue({ datasources: [] }),
  listWorkspaceAlerts: vi.fn(),
}))

const workspaceState = vi.hoisted(() => ({
  workspace: { id: 'ws-1', name: 'Acme', role: 'owner' as string, dashboards: true },
}))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => workspaceState,
  useWorkspaceOptional: () => workspaceState,
}))

import type { WorkspaceAlert, WorkspaceAlertsAnswer } from '@/lib/dashboards/types'
import { ALERTS_PAGE_SIZE, ALERTS_REFRESH_MS, nextAlertsOffset, useWorkspaceAlerts } from '../use-workspace-alerts'
import { WorkspaceAlertsPanel } from '../workspace-alerts-panel'

function alertRow(id: number): WorkspaceAlert {
  return {
    id, fingerprint: `fp-${id}`, alertname: `Alert${id}`, severity: 'warning', status: 'resolved',
    service: null, instance: null, labels: {}, annotations: {},
    starts_at: '2026-12-22T10:00:00Z', ends_at: null, generator_url: null,
    created_at: '2026-12-22T10:00:00Z', updated_at: null, resolved_at: null,
  }
}

function page(ids: readonly number[], total: number, firing: number): WorkspaceAlertsAnswer {
  return { alerts: ids.map((id) => alertRow(id)), count: ids.length, total, firing }
}

/** A failed read the hook does not try again by itself (a 4xx), so the test sees the failure at once. */
const REFUSED = Object.assign(new Error('refused'), { status: 400 })

const FIRST = Array.from({ length: ALERTS_PAGE_SIZE }, (_, i) => i + 1)
const TOTAL = ALERTS_PAGE_SIZE + 1

/** A wrapper around one query client for the whole test: the wrapper is drawn again on every render. */
function withQueries() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return function Wrapper({ children }: { readonly children: ReactNode }) {
    return <QueryClientProvider client={client}>{children}</QueryClientProvider>
  }
}

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  api.listWorkspaceAlerts.mockReset()
})

describe('workspace alerts paging (FE-18)', () => {
  it('takes the firing count from the server, not from the loaded rows', async () => {
    api.listWorkspaceAlerts.mockResolvedValue(page([1, 2], 2, 7))
    render(<WorkspaceAlertsPanel />, { wrapper: withQueries() })
    expect(await screen.findByTestId('workspace-alert-1')).toBeInTheDocument()
    expect(screen.getByText(/\(7 firing\)/)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Load more' })).toBeNull()
  })

  it('loads the next page from where the first ended and stops at the total', async () => {
    api.listWorkspaceAlerts.mockImplementation((params: { readonly offset?: number }) =>
      Promise.resolve(params.offset === ALERTS_PAGE_SIZE ? page([TOTAL], TOTAL, 0) : page(FIRST, TOTAL, 0)),
    )
    render(<WorkspaceAlertsPanel />, { wrapper: withQueries() })
    expect(await screen.findByTestId('workspace-alert-1')).toBeInTheDocument()
    expect(api.listWorkspaceAlerts).toHaveBeenCalledWith({ limit: ALERTS_PAGE_SIZE })
    expect(screen.queryByTestId(`workspace-alert-${TOTAL}`)).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Load more' }))
    expect(await screen.findByTestId(`workspace-alert-${TOTAL}`)).toBeInTheDocument()
    expect(api.listWorkspaceAlerts).toHaveBeenCalledWith({ limit: ALERTS_PAGE_SIZE, offset: ALERTS_PAGE_SIZE })
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Load more' })).toBeNull())
  })

  it('stops paging once the pages hold the total, or on an empty page', () => {
    expect(nextAlertsOffset(page([1, 2], 3, 0), [page([1, 2], 3, 0)])).toBe(2)
    expect(nextAlertsOffset(page([3], 3, 0), [page([1, 2], 3, 0), page([3], 3, 0)])).toBeUndefined()
    expect(nextAlertsOffset(page([], 5, 0), [page([], 5, 0)])).toBeUndefined()
  })

  it('asks the server again while the page is open', async () => {
    vi.useFakeTimers()
    api.listWorkspaceAlerts.mockResolvedValue(page([1], 1, 1))
    const { result } = renderHook(() => useWorkspaceAlerts('all', 'all', true), { wrapper: withQueries() })
    await act(async () => { await vi.advanceTimersByTimeAsync(0) })
    expect(result.current.firing).toBe(1)
    expect(api.listWorkspaceAlerts).toHaveBeenCalledTimes(1)

    api.listWorkspaceAlerts.mockResolvedValue(page([2, 1], 2, 2))
    await act(async () => { await vi.advanceTimersByTimeAsync(ALERTS_REFRESH_MS) })
    // react-query hands the answer on in a timer of 0 ms set once the refresh resolves: run that one too
    await act(async () => { await vi.advanceTimersByTimeAsync(0) })
    expect(api.listWorkspaceAlerts).toHaveBeenCalledTimes(2)
    expect(result.current.firing).toBe(2)
    expect(result.current.alerts.map((a) => a.id)).toEqual([2, 1])
  })

  it('says a failed refresh is a refresh, and its Try again asks the server again', async () => {
    api.listWorkspaceAlerts.mockResolvedValue(page([1], 1, 1))
    const { result } = renderHook(() => useWorkspaceAlerts('all', 'all', true), { wrapper: withQueries() })
    await waitFor(() => expect(result.current.alerts).toHaveLength(1))

    api.listWorkspaceAlerts.mockRejectedValue(REFUSED)
    await act(async () => { result.current.refetch() })
    await waitFor(() => expect(result.current.refreshFailed).toBe(true))
    expect(result.current.moreFailed).toBe(false)
    expect(result.current.alerts).toHaveLength(1)

    api.listWorkspaceAlerts.mockResolvedValue(page([2, 1], 2, 2))
    await act(async () => { result.current.refetch() })
    await waitFor(() => expect(result.current.refreshFailed).toBe(false))
    expect(result.current.alerts.map((a) => a.id)).toEqual([2, 1])
  })

  it('says a failed Load more is one, and its Try again asks for that page again', async () => {
    api.listWorkspaceAlerts.mockImplementation((params: { readonly offset?: number }) =>
      params.offset === ALERTS_PAGE_SIZE ? Promise.reject(REFUSED) : Promise.resolve(page(FIRST, TOTAL, 0)),
    )
    render(<WorkspaceAlertsPanel />, { wrapper: withQueries() })
    expect(await screen.findByTestId('workspace-alert-1')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Load more' }))
    expect(await screen.findByText(/Could not load more alerts/)).toBeInTheDocument()
    expect(screen.queryByText(/Could not refresh/)).toBeNull()

    api.listWorkspaceAlerts.mockImplementation((params: { readonly offset?: number }) =>
      Promise.resolve(params.offset === ALERTS_PAGE_SIZE ? page([TOTAL], TOTAL, 0) : page(FIRST, TOTAL, 0)),
    )
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(await screen.findByTestId(`workspace-alert-${TOTAL}`)).toBeInTheDocument()
    await waitFor(() => expect(screen.queryByText(/Could not load more alerts/)).toBeNull())
  })
})
