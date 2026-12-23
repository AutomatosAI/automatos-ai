/**
 * PRD-315 3.3, 3.8 — the documents counted and paged by the server: the total covers what the page has not loaded, a
 * list goes on where the loaded page ends, and it says when there is no more.
 */
import type { ReactNode } from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'

const request = vi.hoisted(() => vi.fn())
const toastError = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({ apiClient: { request } }))
vi.mock('sonner', () => ({ toast: { error: toastError, success: vi.fn() } }))

import { documentQueryKeys } from '../use-document-api'
import { useDocumentPages, useDocumentTotals, useRefreshDocumentLists } from '../use-document-lists'

const documents = (from: number, count: number) =>
  Array.from({ length: count }, (_, index) => ({ id: from + index, filename: `file-${from + index}.pdf` }))

function wrapper() {
  const client = new QueryClient({ defaultOptions: { queries: { retryDelay: 0 } }, logger: { log: vi.fn(), warn: vi.fn(), error: vi.fn() } })
  return function Wrapper({ children }: { children: ReactNode }) {
    return <QueryClientProvider client={client}>{children}</QueryClientProvider>
  }
}

beforeEach(() => {
  request.mockReset()
  toastError.mockReset()
})

describe('useDocumentTotals', () => {
  it('reads the count for all teams, and for the team filter on screen', async () => {
    const scope = { total: 1942, chunks: 8000, statuses: { processed: 1930, failed: 12 } }
    request.mockResolvedValue({ counts: {}, untagged: 0, total: 1942, agent_outputs: 0, scope })
    const all = renderHook(() => useDocumentTotals(null), { wrapper: wrapper() })
    await waitFor(() => expect(all.result.current.data).toEqual(scope))
    expect(request).toHaveBeenLastCalledWith('/api/documents/team-counts')
    const sales = renderHook(() => useDocumentTotals('sales & ops'), { wrapper: wrapper() })
    await waitFor(() => expect(sales.result.current.data).toEqual(scope))
    expect(request).toHaveBeenLastCalledWith('/api/documents/team-counts?team=sales+%26+ops')
  })

  it('counts only what is kept in Automatos storage, apart from the count of everything (PRD-315 4.11)', async () => {
    request.mockImplementation(async (path: string) => ({ scope: { total: path.includes('synced=false') ? 3 : 5, chunks: 0, statuses: {} } }))
    const { result } = renderHook(() => ({ all: useDocumentTotals(null), kept: useDocumentTotals(null, false) }), { wrapper: wrapper() })
    await waitFor(() => expect(result.current.kept.data?.total).toBe(3))
    await waitFor(() => expect(result.current.all.data?.total).toBe(5))
    expect(request.mock.calls.map(([path]) => path).sort()).toEqual(['/api/documents/team-counts', '/api/documents/team-counts?synced=false'])
  })
})

describe('useDocumentPages', () => {
  it('asks for one list a page at a time, and ends at the total', async () => {
    request.mockResolvedValueOnce(documents(1, 2)).mockResolvedValueOnce(documents(3, 2))
    const { result } = renderHook(
      () => useDocumentPages({ team: 'sales', statuses: ['processed', 'completed'], pageSize: 2, total: 4 }),
      { wrapper: wrapper() },
    )
    await waitFor(() => expect(result.current.documents).toHaveLength(2))
    expect(request).toHaveBeenLastCalledWith('/api/documents/?team=sales&status=processed%2Ccompleted&skip=0&limit=2')
    expect(result.current.hasMore).toBe(true)
    await act(() => result.current.showMore())
    expect(request).toHaveBeenLastCalledWith('/api/documents/?team=sales&status=processed%2Ccompleted&skip=2&limit=2')
    await waitFor(() => expect(result.current.documents.map(({ id }) => id)).toEqual([1, 2, 3, 4]))
    expect(result.current.hasMore).toBe(false)
  })

  it('asks for only what is kept in Automatos storage (PRD-315 4.11)', async () => {
    request.mockResolvedValueOnce(documents(1, 1))
    const { result } = renderHook(() => useDocumentPages({ team: 'sales', synced: false, pageSize: 2 }), { wrapper: wrapper() })
    await waitFor(() => expect(result.current.documents).toHaveLength(1))
    expect(request.mock.calls).toEqual([['/api/documents/?team=sales&synced=false&skip=0&limit=2']])
  })

  it('goes on from the page already loaded without reading it again', async () => {
    request.mockResolvedValueOnce(documents(3, 1))
    const firstPage = documents(1, 2)
    const { result } = renderHook(() => useDocumentPages({ team: null, pageSize: 2, firstPage }), { wrapper: wrapper() })
    expect(result.current.documents).toHaveLength(2)
    expect(request).not.toHaveBeenCalled()
    await act(() => result.current.showMore())
    expect(request.mock.calls).toEqual([['/api/documents/?skip=2&limit=2']])
    await waitFor(() => expect(result.current.documents).toHaveLength(3))
    expect(result.current.hasMore).toBe(false)
  })

  it('shows a first page read a while ago at once, and reads it again', async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    client.setQueryData([...documentQueryKeys.documents, 'sales'], documents(1, 2), { updatedAt: Date.now() - 5 * 60_000 })
    request.mockResolvedValueOnce(documents(1, 1))
    const { result } = renderHook(() => useDocumentPages({ team: 'sales', pageSize: 2, firstPage: documents(1, 2) }), {
      wrapper: ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>,
    })
    expect(result.current.documents).toHaveLength(2)
    await waitFor(() => expect(result.current.documents).toHaveLength(1))
    expect(request.mock.calls).toEqual([['/api/documents/?team=sales&skip=0&limit=2']])
  })

  it('tells the person when the next page cannot be read, and keeps what is on screen', async () => {
    request.mockRejectedValue(new Error('network'))
    const { result } = renderHook(() => useDocumentPages({ team: null, pageSize: 2, firstPage: documents(1, 2) }), { wrapper: wrapper() })
    await act(() => result.current.showMore())
    expect(toastError).toHaveBeenCalledWith('Could not load more documents')
    expect(result.current.documents).toHaveLength(2)
    expect(result.current.error).toBeNull()
  })
})

describe('useRefreshDocumentLists', () => {
  it('reads the count on screen again', async () => {
    request.mockResolvedValue({ scope: { total: 1, chunks: 0, statuses: { processed: 1 } } })
    const { result } = renderHook(() => ({ totals: useDocumentTotals(null), refresh: useRefreshDocumentLists() }), { wrapper: wrapper() })
    await waitFor(() => expect(result.current.totals.data?.total).toBe(1))
    request.mockResolvedValue({ scope: { total: 2, chunks: 0, statuses: { processed: 2 } } })
    await act(() => result.current.refresh())
    await waitFor(() => expect(result.current.totals.data?.total).toBe(2))
  })
})
