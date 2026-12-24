/** The catalogue's size and its category pills come from one read of `GET /api/tools/stats`. */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { renderHook, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/lib/auth-hooks', () => ({ useAuth: () => ({ isLoaded: true, isSignedIn: true }) }))
vi.mock('sonner', () => ({ toast: vi.fn() }))

import { useToolCategories, useToolsStats } from '@/hooks/use-tools-api'

const LAST_SYNCED = '2026-12-01T08:00:00+00:00'

function readBoth() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return renderHook(() => ({ stats: useToolsStats().data, categories: useToolCategories().data }), {
    wrapper: ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>,
  })
}

beforeEach(() => { api.get.mockReset() })

describe('the figures of the app catalogue', () => {
  it('are read once for the size, the last sync and the categories', async () => {
    api.get.mockResolvedValue({ total_apps: 900, last_synced: LAST_SYNCED, categories: { Email: 3, Productivity: 40 } })
    const { result } = readBoth()
    await waitFor(() => expect(result.current.stats).toEqual({ total_tools: 900, last_synced: LAST_SYNCED }))
    expect(result.current.categories).toEqual([
      { id: 'Productivity', name: 'Productivity', count: 40 },
      { id: 'Email', name: 'Email', count: 3 },
    ])
    expect(api.get.mock.calls).toEqual([['/api/tools/stats']])
  })

  it('offer the 15 largest categories', async () => {
    const categories = Object.fromEntries(Array.from({ length: 20 }, (_, index) => [`Category ${index + 1}`, index + 1]))
    api.get.mockResolvedValue({ total_apps: 900, last_synced: null, categories })
    const { result } = readBoth()
    await waitFor(() => expect(result.current.categories).toHaveLength(15))
    expect(result.current.categories?.map(({ count }) => count)).toEqual(Array.from({ length: 15 }, (_, index) => 20 - index))
  })

  it('are zero and none when the server sends nothing', async () => {
    api.get.mockResolvedValue(null)
    const { result } = readBoth()
    await waitFor(() => expect(result.current.stats).toEqual({ total_tools: 0, last_synced: null }))
    expect(result.current.categories).toEqual([])
  })
})
