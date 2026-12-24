/** The schedule feed is asked for a number of days only when the caller names one. */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { renderHook, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const request = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({ apiClient: { request } }))

import { useActivitySchedule } from '@/hooks/use-activity-api'

describe('useActivitySchedule', () => {
  beforeEach(() => request.mockReset().mockResolvedValue({ scheduled: [] }))

  it('asks again, with the days, when they change', async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
    const { rerender } = renderHook(({ days }: { days?: number }) => useActivitySchedule('30d', days), {
      wrapper, initialProps: {},
    })
    await waitFor(() => expect(request).toHaveBeenCalledWith('/api/activity/schedule?range=30d'))

    rerender({ days: 42 })
    await waitFor(() => expect(request).toHaveBeenLastCalledWith('/api/activity/schedule?range=30d&days=42'))
    client.clear()
  })
})
