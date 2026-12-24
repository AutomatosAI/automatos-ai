/** The server answers a consolidation it could not do with 200 and `success: false`: the person is told why. */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const { request, toast } = vi.hoisted(() => ({ request: vi.fn(), toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('@/lib/api-client', () => ({ apiClient: { request } }))
vi.mock('sonner', () => ({ toast }))

import { useConsolidateMemories } from '@/hooks/use-memory-explorer-api'

async function consolidate(answer: object) {
  request.mockResolvedValueOnce(answer)
  const client = new QueryClient()
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  const { result } = renderHook(() => useConsolidateMemories(), { wrapper })
  await act(async () => { await result.current.mutateAsync({ memory_ids: ['m-1', 'm-2'], strategy: 'merge' }) })
}

describe('useConsolidateMemories', () => {
  beforeEach(() => vi.clearAllMocks())

  it('says why when the merged memory was not kept', async () => {
    await consolidate({ success: false, error: 'Failed to store consolidated memory' })
    expect(toast.error).toHaveBeenCalledWith('Failed to store consolidated memory')
    expect(toast.success).not.toHaveBeenCalled()
  })

  it('confirms one that worked', async () => {
    await consolidate({ success: true, message: 'Consolidated 2 memories into 1 (merge)' })
    expect(toast.success).toHaveBeenCalledWith('Consolidated 2 memories into 1 (merge)')
    expect(toast.error).not.toHaveBeenCalled()
  })
})
