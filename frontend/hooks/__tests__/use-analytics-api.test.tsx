/** PRD-315 3.2, 3.5: the Missions number on the Command Center fails when the server could not count, never as zeros. */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { renderHook, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ getMissionSuccessRate: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))

import { useMissionSuccessRate } from '../use-analytics-api'

function read() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } }, logger: { log: () => {}, warn: () => {}, error: () => {} } })
  return renderHook(() => useMissionSuccessRate(), {
    wrapper: ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>,
  })
}

const NONE = { value: 0, total_executions: 0, finished_executions: 0, successful_executions: 0 }

beforeEach(() => { api.getMissionSuccessRate.mockReset() })

describe('useMissionSuccessRate', () => {
  it('hands on the numbers it was given, a workspace with none included', async () => {
    api.getMissionSuccessRate.mockResolvedValue(NONE)
    const { result } = read()
    await waitFor(() => expect(result.current.data).toEqual(NONE))
  })

  it('fails when the answer says the numbers could not be read', async () => {
    api.getMissionSuccessRate.mockResolvedValue({ ...NONE, error: 'unavailable' })
    const { result } = read()
    await waitFor(() => expect(result.current.isError).toBe(true))
    expect(result.current.data).toBeUndefined()
  })
})
