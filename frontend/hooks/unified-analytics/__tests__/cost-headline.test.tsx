/** The number strip's spend figures: two reads, the same numbers the LLM & Costs tab works out from its six. */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ request: vi.fn(), getAgents: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api, getAdminWorkspaceOverride: () => null }))

import { useCostAnalyticsUnified } from '../../use-unified-analytics'
import { useCostHeadline } from '../cost-headline'
import { unifiedAnalyticsKeys } from '../shared'

const SUMMARY_PATH = '/api/analytics/llm/summary?period=7d'
const ROUTES_PATH = '/api/analytics/llm/usage?period=7d&group_by=route'
const SUMMARY = {
  total_cost: 2, total_requests: 400, cache_read_tokens: 250, cost_trend: [{ date: '2026-01-01', cost: 1.5 }],
}
const ROUTES = [{ key: 'm@p', request_count: 400, input_tokens: 1000, cache_read_tokens: 250 }]

function read<T>(hook: () => T) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return { client, ...renderHook(hook, { wrapper }) }
}

function serve(refusing: readonly string[] = []) {
  api.request.mockImplementation(async (path: string) => {
    if (refusing.includes(path)) throw new Error('busy')
    if (path === SUMMARY_PATH) return SUMMARY
    return path === ROUTES_PATH ? ROUTES : []
  })
}

beforeEach(() => {
  vi.spyOn(console, 'warn').mockImplementation(() => {})
  api.getAgents.mockResolvedValue([])
  serve()
})
afterEach(() => {
  vi.restoreAllMocks()
  Object.values(api).forEach((spy) => spy.mockReset())
})

describe('useCostHeadline', () => {
  it('asks for the summary and the routes, and nothing else', async () => {
    const { result } = read(() => useCostHeadline(7))
    await waitFor(() => expect(result.current.data).toBeTruthy())
    expect(api.request.mock.calls.map(([path]) => path).sort()).toEqual([SUMMARY_PATH, ROUTES_PATH])
    expect(api.getAgents).not.toHaveBeenCalled()
    expect(result.current.data).toEqual({
      summaryFailed: false,
      summary: { totalCost: 2, totalRequests: 400, cacheReadTokens: 250, cacheShare: 0.25 },
      costTrend: [{ date: '2026-01-01', total_cost: 1.5 }],
    })
  })

  it('has the figures of the LLM & Costs tab', async () => {
    const strip = read(() => useCostHeadline(7))
    const tab = read(() => useCostAnalyticsUnified(7))
    await waitFor(() => expect(strip.result.current.data && tab.result.current.data).toBeTruthy())
    expect(tab.result.current.data?.summary).toMatchObject(strip.result.current.data!.summary)
    expect(tab.result.current.data?.costTrend).toEqual(strip.result.current.data?.costTrend)
  })

  it('says the summary failed, so its zeros are not drawn as figures', async () => {
    serve([SUMMARY_PATH])
    const { result } = read(() => useCostHeadline(7))
    await waitFor(() => expect(result.current.data?.summaryFailed).toBe(true))
  })

  it('goes stale with the spend of its period', async () => {
    const { client, result } = read(() => useCostHeadline(7))
    await waitFor(() => expect(result.current.data).toBeTruthy())
    await client.invalidateQueries({ queryKey: unifiedAnalyticsKeys.costs(7) })
    await waitFor(() => expect(api.request).toHaveBeenCalledTimes(4))
  })
})
