/** The Analytics hooks share one read of the agents, and a change to an agent makes the next one ask again. */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ request: vi.fn(), getAgents: vi.fn(), getSystemAgentStatistics: vi.fn() }))
const looking = vi.hoisted(() => ({ at: null as string | null }))
vi.mock('@/lib/api-client', () => ({ apiClient: api, getAdminWorkspaceOverride: () => looking.at }))

import { AGENTS_KEY, AGENTS_PER_REQUEST } from '../../agent-roster'
import {
  useAgentAnalytics, useAnalyticsOverview, useCostAnalyticsUnified, usePlanUsage, useRecommendations,
} from '../../use-unified-analytics'
import { readRoster } from '../roster'

const NOVA = { id: 6, name: 'Nova', status: 'active' }

function newClient() {
  return new QueryClient({ defaultOptions: { queries: { retry: false } } })
}

beforeEach(() => {
  looking.at = null
  vi.spyOn(console, 'warn').mockImplementation(() => {})
  api.request.mockResolvedValue(null)
  api.getSystemAgentStatistics.mockResolvedValue(null)
  api.getAgents.mockResolvedValue([NOVA])
})
afterEach(() => {
  vi.restoreAllMocks()
  Object.values(api).forEach((spy) => spy.mockReset())
})

describe('the agents behind the Analytics figures', () => {
  it('are read once for the hooks that ask together', async () => {
    const client = newClient()
    const { result } = renderHook(
      () => ({ overview: useAnalyticsOverview(30), agents: useAgentAnalytics(30), costs: useCostAnalyticsUnified(30) }),
      { wrapper: ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider> },
    )
    await waitFor(() => {
      expect(result.current.overview.data && result.current.agents.data && result.current.costs.data).toBeTruthy()
    })
    expect(result.current.overview.data?.agents).toEqual({ total: 1, active: 1 })
    expect(result.current.agents.data?.agents[0].name).toBe('Nova')
    expect(api.getAgents).toHaveBeenCalledTimes(1)
  })

  it('are one count from one read on the Overview tab, past 100 agents too', async () => {
    api.getAgents.mockResolvedValue(Array.from({ length: 101 }, (_, index) => ({ ...NOVA, id: index + 1 })))
    const client = newClient()
    const { result } = renderHook(
      () => ({ overview: useAnalyticsOverview(30), plan: usePlanUsage(), advice: useRecommendations() }),
      { wrapper: ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider> },
    )
    await waitFor(() => {
      expect(result.current.overview.data && result.current.plan.data && result.current.advice.data).toBeTruthy()
    })
    expect(result.current.overview.data?.agents.total).toBe(101)
    expect(result.current.plan.data?.usage.agents.used).toBe(101)
    expect(result.current.advice.data?.map(({ title }) => title)).toContain('101 active agents have no skills assigned')
    expect(api.getAgents).toHaveBeenCalledTimes(1)
    expect(api.getAgents.mock.calls[0][1]).toBe(AGENTS_PER_REQUEST)
  })

  it('are read again after an agent was changed', async () => {
    const client = newClient()
    await readRoster(client)
    await readRoster(client)
    expect(api.getAgents).toHaveBeenCalledTimes(1)

    await client.invalidateQueries({ queryKey: AGENTS_KEY })
    await readRoster(client)
    expect(api.getAgents).toHaveBeenCalledTimes(2)
  })

  it("are never another workspace's", async () => {
    const client = newClient()
    await readRoster(client)
    looking.at = 'ws-2'
    api.getAgents.mockResolvedValue([])
    expect(await readRoster(client)).toEqual([])
    looking.at = null
    expect(await readRoster(client)).toEqual([NOVA])
  })
})
