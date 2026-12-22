/**
 * PRD-315 2.33, 3.2, 3.3, 3.5: what the Analytics hooks read, and from where.
 * - Missions are the one count and rate of `/api/missions/stats`, for the period on screen;
 * - documents are the ones people added, from the server's totals and never from the length of a list;
 * - a read that failed is named, so its figures are not zeros;
 * - a saving in a suggestion is rounded to the cent, and an agent is named.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  request: vi.fn(),
  getAgents: vi.fn(),
  getWorkflows: vi.fn(),
  getWorkflowStatsDashboard: vi.fn(),
  listWorkflowRecipes: vi.fn(),
}))
vi.mock('@/lib/api-client', () => ({ apiClient: api, getAdminWorkspaceOverride: () => null }))

import { useDocumentAnalyticsUnified, useMoreDocuments, type AnalyticsDocument } from '../documents'
import { useWorkflowAnalytics } from '../missions'
import { channelMessages, useAnalyticsOverview } from '../overview'
import { usePlanUsage } from '../plan-usage'
import { useRecommendations } from '../recommendations'
import { periodWords } from '../shared'

type Answer = unknown
const ANSWERS: Record<string, Answer> = {
  '/api/missions/stats': {
    total_missions: 14, finished_missions: 10, completed_missions: 9, success_rate: 0.9, avg_duration_minutes: 12,
  },
  '/api/missions': { missions: [{ id: 'm-1', goal: 'Plan the launch', state: 'running' }], total: 214 },
  '/api/documents/analytics': { total_documents: 1942, total_storage_bytes: 5 * 1024 ** 3, total_storage_mb: 5120, agent_outputs: 12 },
  '/api/documents/analytics/usage': { total_events: 4, event_counts: { rag_query: 3, document_searched: 1 } },
  '/api/documents/': [{ id: 1, filename: 'Prices.pdf', file_size: 10 }],
  '/api/analytics/llm/summary': { total_cost: 6.84723419, total_requests: 400, total_tokens: 9000, by_provider: [] },
  '/api/analytics/llm/projections': { projected_monthly: 7, change_percent: null },
  '/api/analytics/llm/usage': [],
  '/api/analytics/llm/recommendations': [],
  '/api/workflow-recipes/stats/dashboard': { overview: { total_recipes: 12, total_executions: 340 } },
}

/** Answers each address by its path; a path in `refusing` fails. */
function serve(changes: Record<string, Answer> = {}, refusing: readonly string[] = []): void {
  api.request.mockImplementation(async (address: string) => {
    const path = address.split('?')[0]
    if (refusing.includes(path)) throw new Error('busy')
    return { ...ANSWERS, ...changes }[path] ?? null
  })
}

function read<T>(hook: () => T) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return renderHook(hook, {
    wrapper: ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>,
  })
}

beforeEach(() => {
  vi.spyOn(console, 'warn').mockImplementation(() => {})
  serve()
  api.getAgents.mockResolvedValue([{ id: 6, name: 'Nova', status: 'active', skills: ['x'], tools: ['y'] }])
  api.getWorkflows.mockResolvedValue([])
  api.getWorkflowStatsDashboard.mockResolvedValue(null)
  api.listWorkflowRecipes.mockResolvedValue({ items: [] })
})
afterEach(() => { vi.restoreAllMocks() })

describe('Missions (3.2)', () => {
  it('are the same count and rate on Overview and on the Missions tab, for the period on screen', async () => {
    const overview = read(() => useAnalyticsOverview(7))
    const tab = read(() => useWorkflowAnalytics(7))
    await waitFor(() => expect(overview.result.current.data && tab.result.current.data).toBeTruthy())

    expect(overview.result.current.data?.missions).toEqual(tab.result.current.data?.missions)
    expect(overview.result.current.data?.missions).toMatchObject({ total: 14, finished: 10, completed: 9, successRate: 90 })
    expect(api.request).toHaveBeenCalledWith('/api/missions/stats?period=7d')
  })

  it('have no rate while none has finished', async () => {
    serve({ '/api/missions/stats': { total_missions: 2, finished_missions: 0, completed_missions: 0, success_rate: 0 } })
    const { result } = read(() => useAnalyticsOverview(30))
    await waitFor(() => expect(result.current.data?.missions.total).toBe(2))
    expect(result.current.data?.missions.successRate).toBeNull()
  })

  it('and Playbook runs are counted apart, and Plan Usage counts every Mission', async () => {
    const tab = read(() => useWorkflowAnalytics(30))
    const plan = read(() => usePlanUsage())
    await waitFor(() => expect(tab.result.current.data && plan.result.current.data).toBeTruthy())
    expect(tab.result.current.data?.recipeSummary.totalExecutions).toBe(340)
    expect(tab.result.current.data?.listed).toEqual({ shown: 1, total: 214 })
    expect(plan.result.current.data?.usage.missions.used).toBe(214)
  })
})

describe('documents (3.3)', () => {
  it('are the total the server counts, with what agents wrote left out and said so', async () => {
    const plan = read(() => usePlanUsage())
    const tab = read(() => useDocumentAnalyticsUnified(30))
    await waitFor(() => expect(plan.result.current.data && tab.result.current.data).toBeTruthy())

    expect(plan.result.current.data?.usage.documents).toMatchObject({
      label: 'Documents you added', used: 1942, note: 'Not counting 12 agent outputs',
    })
    expect(plan.result.current.data?.usage.storageGb.used).toBe(5)
    expect(tab.result.current.data?.figures.total).toBe(1942)
    expect(tab.result.current.data?.documents).toHaveLength(1)
  })
})

describe('the documents past the first batch (6.3)', () => {
  const BATCH = 1000
  const row = (id: number) => ({ id, name: `${id}.pdf` }) as AnalyticsDocument
  const FIRST = Array.from({ length: BATCH }, (_, index) => row(index + 1))
  const askedForMore = () => api.request.mock.calls.map(([address]) => String(address)).filter((address) => address.includes('skip='))

  it('are read a batch at a time and only when asked, each document once', async () => {
    // A document added since moved the rest down by one: the batch starts with the last one already read.
    serve({ '/api/documents/': [{ id: BATCH, filename: 'seen.pdf' }, { id: BATCH + 1, filename: 'new.pdf' }] })
    const { result } = read(() => useMoreDocuments(FIRST, 1942))
    expect(result.current.hasMore).toBe(true)
    expect(askedForMore()).toEqual([])

    act(() => result.current.readMore())
    await waitFor(() => expect(result.current.documents).toHaveLength(BATCH + 1))
    expect(askedForMore()).toEqual([`/api/documents/?exclude_source_type=agent_output&limit=${BATCH}&skip=${BATCH}`])
    expect(result.current.documents[BATCH].name).toBe('new.pdf')
    expect(result.current.hasMore).toBe(false)
  })

  it('are none when the first batch was not full, or held them all', () => {
    expect(read(() => useMoreDocuments([row(1)], 1)).result.current.hasMore).toBe(false)
    expect(read(() => useMoreDocuments(FIRST, BATCH)).result.current.hasMore).toBe(false)
  })
})

describe('the words for a range', () => {
  it.each([[1, 'last 24 hours'], [7, 'last 7 days'], [90, 'last 90 days']])('of %s days', (days, words) => {
    expect(periodWords(days)).toBe(words)
  })
})

describe('a read that failed (3.5)', () => {
  it('is named on Overview, and the other figures stand', async () => {
    serve({}, ['/api/missions/stats', '/api/analytics/llm/summary'])
    const { result } = read(() => useAnalyticsOverview(30))
    await waitFor(() => expect(result.current.data).toBeTruthy())
    expect(result.current.data?.failed).toEqual({ agents: false, spend: true, projection: false, documents: false, missions: true })
    expect(result.current.data?.someFailed).toBe(true)
    expect(result.current.data?.documents.total).toBe(1942)
  })

  it('has no figure in Plan Usage, where a zero that was read is still 0', async () => {
    serve({ '/api/missions': { missions: [], total: 0 } }, ['/api/documents/analytics'])
    const { result } = read(() => usePlanUsage())
    await waitFor(() => expect(result.current.data).toBeTruthy())
    expect(result.current.data?.usage.documents.used).toBeNull()
    expect(result.current.data?.usage.storageGb.used).toBeNull()
    expect(result.current.data?.usage.missions.used).toBe(0)
  })

  it('is an error, not zeros, when nothing answered', async () => {
    api.request.mockRejectedValue(new Error('busy'))
    api.getAgents.mockRejectedValue(new Error('busy'))
    const { result } = read(() => useAnalyticsOverview(30))
    await waitFor(() => expect(result.current.isError).toBe(true))
    expect(result.current.data).toBeUndefined()
  })
})

describe('suggestions (2.33)', () => {
  it('say the read failed when nothing was found and a read did not answer, never that there are none', async () => {
    serve({}, ['/api/analytics/llm/recommendations', '/api/analytics/llm/summary'])
    const { result } = read(() => useRecommendations())
    await waitFor(() => expect(result.current.isError).toBe(true))
    expect(result.current.data).toBeUndefined()
  })

  it('are none when every read answered and nothing was found', async () => {
    serve({ '/api/analytics/llm/summary': { total_cost: 0, total_requests: 3, total_tokens: 0 } })
    const { result } = read(() => useRecommendations())
    await waitFor(() => expect(result.current.data).toEqual([]))
  })

  it('round a saving to the cent and call an agent by its name', async () => {
    serve({
      '/api/analytics/llm/recommendations': [{
        type: 'model_switch', title: 'Agent 6 could use a cheaper model', description: 'Agent 6 sends short questions.',
        affected_agent_ids: [6], potential_savings: 6.847234192837,
      }],
    })
    const { result } = read(() => useRecommendations())
    await waitFor(() => expect(result.current.data).toBeTruthy())
    expect(result.current.data?.[0]).toMatchObject({
      title: 'Nova could use a cheaper model',
      description: 'Nova sends short questions.',
      impact: 'Potential savings: $6.85/month',
    })
    expect(result.current.data?.find((rec) => rec.id === 'cost-summary')?.title).toBe('$6.85 spent across 400 LLM requests')
  })
})

describe('channelMessages', () => {
  it('adds today by source, and takes a channel total only where today has none', () => {
    expect(channelMessages({
      today_by_source: { Web: 2, web: 1 },
      channels: [{ platform: 'web', total_messages: 90 }, { platform: 'Slack', total_messages: 4 }],
    })).toEqual({ web: 3, slack: 4 })
    expect(channelMessages(null)).toEqual({})
  })
})
