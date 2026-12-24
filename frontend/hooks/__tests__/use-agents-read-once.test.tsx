/**
 * The agent list and an agent are each read once on a cold load, though their icons come from a read of their own that
 * may answer later; an open agent is not polled, but opening it reads it; and the list holds every agent, however many there are.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ getAgents: vi.fn(), getAgent: vi.fn(), getSystemConfigKey: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))

import { AGENTS_PER_REQUEST } from '@/hooks/agent-roster'
import { agentQueryKeys, useAgent, useAgents, useAssignableAgents } from '@/hooks/use-agent-api'

const ADA = { id: 1, name: 'Ada', agent_type: 'custom', marketplace_category: 'Personal Assistant' }
const ICONS = { config_value: { general: 'sparkle' } }
const TEN_POLLS_MS = 100_000

function newClient(staleTime = 0) {
  return new QueryClient({ defaultOptions: { queries: { retry: false, staleTime } } })
}

function setUp<T>(hook: () => T, client = newClient()) {
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return { client, ...renderHook(hook, { wrapper }) }
}

/** Holds the icons back until `answer` is called. */
function lateIcons() {
  let answer: () => void = () => undefined
  api.getSystemConfigKey.mockImplementation(() => new Promise((resolve) => { answer = () => resolve(ICONS) }))
  return () => act(async () => { answer() })
}

/** A workspace of `count` agents, answered a page at a time as the server does. */
function serveAgents(count: number) {
  const agents = Array.from({ length: count }, (_, index) => ({ ...ADA, id: index + 1 }))
  api.getAgents.mockImplementation(async (skip: number, limit: number) => agents.slice(skip, skip + limit))
}

beforeEach(() => {
  api.getSystemConfigKey.mockResolvedValue(ICONS)
  api.getAgents.mockResolvedValue([ADA])
  api.getAgent.mockResolvedValue(ADA)
})
afterEach(() => {
  vi.useRealTimers()
  Object.values(api).forEach((spy) => spy.mockReset())
})

describe('icons that answer after the agents', () => {
  it('are put on the list without reading or emptying it again', async () => {
    const answerIcons = lateIcons()
    const { result } = setUp(() => useAgents())
    await waitFor(() => expect(result.current.data).toHaveLength(1))
    expect(result.current.data?.[0].premium_icon).toBeNull()

    await answerIcons()
    await waitFor(() => expect(result.current.data?.[0].premium_icon).toBe('sparkle'))
    expect(api.getAgents).toHaveBeenCalledTimes(1)
  })

  it('are put on an open agent without reading it again', async () => {
    const answerIcons = lateIcons()
    const { result } = setUp(() => useAgent('1'))
    await waitFor(() => expect(result.current.data?.name).toBe('Ada'))

    await answerIcons()
    await waitFor(() => expect(result.current.data?.premium_icon).toBe('sparkle'))
    expect(api.getAgent).toHaveBeenCalledTimes(1)
  })
})

describe('an open agent', () => {
  it('is not polled', async () => {
    vi.useFakeTimers()
    setUp(() => useAgent('1'))
    await act(async () => { await vi.advanceTimersByTimeAsync(TEN_POLLS_MS) })
    expect(api.getAgent).toHaveBeenCalledTimes(1)
  })

  it('is shown at once when it is opened again, and read again however fresh it is', async () => {
    const client = newClient(Infinity)
    const first = setUp(() => useAgent('1'), client)
    await waitFor(() => expect(first.result.current.data?.name).toBe('Ada'))
    first.unmount()

    api.getAgent.mockResolvedValue({ ...ADA, status: 'paused' })
    const again = setUp(() => useAgent('1'), client)
    expect(again.result.current.data?.name).toBe('Ada')
    await waitFor(() => expect(again.result.current.data?.status).toBe('paused'))
    expect(api.getAgent).toHaveBeenCalledTimes(2)
  })

  it('is read again when the agents are invalidated, and so is the list', async () => {
    const { client, result } = setUp(() => ({ agent: useAgent('1'), list: useAgents() }))
    await waitFor(() => expect(result.current.agent.data && result.current.list.data).toBeTruthy())
    await act(async () => { await client.invalidateQueries({ queryKey: agentQueryKeys.agents }) })
    expect(api.getAgent).toHaveBeenCalledTimes(2)
    expect(api.getAgents).toHaveBeenCalledTimes(2)
  })
})

describe('the list', () => {
  it('is one request in a workspace with few agents', async () => {
    serveAgents(3)
    const { result } = setUp(() => useAgents())
    await waitFor(() => expect(result.current.data).toHaveLength(3))
    expect(api.getAgents).toHaveBeenCalledTimes(1)
  })

  it.each([101, AGENTS_PER_REQUEST * 2 + 5])('holds all of %i agents, the newest included', async (count) => {
    serveAgents(count)
    const { result } = setUp(() => useAgents())
    await waitFor(() => expect(result.current.data).toHaveLength(count))
    expect(result.current.data?.at(-1).id).toBe(count)
  })

  it('is kept apart for the pickers that offer system agents too', async () => {
    const { result } = setUp(() => ({ roster: useAgents(), pickers: useAssignableAgents() }))
    await waitFor(() => expect(result.current.roster.data && result.current.pickers.data).toBeTruthy())
    expect(api.getAgents.mock.calls.map(([, , options]) => options)).toEqual([
      { includeWorkspaceSystem: false }, { includeWorkspaceSystem: true },
    ])
  })

  it('has failed, rather than being cut short, when a later page could not be read', async () => {
    api.getAgents
      .mockResolvedValueOnce(Array.from({ length: AGENTS_PER_REQUEST }, (_, index) => ({ ...ADA, id: index + 1 })))
      .mockRejectedValueOnce(new Error('busy'))
    const { result } = setUp(() => useAgents())
    await waitFor(() => expect(result.current.isError).toBe(true))
    expect(result.current.data).toBeUndefined()
  })
})
