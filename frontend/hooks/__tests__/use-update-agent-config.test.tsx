/**
 * PRD-291 — the agent page's update (Save, and the status control): after it, the list is read again as
 * well as the agent, and a read of the agent that was already on its way when the update started is
 * dropped, so it cannot put the old record back.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { renderHook, act } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import React from 'react'

const updateAgentMock = vi.hoisted(() => vi.fn())

vi.mock('@/lib/api-client', () => ({
  apiClient: { updateAgent: (...args: unknown[]) => updateAgentMock(...args) },
}))

import { agentQueryKeys, useUpdateAgentConfig } from '@/hooks/use-agent-api'

const AGENT_ID = '12'
const OLD_RECORD = { id: 12, name: 'Invoice Desk', status: 'active' }
const NEW_RECORD = { id: 12, name: 'Invoices', status: 'active' }
/** The list's key as `useAgents` builds it: the family, the icon keys, the system-agent flag. */
const LIST_KEY = [...agentQueryKeys.agents, '', 'noSys']
/** The agent's key as `useAgent` builds it: the agent, then the icon keys. */
const AGENT_KEY = [...agentQueryKeys.agent(AGENT_ID), '']

function wrapper(client: QueryClient) {
  return function Wrapper({ children }: { children: React.ReactNode }) {
    return React.createElement(QueryClientProvider, { client }, children)
  }
}

function makeClient() {
  return new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
}

describe('useUpdateAgentConfig', () => {
  beforeEach(() => {
    updateAgentMock.mockReset().mockResolvedValue(NEW_RECORD)
  })

  it('reads the agent list again after a successful update, not only the agent', async () => {
    const client = makeClient()
    client.setQueryData(LIST_KEY, [OLD_RECORD])
    client.setQueryData(AGENT_KEY, OLD_RECORD)
    const { result } = renderHook(() => useUpdateAgentConfig(), { wrapper: wrapper(client) })

    await act(async () => {
      await result.current.mutateAsync({ agentId: AGENT_ID, config: { name: 'Invoices' } })
    })

    expect(updateAgentMock).toHaveBeenCalledWith(AGENT_ID, { name: 'Invoices' })
    expect(client.getQueryState(LIST_KEY)?.isInvalidated).toBe(true)
    expect(client.getQueryState(AGENT_KEY)?.isInvalidated).toBe(true)
  })

  it('drops a read of the agent that was in flight when the update started', async () => {
    const client = makeClient()
    let answerOldRead: (record: unknown) => void = () => undefined
    const oldRead = client
      .fetchQuery({ queryKey: AGENT_KEY, queryFn: () => new Promise((resolve) => { answerOldRead = resolve }) })
      .catch(() => undefined)
    const { result } = renderHook(() => useUpdateAgentConfig(), { wrapper: wrapper(client) })

    await act(async () => {
      await result.current.mutateAsync({ agentId: AGENT_ID, config: { name: 'Invoices' } })
    })
    answerOldRead(OLD_RECORD)
    await oldRead

    expect(client.getQueryData(AGENT_KEY)).not.toEqual(OLD_RECORD)
  })
})
