/**
 * The saved agent the profile fields show is the agent page's own read: once a save refreshes that read, the
 * fields have the saved values without a reload, and a refresh that fails keeps what was read.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const getAgent = vi.hoisted(() => vi.fn())
const updateAgent = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({
  apiClient: { getAgent, updateAgent, getSystemConfigKey: () => Promise.resolve({ config_value: {} }) },
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

import { useUpdateAgentConfig } from '@/hooks/use-agent-api'
import { useSavedAgent } from '../use-saved-agent'

const agentWith = (profile: string) => ({ id: 7, name: 'Writer', agent_type: 'custom', configuration: { runtime_profile: profile } })

let client: QueryClient

function renderSavedAgent() {
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return renderHook(() => ({ saved: useSavedAgent(7), update: useUpdateAgentConfig() }), { wrapper })
}

beforeEach(() => {
  vi.clearAllMocks()
  vi.spyOn(console, 'error').mockImplementation(() => {})
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
})

afterEach(() => {
  client.clear()
  vi.restoreAllMocks()
})

describe('useSavedAgent', () => {
  it('has the saved values after the page saved the agent', async () => {
    getAgent.mockResolvedValue(agentWith('full'))
    const { result } = renderSavedAgent()
    expect(result.current.saved).toEqual({ status: 'loading' })
    await waitFor(() => expect(result.current.saved).toMatchObject({ status: 'ready', detail: agentWith('full') }))

    getAgent.mockResolvedValue(agentWith('lean'))
    updateAgent.mockResolvedValue(agentWith('lean'))
    await act(async () => { await result.current.update.mutateAsync({ agentId: '7', config: {} }) })
    await waitFor(() => expect(result.current.saved).toMatchObject({ status: 'ready', detail: agentWith('lean') }))
  })

  it('says a first read that failed, and keeps the last read when a later one fails', async () => {
    getAgent.mockRejectedValueOnce(new Error('500'))
    const { result } = renderSavedAgent()
    await waitFor(() => expect(result.current.saved).toEqual({ status: 'failed' }))

    getAgent.mockResolvedValueOnce(agentWith('full'))
    await act(async () => { await client.refetchQueries(['agents', '7']) })
    await waitFor(() => expect(result.current.saved.status).toBe('ready'))

    getAgent.mockRejectedValueOnce(new Error('500'))
    await act(async () => { await client.refetchQueries(['agents', '7']) })
    expect(result.current.saved).toMatchObject({ status: 'ready', detail: agentWith('full') })
  })
})
