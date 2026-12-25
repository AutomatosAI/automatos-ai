/**
 * What an agent's sessions get is read from the agent page's own read: once a save refreshes that read, the boxes
 * have the saved groups without a reload. Nothing else is asked until a selection is to be previewed, and the first
 * value after the hook was not enabled (an API agent, or session mode off) is never an old preview.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ getAgent: vi.fn(), updateAgent: vi.fn(), request: vi.fn() }))
vi.mock('@/lib/api-client', () => ({
  apiClient: { ...api, getSystemConfigKey: () => Promise.resolve({ config_value: {} }) },
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

import { useUpdateAgentConfig } from '@/hooks/use-agent-api'
import { useSessionToolPreview } from '../use-session-tool-preview'

const BOARD_GAP = { kind: 'workspace', message: 'The board is out of reach.', group: 'board' }

/** The agent's detail with these groups on. */
const agentWith = (enabled: string[], gaps: unknown[] = []) => ({
  id: 5, name: 'Writer', agent_type: 'custom', configuration: {},
  session_tool_groups: { available: [{ id: 'board', label: 'Board' }, { id: 'data', label: 'Data' }], enabled },
  session_tool_gaps: gaps,
})

let client: QueryClient

interface Shown {
  readonly draft?: string[]
  readonly enabled: boolean
}

function renderPreview(initialProps: Shown) {
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return renderHook(
    ({ draft, enabled }: Shown) => ({ preview: useSessionToolPreview(5, draft, enabled), update: useUpdateAgentConfig() }),
    { wrapper, initialProps },
  )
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

describe('useSessionToolPreview', () => {
  it('has the saved groups and gaps after the page saved the agent', async () => {
    api.getAgent.mockResolvedValue(agentWith(['board', 'data']))
    const { result } = renderPreview({ enabled: true })
    expect(result.current.preview).toEqual({ status: 'loading', groups: null, gaps: null })
    await waitFor(() => expect(result.current.preview.status).toBe('ready'))
    expect(result.current.preview.groups?.enabled).toEqual(['board', 'data'])

    api.getAgent.mockResolvedValue(agentWith(['data'], [BOARD_GAP]))
    api.updateAgent.mockResolvedValue({})
    await act(async () => { await result.current.update.mutateAsync({ agentId: '5', config: {} }) })
    await waitFor(() => expect(result.current.preview.groups?.enabled).toEqual(['data']))
    expect(result.current.preview.gaps).toEqual([BOARD_GAP])
    expect(api.request).not.toHaveBeenCalled()
  })

  it('previews a selection not saved yet, and drops the preview while it is not enabled', async () => {
    api.getAgent.mockResolvedValue(agentWith(['board', 'data']))
    api.request.mockResolvedValue({ session_tool_gaps: [BOARD_GAP] })
    const { result, rerender } = renderPreview({ enabled: true, draft: ['data'] })
    await waitFor(() => expect(result.current.preview.gaps).toEqual([BOARD_GAP]), { timeout: 2000 })
    expect(api.request).toHaveBeenCalledWith('/api/agents/5?groups=data')

    rerender({ enabled: false, draft: ['data'] })
    expect(result.current.preview).toEqual({ status: 'loading', groups: null, gaps: null })
    rerender({ enabled: true })
    expect(result.current.preview).toMatchObject({ status: 'ready', gaps: [] })
  })

  it('says a read that failed', async () => {
    api.getAgent.mockRejectedValue(new Error('500'))
    const { result } = renderPreview({ enabled: true })
    await waitFor(() => expect(result.current.preview.status).toBe('failed'))
  })
})
