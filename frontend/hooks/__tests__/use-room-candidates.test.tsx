/** Who a room can be offered: every agent of the workspace, also past the first hundred, with Auto among them. */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { renderHook, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), getAgents: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))

import { useRoomCandidates } from '../use-room-candidates'

const ROSTER = Array.from({ length: 101 }, (_, i) => ({ id: i + 1, name: `Agent ${i + 1}` }))

describe('useRoomCandidates', () => {
  it('offers every agent of a workspace with more than 100', async () => {
    api.getAgents.mockImplementation(async (skip: number, limit: number) => ROSTER.slice(skip, skip + limit))
    const client = new QueryClient()
    const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
    const { result } = renderHook(() => useRoomCandidates({ workspaceId: 'ws-1', people: false, agents: true }), { wrapper })

    await waitFor(() => expect(result.current.agents).toHaveLength(101))
    expect(result.current.agents.at(-1)).toEqual({ type: 'agent', id: 101, name: 'Agent 101' })
    expect(api.getAgents).toHaveBeenCalledTimes(1)
    expect(api.getAgents.mock.calls[0][2]).toEqual({ includeWorkspaceSystem: true })
  })
})
