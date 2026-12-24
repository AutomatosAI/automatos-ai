/** Switching a module off pauses its agents on the server, so the lists of agents kept in the browser are read again. */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ switchModuleOff: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ workspace: { id: 'ws-1' } }) }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn() }) }))

import { AGENTS_KEY } from '../agent-roster'
import { MENU_QUERY_KEY, moduleQueryKeys, useSwitchModuleOff } from '../use-modules'

describe('useSwitchModuleOff', () => {
  it('has the modules, the menu and the agents read again', async () => {
    api.switchModuleOff.mockResolvedValue({})
    const client = new QueryClient()
    const invalidate = vi.spyOn(client, 'invalidateQueries')
    const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
    const { result } = renderHook(() => useSwitchModuleOff(), { wrapper })
    await act(async () => { await result.current.mutateAsync('acme.ops') })

    expect(api.switchModuleOff).toHaveBeenCalledWith('acme.ops')
    for (const queryKey of [moduleQueryKeys.all('ws-1'), MENU_QUERY_KEY, AGENTS_KEY]) {
      expect(invalidate).toHaveBeenCalledWith({ queryKey })
    }
  })
})
