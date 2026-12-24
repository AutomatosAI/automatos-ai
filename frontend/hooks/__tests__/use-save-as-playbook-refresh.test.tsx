/**
 * PRD-319 US-101: saving a Mission as a Playbook refreshes a Playbook list that is already loaded. The list is
 * kept for five minutes, so without this the new Playbook was missing from it.
 */
import React from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, renderHook, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

const api = vi.hoisted(() => ({ list: vi.fn(), request: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: { listWorkflowRecipes: api.list, request: api.request } }))

import { useSaveAsRoutine } from '../use-missions-api'
import { useWorkflowPlaybooks } from '../use-playbook-api'

afterEach(cleanup)

describe('saving a Mission as a Playbook', () => {
  it('asks for the Playbook list again, when it was loaded just before', async () => {
    api.list.mockResolvedValue({ items: [], total: 0 })
    api.request.mockResolvedValue({ template_id: 'mission-weekly', playbook_id: 42, name: 'Weekly', task_count: 1 })
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    )
    const { result } = renderHook(
      () => ({ list: useWorkflowPlaybooks({ limit: 100 }), save: useSaveAsRoutine() }),
      { wrapper },
    )
    await waitFor(() => expect(result.current.list.data).toBeDefined())
    expect(api.list).toHaveBeenCalledTimes(1)

    result.current.save.mutate({ id: 'mission-123', body: { name: 'Weekly' } })

    await waitFor(() => expect(api.list).toHaveBeenCalledTimes(2))
  })
})
