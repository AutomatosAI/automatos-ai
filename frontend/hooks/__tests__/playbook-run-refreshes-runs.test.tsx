/**
 * A run that has just started is in the Playbook's list of runs at once, whichever address the list was asked with:
 * the run dots, the link to the latest run and the details all read it, and each keeps its answer for a minute.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { ReactNode } from 'react'

const api = vi.hoisted(() => ({ getRecipeExecutions: vi.fn(), executeRecipe: vi.fn(), request: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api, default: api }))

import { useExecutePlaybook, usePlaybookExecutions, useRerunPlaybook } from '@/hooks/use-playbook-api'

function library() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return renderHook(() => ({
    byName: usePlaybookExecutions('weekly-digest-1', { limit: 1 }),
    byNumber: usePlaybookExecutions('7', { limit: 5 }),
    run: useExecutePlaybook(),
    rerun: useRerunPlaybook(),
  }), { wrapper })
}

const runs = (...ids: string[]) => ({ items: ids.map((execution_id) => ({ execution_id })) })

beforeEach(() => {
  api.getRecipeExecutions.mockReset().mockResolvedValue(runs('run-1'))
  api.executeRecipe.mockReset().mockResolvedValue({ recipe_execution_id: 'run-2' })
  api.request.mockReset().mockResolvedValue({ status: 'started', recipe_execution_id: 'run-2' })
})
afterEach(cleanup)

type Hooks = ReturnType<typeof library>['result']['current']
const STARTS: Array<[string, (hooks: Hooks) => Promise<unknown>]> = [
  ['a run', (hooks) => hooks.run.mutateAsync({ playbookId: 'weekly-digest-1' })],
  ['a run started again', (hooks) => hooks.rerun.mutateAsync({ playbookId: 'weekly-digest-1', executionId: 'run-1' })],
]

describe('the list of runs', () => {
  it.each(STARTS)('has the new run after %s', async (_what, start) => {
    const { result } = library()
    await waitFor(() => expect(result.current.byName.data).toEqual(runs('run-1')))
    await waitFor(() => expect(result.current.byNumber.data).toEqual(runs('run-1')))
    api.getRecipeExecutions.mockResolvedValue(runs('run-2', 'run-1'))

    await act(async () => { await start(result.current) })

    await waitFor(() => expect(result.current.byName.data).toEqual(runs('run-2', 'run-1')))
    await waitFor(() => expect(result.current.byNumber.data).toEqual(runs('run-2', 'run-1')))
  })
})
