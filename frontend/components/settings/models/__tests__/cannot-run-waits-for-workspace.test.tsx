/**
 * Each read of Settings → Models that is kept by workspace is asked once on a cold load: when the workspace is known,
 * or known not to come.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { renderHook, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn() }))
const ws = vi.hoisted(() => ({ value: { workspace: null as { id: string } | null, isLoading: true } }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ws.value }))

import { useAgentsCannotRun } from '../agents/use-agents-cannot-run'
import { useModelLimit } from '../limit/use-model-limit'
import { useModelsSummary } from '../use-models-summary'

const ANSWER = { from: 'the server' }
const READS: ReadonlyArray<readonly [string, () => unknown]> = [
  ['which agents cannot run', () => useAgentsCannotRun().data ?? null],
  ['the summary of the models', () => useModelsSummary().answer],
  ["the owner's limit", () => useModelLimit().read],
]

function draw(read: () => unknown) {
  const client = new QueryClient()
  return renderHook(read, {
    wrapper: ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>,
  })
}

beforeEach(() => {
  api.get.mockReset().mockResolvedValue(ANSWER)
  ws.value = { workspace: null, isLoading: true }
})

describe.each(READS)('%s', (_name, read) => {
  it('waits for the workspace, then asks once', async () => {
    const { result, rerender } = draw(read)
    expect(api.get).not.toHaveBeenCalled()

    ws.value = { workspace: { id: 'ws-1' }, isLoading: false }
    rerender()
    await waitFor(() => expect(result.current).toEqual(ANSWER))
    expect(api.get).toHaveBeenCalledTimes(1)
  })

  it('asks when no workspace could be read, as the rest of the page does', async () => {
    ws.value = { workspace: null, isLoading: false }
    const { result } = draw(read)
    await waitFor(() => expect(result.current).toEqual(ANSWER))
  })
})
