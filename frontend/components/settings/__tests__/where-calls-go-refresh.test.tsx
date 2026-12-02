/**
 * PRD-285 US-203: "Where model calls go" refreshes when what it reads changes. A model key that is
 * added, removed or tested, and a model added to, changed on or removed from your own server, each
 * make the card's query stale on success.
 */
import React from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), patch: vi.fn(), delete: vi.fn() }))
const workspace = vi.hoisted(() => ({ current: { workspaceId: 'ws-a', loading: false, error: null } }))
const installed = vi.hoisted(() => ({ current: { data: [] as unknown[], isLoading: false } }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('@/hooks/use-workspace', () => ({ useWorkspace: () => workspace.current }))
vi.mock('@/hooks/use-model-api', () => ({ useWorkspaceModels: () => installed.current }))

import { useApiKeysMutations } from '../use-api-keys-mutations'
import { useOwnServerModelMutations } from '../own-server/use-own-server-models'
import { WHERE_CALLS_GO_KEY } from '../use-where-calls-go'
import type { OwnServerModelCreate } from '../own-server/own-server-types'

function setUp<T>(hook: () => T) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const invalidate = vi.spyOn(client, 'invalidateQueries')
  const wrapper = ({ children }: { children: React.ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  )
  const { result } = renderHook(hook, { wrapper })
  return { result, invalidate }
}

/** The query key an `invalidateQueries({ queryKey })` call was given; undefined for any other call. */
function keyOf(filters: unknown): unknown {
  return typeof filters === 'object' && filters !== null && 'queryKey' in filters ? filters.queryKey : undefined
}

/** Whether any of the recorded `invalidateQueries` calls (the spy's `mock.calls`) made the card's query stale. */
function refreshedTheCard(calls: ReadonlyArray<ReadonlyArray<unknown>>): boolean {
  return calls.some(([filters]) => JSON.stringify(keyOf(filters)) === JSON.stringify(WHERE_CALLS_GO_KEY))
}

const ADDED: OwnServerModelCreate = { model_id: 'llama-local', context_window: 65536 }

beforeEach(() => {
  Object.values(api).forEach((fn) => fn.mockReset())
})
afterEach(cleanup)

describe('Where model calls go refreshes (PRD-285 US-203)', () => {
  it('after a model key is removed', async () => {
    api.delete.mockResolvedValue({})
    const { result, invalidate } = setUp(() => useApiKeysMutations())

    await act(async () => {
      await result.current.deleteKeyMutation.mutateAsync(5)
    })

    await waitFor(() => expect(refreshedTheCard(invalidate.mock.calls)).toBe(true))
  })

  it('after a model is added to your own server', async () => {
    api.post.mockResolvedValue({ id: 42, model_id: 'llama-local' })
    const { result, invalidate } = setUp(() => useOwnServerModelMutations())

    await act(async () => {
      await result.current.add.mutateAsync(ADDED)
    })

    await waitFor(() => expect(refreshedTheCard(invalidate.mock.calls)).toBe(true))
  })

  it('not after a removal that fails', async () => {
    api.delete.mockRejectedValue(Object.assign(new Error('Key not found'), { status: 404 }))
    const { result, invalidate } = setUp(() => useApiKeysMutations())

    await act(async () => {
      await result.current.deleteKeyMutation.mutateAsync(5).catch(() => undefined)
    })

    expect(refreshedTheCard(invalidate.mock.calls)).toBe(false)
  })
})
