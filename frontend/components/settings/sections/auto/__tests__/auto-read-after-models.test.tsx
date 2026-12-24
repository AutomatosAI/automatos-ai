/**
 * PRD-293 US-404, US-405 — Auto's read and the Models section read the same address. A Models change that reads
 * Auto's model again (a new default model, a key that moved Auto, agents moved: `refreshAgentReads`) marks the Auto
 * section's read stale too, so Auto shows the new model at once, even under the app's one-minute staleTime.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), put: vi.fn(), post: vi.fn(), request: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))

import { ORCHESTRATOR_KEY } from '@/components/settings/models/use-default-model'
import { useAutoRead } from '../use-auto-read'
import { autoRead } from './auto-read-fixture'

const APP_STALE_MS = 60 * 1000
const NEW_MODEL = 'fake-model-after-change'

function harness() {
  const client = new QueryClient({ defaultOptions: { queries: { staleTime: APP_STALE_MS, retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return { client, wrapper }
}

beforeEach(() => {
  api.get.mockReset()
  api.put.mockReset()
  api.post.mockReset()
})

describe('the Auto section’s read after a Models change', () => {
  it('reads Auto’s model again when the Models section re-reads it', async () => {
    api.get.mockResolvedValue(autoRead())
    const { client, wrapper } = harness()
    const { result } = renderHook(() => useAutoRead(), { wrapper })
    await waitFor(() => expect(result.current.data?.llm.model_id).toBe('openai/gpt-6'))

    api.get.mockResolvedValue(autoRead({ llm: { ...autoRead().llm, model_id: NEW_MODEL } }))
    await act(async () => { await client.invalidateQueries({ queryKey: [...ORCHESTRATOR_KEY] }) })

    await waitFor(() => expect(result.current.data?.llm.model_id).toBe(NEW_MODEL))
    expect(api.get).toHaveBeenCalledTimes(2)
  })

  it('a save in the Auto section marks the Models section’s read of Auto’s model stale too', async () => {
    api.get.mockResolvedValue(autoRead())
    api.put.mockResolvedValue({ orchestrator: {} })
    const { client, wrapper } = harness()
    client.setQueryData([...ORCHESTRATOR_KEY], { llm: autoRead().llm })
    const { result } = renderHook(() => useAutoRead(), { wrapper })
    await waitFor(() => expect(result.current.data).toBeDefined())

    await act(async () => { await result.current.save({ communication_style: 'concise' }) })
    expect(client.getQueryState([...ORCHESTRATOR_KEY])?.isInvalidated).toBe(true)
  })

  it('so does a reset, whose answer is already the Auto section’s whole read', async () => {
    api.get.mockResolvedValue(autoRead())
    api.post.mockResolvedValue(autoRead({ llm: { ...autoRead().llm, model_id: NEW_MODEL } }))
    const { client, wrapper } = harness()
    client.setQueryData([...ORCHESTRATOR_KEY], { llm: autoRead().llm })
    const { result } = renderHook(() => useAutoRead(), { wrapper })
    await waitFor(() => expect(result.current.data).toBeDefined())

    await act(async () => { await result.current.reset('llm.model_id') })
    expect(client.getQueryState([...ORCHESTRATOR_KEY])?.isInvalidated).toBe(true)
    await waitFor(() => expect(result.current.data?.llm.model_id).toBe(NEW_MODEL))
    expect(api.get).toHaveBeenCalledTimes(1)
  })
})
