/**
 * PRD-293 US-405, PRD-285 US-203 — Settings → Models' writes on a workspace's model keys (`use-key-writes.ts`):
 * "Where model calls go" and the keys are read again after a key is removed or tested, and not after a removal
 * that deleted nothing; "Use my key" sends only the switched provider, so a stale switch left on for another
 * provider cannot block it.
 */
import type { ReactNode } from 'react'
import { act, cleanup, renderHook } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), put: vi.fn(), delete: vi.fn() }))

vi.mock('@/lib/theme-host/api', async (actual) => ({ ...(await actual<object>()), useStepUp: <T,>(action: T): T => action }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/settings/models/agents/use-move-agents', async (actual) => ({
  ...(await actual<object>()), refreshAgentReads: () => undefined,
}))

import type { ApiKeyOut } from '@/components/settings/api-keys-types'
import { WHERE_CALLS_GO_KEY } from '@/components/settings/use-where-calls-go'
import { useKeyWrites } from '../use-key-writes'

const BYOK_PATH = '/api/workspaces/current/byok-preferences'

function savedKey(id: number, provider: string): ApiKeyOut {
  return { id, provider, is_active: true, base_url: null } as ApiKeyOut
}

function setUp() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const invalidate = vi.spyOn(client, 'invalidateQueries')
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  const offer = vi.fn()
  const { result } = renderHook(() => useKeyWrites(offer), { wrapper })
  return { writes: result.current, invalidate, offer }
}

/** Whether any `invalidateQueries` call made "Where model calls go" stale. */
function refreshedWhereCallsGo(invalidate: ReturnType<typeof vi.spyOn>): boolean {
  return invalidate.mock.calls.some(([filters]: unknown[]) =>
    JSON.stringify((filters as { queryKey?: unknown } | undefined)?.queryKey) === JSON.stringify(WHERE_CALLS_GO_KEY))
}

beforeEach(() => {
  Object.values(api).forEach((fn) => fn.mockReset())
})
afterEach(cleanup)

describe('Where model calls go is read again (PRD-285 US-203)', () => {
  it('after a model key is removed', async () => {
    api.delete.mockResolvedValue({})
    const { writes, invalidate } = setUp()
    await act(async () => { await writes.removeKeys([savedKey(5, 'openai')]) })
    expect(api.delete).toHaveBeenCalledWith('/api/keys/5')
    expect(refreshedWhereCallsGo(invalidate)).toBe(true)
  })

  it('not after a removal that fails', async () => {
    api.delete.mockRejectedValue(Object.assign(new Error('Key not found'), { status: 404 }))
    const { writes, invalidate } = setUp()
    await act(async () => { await writes.removeKeys([savedKey(5, 'openai')]).catch(() => undefined) })
    expect(refreshedWhereCallsGo(invalidate)).toBe(false)
  })

  it('after a removal that deleted one key before it failed', async () => {
    api.delete.mockResolvedValueOnce({}).mockRejectedValueOnce(Object.assign(new Error('down'), { status: 503 }))
    const { writes, invalidate } = setUp()
    await act(async () => {
      await writes.removeKeys([savedKey(5, 'openai'), savedKey(6, 'openai')]).catch(() => undefined)
    })
    expect(refreshedWhereCallsGo(invalidate)).toBe(true)
  })

  it('after a key is tested', async () => {
    api.post.mockResolvedValue({ valid: true, message: 'API key is valid', provider: 'openai' })
    const { writes, invalidate } = setUp()
    await act(async () => { await writes.testKey(5) })
    expect(api.post).toHaveBeenCalledWith('/api/keys/5/test')
    expect(refreshedWhereCallsGo(invalidate)).toBe(true)
  })
})

describe('"Use my key"', () => {
  it('sends only the switched provider, so a stale switch left on for another provider cannot block it', async () => {
    api.put.mockResolvedValue({})
    const { writes } = setUp()
    await act(async () => { await writes.switchOwnKey('own_server', false) })
    expect(api.put).toHaveBeenCalledOnce()
    expect(api.put).toHaveBeenCalledWith(BYOK_PATH, { byok_overrides: { own_server: false } })
  })
})
