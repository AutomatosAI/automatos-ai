/**
 * PRD-291 §4.9a — the tools a session may call do not show a stale answer: enabled, answered, disabled and
 * enabled again, the first value returned after re-enabling is the not-read one, and one new request is made.
 */
import { renderHook, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const world = vi.hoisted(() => ({ request: vi.fn() }))

vi.mock('@/components/agents/lazy-api-client', () => ({ loadApiClient: async () => ({ request: world.request }) }))

import { SESSION_SETTINGS_PATH, useSessionTools } from '../use-session-reads'
import type { SessionToolsRead } from '../use-session-reads'

afterEach(() => {
  vi.clearAllMocks()
})

describe('useSessionTools, enabled again', () => {
  it('returns the not-read value first, and makes exactly one new request', async () => {
    world.request.mockResolvedValue({ session_tools: [] })
    const renders: SessionToolsRead[] = []
    const { result, rerender } = renderHook(
      ({ enabled }) => {
        const read = useSessionTools(enabled)
        renders.push(read)
        return read
      },
      { initialProps: { enabled: true } },
    )
    await waitFor(() => expect(result.current.loaded).toBe(true))
    expect(world.request).toHaveBeenCalledTimes(1)
    expect(world.request).toHaveBeenCalledWith(SESSION_SETTINGS_PATH)

    rerender({ enabled: false })
    expect(result.current.loaded).toBe(false)

    const before = renders.length
    rerender({ enabled: true })
    expect(renders[before]).toEqual({ tools: [], loaded: false })
    await waitFor(() => expect(result.current.loaded).toBe(true))
    expect(world.request).toHaveBeenCalledTimes(2)
  })
})
