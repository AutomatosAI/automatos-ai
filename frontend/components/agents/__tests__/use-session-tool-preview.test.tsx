/**
 * PRD-291 §4.9a — the saved agent's session tool read does not show a stale answer: enabled, answered,
 * disabled and enabled again (session, API, session on a Model tab that stays mounted), the first value
 * returned after re-enabling is the loading one, and one new request is made.
 */
import { renderHook, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const world = vi.hoisted(() => ({ request: vi.fn() }))

vi.mock('../lazy-api-client', () => ({ loadApiClient: async () => ({ request: world.request }) }))

import { useSessionToolPreview } from '../use-session-tool-preview'
import type { SessionToolPreviewRead } from '../use-session-tool-preview'

const DETAIL = {
  session_tool_groups: { available: [{ id: 'board', label: 'Board' }], enabled: ['board'] },
  session_tool_gaps: [],
}

afterEach(() => {
  vi.clearAllMocks()
})

describe('useSessionToolPreview, enabled again', () => {
  it('returns the loading value first, and makes exactly one new request', async () => {
    world.request.mockResolvedValue(DETAIL)
    const renders: SessionToolPreviewRead[] = []
    const { result, rerender } = renderHook(
      ({ enabled }) => {
        const read = useSessionToolPreview(5, undefined, enabled)
        renders.push(read)
        return read
      },
      { initialProps: { enabled: true } },
    )
    await waitFor(() => expect(result.current.status).toBe('ready'))
    expect(result.current.groups?.enabled).toEqual(['board'])
    expect(world.request).toHaveBeenCalledTimes(1)

    rerender({ enabled: false })
    expect(result.current).toMatchObject({ status: 'loading', groups: null, gaps: null })

    const before = renders.length
    rerender({ enabled: true })
    expect(renders[before]).toMatchObject({ status: 'loading', groups: null, gaps: null })
    await waitFor(() => expect(result.current.status).toBe('ready'))
    expect(world.request).toHaveBeenCalledTimes(2)
  })
})
