/**
 * PRD-315 2.12: the workspace is the sign that a session is ready, in every edition. Until its provider
 * names one, the default model is not asked for.
 */
import { renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

type WorkspaceStub = { workspace: { id: string } | null } | null

const ws = vi.hoisted(() => ({ context: null as WorkspaceStub }))
const defaults = vi.hoisted(() => ({ setPlatformDefaultSession: vi.fn() }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => ws.context }))
vi.mock('@/lib/llm-defaults', () => defaults)

import { useLlmDefaultsLoader } from '../use-llm-defaults-loader'

beforeEach(() => {
  ws.context = null
  defaults.setPlatformDefaultSession.mockReset()
})

describe('useLlmDefaultsLoader', () => {
  it.each([
    ['with no workspace provider, as on the sign-in pages', null],
    ['while the workspace is loading', { workspace: null }],
  ])('keeps the default model waiting %s', (_when, context) => {
    ws.context = context
    renderHook(() => useLlmDefaultsLoader())
    expect(defaults.setPlatformDefaultSession).toHaveBeenLastCalledWith(false)
  })

  it('lets it be asked for once the workspace is there, and not after a sign-out', () => {
    ws.context = { workspace: null }
    const { rerender } = renderHook(() => useLlmDefaultsLoader())
    expect(defaults.setPlatformDefaultSession).not.toHaveBeenCalledWith(true)

    ws.context = { workspace: { id: 'workspace-1' } }
    rerender()
    expect(defaults.setPlatformDefaultSession).toHaveBeenLastCalledWith(true)

    ws.context = { workspace: null }
    rerender()
    expect(defaults.setPlatformDefaultSession).toHaveBeenLastCalledWith(false)
  })
})
