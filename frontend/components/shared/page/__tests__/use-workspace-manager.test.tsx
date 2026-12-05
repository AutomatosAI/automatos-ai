/**
 * PRD-293 US-401 — the manager rule for the person's role in the current workspace: true for the owner and an
 * admin, false for any other role, while the workspace loads and outside the provider.
 */
import { renderHook } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

const current = vi.hoisted(() => ({ value: null as null | { workspace: { role: string } | null } }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => current.value }))

import { useIsWorkspaceManager } from '../use-workspace-manager'

function managesAs(value: typeof current.value): boolean {
  current.value = value
  return renderHook(() => useIsWorkspaceManager()).result.current
}

describe('useIsWorkspaceManager', () => {
  it.each([
    ['owner', true],
    ['admin', true],
    ['editor', false],
    ['member', false],
    ['viewer', false],
  ])('%s may manage: %s', (role, manages) => {
    expect(managesAs({ workspace: { role } })).toBe(manages)
  })

  it('is false while the workspace loads and outside the provider', () => {
    expect(managesAs({ workspace: null })).toBe(false)
    expect(managesAs(null)).toBe(false)
  })
})
