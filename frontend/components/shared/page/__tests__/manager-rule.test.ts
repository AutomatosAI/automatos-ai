/**
 * PRD-293 US-401 — the one "may manage this workspace" rule: the owner and an admin, the roles that hold
 * `workspace:manage` on the server; no other role, and nobody while the role is not known.
 */
import { describe, expect, it } from 'vitest'

import { isWorkspaceManager } from '../manager-rule'
import type { WorkspaceRole } from '../manager-rule'

describe('isWorkspaceManager', () => {
  it.each<[WorkspaceRole, boolean]>([
    ['owner', true],
    ['admin', true],
    ['editor', false],
    ['member', false],
    ['viewer', false],
  ])('%s may manage: %s', (role, manages) => {
    expect(isWorkspaceManager(role)).toBe(manages)
  })

  it('is false while no role is known', () => {
    expect(isWorkspaceManager(undefined)).toBe(false)
    expect(isWorkspaceManager(null)).toBe(false)
  })
})
