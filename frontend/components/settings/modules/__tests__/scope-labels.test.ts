/**
 * PRD-288 — a module key's scopes in words (scope-labels.ts).
 *
 * - A scope Settings › API keys knows reads as it does there (Wave 1).
 * - Wave 3 (D44): `records:read` and `records:write`, the scopes only a module's own key holds, have
 *   plain labels and hints, and Settings › API keys still does not offer them.
 * - A scope neither list knows is shown as itself, never hidden.
 */
import { describe, expect, it } from 'vitest'

import { COMMON_PERMISSIONS, SERVER_KEY_PERMISSIONS } from '../../api-keys/api-key-types'
import { MODULE_KEY_SCOPES, scopeView, scopeViews } from '../scope-labels'

describe('scope labels', () => {
  it('reads a scope Settings › API keys knows as it does there', () => {
    expect(scopeView('tasks:write')).toMatchObject({ scope: 'tasks:write', label: 'Tasks: Write' })
  })

  it('names the two records scopes plainly, each with a hint', () => {
    expect(scopeView('records:read')).toEqual({
      scope: 'records:read',
      label: 'Records: Read',
      hint: "Read this module's own records in this workspace.",
    })
    expect(scopeView('records:write')).toEqual({
      scope: 'records:write',
      label: 'Records: Write',
      hint: "Add, change and remove this module's own records in this workspace, while the module is on.",
    })
  })

  it('keeps the records scopes off the API keys form: only a module key holds them', () => {
    const offered = [...COMMON_PERMISSIONS, ...SERVER_KEY_PERMISSIONS].map((option) => String(option.value))
    for (const scope of MODULE_KEY_SCOPES) {
      expect(offered).not.toContain(scope.value)
    }
  })

  it('shows a scope no list knows as itself, in the order the server sent', () => {
    expect(scopeViews(['records:write', 'calendar:read'])).toEqual([
      expect.objectContaining({ scope: 'records:write', label: 'Records: Write' }),
      { scope: 'calendar:read', label: 'calendar:read', hint: null },
    ])
  })
})
