/**
 * PRD-288 — a module key's scopes in words (scope-labels.ts).
 *
 * - A scope Settings › API keys knows reads as it does there (Wave 1): the scope route's words
 *   (`GET /api/api-keys/scopes`, PRD-299 US-204), and before it answers the common scopes' labels.
 * - Wave 3 (D44): `records:read` and `records:write`, the scopes only a module's own key holds, have
 *   plain labels and hints, and Settings › API keys still does not offer them (the route leaves them
 *   out: orchestrator/tests/test_prd299_w2_key_scopes_route.py).
 * - A scope neither list knows is shown as itself, never hidden.
 */
import { describe, expect, it } from 'vitest'

import { COMMON_PERMISSIONS } from '../../api-keys/api-key-types'
import { TASKS_WRITE_DESCRIPTION, scopeChoices } from '../../sections/api-keys/__tests__/key-scopes-fixture'
import { MODULE_KEY_SCOPES, scopeView, scopeViews } from '../scope-labels'

describe('scope labels', () => {
  it('reads a scope Settings › API keys knows as it does there: the scope route\'s label and description', () => {
    expect(scopeView('tasks:write', scopeChoices())).toEqual({
      scope: 'tasks:write', label: 'Tasks: Write', hint: TASKS_WRITE_DESCRIPTION,
    })
  })

  it('before the route answers, a common scope still reads as the form labels it, and a server-key scope as itself', () => {
    expect(scopeView('data:query')).toMatchObject({ scope: 'data:query', label: 'Data: Query' })
    expect(scopeView('tasks:write')).toEqual({ scope: 'tasks:write', label: 'tasks:write', hint: null })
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
    const answered = scopeChoices().categories.flatMap((category) => category.scopes.map((choice) => choice.scope))
    const offered = [...COMMON_PERMISSIONS.map((option) => String(option.value)), ...answered]
    for (const scope of MODULE_KEY_SCOPES) {
      expect(offered).not.toContain(scope.value)
    }
  })

  it('shows a scope no list knows as itself, in the order the server sent', () => {
    expect(scopeViews(['records:write', 'calendar:read'], scopeChoices())).toEqual([
      expect.objectContaining({ scope: 'records:write', label: 'Records: Write' }),
      { scope: 'calendar:read', label: 'calendar:read', hint: null },
    ])
  })
})
