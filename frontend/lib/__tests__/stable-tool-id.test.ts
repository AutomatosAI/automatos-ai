/**
 * PRD-286 Wave 3 — the id an agent form saves for an app. The backend reads `tool_ids` back into
 * app names with `_stable_tool_id` (orchestrator/api/agents.py); the values below are what that
 * Python function returns for these names, so a drift on either side fails here.
 */
import { describe, expect, it } from 'vitest'

import { assignedToolIds } from '@/components/agents/tools-picker/agent-tool'
import { stableToolId, toolIdOf } from '../tools/stable-tool-id'

describe('stableToolId', () => {
  it.each([
    ['GOOGLE_DRIVE', -1432684516],
    ['ACME', -2003258],
    ['GMAIL', -67928702],
    ['COMPOSIO_SEARCH', -204166926],
  ])('%s gives the backend’s id %d', (name, id) => {
    expect(stableToolId(name)).toBe(id)
  })

  it('is -1 for an empty name, as the backend', () => {
    expect(stableToolId('')).toBe(-1)
  })
})

describe('toolIdOf', () => {
  it('uses the catalogue id when there is one, including 0', () => {
    expect(toolIdOf({ id: 42, name: 'GMAIL' })).toBe(42)
    expect(toolIdOf({ id: 0, name: 'GMAIL' })).toBe(0)
  })

  it('uses the stable id of the name when the catalogue has no row', () => {
    expect(toolIdOf({ id: null, name: 'ACME' })).toBe(-2003258)
    expect(toolIdOf({ name: 'ACME' })).toBe(-2003258)
  })
})

describe('assignedToolIds', () => {
  it('keeps every assigned app: none is dropped for having no catalogue id', () => {
    const agent = { tools: [{ id: 9, name: 'SLACK' }, { id: null, name: 'ACME' }, { name: '' }, null] }

    expect(assignedToolIds(agent)).toEqual([9, -2003258])
  })

  it('is empty for an agent with no tool list', () => {
    expect(assignedToolIds(undefined)).toEqual([])
    expect(assignedToolIds({ tools: 'none' })).toEqual([])
  })
})
