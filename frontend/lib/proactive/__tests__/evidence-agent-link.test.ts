/** PRD-290 US-111 — an agent a suggestion cites opens the agent page at its own address. */
import { describe, it, expect } from 'vitest'
import { evidenceHref } from '../evidence'

describe('evidenceHref for an agent', () => {
  it('opens /agents/<id>, not the roster query', () => {
    expect(evidenceHref({ type: 'agent', id: '12' })).toBe('/agents/12')
  })
})
