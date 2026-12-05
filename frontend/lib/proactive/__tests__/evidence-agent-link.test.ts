/** PRD-291 US-111 — an agent a suggestion cites opens the agent page at its own address. */
import { describe, it, expect } from 'vitest'
import { evidenceHref } from '../evidence'

describe('evidenceHref for an agent', () => {
  it('opens /agents/<id>, not the roster query', () => {
    expect(evidenceHref({ type: 'agent', id: '12' })).toBe('/agents/12')
  })
})

describe('evidenceHref for AI credits', () => {
  it('opens Settings → Billing at its own address (PRD-293 §4.3)', () => {
    expect(evidenceHref({ type: 'credits', id: 'workspace' })).toBe('/settings/billing')
  })
})
