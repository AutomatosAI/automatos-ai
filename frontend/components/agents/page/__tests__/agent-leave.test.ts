/**
 * PRD-291 US-105 — which moves from the agent page ask Save, Discard or Stay first: the shared decision
 * (`asksBeforeLeaving`) with the agent page's own rule, the same agent on any of its tabs (`sameAgentPage`).
 */
import { describe, expect, it } from 'vitest'

import { asksBeforeLeaving } from '@/components/shared/page/draft/leave-decision'
import { AGENT_DRAFT_AREAS, sameAgentPage } from '../agent-draft'

const ORIGIN = 'https://app.example.test'
const from = '/agents/12/model'

function asks(toHref: string, dirty = true, fromPath = from): boolean {
  return asksBeforeLeaving({ dirty, fromPath, toHref, origin: ORIGIN, samePage: sameAgentPage })
}

describe('asksBeforeLeaving with the agent page rule', () => {
  it('never asks with nothing unsaved', () => {
    expect(asks('/chat', false)).toBe(false)
  })

  it('asks for another agent in the list', () => {
    expect(asks('/agents/13')).toBe(true)
  })

  it('asks for a menu entry, the Roster and the New agent form', () => {
    expect(asks('/documents')).toBe(true)
    expect(asks('/agents')).toBe(true)
    expect(asks('/agents/new')).toBe(true)
  })

  it('asks for Org Chart and Skills, which are pages of their own and never an agent (PRD-291 §4.10)', () => {
    expect(asks('/agents/org-chart')).toBe(true)
    expect(asks('/agents/skills')).toBe(true)
    expect(asks(`${ORIGIN}/agents/skills`)).toBe(true)
    expect(asks('/agents/skills', true, '/agents/new')).toBe(true)
  })

  it("does not ask between this agent's tabs, by path or by full URL", () => {
    expect(asks('/agents/12')).toBe(false)
    expect(asks('/agents/12/heartbeat')).toBe(false)
    expect(asks(`${ORIGIN}/agents/12/persona`)).toBe(false)
  })

  it('does not ask for this page itself (a hash, a query)', () => {
    expect(asks('#tools')).toBe(false)
    expect(asks('?x=1')).toBe(false)
  })

  it('leaves another site to the browser’s own prompt', () => {
    expect(asks('https://docs.example.org/agents')).toBe(false)
  })

  it('asks for any other page from the New agent form', () => {
    expect(asks('/agents/12', true, '/agents/new')).toBe(true)
    expect(asks('/agents/new', true, '/agents/new')).toBe(false)
  })
})

describe('the agent page areas', () => {
  it('are its seven tabs, in the tab row order, with their names', () => {
    expect(AGENT_DRAFT_AREAS).toEqual([
      { id: 'general', label: 'General' },
      { id: 'persona', label: 'Persona' },
      { id: 'capabilities', label: 'Capabilities' },
      { id: 'model', label: 'Model' },
      { id: 'tools', label: 'Tools' },
      { id: 'heartbeat', label: 'Heartbeat' },
      { id: 'activity', label: 'Activity' },
    ])
  })
})
