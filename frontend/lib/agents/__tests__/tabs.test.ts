/** PRD-290 D2 — the Agents page's tabs: Roster, Org Chart and Skills; an old `configuration` link is the Roster. */
import { describe, expect, it } from 'vitest'

import { AGENT_TAB_VALUES, agentTabOf } from '@/lib/agents/tabs'

describe('the Agents page tabs', () => {
  it('are Roster, Org Chart and Skills, with no Configuration', () => {
    expect([...AGENT_TAB_VALUES]).toEqual(['roster', 'org-chart', 'skills'])
  })

  it('read ?tab= by name, and anything else as the Roster', () => {
    expect(agentTabOf('org-chart')).toBe('org-chart')
    expect(agentTabOf('skills')).toBe('skills')
    expect(agentTabOf('configuration')).toBe('roster')
    expect(agentTabOf(null)).toBe('roster')
    expect(agentTabOf('Skills')).toBe('roster')
  })
})
