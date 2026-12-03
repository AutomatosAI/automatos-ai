/** PRD-291 US-101 — the agent page's addresses and the old links that are sent to them. */
import { describe, expect, it } from 'vitest'

import {
  AGENT_PAGE_TABS, NEW_AGENT_HREF, ORG_CHART_HREF, RESERVED_AGENT_SEGMENTS, ROSTER_HREF, SKILLS_HREF, agentHref,
  agentSegmentOf, isAgentPageTab, legacyAgentHref, parseAgentId, parseAgentTab,
} from '../agent-address'

const query = (search: string) => new URLSearchParams(search)

describe('agentHref', () => {
  it('gives the agent on General without a tab segment', () => {
    expect(agentHref(12)).toBe('/agents/12')
    expect(agentHref(12, 'general')).toBe('/agents/12')
  })

  it('gives every other tab its own segment', () => {
    const others = AGENT_PAGE_TABS.filter((tab) => tab !== 'general')
    expect(others.map((tab) => agentHref(7, tab))).toEqual([
      '/agents/7/persona', '/agents/7/capabilities', '/agents/7/model', '/agents/7/tools', '/agents/7/heartbeat',
      '/agents/7/activity',
    ])
  })

  it('encodes an id that is not a number, so the page can say it does not exist', () => {
    expect(agentHref('old bot/1')).toBe('/agents/old%20bot%2F1')
  })

  it('names the Roster and the New agent form', () => {
    expect(ROSTER_HREF).toBe('/agents')
    expect(NEW_AGENT_HREF).toBe('/agents/new')
  })
})

describe('parseAgentId', () => {
  it('reads a positive whole number', () => {
    expect(parseAgentId('42')).toBe(42)
  })

  it.each(['', '0', '-3', '007', '4.5', '1e3', ' 4', 'invoice-desk', 'new', '99999999999999999999'])(
    'refuses %j', (segment) => {
      expect(parseAgentId(segment)).toBeNull()
    })

  it('refuses no segment at all', () => {
    expect(parseAgentId(undefined)).toBeNull()
    expect(parseAgentId(null)).toBeNull()
  })
})

describe('parseAgentTab', () => {
  it('reads each tab by name', () => {
    expect(AGENT_PAGE_TABS.map((tab) => parseAgentTab([tab]))).toEqual([...AGENT_PAGE_TABS])
    expect(parseAgentTab('model')).toBe('model')
  })

  it('shows General for no tab, an unknown tab or more than one segment', () => {
    expect(parseAgentTab(undefined)).toBe('general')
    expect(parseAgentTab([])).toBe('general')
    expect(parseAgentTab(['resources'])).toBe('general')
    expect(parseAgentTab(['Model'])).toBe('general')
    expect(parseAgentTab(['model', 'extra'])).toBe('general')
  })

  it('knows the seven tabs and nothing else', () => {
    expect(isAgentPageTab('heartbeat')).toBe(true)
    expect(isAgentPageTab('reports')).toBe(false)
    expect(isAgentPageTab(3)).toBe(false)
  })
})

describe('agentSegmentOf', () => {
  it('gives the agent segment of an agent page, on any tab', () => {
    expect(agentSegmentOf('/agents/12')).toBe('12')
    expect(agentSegmentOf('/agents/12/model')).toBe('12')
  })

  it('gives nothing for the Roster, the New agent form and other pages', () => {
    expect(agentSegmentOf('/agents')).toBeNull()
    expect(agentSegmentOf('/agents/new')).toBeNull()
    expect(agentSegmentOf('/chat')).toBeNull()
    expect(agentSegmentOf('/agentsx/12')).toBeNull()
  })

  it('gives nothing for Org Chart and Skills, which are pages of their own (PRD-291 §4.10)', () => {
    expect(agentSegmentOf(ORG_CHART_HREF)).toBeNull()
    expect(agentSegmentOf(SKILLS_HREF)).toBeNull()
    expect(agentSegmentOf('/agents/skills?q=x')).toBeNull()
  })
})

describe('the segments under /agents that are never an agent', () => {
  it('are new, org-chart and skills, one list', () => {
    expect([...RESERVED_AGENT_SEGMENTS]).toEqual(['new', 'org-chart', 'skills'])
    expect(ORG_CHART_HREF).toBe('/agents/org-chart')
    expect(SKILLS_HREF).toBe('/agents/skills')
  })

  it.each(['new', 'org-chart', 'skills'])('%s is not an agent number', (segment) => {
    expect(parseAgentId(segment)).toBeNull()
  })
})

describe('legacyAgentHref', () => {
  it('sends ?agent=<id> to the agent on General', () => {
    expect(legacyAgentHref(query('agent=12'))).toBe('/agents/12')
  })

  it('sends panel=reports to Activity', () => {
    expect(legacyAgentHref(query('agent=12&panel=reports'))).toBe('/agents/12/activity')
  })

  it("sends the run detail's tab=heartbeat to Heartbeat", () => {
    expect(legacyAgentHref(query('agent=12&tab=heartbeat'))).toBe('/agents/12/heartbeat')
  })

  it('sends global search, which used agent_id, to the agent', () => {
    expect(legacyAgentHref(query('agent_id=31'))).toBe('/agents/31')
  })

  it('treats an empty agent= as absent and opens the agent_id beside it', () => {
    expect(legacyAgentHref(query('agent=&agent_id=5'))).toBe('/agents/5')
  })

  it('prefers the reports panel over a tab', () => {
    expect(legacyAgentHref(query('agent=12&panel=reports&tab=heartbeat'))).toBe('/agents/12/activity')
  })

  it('ignores a Roster tab or an unknown panel next to an agent', () => {
    expect(legacyAgentHref(query('agent=12&tab=org-chart'))).toBe('/agents/12')
    expect(legacyAgentHref(query('agent=12&panel=overview'))).toBe('/agents/12')
  })

  it('leaves the Roster alone when no agent is named', () => {
    expect(legacyAgentHref(query(''))).toBeNull()
    expect(legacyAgentHref(query('tab=skills'))).toBeNull()
    expect(legacyAgentHref(query('tab=heartbeat'))).toBeNull()
    expect(legacyAgentHref(query('agent='))).toBeNull()
    expect(legacyAgentHref(null)).toBeNull()
  })

  it('still sends an id that is not a number on, encoded', () => {
    expect(legacyAgentHref(query('agent=old-bot'))).toBe('/agents/old-bot')
  })
})
