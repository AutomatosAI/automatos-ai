/**
 * PRD-291 US-204 (§4.10) — Agent Management's three pages have addresses of their own, and an old `?tab=` link
 * is replaced with the address of the page it named. An old `configuration` link, `roster` and anything
 * unknown are the Roster at `/agents`.
 */
import { describe, expect, it } from 'vitest'

import { AGENT_SECTIONS, AGENT_SECTION_HREFS, AGENT_SECTION_LABELS, legacySectionHref } from '@/lib/agents/tabs'

const query = (search: string) => new URLSearchParams(search)

describe("Agent Management's pages", () => {
  it('are the Roster, Org Chart and Skills, in that order, with no Configuration', () => {
    expect([...AGENT_SECTIONS]).toEqual(['roster', 'org-chart', 'skills'])
    expect(AGENT_SECTIONS.map((section) => AGENT_SECTION_LABELS[section])).toEqual(['Roster', 'Org Chart', 'Skills'])
  })

  it('each have an address of their own, as the menu names them', () => {
    expect(AGENT_SECTIONS.map((section) => AGENT_SECTION_HREFS[section])).toEqual([
      '/agents', '/agents/org-chart', '/agents/skills',
    ])
  })
})

describe('legacySectionHref', () => {
  it('sends ?tab=org-chart and ?tab=skills to their pages', () => {
    expect(legacySectionHref(query('tab=org-chart'))).toBe('/agents/org-chart')
    expect(legacySectionHref(query('tab=skills'))).toBe('/agents/skills')
  })

  it.each(['roster', 'configuration', 'Skills', 'heartbeat', ''])('sends ?tab=%s to the Roster at /agents', (tab) => {
    expect(legacySectionHref(query(`tab=${tab}`))).toBe('/agents')
  })

  it('keeps the other parameters and drops tab, so the new address is never sent on again', () => {
    expect(legacySectionHref(query('tab=skills&q=finance'))).toBe('/agents/skills?q=finance')
    expect(legacySectionHref(query('q=finance&tab=configuration'))).toBe('/agents?q=finance')
  })

  it('leaves a link with no tab alone', () => {
    expect(legacySectionHref(query(''))).toBeNull()
    expect(legacySectionHref(query('q=finance'))).toBeNull()
    expect(legacySectionHref(null)).toBeNull()
    expect(legacySectionHref(undefined)).toBeNull()
  })
})
