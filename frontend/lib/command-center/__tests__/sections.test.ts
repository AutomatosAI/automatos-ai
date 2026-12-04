/**
 * PRD-292 §4.1 (US-101, US-102) — the Command Center's seven sections and their addresses, both ways, and where an
 * old `?tab=` link or an old link to one Playbook run goes now. The addresses are the ones the served menu's
 * sub-entries point at (`cmd/<section>`, orchestrator/services/core_menu/entries.py), so the page and the menu agree.
 */
import { describe, expect, it } from 'vitest'

import {
  COMMAND_CENTER_HREF,
  COMMAND_CENTER_SECTIONS,
  COMMAND_CENTER_SECTION_LABELS,
  DEFAULT_COMMAND_CENTER_SECTION,
  commandCenterHref,
  legacyCommandCenterHref,
  openExecutionHref,
  sectionFromPath,
  sectionHref,
  unknownSectionHref,
} from '@/lib/command-center/sections'

const query = (search: string) => new URLSearchParams(search)

const ADDRESSES = [
  ['summary', '/command-center', 'Summary'],
  ['board', '/command-center/board', 'Board'],
  ['calendar', '/command-center/calendar', 'Calendar'],
  ['activity', '/command-center/activity', 'Activity'],
  ['watchlist', '/command-center/watchlist', 'Watchlist'],
  ['questions', '/command-center/questions', 'Questions'],
  ['governance', '/command-center/governance', 'Governance'],
] as const

describe('the Command Center sections', () => {
  it("are Studio's seven, in the menu's order, Summary first (D1)", () => {
    expect([...COMMAND_CENTER_SECTIONS]).toEqual(ADDRESSES.map(([section]) => section))
    expect(DEFAULT_COMMAND_CENTER_SECTION).toBe('summary')
    expect(COMMAND_CENTER_HREF).toBe('/command-center')
  })

  it.each(ADDRESSES)('%s lives at %s, reads %s, and is read back from its address', (section, href, label) => {
    expect(sectionHref(section)).toBe(href)
    expect(COMMAND_CENTER_SECTION_LABELS[section]).toBe(label)
    expect(sectionFromPath(href)).toEqual({ section, replace: false })
  })

  it('ignores a query, a hash and a trailing slash on a pathname', () => {
    expect(sectionFromPath('/command-center/board?task_id=4')).toEqual({ section: 'board', replace: false })
    expect(sectionFromPath('/command-center/activity#top')).toEqual({ section: 'activity', replace: false })
    expect(sectionFromPath('/command-center/questions/')).toEqual({ section: 'questions', replace: false })
    expect(sectionFromPath('/command-center/')).toEqual({ section: 'summary', replace: false })
  })

  it.each([
    ['an unknown section', '/command-center/nowhere'],
    ['an old Classic tab as a section', '/command-center/feed'],
    ['a section in another case', '/command-center/Board'],
    ['a path deeper than a section', '/command-center/board/extra'],
    ['Summary named as a segment of the page', '/command-center/summary'],
  ])('shows Summary for %s (%s) and asks for /command-center instead', (_what, pathname) => {
    expect(sectionFromPath(pathname)).toEqual({ section: 'summary', replace: true })
  })

  it.each([
    ['another page', '/agents'],
    ['an address that only starts with the same letters', '/command-centerx/board'],
    ['no pathname', null],
    ['an undefined pathname', undefined],
  ])('shows Summary for %s and leaves it alone', (_what, pathname) => {
    expect(sectionFromPath(pathname)).toEqual({ section: 'summary', replace: false })
  })
})

describe('commandCenterHref, the one builder every link uses', () => {
  it('builds a section with the parameters it carries, in order', () => {
    expect(commandCenterHref('board', { task_id: 42 })).toBe('/command-center/board?task_id=42')
    expect(commandCenterHref('board', { task_id: '612', question: 41 })).toBe('/command-center/board?task_id=612&question=41')
    expect(commandCenterHref('activity', { report: 'r:1' })).toBe('/command-center/activity?report=r%3A1')
    expect(commandCenterHref('summary', { suggestion: 's-1' })).toBe('/command-center?suggestion=s-1')
  })

  it('leaves out a null or undefined value, and the query when nothing is left', () => {
    expect(commandCenterHref('board', { task_id: 7, question: null })).toBe('/command-center/board?task_id=7')
    expect(commandCenterHref('board', { question: undefined })).toBe('/command-center/board')
    expect(commandCenterHref('governance')).toBe('/command-center/governance')
    expect(commandCenterHref('summary')).toBe('/command-center')
  })

  it('never builds the old ?tab= form', () => {
    for (const section of COMMAND_CENTER_SECTIONS) {
      expect(commandCenterHref(section, { task_id: 1 })).not.toMatch(/[?&]tab=/)
    }
  })
})

describe('legacyCommandCenterHref, for old ?tab= links (they are stored, so for good)', () => {
  it.each(ADDRESSES.filter(([section]) => section !== 'summary'))('sends ?tab=%s to %s', (section, href) => {
    expect(legacyCommandCenterHref(query(`tab=${section}`))).toBe(href)
  })

  it('sends ?tab=summary to the page itself', () => {
    expect(legacyCommandCenterHref(query('tab=summary'))).toBe('/command-center')
  })

  it("sends Classic's old Feed and History tabs to Activity (D1)", () => {
    expect(legacyCommandCenterHref(query('tab=feed'))).toBe('/command-center/activity')
    expect(legacyCommandCenterHref(query('tab=history'))).toBe('/command-center/activity')
  })

  it.each(['nowhere', 'Board', ''])('sends an unknown ?tab=%s to /command-center', (tab) => {
    expect(legacyCommandCenterHref(query(`tab=${tab}`))).toBe('/command-center')
  })

  it('keeps every other parameter, and drops tab and the agent_id nothing reads', () => {
    expect(legacyCommandCenterHref(query('tab=board&task_id=422'))).toBe('/command-center/board?task_id=422')
    expect(legacyCommandCenterHref(query('tab=board&task_id=612&question=41'))).toBe(
      '/command-center/board?task_id=612&question=41',
    )
    expect(legacyCommandCenterHref(query('tab=board&agent_id=9'))).toBe('/command-center/board')
    expect(legacyCommandCenterHref(query('tab=feed&report=12'))).toBe('/command-center/activity?report=12')
    expect(legacyCommandCenterHref(query('tab=summary&suggestion=s-1'))).toBe('/command-center?suggestion=s-1')
    expect(legacyCommandCenterHref(query('question=41&tab=nowhere'))).toBe('/command-center?question=41')
  })

  it('leaves a link with no tab alone', () => {
    expect(legacyCommandCenterHref(query(''))).toBeNull()
    expect(legacyCommandCenterHref(query('task_id=4'))).toBeNull()
    expect(legacyCommandCenterHref(null)).toBeNull()
    expect(legacyCommandCenterHref(undefined)).toBeNull()
  })
})

describe('openExecutionHref, for old links to one Playbook run', () => {
  it('opens the run in the live run viewer, with its Playbook when the link names one', () => {
    expect(openExecutionHref(query('openExecution=e1&recipeId=p1'))).toBe('/activity/execution?id=e1&recipeId=p1')
    expect(openExecutionHref(query('tab=feed&openExecution=e1'))).toBe('/activity/execution?id=e1')
  })

  it('leaves a link that names no run alone', () => {
    expect(openExecutionHref(query('recipeId=p1'))).toBeNull()
    expect(openExecutionHref(query('openExecution='))).toBeNull()
    expect(openExecutionHref(null)).toBeNull()
    expect(openExecutionHref(undefined)).toBeNull()
  })
})

describe('unknownSectionHref, for an address that names no section', () => {
  it('goes to /command-center with its query kept', () => {
    expect(unknownSectionHref('/command-center/nowhere', query('task_id=3'))).toBe('/command-center?task_id=3')
    expect(unknownSectionHref('/command-center/summary', query('suggestion=s1'))).toBe('/command-center?suggestion=s1')
    expect(unknownSectionHref('/command-center/nowhere', null)).toBe('/command-center')
  })

  it('leaves a section address, the page itself and other pages alone', () => {
    expect(unknownSectionHref('/command-center/board', query('task_id=3'))).toBeNull()
    expect(unknownSectionHref('/command-center', query('suggestion=s1'))).toBeNull()
    expect(unknownSectionHref('/agents', null)).toBeNull()
  })
})
