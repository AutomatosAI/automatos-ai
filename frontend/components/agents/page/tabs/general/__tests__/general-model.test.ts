/**
 * PRD-290 §4.3 — the General tab's pure parts: tags as a list, the facts as words, the agent id Details
 * showed and copied, the share request, and a room's address.
 */
import { describe, expect, it } from 'vitest'

import {
  addTags, addsTag, agentTypeWord, categoryName, copiedAgentId, factDate, removeTagAt, roomHref, shareRequest,
  shownAgentId,
} from '../general-model'

describe('tags', () => {
  it('adds what was typed, split on commas, trimmed, without blanks or a tag already there in any case', () => {
    const tags = ['ap']
    expect(addTags(tags, ' invoices , ,AP, Invoices,pdf ')).toEqual(['ap', 'invoices', 'pdf'])
    expect(tags).toEqual(['ap'])
  })

  it('adds nothing for blank input', () => {
    expect(addTags(['ap'], ' , ')).toEqual(['ap'])
  })

  it('removes the tag at an index and leaves the list it was given alone', () => {
    const tags = ['a', 'b', 'c']
    expect(removeTagAt(tags, 1)).toEqual(['a', 'c'])
    expect(tags).toEqual(['a', 'b', 'c'])
  })

  it('adds on Enter or a comma only', () => {
    expect(addsTag('Enter')).toBe(true)
    expect(addsTag(',')).toBe(true)
    expect(addsTag('a')).toBe(false)
    expect(addsTag('Tab')).toBe(false)
  })
})

describe('facts', () => {
  it('reads the stored type as words', () => {
    expect(agentTypeWord('code_architect')).toBe('Code architect')
    expect(agentTypeWord('custom')).toBe('Custom')
    expect(agentTypeWord('')).toBe('—')
  })

  it('reads a date, and none or a broken one as a dash', () => {
    expect(factDate('2026-03-12T09:00:00Z', 'en-GB')).toBe('12 Mar 2026')
    expect(factDate(null)).toBe('—')
    expect(factDate('not a date')).toBe('—')
  })

  it("shows and copies the public id when there is one, else the agent's number", () => {
    expect(shownAgentId({ id: 12, public_id: 'agt_1' })).toBe('agt_1')
    expect(copiedAgentId({ id: 12, public_id: 'agt_1' })).toBe('agt_1')
    expect(shownAgentId({ id: 12, public_id: null })).toBe('#12')
    expect(copiedAgentId({ id: 12, public_id: null })).toBe('12')
  })

  it("names a category by its id, or keeps an id the list does not have", () => {
    expect(categoryName('research')).toBe('Research')
    expect(categoryName('finance_ops')).toBe('finance_ops')
    expect(categoryName('')).toBe('—')
  })
})

describe('share and rooms', () => {
  it("sends the saved category and the Details popup's icon for the stored type", () => {
    expect(shareRequest({ id: 12, agent_type: 'data_analyst' }, 'analytics')).toEqual({
      item_type: 'agent', category: 'analytics', metadata: { agent_id: 12, icon: '📊' },
    })
    expect(shareRequest({ id: 7, agent_type: 'worker' }, '')).toEqual({
      item_type: 'agent', category: 'worker', metadata: { agent_id: 7, icon: '🤖' },
    })
  })

  it("links a room as the Rooms page does", () => {
    expect(roomHref('room 1')).toBe('/rooms?room=room%201')
  })
})
