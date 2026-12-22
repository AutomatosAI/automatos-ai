/**
 * PRD-291 §4.3 — the Capabilities tab's reads, keyed as the routes key them (a plugin by `plugin_id`; a
 * workspace skill by `skill_id` and an agent's skill by `id`, both the skill's own id), and the switch sums.
 */
import { describe, expect, it } from 'vitest'

import {
  assignedPluginIdsOf, assignedSkillIdsOf, assignedTokens, changesOf, filterRows, isFiltering, itemsOf, onCount, sameIds,
  toggled, withChanges, workspacePluginsOf, workspaceSkillsOf,
} from '../capabilities-model'

describe('the plugin reads', () => {
  it('reads the workspace plugins with the fields the rows show', () => {
    const rows = workspacePluginsOf({
      items: [
        { plugin_id: 'a1', name: 'Invoice reader', version: '1.2', description: 'Reads invoices.', category_name: 'Finance',
          security_status: 'safe', skills_count: 3, commands_count: 2, token_estimate: 1200 },
        { plugin_id: 'b2', name: 'Converter', security_status: 'pending' },
        { name: 'no id' },
      ],
    })
    expect(rows).toEqual([
      { id: 'a1', name: 'Invoice reader', version: '1.2', description: 'Reads invoices.', category: 'Finance', verified: true,
        skillsCount: 3, commandsCount: 2, tokens: 1200 },
      { id: 'b2', name: 'Converter', version: null, description: null, category: null, verified: false,
        skillsCount: 0, commandsCount: 0, tokens: 0 },
    ])
  })

  it("keys the agent's plugins by plugin_id", () => {
    expect([...assignedPluginIdsOf({ items: [{ plugin_id: 'a1' }, { plugin_id: 'c3' }, {}] })]).toEqual(['a1', 'c3'])
  })
})

describe('the skill reads', () => {
  it('reads the workspace skills by skill_id', () => {
    const rows = workspaceSkillsOf({
      items: [{ skill_id: 7, name: 'Approval policy', skill_version: '2', category: 'finance', skill_source: 'workspace', estimated_tokens: 300 }],
      marketplace_total: 40,
    })
    expect(rows).toEqual([
      { id: 7, name: 'Approval policy', version: '2', description: null, category: 'finance', source: 'workspace', tokens: 300 },
    ])
  })

  it("keys the agent's skills by id, which is the workspace list's skill_id", () => {
    const on = assignedSkillIdsOf({ data: [{ id: 7, name: 'Approval policy' }, { id: 9 }, { skill_id: 11 }] })
    expect([...on]).toEqual([7, 9])
    const rows = workspaceSkillsOf({ items: [{ skill_id: 7, name: 'Approval policy', estimated_tokens: 300 }, { skill_id: 8, name: 'Brand voice', estimated_tokens: 50 }] })
    expect(assignedTokens(rows, on)).toBe(300)
  })
})

describe('itemsOf', () => {
  it('takes items, data or a bare list, and nothing else', () => {
    expect(itemsOf({ items: [1] })).toEqual([1])
    expect(itemsOf({ data: [2] })).toEqual([2])
    expect(itemsOf([3])).toEqual([3])
    expect(itemsOf({ data: { message: 'x' } })).toEqual([])
    expect(itemsOf(null)).toEqual([])
  })
})

describe('toggled', () => {
  it('returns a new set with the id switched, leaving the old one alone', () => {
    const before = new Set(['a1'])
    expect([...toggled(before, 'b2')]).toEqual(['a1', 'b2'])
    expect([...toggled(before, 'a1')]).toEqual([])
    expect([...before]).toEqual(['a1'])
  })
})

describe('what a Save would change (PRD-315 7.5)', () => {
  const saved = new Set(['a', 'b', 'c'])

  it('names the ids switched on and the ids switched off', () => {
    expect(changesOf(saved, new Set(['c', 'a', 'd']))).toEqual({ added: ['d'], removed: ['b'] })
    expect(changesOf(saved, new Set(['c', 'b', 'a']))).toEqual({ added: [], removed: [] })
  })

  it('lays them over a set in the order it has, the added ids last, so the plugins keep their order of use', () => {
    expect([...withChanges(saved, { added: ['d'], removed: ['b'] })]).toEqual(['a', 'c', 'd'])
    expect([...withChanges(new Set(['d', 'b']), { added: ['d'], removed: ['b'] })]).toEqual(['d'])
    expect([...saved]).toEqual(['a', 'b', 'c'])
  })

  it('has nothing to save when both sets hold the same ids, in any order', () => {
    expect(sameIds(saved, new Set(['c', 'b', 'a']))).toBe(true)
    expect(sameIds(saved, new Set(['a', 'b']))).toBe(false)
    expect(sameIds(saved, new Set(['a', 'b', 'd']))).toBe(false)
  })

  it('counts the listed rows that are on, and only those', () => {
    expect(onCount([{ id: 'a' }, { id: 'z' }], saved)).toBe(1)
  })
})

describe('filterRows (the Skills filter, D31)', () => {
  const rows = [
    { id: 1, name: 'Approval policy', description: 'Who signs what.' },
    { id: 2, name: 'Brand voice', description: 'Tone of every APPROVAL letter' },
    { id: 3, name: 'Tax rules', description: null },
  ]
  const on = new Set([2, 3])
  const ids = (found: readonly { id: number }[]) => found.map((row) => row.id)

  it('shows every row with no text and On only off', () => {
    expect(ids(filterRows(rows, on, '', false))).toEqual([1, 2, 3])
    expect(ids(filterRows(rows, on, '   ', false))).toEqual([1, 2, 3])
  })

  it('matches the name or the description, anywhere, whatever the case and the spaces around it', () => {
    expect(ids(filterRows(rows, on, '  APPROVAL ', false))).toEqual([1, 2])
    expect(ids(filterRows(rows, on, 'ax ru', false))).toEqual([3])
  })

  it('with On only shows just the rows that are on, and with both applies both', () => {
    expect(ids(filterRows(rows, on, '', true))).toEqual([2, 3])
    expect(ids(filterRows(rows, on, 'approval', true))).toEqual([2])
  })

  it('with On only keeps a row the caller still counts as on, one switched off and not saved, subject to the text', () => {
    const onOrSaved = new Set([...on, 1])
    expect(ids(filterRows(rows, onOrSaved, '', true))).toEqual([1, 2, 3])
    expect(ids(filterRows(rows, onOrSaved, 'policy', true))).toEqual([1])
  })

  it('returns nothing when nothing matches, and never changes its arguments', () => {
    expect(filterRows(rows, on, 'zzz', false)).toEqual([])
    expect([...on]).toEqual([2, 3])
    expect(rows).toHaveLength(3)
  })

  it('says a filter is active only for some text or On only', () => {
    expect(isFiltering('', false)).toBe(false)
    expect(isFiltering('  ', false)).toBe(false)
    expect(isFiltering('a', false)).toBe(true)
    expect(isFiltering('', true)).toBe(true)
  })
})
