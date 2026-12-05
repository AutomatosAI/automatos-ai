/**
 * PRD-293 D24, D30, US-413 — the Advanced card's rows as pure functions: which rows of the read it draws (the
 * open section's, marked advanced by the register), and what a Save sends (the edited rows only, each set here;
 * choosing the shown value of a row from the default or the environment counts; a locked row, a secret and a row
 * nobody touched never do).
 */
import { describe, expect, it } from 'vitest'

import type { SystemSetting } from '@/lib/api/system-settings'

import { advancedRowsOf, controlOf, hashNamesAdvancedRow, itemsToSave, sourceOf } from '../advanced-rows'

function row(overrides: Partial<SystemSetting>): SystemSetting {
  return {
    id: 1, category: 'recipe', key: 'default_max_iterations', value: '20', value_type: 'number', description: null,
    is_sensitive: false, is_required: false, default_value: '20', validation_rules: null, created_at: '', updated_at: '',
    created_by: 'system', section: 'limits', label: 'Tool turns per Playbook step', help: null, source: 'default',
    locked: false, ...overrides,
  }
}

describe('which rows the card draws', () => {
  it("is the open section's rows the register marks advanced, and no other", () => {
    const advanced = row({ id: 1 })
    const notAdvanced = row({ id: 2, category: 'llm_cost_audit', key: 'spend_ceiling_usd' })
    const otherSection = row({ id: 3, category: 'chatbot', key: 'max_tool_iterations', section: 'auto' })
    const unlisted = row({ id: 4, category: 'recipe', key: 'something_else' })
    const read = [
      { category: 'recipe', settings: [advanced, unlisted], total_count: 2 },
      { category: 'llm_cost_audit', settings: [notAdvanced], total_count: 1 },
      { category: 'chatbot', settings: [otherSection], total_count: 1 },
    ]
    expect(advancedRowsOf(read, 'limits').map((found) => found.id)).toEqual([1])
    expect(advancedRowsOf(read, 'auto').map((found) => found.id)).toEqual([3])
  })
})

describe('what a Save sends', () => {
  it('sends only the edited row, set here', () => {
    const rows = [row({ id: 1 }), row({ id: 2, key: 'other', value: '5', default_value: '5' })]
    expect(itemsToSave(rows, { 1: '25' })).toEqual([{ id: 1, value: '25', set_here: true }])
  })

  it('sends the shown value chosen on a row from the environment or the default', () => {
    expect(itemsToSave([row({ id: 7, source: 'environment', value: '40' })], { 7: '40' }))
      .toEqual([{ id: 7, value: '40', set_here: true }])
    expect(itemsToSave([row({ id: 8, source: 'default' })], { 8: '20' })).toEqual([{ id: 8, value: '20', set_here: true }])
  })

  it('does not send a row set here typed back to its value, a locked row or a secret', () => {
    expect(itemsToSave([row({ id: 1, source: 'here', value: '30' })], { 1: '30' })).toEqual([])
    expect(itemsToSave([row({ id: 2, locked: true, source: 'environment' })], { 2: '99' })).toEqual([])
    expect(itemsToSave([row({ id: 3, is_sensitive: true, value: null })], { 3: 'abc' })).toEqual([])
    expect(itemsToSave([row({ id: 4 })], {})).toEqual([])
  })
})

describe('a row', () => {
  it('reads the source the read gives, Default when it gives none', () => {
    expect(sourceOf(row({ source: 'here' }))).toBe('set_here')
    expect(sourceOf(row({ source: 'environment' }))).toBe('environment')
    expect(sourceOf(row({ source: undefined }))).toBe('default')
  })

  it('takes a control fit for its type', () => {
    expect(controlOf(row({ value_type: 'boolean', validation_rules: { options: ['true', 'false'] } }))).toBe('choice')
    expect(controlOf(row({ value_type: 'number' }))).toBe('number')
    expect(controlOf(row({ value_type: 'json' }))).toBe('json')
    expect(controlOf(row({ value_type: 'string' }))).toBe('text')
  })

  it('knows when the address names one of the section’s Advanced rows', () => {
    expect(hashNamesAdvancedRow('#setting-recipe.default_max_iterations', 'limits')).toBe(true)
    expect(hashNamesAdvancedRow('#setting-llm_cost_audit.spend_ceiling_usd', 'limits')).toBe(false)
    expect(hashNamesAdvancedRow('', 'limits')).toBe(false)
  })
})
