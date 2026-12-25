/**
 * What "Reset all" lists is what the server's reset changes: a row set here counts even at its default value.
 */
import { describe, expect, it } from 'vitest'

import type { SystemSetting } from '@/lib/api/system-settings'

import { rowsReset } from '../rows-reset'

function row(key: string, over: Partial<SystemSetting> = {}): SystemSetting {
  return {
    id: 1, category: 'system_llm', key, value: '0.5', value_type: 'float', description: null, is_sensitive: false,
    is_required: false, default_value: '0.5', validation_rules: null, created_at: '2026-12-01T00:00:00Z',
    updated_at: '2026-12-01T00:00:00Z', created_by: 'seed', source: 'default', locked: false, set_at: null, ...over,
  }
}

const SET_AT = '2026-12-05T09:30:00Z'

describe('rowsReset', () => {
  it('lists a row off its default, and one set here at its default', () => {
    const rows = [
      row('untouched'),
      row('changed', { value: '0.9', source: 'here', set_at: SET_AT }),
      row('set-to-its-default', { source: 'here', set_at: SET_AT }),
    ]
    expect(rowsReset(rows).map(({ key }) => key)).toEqual(['changed', 'set-to-its-default'])
  })

  it('leaves out what a reset never changes: a secret, a row the environment holds, a row with no default', () => {
    const rows = [
      row('secret', { is_sensitive: true, value: null, default_value: null, set_at: SET_AT }),
      row('held', { value: '0.2', source: 'environment', locked: true, set_at: SET_AT }),
      row('no-default', { default_value: null, set_at: SET_AT }),
    ]
    expect(rowsReset(rows)).toEqual([])
  })
})
