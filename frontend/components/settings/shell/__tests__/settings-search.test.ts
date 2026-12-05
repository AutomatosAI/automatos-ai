/**
 * PRD-293 §4.8, US-307 — "Search settings" finds a section by its name, only among the person's own sections,
 * and lists results by kind so settings (kind `setting`) can join them.
 */
import { describe, expect, it } from 'vitest'

import { settingsGroupsFor } from '@/lib/settings/sections'
import type { SettingsPerson } from '@/lib/settings/sections'

import { searchSettings, sectionSearchEntries } from '../settings-search'
import type { SettingsSearchEntry } from '../settings-search'

const operator: SettingsPerson = {
  role: 'owner',
  isOperator: true,
  edition: { isSaaS: false, isLocal: true, isEnterprise: false },
  hosted: { cloudSyncOn: false },
}
const viewer: SettingsPerson = { ...operator, role: 'viewer', isOperator: false, edition: { isSaaS: true, isLocal: false, isEnterprise: false } }

const entriesOf = (who: SettingsPerson) => sectionSearchEntries(settingsGroupsFor(who))
const labels = (who: SettingsPerson, query: string) => searchSettings(entriesOf(who), query).ordered.map((hit) => hit.entry.label)

describe('the entries', () => {
  it('is one section entry per section the person has, with its group and address', () => {
    const entries = entriesOf(viewer)
    expect(entries.every((entry) => entry.kind === 'section')).toBe(true)
    expect(entries.find((entry) => entry.label === 'Auto')).toEqual({
      kind: 'section', label: 'Auto', where: 'Workspace', href: '/settings/auto', icon: 'sparkles',
    })
  })
})

describe('searching', () => {
  it('finds a section by its name, in either case', () => {
    expect(labels(operator, 'LOGG')).toEqual(['Logging'])
    expect(labels(viewer, 'mod')).toEqual(['Models', 'Modules'])
  })

  it('finds a section by one word of a longer query, and marks the word', () => {
    const results = searchSettings(entriesOf(operator), 'rate limit')
    expect(results.byKind.section.map((hit) => hit.entry.label)).toEqual(['Limits'])
    expect(results.byKind.section[0].match).toEqual([0, 5])
  })

  it('lists whole-query matches before one-word matches', () => {
    // "mode" alone finds Models, which the list draws before Session mode.
    expect(labels(operator, 'session mode')).toEqual(['Session mode', 'Models'])
  })

  it('never finds a section the person does not have', () => {
    expect(labels(viewer, 'prompts')).toEqual([])
    expect(labels(viewer, 'credentials')).toEqual([])
    expect(labels(operator, 'prompts')).toEqual(['Prompts'])
  })

  it('finds nothing for a blank query', () => {
    expect(searchSettings(entriesOf(operator), '   ').ordered).toEqual([])
  })

  it('lists sections first, then settings', () => {
    const setting: SettingsSearchEntry = {
      kind: 'setting', label: 'Requests a minute', where: 'Limits · Platform', href: '/settings/limits', icon: 'gauge',
    }
    const results = searchSettings([setting, ...entriesOf(operator)], 'minute limit')
    expect(results.ordered.map((hit) => hit.entry.kind)).toEqual(['section', 'setting'])
    expect(results.byKind.setting.map((hit) => hit.entry.label)).toEqual(['Requests a minute'])
  })
})
