/**
 * PRD-293 §4.8, US-307, US-413 — "Search settings" finds a section by its name and a setting by its label (from
 * the register), only among the person's own sections, and lists results by kind: sections, then settings.
 */
import { describe, expect, it } from 'vitest'

import { settingsGroupsFor } from '@/lib/settings/sections'
import type { SettingsPerson } from '@/lib/settings/sections'

import { searchSettings, sectionSearchEntries, settingSearchEntries, settingsSearchEntries } from '../settings-search'
import type { SettingsSearchEntry } from '../settings-search'

const LOCAL = { billing: false, sessionMode: true, cloudSync: true, developer: false, multiPerson: false, profileEditable: true }
const HOSTED = { billing: true, sessionMode: false, cloudSync: false, developer: true, multiPerson: true, profileEditable: false }

const operator: SettingsPerson = {
  role: 'owner',
  isOperator: true,
  edition: LOCAL,
  hosted: { cloudSyncOn: false },
}
const viewer: SettingsPerson = { ...operator, role: 'viewer', isOperator: false, edition: HOSTED }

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

describe('the setting entries (US-413)', () => {
  const settingsOf = (who: SettingsPerson) => settingSearchEntries(settingsGroupsFor(who))

  it('is one entry per register setting in a section the person has: where it lives, and the address of its row', () => {
    expect(settingsOf(operator).find((entry) => entry.label === 'Requests a minute')).toEqual({
      kind: 'setting',
      label: 'Requests a minute',
      where: 'Limits · Workspace',
      href: '/settings/limits#setting-api_rate_limiting.requests_per_minute',
      icon: 'gauge',
    })
    expect(settingsOf(operator).find((entry) => entry.label === 'Lift for the newest document')?.href)
      .toBe('/settings/models#setting-embeddings.rag_recency_prior')
  })

  it('offers series approval and the monthly media cap, at their rows on Socials (PRD-315)', () => {
    const hrefOf = (label: string) => settingsOf(viewer).find((entry) => entry.label === label)?.href
    expect(hrefOf('Series approval')).toBe('/settings/socials#setting-workspace.socials.series_approval')
    expect(hrefOf('Media spend a month (USD)')).toBe('/settings/socials#setting-workspace.socials.media_monthly_cap_usd')
  })

  it('never names a setting of a section the person does not have', () => {
    const viewerSections = new Set(settingsGroupsFor(viewer).flatMap((group) => group.sections.map(({ section }) => section.label)))
    const entries = settingsOf(viewer)
    expect(entries.length).toBeGreaterThan(0)
    expect(entries.every((entry) => viewerSections.has(entry.where.split(' · ')[0]))).toBe(true)
    expect(entries.find((entry) => entry.label === 'Daily spend limit')).toBeUndefined()
  })

  it('gives the install’s settings to the operator only, in a section everyone has (PRD-307)', () => {
    const inLimits = (who: SettingsPerson) => settingsOf(who).filter((entry) => entry.where === 'Limits · Workspace')
    expect(inLimits(operator).length).toBeGreaterThan(0)
    expect(inLimits(viewer)).toEqual([])
    expect(inLimits({ ...viewer, role: 'owner' })).toEqual([])
    expect(inLimits({ ...viewer, isOperator: true }).length).toBeGreaterThan(0)
  })

  it('follows the list’s order of sections', () => {
    const sections = settingsOf(operator).map((entry) => entry.where)
    expect(sections.indexOf('Limits · Workspace')).toBeGreaterThan(sections.lastIndexOf('Auto · Workspace'))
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

  it.each([
    ['theme', ['Appearance', 'Appearance']],
    ['colours', ['Appearance', 'Appearance']],
    ['look', ['Appearance', 'Appearance']],
    ['keys', ['API keys', 'Models']],
  ])('finds a section by another word people use: %s (PRD-315 8.2)', (words, found) => {
    expect(labels(operator, words)).toEqual(found)
  })

  it('finds Billing by what is in it, and marks no part of its name', () => {
    const owner: SettingsPerson = { ...operator, isOperator: false, edition: HOSTED }
    const [hit] = searchSettings(entriesOf(owner), 'invoices').ordered
    expect(hit.entry.label).toBe('Billing')
    expect(hit.match).toEqual([0, 0])
    expect(labels(viewer, 'invoices')).toEqual([])
  })

  it('finds nothing for a blank query', () => {
    expect(searchSettings(entriesOf(operator), '   ').ordered).toEqual([])
  })

  it('finds a setting by its label, among the person’s own sections only', () => {
    const forOperator = searchSettings(settingsSearchEntries(settingsGroupsFor(operator)), 'requests a minute')
    expect(forOperator.byKind.setting.map((hit) => hit.entry.label).slice(0, 2))
      .toEqual(['Requests a minute', 'Requests a minute for one server key'])
    const forViewer = searchSettings(settingsSearchEntries(settingsGroupsFor(viewer)), 'requests a minute')
    expect(forViewer.byKind.setting.map((hit) => hit.entry.label)).not.toContain('Requests a minute')
  })

  it('lists sections first, then settings', () => {
    const setting: SettingsSearchEntry = {
      kind: 'setting', label: 'Requests a minute', where: 'Limits · Workspace', href: '/settings/limits', icon: 'gauge',
    }
    const results = searchSettings([setting, ...entriesOf(operator)], 'minute limit')
    expect(results.ordered.map((hit) => hit.entry.kind)).toEqual(['section', 'setting'])
    expect(results.byKind.setting.map((hit) => hit.entry.label)).toEqual(['Requests a minute'])
  })
})
