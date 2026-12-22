/**
 * PRD-293 §4.1 and §4.3 (US-301, US-302, US-303) — Settings' sections: who has which, and how; each section's
 * address; and where every old `/settings?tab=` link goes, with its other parameters and its hash.
 */
import { describe, expect, it } from 'vitest'

import type { WorkspaceRole } from '@/components/shared/page/manager-rule'

import {
  SETTINGS_GROUP_IDS,
  SETTINGS_SECTIONS,
  SETTINGS_SECTION_IDS,
  firstSettingsSection,
  legacySettingsHref,
  settingsAddressOf,
  settingsGroupsFor,
  settingsSectionHref,
  settingsSectionsFor,
} from '../sections'
import type { SettingsPerson, SettingsSectionId } from '../sections'

/** What the server's edition read says each edition offers (`GET /api/settings/edition`). */
const HOSTED = { billing: true, sessionMode: false, cloudSync: false, developer: true, multiPerson: true, profileEditable: false }
const LOCAL = { billing: false, sessionMode: true, cloudSync: true, developer: false, multiPerson: false, profileEditable: true }
const ENTERPRISE = { billing: false, sessionMode: false, cloudSync: false, developer: true, multiPerson: true, profileEditable: false }
const NO_SYNC = { cloudSyncOn: false }

function person(role: WorkspaceRole | undefined, overrides: Partial<SettingsPerson> = {}): SettingsPerson {
  return { role, isOperator: false, edition: HOSTED, hosted: NO_SYNC, ...overrides }
}

const LOCAL_OPERATOR = person('owner', { isOperator: true, edition: LOCAL })

/** `id:access` for every section the person has, in list order. */
const accessList = (who: SettingsPerson) => settingsSectionsFor(who).map(({ section, access }) => `${section.id}:${access}`)
const groupsOf = (who: SettingsPerson) => settingsGroupsFor(who).map((group) => group.label)
const idsOf = (who: SettingsPerson) => settingsSectionsFor(who).map(({ section }) => section.id)

const YOU_EDIT = ['profile:edit', 'notifications:edit', 'phones-devices:edit', 'appearance:edit']
const PLATFORM = ['prompts', 'logging', 'blocked-actions', 'icons']

describe('the sections (§4.1)', () => {
  it('lists the 25 sections in the five groups, in order', () => {
    expect(SETTINGS_SECTIONS.map((section) => section.id)).toEqual([...SETTINGS_SECTION_IDS])
    expect(SETTINGS_SECTION_IDS).toHaveLength(25)
    const groups = SETTINGS_SECTIONS.map((section) => section.group)
    expect([...new Set(groups)]).toEqual([...SETTINGS_GROUP_IDS])
  })

  it('gives every section a label, a line and an icon', () => {
    for (const section of SETTINGS_SECTIONS) {
      expect(section.label, section.id).not.toBe('')
      expect(section.line, section.id).not.toBe('')
      expect(section.icon, section.id).not.toBe('')
    }
  })
})

describe('who has which section (§4.1, D20, D29)', () => {
  it.each(['viewer', 'editor', 'member'] as const)(
    'a hosted %s has You, and Workspace and Connections to read, without Credentials, Billing, Developer or Platform',
    (role) => {
      expect(accessList(person(role))).toEqual([
        ...YOU_EDIT,
        'auto:read', 'models:read', 'modules:read', 'workspace-appearance:read', 'limits:read',
        'channels:read', 'voice:read', 'socials:read',
      ])
      expect(groupsOf(person(role))).toEqual(['You', 'Workspace', 'Connections'])
    },
  )

  it.each(['owner', 'admin'] as const)('a hosted %s has You, Workspace, Connections and Developer, all to change', (role) => {
    expect(accessList(person(role))).toEqual([
      ...YOU_EDIT,
      'auto:edit', 'models:edit', 'modules:edit', 'workspace-appearance:edit', 'limits:edit',
      'billing:edit', 'move-workspace:edit',
      'channels:edit', 'credentials:edit', 'voice:edit', 'socials:edit',
      'api-keys:edit', 'webhooks:edit', 'widget:edit',
    ])
    expect(groupsOf(person(role))).toEqual(['You', 'Workspace', 'Connections', 'Developer'])
  })

  it('a local install’s operator has every group, Developer with API keys alone, no Billing, and Session mode', () => {
    expect(groupsOf(LOCAL_OPERATOR)).toEqual(['You', 'Workspace', 'Connections', 'Developer', 'Platform'])
    expect(idsOf(LOCAL_OPERATOR)).not.toContain('billing')
    const developer = settingsSectionsFor(LOCAL_OPERATOR).filter(({ section }) => section.group === 'developer')
    expect(developer.map(({ section }) => section.id)).toEqual(['api-keys'])
    const platform = settingsSectionsFor(LOCAL_OPERATOR).filter(({ section }) => section.group === 'platform')
    expect(platform.map(({ section }) => section.id)).toEqual([...PLATFORM, 'session-mode', 'about'])
    expect(accessList(LOCAL_OPERATOR).every((entry) => entry.endsWith(':edit'))).toBe(true)
  })

  it('Cloud sync is there only while this install syncs and the Sync is on', () => {
    const syncing = { ...LOCAL_OPERATOR, hosted: { cloudSyncOn: true } }
    expect(idsOf(syncing).slice(-3)).toEqual(['session-mode', 'cloud-sync', 'about'])
    expect(idsOf(LOCAL_OPERATOR)).not.toContain('cloud-sync')
  })

  it('an enterprise manager has Developer (D20), and no Billing', () => {
    const manager = person('admin', { edition: ENTERPRISE })
    expect(groupsOf(manager)).toEqual(['You', 'Workspace', 'Connections', 'Developer'])
    expect(idsOf(manager)).not.toContain('billing')
  })

  it("an enterprise install's operator has Platform without Session mode, and Developer", () => {
    const operator = person('owner', { isOperator: true, edition: ENTERPRISE })
    expect(groupsOf(operator)).toEqual(['You', 'Workspace', 'Connections', 'Developer', 'Platform'])
    expect(idsOf(operator)).not.toContain('session-mode')
  })

  it('a hosted workspace owner is not the operator: no Platform group', () => {
    expect(idsOf(person('owner'))).not.toContain('prompts')
  })

  it('each edition gate follows its own fact of the server’s edition read (US-213)', () => {
    const only = (fact: Partial<typeof LOCAL>) => ({
      ...LOCAL_OPERATOR, hosted: { cloudSyncOn: true },
      edition: { billing: false, sessionMode: false, cloudSync: false, developer: false, multiPerson: false, profileEditable: false, ...fact },
    })
    const gated = ['billing', 'webhooks', 'widget', 'session-mode', 'cloud-sync']
    const gatedIn = (who: SettingsPerson) => idsOf(who).filter((id) => gated.includes(id))
    expect(gatedIn(only({}))).toEqual([])
    expect(gatedIn(only({ billing: true }))).toEqual(['billing'])
    expect(gatedIn(only({ developer: true }))).toEqual(['webhooks', 'widget'])
    expect(idsOf(only({}))).toContain('api-keys')
    expect(gatedIn(only({ sessionMode: true }))).toEqual(['session-mode'])
    expect(gatedIn(only({ cloudSync: true }))).toEqual(['cloud-sync'])
  })

  it('Cloud sync needs both the edition’s Cloud sync and the Sync on', () => {
    const syncOnly = { ...LOCAL_OPERATOR, edition: { ...LOCAL, cloudSync: false }, hosted: { cloudSyncOn: true } }
    expect(idsOf(syncOnly)).not.toContain('cloud-sync')
  })

  it('the role rules hold whatever the edition offers: a viewer never has Billing or Developer', () => {
    const everything = { ...HOSTED, sessionMode: true, cloudSync: true }
    const viewer = person('viewer', { edition: everything, hosted: { cloudSyncOn: true } })
    expect(idsOf(viewer)).not.toContain('billing')
    expect(idsOf(viewer)).not.toContain('move-workspace')
    expect(idsOf(viewer)).not.toContain('api-keys')
    expect(idsOf(viewer)).not.toContain('session-mode')
  })

  it('a person whose role is not known yet has You, and Workspace and Connections to read', () => {
    expect(groupsOf(person(undefined))).toEqual(['You', 'Workspace', 'Connections'])
  })

  it('/settings opens Profile, the first section everyone has', () => {
    expect(firstSettingsSection(person('viewer'))).toBe('profile')
    expect(firstSettingsSection(LOCAL_OPERATOR)).toBe('profile')
  })
})

describe('the address of each section (§4.3)', () => {
  it.each(SETTINGS_SECTION_IDS.map((id) => [id]))('%s has its own address under /settings', (id) => {
    expect(settingsSectionHref(id as SettingsSectionId)).toBe(`/settings/${id}`)
  })

  it('carries a query and a hash', () => {
    expect(settingsSectionHref('models', { params: { model: 'anthropic:claude' }, hash: 'model-limit' }))
      .toBe('/settings/models?model=anthropic%3Aclaude#model-limit')
    expect(settingsSectionHref('billing', { params: { plan: 'pro' } })).toBe('/settings/billing?plan=pro')
    expect(settingsSectionHref('models', { hash: '#model-provider-openai' })).toBe('/settings/models#model-provider-openai')
  })
})

const query = (search: string) => new URLSearchParams(search)
const HOSTED_OWNER = person('owner')

describe('every old ?tab= link lands on its section (§4.3)', () => {
  it.each([
    ['tab=profile', '/settings/profile'],
    ['tab=notifications', '/settings/notifications'],
    ['tab=phones-devices', '/settings/phones-devices'],
    ['tab=orchestrator', '/settings/auto'],
    ['tab=models', '/settings/models'],
    ['tab=model-keys', '/settings/models'],
    ['tab=modules', '/settings/modules'],
    ['tab=billing', '/settings/billing'],
    ['tab=credentials', '/settings/credentials'],
    ['tab=channels', '/settings/channels'],
    ['tab=voice', '/settings/voice'],
    ['tab=socials', '/settings/socials'],
    ['tab=api-keys', '/settings/api-keys'],
    ['tab=webhooks', '/settings/webhooks'],
    ['tab=widget-sdk', '/settings/widget'],
    ['tab=appearance', '/settings/workspace-appearance'],
    ['tab=themes', '/settings/workspace-appearance#themes'],
    ['tab=look', '/settings/appearance#look'],
  ])('%s → %s for a hosted owner', (search, target) => {
    expect(legacySettingsHref(query(search), { person: HOSTED_OWNER })).toBe(target)
  })

  it.each([
    ['tab=session-mode', '/settings/session-mode'],
    ['tab=automatos-cloud', '/settings/cloud-sync'],
    ['tab=system-settings', '/settings/prompts'],
  ])('%s → %s for the operator of a syncing local install', (search, target) => {
    const syncing = { ...LOCAL_OPERATOR, hosted: { cloudSyncOn: true } }
    expect(legacySettingsHref(query(search), { person: syncing })).toBe(target)
  })

  it('keeps every other parameter and the hash', () => {
    expect(legacySettingsHref(query('tab=models&model=anthropic%3Aclaude-sonnet'), { person: HOSTED_OWNER }))
      .toBe('/settings/models?model=anthropic%3Aclaude-sonnet')
    expect(legacySettingsHref(query('tab=models'), { person: HOSTED_OWNER, hash: '#model-limit' }))
      .toBe('/settings/models#model-limit')
    expect(legacySettingsHref(query('tab=billing&checkout=return'), { person: HOSTED_OWNER }))
      .toBe('/settings/billing?checkout=return')
    expect(legacySettingsHref(query('tab=billing&plan=pro'), { person: HOSTED_OWNER }))
      .toBe('/settings/billing?plan=pro')
    expect(legacySettingsHref(query('tab=orchestrator&a=1&b=2'), { person: HOSTED_OWNER, hash: 'x' }))
      .toBe('/settings/auto?a=1&b=2#x')
  })

  it('Appearance is the workspace page for a manager and their own for anyone else', () => {
    expect(legacySettingsHref(query('tab=appearance'), { person: person('admin') })).toBe('/settings/workspace-appearance')
    expect(legacySettingsHref(query('tab=appearance'), { person: person('viewer') })).toBe('/settings/appearance')
  })

  it('System Settings is the first Platform section the person has, else /settings', () => {
    expect(legacySettingsHref(query('tab=system-settings'), { person: LOCAL_OPERATOR })).toBe('/settings/prompts')
    expect(legacySettingsHref(query('tab=system-settings'), { person: HOSTED_OWNER })).toBe('/settings')
  })

  it('an unknown tab, or a section the person does not have, goes to /settings', () => {
    expect(legacySettingsHref(query('tab=integrations&plan=pro'), { person: HOSTED_OWNER })).toBe('/settings')
    expect(legacySettingsHref(query('tab=billing&plan=pro'), { person: LOCAL_OPERATOR })).toBe('/settings')
    expect(legacySettingsHref(query('tab=credentials'), { person: person('viewer') })).toBe('/settings')
  })

  it('an address with no tab is not an old link', () => {
    expect(legacySettingsHref(query('plan=pro'), { person: HOSTED_OWNER })).toBeNull()
    expect(legacySettingsHref(null)).toBeNull()
  })

  it('without the person, Appearance is their own and System Settings is Prompts', () => {
    expect(legacySettingsHref(query('tab=appearance'))).toBe('/settings/appearance')
    expect(legacySettingsHref(query('tab=system-settings'))).toBe('/settings/prompts')
  })
})

describe('what an address shows (§4.1, §4.3)', () => {
  const at = (pathname: string, search = '', hash = '') =>
    settingsAddressOf({ pathname, params: query(search), hash }, HOSTED_OWNER)

  it('/settings is Settings itself', () => {
    expect(at('/settings')).toEqual({ kind: 'home' })
    expect(at('/settings/')).toEqual({ kind: 'home' })
  })

  it("a section's address is that section", () => {
    expect(at('/settings/auto')).toEqual({ kind: 'section', section: 'auto' })
    expect(at('/settings/billing', 'checkout=return')).toEqual({ kind: 'section', section: 'billing' })
  })

  it('an old ?tab= link is replaced with its section, its hash kept', () => {
    expect(at('/settings', 'tab=models', '#model-limit')).toEqual({ kind: 'replace', href: '/settings/models#model-limit' })
  })

  it('an unknown section, a deeper path, or a section the person lacks is replaced with /settings, never the 404', () => {
    expect(at('/settings/nowhere')).toEqual({ kind: 'replace', href: '/settings' })
    expect(at('/settings/auto/more')).toEqual({ kind: 'replace', href: '/settings' })
    expect(at('/settings/prompts')).toEqual({ kind: 'replace', href: '/settings' })
    expect(settingsAddressOf({ pathname: '/settings/billing' }, LOCAL_OPERATOR)).toEqual({ kind: 'replace', href: '/settings' })
  })
})

describe('the four sections the Appearance pages took in (PRD-315 8.3)', () => {
  const OLD = [
    ['/settings/theme', '/settings/appearance#theme'],
    ['/settings/look', '/settings/appearance#look'],
    ['/settings/themes', '/settings/workspace-appearance#themes'],
    ['/settings/workspace-look', '/settings/workspace-appearance#look'],
  ] as const
  const at = (who: SettingsPerson, pathname: string, search = '', hash = '') =>
    settingsAddressOf({ pathname, params: query(search), hash }, who)

  it('are two entries, both called Appearance, one under You and one under Workspace', () => {
    const entries = SETTINGS_SECTIONS.filter((section) => section.label === 'Appearance')
    expect(entries.map(({ id, group }) => [id, group])).toEqual([['appearance', 'you'], ['workspace-appearance', 'workspace']])
    const labels = SETTINGS_SECTIONS.map((section) => section.label)
    for (const gone of ['Theme', 'Look', 'Themes', 'Workspace look']) expect(labels).not.toContain(gone)
  })

  it.each(OLD)('%s opens %s, for a manager and for a reader', (from, to) => {
    for (const who of [HOSTED_OWNER, person('viewer'), LOCAL_OPERATOR]) {
      expect(at(who, from)).toEqual({ kind: 'replace', href: to })
    }
  })

  it('keeps the query and a hash of its own', () => {
    expect(at(HOSTED_OWNER, '/settings/themes', 'from=mail', '#theme-pins'))
      .toEqual({ kind: 'replace', href: '/settings/workspace-appearance?from=mail#theme-pins' })
  })
})
