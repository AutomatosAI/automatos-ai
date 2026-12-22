/**
 * PRD-293 §4.1 and §4.3 — who sees which section, for each kind of person the design brief names (owner, admin,
 * editor, viewer, and the install's operator, a system admin, whatever their role in the workspace) on the local,
 * hosted and enterprise editions; and that each section's address opens that section for a person who has it, and
 * is replaced with /settings for one who does not. sections.test.ts covers the managers and the local operator;
 * this file adds the operator who only edits or reads the workspace, the enterprise editor and viewer, and every
 * address.
 */
import { describe, expect, it } from 'vitest'

import type { WorkspaceRole } from '@/components/shared/page/manager-rule'

import { SETTINGS_SECTION_IDS, settingsAddressOf, settingsSectionsFor } from '../sections'
import type { SettingsEdition, SettingsPerson } from '../sections'

/** What the server's edition read says each edition offers (`GET /api/settings/edition`). */
const HOSTED: SettingsEdition = { billing: true, sessionMode: false, cloudSync: false, developer: true, multiPerson: true, profileEditable: false }
const LOCAL: SettingsEdition = { billing: false, sessionMode: true, cloudSync: true, developer: false, multiPerson: false, profileEditable: true }
const ENTERPRISE: SettingsEdition = { billing: false, sessionMode: false, cloudSync: false, developer: true, multiPerson: true, profileEditable: false }

const YOU = ['profile:edit', 'notifications:edit', 'phones-devices:edit', 'theme:edit', 'look:edit']
const WORKSPACE_READ = ['auto:read', 'models:read', 'modules:read', 'themes:read', 'workspace-look:read']
const CONNECTIONS_READ = ['channels:read', 'voice:read', 'socials:read']
const PLATFORM_EDIT = ['prompts:edit', 'limits:edit', 'logging:edit', 'blocked-actions:edit', 'icons:edit']

function person(role: WorkspaceRole, edition: SettingsEdition, isOperator: boolean, cloudSyncOn = false): SettingsPerson {
  return { role, isOperator, edition, hosted: { cloudSyncOn } }
}

/** `id:access` for every section the person has, in list order. */
const accessList = (who: SettingsPerson) => settingsSectionsFor(who).map(({ section, access }) => `${section.id}:${access}`)

describe('the operator who only edits or reads this workspace (D29: the install right is separate)', () => {
  it.each(['editor', 'viewer'] as const)('a hosted %s who is the operator reads the workspace and changes Platform', (role) => {
    expect(accessList(person(role, HOSTED, true))).toEqual([
      ...YOU, ...WORKSPACE_READ, ...CONNECTIONS_READ, ...PLATFORM_EDIT, 'about:edit',
    ])
  })

  it.each(['editor', 'viewer'] as const)('an enterprise %s who is the operator: the same, no Developer', (role) => {
    expect(accessList(person(role, ENTERPRISE, true))).toEqual([
      ...YOU, ...WORKSPACE_READ, ...CONNECTIONS_READ, ...PLATFORM_EDIT, 'about:edit',
    ])
  })

  it('a local viewer who is the operator has Session mode and Cloud sync (the Sync on), and no Credentials', () => {
    expect(accessList(person('viewer', LOCAL, true, true))).toEqual([
      ...YOU, ...WORKSPACE_READ, ...CONNECTIONS_READ, ...PLATFORM_EDIT, 'session-mode:edit', 'cloud-sync:edit', 'about:edit',
    ])
  })

  it('a hosted admin who is the operator has every group, all to change', () => {
    const list = accessList(person('admin', HOSTED, true))
    expect(list).toContain('billing:edit')
    expect(list).toContain('api-keys:edit')
    expect(list).toContain('prompts:edit')
    expect(list.every((entry) => entry.endsWith(':edit'))).toBe(true)
  })
})

describe('editors and viewers on each edition', () => {
  it.each([
    ['local', LOCAL],
    ['hosted', HOSTED],
    ['enterprise', ENTERPRISE],
  ] as const)('a %s editor or viewer has You, and Workspace and Connections to read, nothing else', (_name, edition) => {
    for (const role of ['editor', 'viewer'] as const) {
      expect(accessList(person(role, edition, false)), role).toEqual([...YOU, ...WORKSPACE_READ, ...CONNECTIONS_READ])
    }
  })

  it('a local owner who is not the operator changes the workspace, without Platform or Session mode', () => {
    const ids = settingsSectionsFor(person('owner', LOCAL, false)).map(({ section }) => section.id)
    expect(ids).toContain('credentials')
    expect(ids).toContain('api-keys')
    expect(ids).not.toContain('prompts')
    expect(ids).not.toContain('session-mode')
    expect(ids).not.toContain('billing')
    expect(ids).not.toContain('webhooks')
  })

  it('an enterprise owner who is not the operator has Developer, without Platform or Billing', () => {
    const ids = settingsSectionsFor(person('owner', ENTERPRISE, false)).map(({ section }) => section.id)
    expect(ids).toEqual(expect.arrayContaining(['credentials', 'api-keys', 'webhooks', 'widget']))
    expect(ids).not.toContain('prompts')
    expect(ids).not.toContain('billing')
  })
})

describe('every section’s address (§4.3)', () => {
  const EVERYONE: readonly [string, SettingsPerson][] = [
    ['a hosted admin operator', person('admin', HOSTED, true)],
    ['a syncing local owner operator', person('owner', LOCAL, true, true)],
    ['an enterprise owner operator', person('owner', ENTERPRISE, true)],
    ['a hosted viewer', person('viewer', HOSTED, false)],
    ['an enterprise editor', person('editor', ENTERPRISE, false)],
  ]

  it.each(EVERYONE)('for %s, each section they have opens at its address, and every other is sent to /settings', (_who, who) => {
    const theirs = new Set(settingsSectionsFor(who).map(({ section }) => section.id))
    for (const id of SETTINGS_SECTION_IDS) {
      const expected = theirs.has(id) ? { kind: 'section', section: id } : { kind: 'replace', href: '/settings' }
      expect(settingsAddressOf({ pathname: `/settings/${id}` }, who), id).toEqual(expected)
    }
  })

  it('across these people, every one of the 27 sections opens at its address for someone', () => {
    const opened = new Set(EVERYONE.flatMap(([, who]) =>
      SETTINGS_SECTION_IDS.filter((id) => settingsAddressOf({ pathname: `/settings/${id}` }, who).kind === 'section')))
    expect([...opened].sort()).toEqual([...SETTINGS_SECTION_IDS].sort())
  })
})
