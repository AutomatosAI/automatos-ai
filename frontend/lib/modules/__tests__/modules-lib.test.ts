/**
 * PRD-288 Wave 1 — reading the module host's answers (rows.ts) and the rules behind the words the
 * Modules screen and the plain page show (labels.ts, parts.ts).
 */
import { describe, expect, it } from 'vitest'

import {
  ALLOWED_BASIS_LABELS,
  MODULES_SETTINGS_HREF,
  NOT_READY_HERE,
  ROLE_HAS_NO_ACCESS,
  SWITCH_OFF_NOTHING_DELETED,
  allowedBasisSentence,
  falseReasons,
  installRequestedSentence,
  moduleIdOf,
  notVisibleReasons,
  scopesChanged,
  switchOffSentence,
} from '../labels'
import { leftOutSentence, partTitle } from '../parts'
import { UNREADABLE_MODULE, UNREADABLE_MODULES, moduleOf, modulesOf } from '../rows'
import type { ModuleRow } from '../types'
import { NOT_ALLOWED_REASON, NOT_PRESENT_REASON, ROWS_BY_STATE, moduleRow } from './module-row-fixture'

describe('reading the answers (rows.ts)', () => {
  it('reads the list as { modules }', () => {
    const row = moduleRow()
    expect(modulesOf({ modules: [row] })).toEqual([row])
    expect(modulesOf({ modules: [] })).toEqual([])
  })

  it('refuses a list it cannot read', () => {
    expect(() => modulesOf(null)).toThrow(UNREADABLE_MODULES)
    expect(() => modulesOf([moduleRow()])).toThrow(UNREADABLE_MODULES)
    expect(() => modulesOf({ installs: [] })).toThrow(UNREADABLE_MODULES)
    expect(() => modulesOf({ modules: [{ id: 'x' }] })).toThrow(UNREADABLE_MODULES)
  })

  it('reads one module as the row itself', () => {
    const row = moduleRow()
    expect(moduleOf(row)).toEqual(row)
    expect(() => moduleOf({ module: row, key: null })).toThrow(UNREADABLE_MODULE)
    expect(() => moduleOf({ detail: 'nope' })).toThrow(UNREADABLE_MODULE)
  })
})

describe('the rules behind the words (labels.ts, parts.ts)', () => {
  it('gives one reason: the first state that is false, in the order allowed, present, on', () => {
    const NOT_ON = 'No one has switched it on in this workspace.'
    // The server sends the `on` reason whenever a module is not on, so each row also carries it.
    const withOnReason = (row: ModuleRow): ModuleRow => ({ ...row, on: { value: false, reason: NOT_ON } })
    expect(falseReasons(withOnReason(ROWS_BY_STATE.not_allowed))).toEqual([NOT_ALLOWED_REASON])
    expect(falseReasons(withOnReason(ROWS_BY_STATE.not_present))).toEqual([NOT_PRESENT_REASON])
    expect(falseReasons(ROWS_BY_STATE.off)).toEqual([ROWS_BY_STATE.off.on.reason])
    expect(falseReasons(ROWS_BY_STATE.on)).toEqual([])
    expect(falseReasons(ROWS_BY_STATE.read_only)).toEqual([])
    expect(falseReasons(moduleRow({ on: { value: false, reason: '  ' } }))).toEqual([])
  })

  it('says why a module is allowed, and nothing while it is not (PRD-290 §5.1)', () => {
    const allowedBy = (basis: 'provider' | 'plan' | 'operator' | 'data_only') =>
      allowedBasisSentence(moduleRow({ allowed: { value: true, reason: null, basis } }))
    expect(allowedBy('operator')).toBe('Allowed by this install’s operator.')
    expect(allowedBy('plan')).toBe(ALLOWED_BASIS_LABELS.plan)
    expect(allowedBy('provider')).toBe(ALLOWED_BASIS_LABELS.provider)
    expect(allowedBy('data_only')).toBe(ALLOWED_BASIS_LABELS.data_only)
    expect(allowedBasisSentence(ROWS_BY_STATE.not_allowed)).toBeNull()
    expect(allowedBasisSentence(moduleRow({ allowed: { value: true, reason: null } }))).toBeNull()
  })

  it('says why the caller cannot use a module, or that their role is why', () => {
    const NOT_ON = 'No one has switched it on in this workspace.'
    const notAllowed = { ...ROWS_BY_STATE.not_allowed, on: { value: false, reason: NOT_ON } }
    const notPresent = { ...ROWS_BY_STATE.not_present, on: { value: false, reason: NOT_ON } }
    expect(notVisibleReasons(notAllowed)).toEqual([NOT_ALLOWED_REASON])
    expect(notVisibleReasons(notPresent)).toEqual([NOT_PRESENT_REASON])
    expect(notVisibleReasons(ROWS_BY_STATE.off)).toEqual([ROWS_BY_STATE.off.on.reason])
    expect(notVisibleReasons(moduleRow({ on: { value: false, reason: null } }))).toEqual([NOT_READY_HERE])
    expect(notVisibleReasons(moduleRow({ on: { value: true, reason: null }, visible: false }))).toEqual([
      ROLE_HAS_NO_ACCESS,
    ])
  })

  it('says switching off deletes nothing and that switching on again makes a new key', () => {
    expect(SWITCH_OFF_NOTHING_DELETED).toBe('Nothing is deleted. Switching it on again makes a new key.')
  })

  it('flags a key whose scopes no longer match the manifest only', () => {
    expect(scopesChanged(ROWS_BY_STATE.on)).toBe(false)
    expect(scopesChanged(moduleRow({ key: { id: 'k', prefix: 'p', scopes_match: false } }))).toBe(true)
    expect(scopesChanged(moduleRow({ key: null }))).toBe(false)
  })

  it('names the Task an install request filed by its number, else its id', () => {
    expect(installRequestedSentence({ task_id: 7, number: '#0042' })).toBe('Install requested: Ticket #0042.')
    expect(installRequestedSentence({ task_id: 7, number: null })).toBe('Install requested: Ticket 7.')
  })

  it('says the key stops only for a module that has one', () => {
    expect(switchOffSentence(ROWS_BY_STATE.on)).toContain('its key stops working')
    expect(switchOffSentence(moduleRow({ key: null, scopes: [] }))).not.toContain('key')
  })

  it('names a part by its socket and form, and a part left out by the module it waits for', () => {
    expect(partTitle({ socket: 'records', form: 'data' })).toBe('Records · data')
    expect(partTitle({ socket: 'something-new', form: 'data' })).toBe('something-new · data')
    expect(leftOutSentence({ left_out_for: 'acme.maps' })).toContain('acme.maps')
    expect(leftOutSentence({ left_out_for: null })).toBeNull()
  })

  it('makes the id from the page address', () => {
    expect(moduleIdOf('automatos', 'example')).toBe('automatos.example')
  })

  it('links to Settings → Modules at its own address (PRD-293 §4.3)', () => {
    expect(MODULES_SETTINGS_HREF).toBe('/settings/modules')
  })
})
