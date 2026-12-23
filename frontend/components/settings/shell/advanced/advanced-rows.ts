/**
 * PRD-293 §4.6, D24, D30, US-413 — a section's Advanced rows, as pure functions: which rows of the system-settings
 * read the card draws, where a row's value comes from, the control it takes, and what a Save sends.
 *
 * - **Which rows:** a row whose `section` is the open section and which the register marks advanced. The read
 *   carries each row's section, label and help but not whether it is advanced; that comes from the register
 *   (../settings-register.ts), never a list kept here.
 * - **What a Save sends:** only the rows the person edited, each with `set_here: true`. A row counts as edited when
 *   its typed value differs from the value shown, and also, for a row whose value comes from the default or the
 *   environment, when the person chose the value it already shows: saving it makes the row "Set here". A row
 *   nobody touched, a locked row and a secret are never sent.
 */
import type { ValueSource } from '@/components/settings/parts/parts-copy'
import type { BulkUpdateRequest, SystemSetting, SystemSettingsByCategory } from '@/lib/api/system-settings'
import type { SettingsSectionId } from '@/lib/settings/sections'

import { advancedSettingsOf, settingAnchor } from '../settings-register'

/** What the person typed, by row id. */
export type TypedValues = Readonly<Record<number, string>>

export type AdvancedControl = 'choice' | 'number' | 'json' | 'text'

const SERVER_SOURCES: Readonly<Record<string, ValueSource>> = { here: 'set_here', environment: 'environment', default: 'default' }
const NUMBER_TYPES: ReadonlySet<string> = new Set(['int', 'integer', 'float', 'number'])
const JSON_TYPE = 'json'
export const BOOLEAN_TYPE = 'boolean'

/** The rows of the read the open section's Advanced card draws, in the read's order. */
export function advancedRowsOf(categories: readonly SystemSettingsByCategory[], section: SettingsSectionId): readonly SystemSetting[] {
  const wanted = new Set(advancedSettingsOf(section).map((entry) => settingAnchor(entry.category, entry.key)))
  return categories
    .flatMap((entry) => entry.settings)
    .filter((row) => row.section === section && wanted.has(settingAnchor(row.category, row.key)))
}

/** Where the row's value comes from, as the read says it; the default when it says nothing. */
export function sourceOf(row: SystemSetting): ValueSource {
  return (row.source && SERVER_SOURCES[row.source]) || 'default'
}

/** The value the row shows: the environment's where it comes from there, else the stored one, else the default. */
export function shownValue(row: SystemSetting): string {
  return row.value ?? row.default_value ?? ''
}

/** Only the environment can change it (D24's lock). */
export function isLocked(row: SystemSetting): boolean {
  return row.locked === true
}

/** The row's name: the register's label, else its key. */
export function rowLabel(row: SystemSetting): string {
  return row.label ?? row.key
}

/** The choices a row offers, the shown value kept even when the list no longer has it; null for none. */
export function choicesOf(row: SystemSetting): readonly string[] | null {
  const options = row.validation_rules?.options
  if (!Array.isArray(options)) return null
  const listed = options.filter((option): option is string => typeof option === 'string')
  const shown = shownValue(row)
  return shown && !listed.includes(shown) ? [shown, ...listed] : listed
}

export function controlOf(row: SystemSetting): AdvancedControl {
  if (choicesOf(row)) return 'choice'
  if (NUMBER_TYPES.has(row.value_type)) return 'number'
  return row.value_type === JSON_TYPE ? 'json' : 'text'
}

/** Whether a Save sends the row (the rule above). */
export function isEdited(row: SystemSetting, typed: TypedValues): boolean {
  const value = typed[row.id]
  if (value === undefined || row.is_sensitive || isLocked(row)) return false
  return value.trim() !== shownValue(row) || sourceOf(row) !== 'set_here'
}

/** What a Save sends: each edited row, marked set here. */
export function itemsToSave(rows: readonly SystemSetting[], typed: TypedValues): BulkUpdateRequest[] {
  return rows.filter((row) => isEdited(row, typed)).map((row) => ({ id: row.id, value: typed[row.id].trim(), set_here: true }))
}

/** How many rows hold a value set here. */
export function changedCount(rows: readonly SystemSetting[]): number {
  return rows.filter((row) => sourceOf(row) === 'set_here').length
}

/** Whether the address's hash names one of the section's Advanced rows (a search result's link). */
export function hashNamesAdvancedRow(hash: string, section: SettingsSectionId): boolean {
  const bare = hash.replace(/^#/, '')
  if (!bare) return false
  let id = bare
  try {
    id = decodeURIComponent(bare)
  } catch {
    id = bare
  }
  return advancedSettingsOf(section).some((entry) => settingAnchor(entry.category, entry.key) === id)
}
