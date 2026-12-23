/**
 * PRD-293 US-408 — the install's Socials rows (`/api/system-settings`, category `socials`), as pure functions: the
 * install's switch, its state, and the rows a reset of the category would change.
 *
 * `socials.enabled` is the install's switch, stored as the text 'true' or 'false'. Off hides Socials from every
 * workspace (`modules/socials/settings.py` reads it). The category's other rows (the media and post action lists)
 * have no row on this screen, but a reset changes them too, so the reset's confirm names them.
 */
import type { SystemSetting } from '@/lib/api/system-settings'
import { INSTALL_ROW_LABELS } from './copy'

export const SOCIALS_CATEGORY = 'socials'
export const SOCIALS_ENABLED_KEY = 'enabled'

const ON_TEXT = 'true'
const OFF_TEXT = 'false'

/** The install's switch row, or undefined when it has not been seeded. */
export function enabledRow(rows: readonly SystemSetting[]): SystemSetting | undefined {
  return rows.find((row) => row.key === SOCIALS_ENABLED_KEY)
}

/** Whether the install's switch is on: its stored value, else its default; off when neither is 'true'. */
export function isOn(row: SystemSetting): boolean {
  return (row.value ?? row.default_value ?? OFF_TEXT) === ON_TEXT
}

/** The text a switch's state is stored as. */
export function storedSwitch(on: boolean): string {
  return on ? ON_TEXT : OFF_TEXT
}

/**
 * The rows a reset of the category changes: each row with a default whose value differs from it. The server's
 * reset writes the default into every row that has one, and never touches a secret.
 */
export function rowsReset(rows: readonly SystemSetting[]): readonly SystemSetting[] {
  return rows.filter((row) => !row.is_sensitive && row.default_value !== null && (row.value ?? '') !== row.default_value)
}

/** A row's name in the reset's list: its label, else its key. */
export function installRowLabel(row: SystemSetting): string {
  return INSTALL_ROW_LABELS[row.key] ?? row.key
}
