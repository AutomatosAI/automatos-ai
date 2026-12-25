/**
 * The rows a reset of the install's settings changes, by the server's own rule (`_resettable` in
 * api/system_settings.py): each with a default, not a secret, not held by the environment, and either set here (a
 * person may have set the default itself) or off its default.
 */
import type { SystemSetting } from '@/lib/api/system-settings'

function setHere(row: SystemSetting): boolean {
  return Boolean(row.set_at) || row.source === 'here'
}

function heldByEnvironment(row: SystemSetting): boolean {
  return row.locked === true || row.source === 'environment'
}

export function rowsReset(rows: readonly SystemSetting[]): readonly SystemSetting[] {
  return rows.filter((row) => !row.is_sensitive && !heldByEnvironment(row) && row.default_value !== null
    && (setHere(row) || (row.value ?? '') !== row.default_value))
}
