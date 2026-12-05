/**
 * PRD-293 US-408 — the install's Voice rows (`/api/system-settings`, category `voice`), as pure functions: which
 * row a write goes to, the text a switch is stored as, and the rows a reset of the category would change.
 *
 * The rows are read only for their ids, which every write needs: what the card shows (on or off, set or not set,
 * when and by whom) comes from the section's one read.
 */
import type { SystemSetting } from '@/lib/api/system-settings'
import { INSTALL_ROW_LABELS } from './copy'

export const VOICE_CATEGORY = 'voice'
export const LIVE_ENABLED_KEY = 'live_enabled'
export const AGENT_ID_KEY = 'retell_agent_id'
export const API_KEY_KEY = 'retell_api_key'
export const WEBHOOK_SECRET_KEY = 'retell_webhook_secret'

/** The provider's two secrets: saved and removed each on its own, never sent with anything else. */
export type VoiceSecretKey = typeof API_KEY_KEY | typeof WEBHOOK_SECRET_KEY

/** Every row the card writes; the card says how to add them when one is missing. */
const CARD_KEYS: readonly string[] = [LIVE_ENABLED_KEY, API_KEY_KEY, WEBHOOK_SECRET_KEY, AGENT_ID_KEY]

const ON_TEXT = 'true'
const OFF_TEXT = 'false'

/** The row with this key, or undefined when it has not been seeded. */
export function rowOf(rows: readonly SystemSetting[], key: string): SystemSetting | undefined {
  return rows.find((row) => row.key === key)
}

/** Whether every row the card writes is there. */
export function hasCardRows(rows: readonly SystemSetting[]): boolean {
  return CARD_KEYS.every((key) => rowOf(rows, key) !== undefined)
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
