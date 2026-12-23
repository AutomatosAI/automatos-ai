'use client'

/**
 * PRD-293 US-408 — the operator's writes on Settings → Voice, mounted only for the operator. Each write goes to
 * one install row by its id, so the rows of the `voice` category are read too (the shell's `useSystemSettings`,
 * `GET /api/system-settings/by-category`); the card's facts come from the section's one read.
 *
 * - **The install's switch** saves at once and alone: `[{id, value, set_here}]` through `bulkUpdateSettings`.
 * - **The agent id** saves with the section's Save, alone: `[{id, value, set_here}]`. Each is marked as set here
 *   (D24), so a value saved here reads "Set here" even when it equals the value shown.
 * - **A secret** saves on its own (`saveSecret`) and is removed on its own (`removeSecret`), D32. A value that is
 *   empty once trimmed is never sent: an empty field means keep.
 * - **The reset** is the category's (`POST /api/system-settings/reset-to-defaults?category=voice`); it never
 *   clears a secret.
 *
 * Every write rejects when refused, so its control says why. After one, the rows and the section are read again.
 */
import { useCallback } from 'react'

import { useSystemSettings } from '@/components/settings/shell/use-system-settings'
import {
  bulkUpdateSettings, removeSecret as removeSecretRow, resetSettingsToDefaults, saveSecret as saveSecretRow,
} from '@/lib/api/system-settings'
import type { SystemSetting } from '@/lib/api/system-settings'
import { EMPTY_SECRET, INSTALL_ROW_MISSING } from './copy'
import { AGENT_ID_KEY, LIVE_ENABLED_KEY, VOICE_CATEGORY, rowOf, storedSwitch } from './install-rows'
import type { VoiceSecretKey } from './install-rows'

export type InstallRowsRead =
  | { readonly state: 'loading' }
  | { readonly state: 'failed'; readonly retry: () => void }
  | { readonly state: 'ready'; readonly rows: readonly SystemSetting[] }

export interface InstallVoice {
  readonly rows: InstallRowsRead
  saveSwitch(next: boolean): Promise<void>
  saveAgentId(value: string): Promise<void>
  /** The agent id is set here; else any typed value, even the one shown, is a change that makes it "Set here". */
  readonly agentIdSetHere: boolean
  saveSecret(key: VoiceSecretKey, value: string): Promise<void>
  removeSecret(key: VoiceSecretKey): Promise<void>
  reset(): Promise<void>
}

function rowsReadOf(rows: readonly SystemSetting[], loading: boolean, failed: boolean, retry: () => void): InstallRowsRead {
  if (rows.length > 0) return { state: 'ready', rows }
  if (failed) return { state: 'failed', retry }
  return loading ? { state: 'loading' } : { state: 'ready', rows }
}

function idOf(rows: readonly SystemSetting[], key: string): number {
  const row = rowOf(rows, key)
  if (!row) throw new Error(INSTALL_ROW_MISSING)
  return row.id
}

/** The writes, each followed by `readAgain`. */
function useWrites(rows: readonly SystemSetting[], readAgain: () => Promise<void>) {
  const saveRow = useCallback(async (key: string, value: string) => {
    await bulkUpdateSettings([{ id: idOf(rows, key), value, set_here: true }])
    await readAgain()
  }, [rows, readAgain])

  const saveSecret = useCallback(async (key: VoiceSecretKey, value: string) => {
    const typed = value.trim()
    if (typed === '') throw new Error(EMPTY_SECRET)
    await saveSecretRow(idOf(rows, key), typed)
    await readAgain()
  }, [rows, readAgain])

  const removeSecret = useCallback(async (key: VoiceSecretKey) => {
    await removeSecretRow(idOf(rows, key))
    await readAgain()
  }, [rows, readAgain])

  const reset = useCallback(async () => {
    await resetSettingsToDefaults(VOICE_CATEGORY)
    await readAgain()
  }, [readAgain])

  return { saveRow, saveSecret, removeSecret, reset }
}

/** `readVoiceAgain` reads the section's one read again after a write. */
export function useInstallVoice(readVoiceAgain: () => Promise<void>): InstallVoice {
  const settings = useSystemSettings()
  const { reload } = settings
  const rows = settings.settingsOf(VOICE_CATEGORY)
  const readAgain = useCallback(async () => {
    await Promise.all([reload(), readVoiceAgain()])
  }, [reload, readVoiceAgain])
  const writes = useWrites(rows, readAgain)
  const { saveRow } = writes
  const saveSwitch = useCallback((next: boolean) => saveRow(LIVE_ENABLED_KEY, storedSwitch(next)), [saveRow])
  const saveAgentId = useCallback((value: string) => saveRow(AGENT_ID_KEY, value), [saveRow])
  const retry = () => { void reload() }
  return {
    rows: rowsReadOf(rows, settings.loading, settings.error !== null, retry),
    saveSwitch,
    saveAgentId,
    agentIdSetHere: rowOf(rows, AGENT_ID_KEY)?.source === 'here',
    saveSecret: writes.saveSecret,
    removeSecret: writes.removeSecret,
    reset: writes.reset,
  }
}
