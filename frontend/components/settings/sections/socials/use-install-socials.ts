'use client'

/**
 * PRD-293 US-408 — the operator's part of Settings → Socials: the install's `socials` rows, read with the shell's
 * `useSystemSettings` (`GET /api/system-settings/by-category`), mounted only for the operator.
 *
 * - **Its own read state.** The install's read failing does not fail the section: the operator's card says so,
 *   with Retry, and the workspace's card stays. A read that answered once keeps its rows while it reads again.
 * - **The switch saves at once and alone:** one row, `{id, value}`, through `bulkUpdateSettings`, so a refusal
 *   reaches the switch; never the category's other rows (a whole-category save would write back what was read).
 * - **The reset** is the category's (`POST /api/system-settings/reset-to-defaults?category=socials`), asked first
 *   by the side column's confirm. A refusal rejects, so the confirm stays open and says why.
 *
 * After either, the rows and the workspace are read again: the install's switch decides whether the workspace's
 * switch is locked.
 */
import { useCallback } from 'react'

import { useSystemSettings } from '@/components/settings/shell/use-system-settings'
import { useWorkspace } from '@/components/workspace-provider'
import { bulkUpdateSettings, resetSettingsToDefaults } from '@/lib/api/system-settings'
import type { SystemSetting } from '@/lib/api/system-settings'
import { SOCIALS_CATEGORY, enabledRow, storedSwitch } from './install-rows'

export type InstallRead =
  | { readonly state: 'loading' }
  | { readonly state: 'failed'; readonly retry: () => void }
  | { readonly state: 'ready'; readonly rows: readonly SystemSetting[] }

export interface InstallSocials {
  readonly read: InstallRead
  /** Saves the install's switch on its own; rejects when refused. */
  saveSwitch(next: boolean): Promise<void>
  /** Resets the category to its defaults; rejects when refused. */
  reset(): Promise<void>
}

const NO_SWITCH_ROW = 'The install’s Socials setting is not in the database yet.'

function installReadOf(rows: readonly SystemSetting[], loading: boolean, failed: boolean, retry: () => void): InstallRead {
  if (rows.length > 0) return { state: 'ready', rows }
  if (failed) return { state: 'failed', retry }
  return loading ? { state: 'loading' } : { state: 'ready', rows }
}

export function useInstallSocials(): InstallSocials {
  const settings = useSystemSettings()
  const { refreshWorkspace } = useWorkspace()
  const { reload } = settings
  const rows = settings.settingsOf(SOCIALS_CATEGORY)
  const switchRow = enabledRow(rows)

  const readAgain = useCallback(async () => {
    await Promise.all([reload(), refreshWorkspace()])
  }, [reload, refreshWorkspace])

  const saveSwitch = useCallback(async (next: boolean) => {
    if (!switchRow) throw new Error(NO_SWITCH_ROW)
    await bulkUpdateSettings([{ id: switchRow.id, value: storedSwitch(next), set_here: true }])
    await readAgain()
  }, [switchRow, readAgain])

  const reset = useCallback(async () => {
    await resetSettingsToDefaults(SOCIALS_CATEGORY)
    await readAgain()
  }, [readAgain])

  const retry = () => { void reload() }
  return { read: installReadOf(rows, settings.loading, settings.error !== null, retry), saveSwitch, reset }
}
