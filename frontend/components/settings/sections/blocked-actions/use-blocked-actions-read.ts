'use client'

/**
 * PRD-293 US-410 — what Settings → Blocked actions reads and writes: the install-wide row `composio.denied_actions`,
 * read with the other install-wide rows (components/settings/shell/use-system-settings.ts).
 *
 * The section's own save and reset go through the system-settings client (`bulkUpdateSettings`,
 * `resetSettingsToDefaults`), so the section's Save bar and its reset box hear a refusal, say why and keep the
 * edit. A save sends the one row the person changed, marked `set_here` (D24): saved here, even at the value it
 * already shows, the row reads "Set here"; a reset returns the category to its defaults, as today. Both read the rows again afterwards.
 *
 * A re-read that fails after the list was shown once leaves the old list on the screen, so it says so (`reread`):
 * the list shown may not be the one in force, Retry reads it again, and a save is refused until it has been read.
 */
import { useCallback, useEffect, useState } from 'react'

import { sectionReadOf } from '@/components/settings/parts/section-read'
import type { SectionRead } from '@/components/settings/parts/section-read'
import { useSystemSettings } from '@/components/settings/shell/use-system-settings'
import type { SystemSettingsState } from '@/components/settings/shell/use-system-settings'
import { DraftRefusal } from '@/components/shared/page/draft/draft-model'
import { bulkUpdateSettings, resetSettingsToDefaults } from '@/lib/api/system-settings'
import type { SystemSetting } from '@/lib/api/system-settings'
import { FAILED_DETAIL, REREAD_FIRST } from './copy'
import { COMPOSIO_CATEGORY, COMPOSIO_DENIED_ACTIONS_KEY } from './deny-list'

/** The state of the list after it was shown once: read and current, being read again, or a re-read that failed. */
export interface ListReread {
  /** The last read answered and none is out: the list shown is the one stored. */
  readonly current: boolean
  /** The last re-read failed: the list shown may not be the one in force. */
  readonly failed: boolean
  readonly retry: () => void
}

export interface BlockedActionsRead {
  readonly read: SectionRead
  readonly reread: ListReread
  /** The list's row; undefined until read, or when it has not been seeded. */
  readonly row: SystemSetting | undefined
  /** Stores the list (its JSON text); rejects when the server refused it. */
  save(value: string): Promise<void>
  /** Puts the list back to the built-in one; rejects when refused. */
  reset(): Promise<void>
}

/** True from the first read that answered; a later failed re-read keeps the answer on the screen. */
function useAnsweredOnce(state: Pick<SystemSettingsState, 'loading' | 'error'>): boolean {
  const [answered, setAnswered] = useState(false)
  const settled = !state.loading && state.error === null
  useEffect(() => {
    if (settled) setAnswered(true)
  }, [settled])
  return answered
}

export function useBlockedActionsRead(): BlockedActionsRead {
  const state = useSystemSettings()
  const { reload } = state
  const answered = useAnsweredOnce(state)
  const row = state.settingsOf(COMPOSIO_CATEGORY).find((setting) => setting.key === COMPOSIO_DENIED_ACTIONS_KEY)
  const rowId = row?.id
  const read = sectionReadOf(
    [{ data: answered ? true : undefined, isError: state.error !== null, isFetching: state.loading, refetch: reload }],
    FAILED_DETAIL,
  )
  const current = answered && state.error === null && !state.loading
  const reread: ListReread = { current, failed: answered && state.error !== null && !state.loading, retry: () => { void reload() } }
  const save = useCallback(async (value: string) => {
    if (!current) throw new DraftRefusal(REREAD_FIRST)
    if (rowId === undefined) throw new Error('The blocked list has no row to save into.')
    await bulkUpdateSettings([{ id: rowId, value, set_here: true }])
    await reload()
  }, [current, rowId, reload])
  const reset = useCallback(async () => {
    await resetSettingsToDefaults(COMPOSIO_CATEGORY)
    await reload()
  }, [reload])
  return { read, reread, row, save, reset }
}
