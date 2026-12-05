'use client'

/**
 * PRD-293 D30, US-413 — the Advanced card's read and its edits.
 *
 * - **The read** is `GET /api/system-settings/by-category`, asked only once the card has been opened. The route
 *   answers the install's operator only; a refusal (403) means the card is not this person's to draw.
 * - **The edits** are held until the card's Save (`useDraftPart`), by row id. Save sends the edited rows only
 *   (./advanced-rows.ts `itemsToSave`), lets a refusal throw (the Save bar says why and keeps the edits), and on
 *   success clears what it sent, as it was sent, and reads again: a row typed during the save keeps what was typed
 *   and stays unsaved (parts/edits-since-save.ts). Discard clears them.
 * - **Saved at once:** a row's Reset (`resetSetting`), and a secret's save or removal: each reads again after.
 */
import { useCallback, useState } from 'react'
import { useQuery } from '@tanstack/react-query'

import { editsSinceSave } from '@/components/settings/parts/edits-since-save'
import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import type { ApiHttpError } from '@/lib/api-client'
import {
  bulkUpdateSettings, getSettingsByCategory, removeSecret, resetSetting, saveSecret,
} from '@/lib/api/system-settings'
import type { SystemSetting, SystemSettingsByCategory } from '@/lib/api/system-settings'

import { ADVANCED_TITLE } from './advanced-copy'
import { itemsToSave, shownValue } from './advanced-rows'
import type { TypedValues } from './advanced-rows'

export const ADVANCED_READ_KEY = ['settings', 'advanced', 'by-category'] as const
export const ADVANCED_AREA = { id: 'advanced', label: ADVANCED_TITLE } as const
const FORBIDDEN = 403

export function useAdvancedRead(asked: boolean) {
  return useQuery<SystemSettingsByCategory[]>({
    queryKey: ADVANCED_READ_KEY,
    queryFn: getSettingsByCategory,
    enabled: asked,
    retry: false,
  })
}

/** The read was refused to this person: the card is not theirs. */
export function isRefused(error: unknown): boolean {
  return (error as Partial<ApiHttpError> | null)?.status === FORBIDDEN
}

/** What a row does at once, each followed by a new read. */
export interface RowActions {
  reset(row: SystemSetting): Promise<void>
  saveSecret(row: SystemSetting, value: string): Promise<void>
  removeSecret(row: SystemSetting): Promise<void>
}

export function rowActions(reread: () => Promise<unknown>): RowActions {
  return {
    reset: async (row) => { await resetSetting(row.category, row.key); await reread() },
    saveSecret: async (row, value) => { await saveSecret(row.id, value); await reread() },
    removeSecret: async (row) => { await removeSecret(row.id); await reread() },
  }
}

export interface AdvancedDraft {
  /** What the row shows: what was typed, else the value it holds. */
  valueOf(row: SystemSetting): string
  set(row: SystemSetting, value: string): void
}

const NOTHING_TYPED: TypedValues = {}

export function useAdvancedDraft(rows: readonly SystemSetting[], reread: () => Promise<unknown>): AdvancedDraft {
  const [typed, setTyped] = useState<TypedValues>(NOTHING_TYPED)
  const items = itemsToSave(rows, typed)
  useDraftPart({
    id: ADVANCED_AREA.id,
    area: ADVANCED_AREA.id,
    label: ADVANCED_AREA.label,
    dirty: items.length > 0,
    save: async () => {
      const sent: TypedValues = Object.fromEntries(items.map((item) => [item.id, typed[item.id]]))
      await bulkUpdateSettings(items)
      setTyped((now) => editsSinceSave(now, sent))
      await reread()
    },
    discard: () => setTyped(NOTHING_TYPED),
  })
  const set = useCallback((row: SystemSetting, value: string) => setTyped((now) => ({ ...now, [row.id]: value })), [])
  const valueOf = useCallback((row: SystemSetting) => typed[row.id] ?? shownValue(row), [typed])
  return { valueOf, set }
}
