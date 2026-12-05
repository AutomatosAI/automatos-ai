'use client'

/**
 * PRD-293 US-410, D24 — what an install-wide section (Limits, Logging) reads and writes: the rows of its
 * categories from `/api/system-settings/by-category`, a save of the changed rows through the bulk update, and a
 * reset of one row through the one-row reset route.
 *
 * The section reads under a key of its own. A list that lacks a row the section draws is a failed read, never an
 * empty form: a failed read must show as failed and never be saved over real settings.
 */
import { useCallback } from 'react'
import { useQuery } from '@tanstack/react-query'

import type { ValueSource } from '@/components/settings/parts/parts-copy'
import { sectionReadOf } from '@/components/settings/parts/section-read'
import type { SectionRead } from '@/components/settings/parts/section-read'
import { bulkUpdateSettings, getSettingsByCategory, resetSetting } from '@/lib/api/system-settings'
import type { BulkUpdateRequest, SystemSetting } from '@/lib/api/system-settings'

export interface RowId {
  readonly category: string
  readonly key: string
}

export function rowName({ category, key }: RowId): string {
  return `${category}.${key}`
}

/** The list's `source` (`here`) in the parts' words (`set_here`). */
export function sourceOf(row: SystemSetting): ValueSource {
  if (row.source === 'here') return 'set_here'
  return row.source === 'environment' ? 'environment' : 'default'
}

export function isLocked(row: SystemSetting): boolean {
  return row.locked === true
}

/** A row a person set on a screen and the install does not lock: the ones Reset can take back. */
export function isResettable(row: SystemSetting): boolean {
  return row.source === 'here' && !isLocked(row)
}

export function findRow(rows: readonly SystemSetting[], id: RowId): SystemSetting | undefined {
  return rows.find((row) => row.category === id.category && row.key === id.key)
}

async function readRows(wanted: readonly RowId[]): Promise<SystemSetting[]> {
  const categories = new Set(wanted.map((id) => id.category))
  const rows = (await getSettingsByCategory()).filter((entry) => categories.has(entry.category)).flatMap((entry) => entry.settings)
  const missing = wanted.filter((id) => findRow(rows, id) === undefined).map(rowName)
  if (missing.length > 0) throw new Error(`The settings list lacks ${missing.join(', ')}`)
  return rows
}

export interface InstallRows {
  readonly read: SectionRead
  /** Undefined until read. */
  readonly rows: readonly SystemSetting[] | undefined
  /** Saves the changed rows; rejects with the server's refusal. Reads the rows again after. */
  save(updates: readonly BulkUpdateRequest[]): Promise<void>
  /** Takes each row back to its default or the environment's value, one at a time; reads again after. */
  reset(rows: readonly SystemSetting[]): Promise<void>
}

export function useInstallRows(section: string, wanted: readonly RowId[], failedDetail: string): InstallRows {
  const query = useQuery({
    queryKey: ['settings', section, 'install-rows'],
    queryFn: () => readRows(wanted),
    refetchOnWindowFocus: false,
  })
  const { refetch } = query
  const save = useCallback(async (updates: readonly BulkUpdateRequest[]) => {
    if (updates.length === 0) return
    await bulkUpdateSettings([...updates])
    await refetch()
  }, [refetch])
  const reset = useCallback(async (rows: readonly SystemSetting[]) => {
    try {
      for (const row of rows) await resetSetting(row.category, row.key)
    } finally {
      await refetch()
    }
  }, [refetch])
  return { read: sectionReadOf([query], failedDetail), rows: query.data, save, reset }
}
