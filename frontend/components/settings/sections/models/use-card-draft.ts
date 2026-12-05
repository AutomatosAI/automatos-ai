'use client'

/**
 * PRD-293 US-405, §4.4, D24 — one install card's edits, held until the section's Save: the values typed into its
 * rows, keyed by the row's key. A row is edited when a person typed or chose a value for it and that value differs
 * from what is stored, or the row is not set here yet: choosing the value a default row already shows makes it
 * "Set here". A row the environment holds is never sent, nor is a row nobody touched. Save sends the edited rows
 * of the card in one write, each marked `set_here`; a refusal keeps the edits and the frame says why; Discard puts
 * the stored values back.
 */
import { useCallback, useState } from 'react'

import { editsSinceSave } from '@/components/settings/parts/edits-since-save'
import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import type { BulkUpdateRequest, SystemSetting } from '@/lib/api/system-settings'
import { lockedByEnvironment, storedValue, valueSourceOf } from './install-rows'

export interface CardDraft {
  /** The value a row shows: what was typed, else what is stored. */
  valueOf(row: SystemSetting): string
  set(key: string, value: string): void
}

export interface CardDraftOptions {
  readonly area: string
  readonly label: string
  readonly rows: readonly SystemSetting[]
  readonly saveRows: (updates: readonly BulkUpdateRequest[]) => Promise<void>
}

const NOTHING_TYPED: Readonly<Record<string, string>> = {}

/** A typed value is an edit: it differs from what is stored, or the row is not set here yet. */
function isEdit(row: SystemSetting, text: string | undefined): text is string {
  if (text === undefined || lockedByEnvironment(row)) return false
  return text.trim() !== storedValue(row).trim() || valueSourceOf(row) !== 'set_here'
}

/** The rows a person edited, as the write sends them: each marked as set here (D24). */
function changedRows(rows: readonly SystemSetting[], typed: Readonly<Record<string, string>>): BulkUpdateRequest[] {
  return rows
    .filter((row) => isEdit(row, typed[row.key]))
    .map((row) => ({ id: row.id, value: typed[row.key].trim(), set_here: true }))
}

export function useCardDraft({ area, label, rows, saveRows }: CardDraftOptions): CardDraft {
  const [typed, setTyped] = useState<Readonly<Record<string, string>>>(NOTHING_TYPED)
  const changes = changedRows(rows, typed)
  useDraftPart({
    id: `models-install-${area}`,
    area,
    label,
    dirty: changes.length > 0,
    save: async () => {
      const sent = typed
      await saveRows(changes)
      setTyped((now) => editsSinceSave(now, sent))
    },
    discard: () => setTyped(NOTHING_TYPED),
  })
  const set = useCallback((key: string, value: string) => setTyped((now) => ({ ...now, [key]: value })), [])
  const valueOf = useCallback((row: SystemSetting) => typed[row.key] ?? storedValue(row), [typed])
  return { valueOf, set }
}
