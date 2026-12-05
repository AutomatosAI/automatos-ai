'use client'

/**
 * PRD-293 US-410, D24, D27, D29 — the edits of an install section's rows, apart from what was read. A row shows the
 * text typed, else what was read; a limit whose unset value means "no limit" reads as an empty text, never a zero,
 * and a limit whose value always applies (a server key's ceiling) shows the value in force. A change is a typed
 * text that is not empty and either differs from the text read or sits on a row not yet set here: typing the
 * value a default row shows makes it "Set here". Save sends those rows only, each marked `set_here`; a row
 * nobody touched, and a locked row, are never sent. Emptying a row that shows a value is not a change: the row
 * says so as it is emptied (`isCleared`), and that a limit is removed with Reset.
 */
import { useCallback, useState } from 'react'

import { editsSinceSave } from '@/components/settings/parts/edits-since-save'
import type { BulkUpdateRequest, SystemSetting } from '@/lib/api/system-settings'
import type { RowKind, RowRule } from './copy'
import { isLocked, rowName } from './install-rows'

type Edits = Readonly<Record<string, string>>
const NO_EDITS: Edits = {}
const LEVEL_RULE: RowRule = { kind: 'level' }

function numberOf(text: string): number | null {
  const value = Number(text.trim())
  return text.trim() !== '' && Number.isFinite(value) ? value : null
}

/** The text a row reads as: empty when no limit applies (not set; a spend limit of 0); else the value in force. */
export function shownText(row: SystemSetting, { kind, appliesUnset }: RowRule): string {
  const value = (row.value ?? '').trim()
  if (kind === 'level' || appliesUnset) return value || (row.default_value ?? '').trim()
  if (kind === 'whole') return row.source === 'default' ? '' : value
  const amount = numberOf(value)
  return amount !== null && amount > 0 ? value : ''
}

function sameText(kind: RowKind, saved: string, typed: string): boolean {
  const [a, b] = [numberOf(saved), numberOf(typed)]
  if (kind !== 'level' && a !== null && b !== null) return a === b
  return saved.trim() === typed.trim()
}

/** A typed text is a change when it is not empty, and differs from the text read or the row is not set here. */
function isChange(row: SystemSetting, rule: RowRule, typed: string | undefined): typed is string {
  if (typed === undefined || isLocked(row) || typed.trim() === '') return false
  return row.source !== 'here' || !sameText(rule.kind, shownText(row, rule), typed)
}

export interface RowEdits {
  /** The text the row's control shows. */
  textOf(row: SystemSetting): string
  change(row: SystemSetting, text: string): void
  /** The person emptied a row that shows a value: nothing is sent for it, and the row says so. */
  isCleared(row: SystemSetting): boolean
  /** The rows a person changed, as the bulk update takes them, each marked as set here; never a locked row. */
  readonly updates: readonly BulkUpdateRequest[]
  readonly dirty: boolean
  clear(): void
  /**
   * Sends the changed rows through `write`; once it is done, clears the texts it sent, as they were sent. A text
   * typed while the write was out stays, and so stays unsaved.
   */
  saveWith(write: (updates: readonly BulkUpdateRequest[]) => Promise<void>): Promise<void>
}

export function useRowEdits(rows: readonly SystemSetting[], rules: Readonly<Record<string, RowRule>>): RowEdits {
  const [edits, setEdits] = useState<Edits>(NO_EDITS)
  const ruleOf = (row: SystemSetting): RowRule => rules[rowName(row)] ?? LEVEL_RULE
  const textOf = (row: SystemSetting) => edits[rowName(row)] ?? shownText(row, ruleOf(row))
  const change = (row: SystemSetting, text: string) => setEdits((previous) => ({ ...previous, [rowName(row)]: text }))
  const updates = rows
    .filter((row) => isChange(row, ruleOf(row), edits[rowName(row)]))
    .map((row) => ({ id: row.id, value: edits[rowName(row)].trim(), set_here: true }))
  const isCleared = (row: SystemSetting) => {
    const typed = edits[rowName(row)]
    return typed !== undefined && typed.trim() === '' && !isLocked(row) && shownText(row, ruleOf(row)) !== ''
  }
  const clear = useCallback(() => setEdits(NO_EDITS), [])
  const saveWith = async (write: (sending: readonly BulkUpdateRequest[]) => Promise<void>) => {
    const sent = edits
    await write(updates)
    setEdits((now) => editsSinceSave(now, sent))
  }
  return { textOf, change, isCleared, updates, dirty: updates.length > 0, clear, saveWith }
}
