'use client'

/**
 * PRD-293 US-410, D24 — Reset on an install section: one row goes back to the environment's value or the default
 * through the one-row reset route, and the section's Reset takes every row set here back the same way. Both ask
 * first in the confirm box with a tick (the Reset frame), and say why when the server refuses.
 */
import { useState } from 'react'

import { ConfirmWithTick } from '@/components/settings/parts/confirm-with-tick'
import type { ConfirmWords } from '@/components/settings/parts/confirm-with-tick'
import { DangerAction } from '@/components/settings/parts/danger-action'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import type { SystemSetting } from '@/lib/api/system-settings'

const TAKES_EFFECT = 'This takes effect at once and cannot be undone.'

function settingsWord(count: number): string {
  return count === 1 ? '1 setting' : `${count} settings`
}

function rowResetWords(label: string): ConfirmWords {
  return {
    title: `Reset ${label} to its default?`,
    intro: 'This setting goes back to the environment’s value, or its default:',
    changes: [label],
    note: TAKES_EFFECT,
    tickLabel: 'I understand that this setting goes back to its default.',
    confirmLabel: 'Reset',
  }
}

export interface RowReset {
  /** The row Reset was pressed on; null when no box is open. */
  readonly target: SystemSetting | null
  ask(row: SystemSetting): void
  cancel(): void
  confirm(): Promise<void>
  readonly busy: boolean
  readonly refused: string | null
}

export function useRowReset(onReset: (rows: readonly SystemSetting[]) => Promise<void>): RowReset {
  const [target, setTarget] = useState<SystemSetting | null>(null)
  const action = useInstantSave()
  const confirm = async () => {
    if (target && (await action.run(() => onReset([target])))) setTarget(null)
  }
  return {
    target, confirm, busy: action.phase === 'saving', refused: action.refused,
    ask: (row) => { action.reset(); setTarget(row) },
    cancel: () => setTarget(null),
  }
}

export function RowResetDialog({ reset, labelOf }: { readonly reset: RowReset; readonly labelOf: (row: SystemSetting) => string }) {
  const label = reset.target ? labelOf(reset.target) : ''
  return (
    <ConfirmWithTick
      open={reset.target !== null} words={rowResetWords(label)} busy={reset.busy} refused={reset.refused}
      onConfirm={() => { void reset.confirm() }} onCancel={reset.cancel}
    />
  )
}

export interface ResetSectionActionProps {
  /** The rows set here that the install does not lock: what a reset changes. */
  readonly rows: readonly SystemSetting[]
  readonly labelOf: (row: SystemSetting) => string
  /** "Limits": the box's title reads "Reset Limits to their defaults?" */
  readonly sectionName: string
  readonly onReset: (rows: readonly SystemSetting[]) => Promise<void>
}

export function ResetSectionAction({ rows, labelOf, sectionName, onReset }: ResetSectionActionProps) {
  const count = rows.length
  const confirm: ConfirmWords = {
    title: `Reset ${sectionName} to their defaults?`,
    intro: `${settingsWord(count)} go back to their defaults:`,
    changes: rows.map(labelOf),
    note: TAKES_EFFECT,
    tickLabel: 'I understand that these settings go back to their defaults.',
    confirmLabel: 'Reset',
  }
  return (
    <DangerAction
      title="Reset this section" actionLabel="Reset this section" confirm={confirm} disabled={count === 0}
      description={count === 0 ? 'Nothing is set here. Every setting is at its default.' : `${settingsWord(count)} go back to their defaults. You are asked first.`}
      onConfirm={() => onReset(rows)} testId="reset-section"
    />
  )
}
