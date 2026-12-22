'use client'

/**
 * PRD-293 §4.5 — a row whose choice applies when it is picked, as a switch's does: the choice moves, the caller's
 * save runs, "Saved" shows for a moment; a refused save puts the choice back and says why under the row. Read-only,
 * the chosen option's words; locked, the reason and no working control.
 */
import { useEffect, useState, type ReactNode } from 'react'

import { FOCUS_RING, TOUCH_TARGET } from '@/components/settings/parts/chips'
import { RefusedLine, SavedWord } from '@/components/settings/parts/save-status'
import { SettingRow } from '@/components/settings/parts/setting-row'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import { cn } from '@/lib/utils'

const SELECT_CLASS = cn('h-9 rounded-lg border border-border bg-background px-2.5 text-[13px] text-foreground', FOCUS_RING, TOUCH_TARGET)

export interface SelectOption {
  readonly value: string
  readonly label: string
}

export interface InstantSelectRowProps {
  readonly label: string
  readonly help?: ReactNode
  readonly keyName?: string
  /** The saved choice. */
  readonly value: string
  readonly options: readonly SelectOption[]
  /** Saves the choice; rejects when it was refused. */
  readonly onSave: (next: string) => Promise<void>
  readonly readOnly?: boolean
  readonly lockedReason?: string
  readonly testId?: string
}

export function InstantSelectRow(props: InstantSelectRowProps) {
  const { value, options, onSave, readOnly, lockedReason } = props
  const save = useInstantSave()
  /** The choice while its save is on its way, until the section reads it back. */
  const [moved, setMoved] = useState<string | null>(null)
  useEffect(() => setMoved(null), [value])
  const shown = moved ?? value
  const change = async (next: string) => {
    setMoved(next)
    if (!(await save.run(() => onSave(next)))) setMoved(null)
  }
  return (
    <SettingRow
      label={props.label} help={props.help} keyName={props.keyName} readOnly={readOnly} lockedReason={lockedReason}
      value={options.find((option) => option.value === shown)?.label ?? shown} testId={props.testId}
      control={(ids) => (
        <>
          <SavedWord save={save} />
          <select
            id={ids.controlId} aria-describedby={ids.helpId} className={SELECT_CLASS} value={shown}
            disabled={ids.disabled || save.phase === 'saving'} onChange={(event) => { void change(event.target.value) }}
          >
            {options.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}
          </select>
        </>
      )}
    >
      <RefusedLine save={save} />
    </SettingRow>
  )
}
