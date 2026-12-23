'use client'

/**
 * PRD-293 §4.5 — a row whose switch turns a thing on or off. It saves at once, outside the section's Save: the
 * switch moves, the caller's save runs, and "Saved" shows beside it for a moment. A refused save puts the switch
 * back and says why under the row. The state is written beside the switch ("On", "Off").
 */
import { useEffect, useState, type ReactNode } from 'react'

import { Switch } from '@/components/ui/switch'
import { cn } from '@/lib/utils'
import { FOCUS_RING } from '@/components/shared/fold/chips'
import { OFF, ON } from './parts-copy'
import { RefusedLine, SavedWord } from './save-status'
import { SettingRow } from './setting-row'
import { useInstantSave } from './use-instant-save'

export interface SwitchRowProps {
  readonly label: string
  readonly help?: ReactNode
  readonly keyName?: string
  readonly marks?: ReactNode
  /** The saved state. */
  readonly checked: boolean
  /** Saves the new state; rejects when the save was refused. */
  readonly onSave: (next: boolean) => Promise<void>
  /** Draws the state as words, with no switch. */
  readonly readOnly?: boolean
  /** Locks the row, with this reason. */
  readonly lockedReason?: string
  /** The words for the two states; "On" and "Off" by default. */
  readonly onWord?: string
  readonly offWord?: string
  /** The section's sentence for a refused save, said when the failure carries none meant for the person. */
  readonly refusedWords?: string
  readonly testId?: string
  /** What a link to this setting names (`settingAnchor`). */
  readonly id?: string
}

export function SwitchRow(props: SwitchRowProps) {
  const { checked, onSave, readOnly, lockedReason, onWord = ON, offWord = OFF, refusedWords } = props
  const save = useInstantSave()
  /** The state while a save is on its way, or after it was made and before the caller reads it again. */
  const [moved, setMoved] = useState<boolean | null>(null)
  useEffect(() => setMoved(null), [checked])
  const shown = moved ?? checked

  const change = async (next: boolean) => {
    setMoved(next)
    const made = await save.run(() => onSave(next), refusedWords)
    if (!made) setMoved(null)
  }

  return (
    <SettingRow
      label={props.label} help={props.help} keyName={props.keyName} marks={props.marks}
      readOnly={readOnly} value={shown ? onWord : offWord} lockedReason={lockedReason} testId={props.testId} id={props.id}
      control={(ids) => (
        <>
          <SavedWord save={save} />
          <span className="min-w-[22px] text-right text-[12.5px] font-medium text-foreground">{shown ? onWord : offWord}</span>
          <Switch
            id={ids.controlId}
            aria-describedby={ids.helpId}
            checked={shown}
            disabled={ids.disabled || save.phase === 'saving'}
            onCheckedChange={(next) => { void change(next) }}
            className={cn('data-[state=checked]:bg-success', FOCUS_RING)}
          />
        </>
      )}
    >
      <RefusedLine save={save} />
    </SettingRow>
  )
}
