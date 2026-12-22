'use client'

/**
 * PRD-293 §4.5 — the confirm box for a dangerous action: what it is, the list of what will change (passed in by
 * the section), an optional line after it, and a box to tick that enables the button. Cancel and Esc close it;
 * the tick is cleared each time it opens.
 */
import { useId, useState } from 'react'

import {
  AlertDialog, AlertDialogContent, AlertDialogDescription, AlertDialogFooter, AlertDialogHeader, AlertDialogTitle,
} from '@/components/ui/alert-dialog'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { OUTLINE_BUTTON, PART_BUTTON } from '@/components/shared/fold/chips'
import { CANCEL } from './parts-copy'

/** The words of one confirm box; the section writes them. */
export interface ConfirmWords {
  /** "Reset Limits to their defaults?" */
  readonly title: string
  /** The line before the list: "3 settings go back to their defaults:" */
  readonly intro: string
  /** What will change, one line each. */
  readonly changes: readonly string[]
  /** A line after the list: "This takes effect at once and cannot be undone." */
  readonly note?: string
  /** The box to tick: "I understand that these settings go back to their defaults." */
  readonly tickLabel: string
  /** The button: "Reset". */
  readonly confirmLabel: string
}

export interface ConfirmWithTickProps {
  readonly open: boolean
  readonly words: ConfirmWords
  /** The action is on its way: the button waits. */
  readonly busy?: boolean
  /** Why the action was not done, under the list. */
  readonly refused?: string | null
  readonly onConfirm: () => void
  readonly onCancel: () => void
}

/** The box's inside, mounted only while it is open, so the tick starts cleared. */
function ConfirmBody({ words, busy, refused, onConfirm, onCancel }: Omit<ConfirmWithTickProps, 'open'>) {
  const [ticked, setTicked] = useState(false)
  const tickId = useId()
  return (
    <>
      <AlertDialogHeader>
        <AlertDialogTitle className="font-serif text-[21px] font-medium leading-tight">{words.title}</AlertDialogTitle>
        <AlertDialogDescription className="text-sm text-foreground">{words.intro}</AlertDialogDescription>
      </AlertDialogHeader>
      <ul data-testid="confirm-changes" className="m-0 flex list-disc flex-col gap-1 pl-[18px] text-sm leading-normal text-foreground">
        {words.changes.map((change) => <li key={change}>{change}</li>)}
      </ul>
      {words.note && <p className="m-0 text-[13px] leading-normal text-muted-foreground">{words.note}</p>}
      <div className="rounded-lg border border-border bg-secondary/40 px-3.5 py-3">
        <div className="flex items-start gap-2.5">
          <Checkbox id={tickId} checked={ticked} onCheckedChange={(next) => setTicked(next === true)} className="mt-0.5" />
          <label htmlFor={tickId} className="cursor-pointer text-[13.5px] leading-snug text-foreground">{words.tickLabel}</label>
        </div>
      </div>
      {refused && <p role="alert" className="m-0 text-[12.5px] text-destructive">{refused}</p>}
      <AlertDialogFooter className="gap-2">
        <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={onCancel}>{CANCEL}</Button>
        <Button type="button" variant="destructive" className={PART_BUTTON} disabled={!ticked || busy} onClick={onConfirm}>
          {words.confirmLabel}
        </Button>
      </AlertDialogFooter>
    </>
  )
}

export function ConfirmWithTick({ open, onCancel, ...rest }: ConfirmWithTickProps) {
  return (
    <AlertDialog open={open} onOpenChange={(next) => { if (!next) onCancel() }}>
      <AlertDialogContent data-testid="confirm-with-tick">
        {open && <ConfirmBody {...rest} onCancel={onCancel} />}
      </AlertDialogContent>
    </AlertDialog>
  )
}
