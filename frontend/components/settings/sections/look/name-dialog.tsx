'use client'

/**
 * PRD-301 (US-304) — the small dialog that names a saved look: *Save as…* and *Rename*. One field, 1 to 40
 * characters of plain text (`savedLookName`), with a counter. The button waits until the name is one; a refused
 * save keeps the dialog open and says why. When the list is full, the dialog says so and saves nothing.
 */
import { useEffect, useId, useState } from 'react'

import { OUTLINE_BUTTON, PART_BUTTON } from '@/components/settings/parts/chips'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import {
  AlertDialog, AlertDialogContent, AlertDialogDescription, AlertDialogFooter, AlertDialogHeader, AlertDialogTitle,
} from '@/components/ui/alert-dialog'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { SAVED_NAME_MAX, savedLookName } from '@/lib/studio-look/saved-looks'
import { CANCEL, NAME_HELP, NAME_LABEL, SAVED_LOOK_NOT_CHANGED, nameCount } from './copy'

export interface NameDialogProps {
  readonly open: boolean
  readonly title: string
  readonly line: string
  readonly confirmLabel: string
  /** The name the field starts with (a rename's current name). */
  readonly startName?: string
  /** Why nothing can be saved (the list is full); the field and the button wait. */
  readonly blocked?: string | null
  /** Saves under the name; rejects when refused. */
  readonly onConfirm: (name: string) => Promise<void>
  readonly onClose: () => void
  readonly testId?: string
}

export function NameDialog(props: NameDialogProps) {
  const { open, title, line, confirmLabel, startName = '', blocked = null, onConfirm, onClose, testId } = props
  const [typed, setTyped] = useState(startName)
  const save = useInstantSave()
  const fieldId = useId()
  const { reset } = save
  useEffect(() => {
    if (!open) return
    setTyped(startName)
    reset()
  }, [open, startName, reset])
  const name = savedLookName(typed)
  const confirm = async () => {
    if (name === null) return
    if (await save.run(() => onConfirm(name), SAVED_LOOK_NOT_CHANGED)) onClose()
  }
  return (
    <AlertDialog open={open} onOpenChange={(next) => { if (!next) onClose() }}>
      <AlertDialogContent data-testid={testId}>
        <AlertDialogHeader>
          <AlertDialogTitle className="text-[19px] font-medium leading-tight">{title}</AlertDialogTitle>
          <AlertDialogDescription className="text-sm text-foreground">{line}</AlertDialogDescription>
        </AlertDialogHeader>
        {blocked && <p role="status" className="m-0 text-[13px] text-foreground" data-testid="saved-looks-full">{blocked}</p>}
        <div className="flex flex-col gap-1.5">
          <label htmlFor={fieldId} className="text-[13px] font-medium text-foreground">{NAME_LABEL}</label>
          <Input
            id={fieldId} value={typed} maxLength={SAVED_NAME_MAX} disabled={blocked !== null}
            onChange={(event) => setTyped(event.target.value)}
          />
          <div className="flex justify-between gap-3 text-[12px] text-muted-foreground">
            <span>{NAME_HELP}</span>
            <span>{nameCount(typed.length, SAVED_NAME_MAX)}</span>
          </div>
        </div>
        {save.refused && <p role="alert" className="m-0 text-[12.5px] text-destructive">{save.refused}</p>}
        <AlertDialogFooter className="gap-2">
          <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={onClose}>{CANCEL}</Button>
          <Button
            type="button" className={PART_BUTTON} disabled={name === null || blocked !== null || save.phase === 'saving'}
            onClick={() => { void confirm() }}
          >
            {confirmLabel}
          </Button>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}
