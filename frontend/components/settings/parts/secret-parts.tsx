'use client'

/**
 * PRD-293 §4.7, D32 — the pieces of a secret's row: its state in words, the empty field a new value is typed
 * into (with its own Save key, and Cancel while replacing), and the one question before Remove, with the caller's
 * own warning line where removing it costs more than its own row (an install key: who loses the provider).
 *
 * The field starts empty and is never given a value; it is emptied once the new value is saved.
 */
import { useEffect, useState } from 'react'

import {
  AlertDialog, AlertDialogContent, AlertDialogDescription, AlertDialogFooter, AlertDialogHeader, AlertDialogTitle,
} from '@/components/ui/alert-dialog'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import { FOCUS_RING, OUTLINE_BUTTON, PART_BUTTON, TOUCH_TARGET } from '@/components/shared/fold/chips'
import {
  CANCEL, NEW_VALUE_PLACEHOLDER, OLD_KEY_STAYS, REMOVE, REMOVE_SECRET_BODY, SECRET_NOT_SET, SECRET_SET, newValueLabel,
  removeSecretTitle,
} from './parts-copy'

/** "Set" or "Not set", a dot beside the word. */
export function SecretState({ isSet }: { readonly isSet: boolean }) {
  return (
    <span data-testid="secret-state" className="inline-flex items-center gap-1.5 whitespace-nowrap text-[12.5px] font-medium text-foreground">
      <span aria-hidden="true" className={cn('h-[7px] w-[7px] rounded-full', isSet ? 'bg-success' : 'bg-muted-foreground')} />
      {isSet ? SECRET_SET : SECRET_NOT_SET}
    </span>
  )
}

export interface NewSecretFormProps {
  readonly label: string
  readonly saveLabel: string
  /** Saves the typed value; resolves true when it was saved. */
  readonly onSave: (value: string) => Promise<boolean>
  /** Present while replacing a saved value. */
  readonly onCancel?: () => void
  /** Told what is typed and not saved yet, '' once the field is emptied or closed. Pass a stable function. */
  readonly onTyped?: (value: string) => void
  readonly busy: boolean
}

/** The empty field under the row, with its own Save key. */
export function NewSecretForm({ label, saveLabel, onSave, onCancel, onTyped, busy }: NewSecretFormProps) {
  const [typed, setTyped] = useState('')
  useEffect(() => {
    onTyped?.(typed)
    return () => onTyped?.('')
  }, [typed, onTyped])
  const empty = typed.trim() === ''
  const submit = async () => {
    if (busy || empty) return
    if (await onSave(typed)) setTyped('')
  }
  return (
    <div className="flex flex-col gap-1.5" data-testid="new-secret-form">
      <div className="flex flex-wrap items-center gap-2">
        <input
          type="password"
          autoComplete="new-password"
          spellCheck={false}
          aria-label={newValueLabel(label)}
          placeholder={NEW_VALUE_PLACEHOLDER}
          value={typed}
          onChange={(event) => setTyped(event.target.value)}
          onKeyDown={(event) => { if (event.key === 'Enter') { event.preventDefault(); void submit() } }}
          className={cn(
            'h-9 min-w-[12rem] flex-1 rounded-lg border border-input bg-card px-2.5 font-mono text-[13.5px] text-foreground placeholder:text-muted-foreground',
            FOCUS_RING, TOUCH_TARGET,
          )}
        />
        <Button type="button" size="sm" className={PART_BUTTON} disabled={busy || empty} onClick={() => { void submit() }}>
          {saveLabel}
        </Button>
        {onCancel && <Button type="button" size="sm" variant="ghost" className={PART_BUTTON} onClick={onCancel}>{CANCEL}</Button>}
      </div>
      {onCancel && <span className="text-xs text-muted-foreground">{OLD_KEY_STAYS}</span>}
    </div>
  )
}

export interface RemoveSecretConfirmProps {
  readonly label: string
  readonly open: boolean
  readonly busy: boolean
  /** A line under the question saying what else removing it takes away; none where left out. */
  readonly warning?: string
  readonly onConfirm: () => void
  readonly onCancel: () => void
}

/** The one question before a secret is removed. Esc cancels. */
export function RemoveSecretConfirm({ label, open, busy, warning, onConfirm, onCancel }: RemoveSecretConfirmProps) {
  return (
    <AlertDialog open={open} onOpenChange={(next) => { if (!next) onCancel() }}>
      <AlertDialogContent data-testid="remove-secret-confirm">
        <AlertDialogHeader>
          <AlertDialogTitle className="font-serif text-[21px] font-medium leading-tight">{removeSecretTitle(label)}</AlertDialogTitle>
          <AlertDialogDescription>{REMOVE_SECRET_BODY}</AlertDialogDescription>
          {warning && <p data-testid="remove-secret-warning" className="m-0 text-sm font-medium text-foreground">{warning}</p>}
        </AlertDialogHeader>
        <AlertDialogFooter className="gap-2">
          <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={onCancel}>{CANCEL}</Button>
          <Button type="button" variant="destructive" className={PART_BUTTON} disabled={busy} onClick={onConfirm}>{REMOVE}</Button>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}
