'use client'

import * as React from 'react'
import { Loader2 } from 'lucide-react'
import {
  AlertDialog,
  AlertDialogContent,
  AlertDialogHeader,
  AlertDialogFooter,
  AlertDialogTitle,
  AlertDialogDescription,
  AlertDialogCancel,
  AlertDialogAction,
} from '@/components/ui/alert-dialog'
import { buttonVariants } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import { useReturnFocus } from './use-return-focus'

export interface DeleteConfirmationProps {
  open: boolean
  onOpenChange: (open: boolean) => void
  title?: string
  description?: string
  /** When set, builds a default description: "This permanently deletes <itemName>." */
  itemName?: string
  confirmLabel?: string
  cancelLabel?: string
  /** Sync or async. Modal closes on resolve, stays open (so caller can toast) on throw. */
  onConfirm: () => void | Promise<void>
  /** Controlled busy state; when omitted the modal tracks its own pending state. */
  loading?: boolean
  /** Destructive (red) confirm styling. Default true — this is a delete primitive. */
  destructive?: boolean
  /** Under the description: what depends on the thing, a box to tick, why it was refused. */
  children?: React.ReactNode
  /** Holds the confirm button off, for a question that `children` asks first. */
  confirmDisabled?: boolean
  testId?: string
}

/**
 * Canonical destructive-confirmation modal (PRD-169 S2). Replaces every
 * `window.confirm(...)` / `window.location.reload()` delete flow with one
 * accessible, themed dialog.
 */
export function DeleteConfirmation({
  open,
  onOpenChange,
  title = 'Delete this item?',
  description,
  itemName,
  confirmLabel = 'Delete',
  cancelLabel = 'Cancel',
  onConfirm,
  loading,
  destructive = true,
  children,
  confirmDisabled = false,
  testId,
}: DeleteConfirmationProps) {
  const [pending, setPending] = React.useState(false)
  const busy = loading ?? pending
  const returnFocus = useReturnFocus(open)

  const body =
    description ??
    (itemName
      ? `This permanently deletes ${itemName}. This action cannot be undone.`
      : 'This action cannot be undone.')

  async function handleConfirm() {
    try {
      setPending(true)
      await onConfirm()
      onOpenChange(false)
    } catch (error) {
      // A throw keeps the dialog open so the person can retry; the caller has already said why
      // (its toast), so nothing more is shown here. Logged, never an unhandled rejection.
      console.warn('[delete-confirmation] the confirm action failed; the dialog stays open', error)
    } finally {
      setPending(false)
    }
  }

  return (
    <AlertDialog open={open} onOpenChange={(next) => !busy && onOpenChange(next)}>
      <AlertDialogContent data-testid={testId} onCloseAutoFocus={returnFocus}>
        <AlertDialogHeader>
          <AlertDialogTitle>{title}</AlertDialogTitle>
          <AlertDialogDescription>{body}</AlertDialogDescription>
        </AlertDialogHeader>
        {children}
        <AlertDialogFooter>
          <AlertDialogCancel disabled={busy}>{cancelLabel}</AlertDialogCancel>
          <AlertDialogAction
            disabled={busy || confirmDisabled}
            onClick={(e) => {
              e.preventDefault()
              void handleConfirm()
            }}
            className={cn(destructive && buttonVariants({ variant: 'destructive' }))}
          >
            {busy && <Loader2 className="w-4 h-4 mr-2 animate-spin" />}
            {confirmLabel}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}
