'use client'

/**
 * PRD-291 §4.2 — the one question before changing the status of an agent that has tasks in progress: how
 * many it has, then Cancel or the change. Esc cancels.
 */
import {
  AlertDialog, AlertDialogContent, AlertDialogDescription, AlertDialogFooter, AlertDialogHeader, AlertDialogTitle,
} from '@/components/ui/alert-dialog'
import { Button } from '@/components/ui/button'
import { CANCEL, confirmAction, confirmTitle, inProgressSentence, inProgressUnknownSentence } from './head-actions-copy'
import type { StatusChoice } from './status-model'

export interface StatusConfirmProps {
  readonly agentName: string
  /** The asked-for change; null while nothing is asked. */
  readonly asking: { readonly choice: StatusChoice; readonly count: number | null } | null
  onConfirm(): void
  onCancel(): void
}

export function StatusConfirm({ agentName, asking, onConfirm, onCancel }: StatusConfirmProps) {
  return (
    <AlertDialog open={asking !== null} onOpenChange={(next) => { if (!next) onCancel() }}>
      {asking && (
        <AlertDialogContent data-testid="agent-status-confirm">
          <AlertDialogHeader>
            <AlertDialogTitle className="font-serif text-xl font-medium">{confirmTitle(asking.choice, agentName)}</AlertDialogTitle>
            <AlertDialogDescription>
              {asking.count === null ? inProgressUnknownSentence(agentName) : inProgressSentence(agentName, asking.count)}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter className="gap-2">
            <Button type="button" variant="outline" onClick={onCancel}>{CANCEL}</Button>
            <Button type="button" onClick={onConfirm}>{confirmAction(asking.choice)}</Button>
          </AlertDialogFooter>
        </AlertDialogContent>
      )}
    </AlertDialog>
  )
}
