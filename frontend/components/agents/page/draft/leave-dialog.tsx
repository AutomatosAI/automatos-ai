'use client'

/**
 * PRD-290 §4.5 — the leave question: Save, Discard or Stay. Asked once, for another agent in the list, a
 * link anywhere in the app and the browser's Back button. Focus starts on Save; Esc means Stay.
 */
import { useRef } from 'react'
import { Loader2 } from 'lucide-react'

import {
  AlertDialog, AlertDialogContent, AlertDialogDescription, AlertDialogFooter, AlertDialogHeader, AlertDialogTitle,
} from '@/components/ui/alert-dialog'
import { Button } from '@/components/ui/button'
import { DISCARD, LEAVE_TITLE, SAVE, STAY, leaveQuestion } from '../agent-page-copy'

export interface LeaveDialogProps {
  readonly open: boolean
  readonly agentName: string
  /** The labels of the tabs with unsaved changes. */
  readonly tabs: readonly string[]
  readonly saving: boolean
  onSave(): void
  onDiscard(): void
  onStay(): void
}

export function LeaveDialog({ open, agentName, tabs, saving, onSave, onDiscard, onStay }: LeaveDialogProps) {
  const saveRef = useRef<HTMLButtonElement>(null)
  return (
    <AlertDialog open={open} onOpenChange={(next) => { if (!next && !saving) onStay() }}>
      <AlertDialogContent
        data-testid="agent-leave-dialog"
        onOpenAutoFocus={(event) => { event.preventDefault(); saveRef.current?.focus() }}
      >
        <AlertDialogHeader>
          <AlertDialogTitle className="font-serif text-xl font-medium">{LEAVE_TITLE}</AlertDialogTitle>
          <AlertDialogDescription>{leaveQuestion(agentName, tabs)}</AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter className="gap-2">
          <Button type="button" variant="outline" className="sm:mr-auto" disabled={saving} onClick={onStay}>{STAY}</Button>
          <Button type="button" variant="outline" disabled={saving} onClick={onDiscard}>{DISCARD}</Button>
          <Button type="button" ref={saveRef} disabled={saving} onClick={onSave}>
            {saving && <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" />}
            {SAVE}
          </Button>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}
