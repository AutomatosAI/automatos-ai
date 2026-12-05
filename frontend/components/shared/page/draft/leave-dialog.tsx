'use client'

/**
 * PRD-291 §4.5, shared by PRD-293 US-401 — the leave question: Save, Discard or Stay. Asked once, for a link
 * anywhere in the app, a move made from code and the browser's Back button. Focus starts on Save; Esc means
 * Stay. The title and the question come from the page (LeaveGuard words them).
 */
import { useRef } from 'react'
import { Loader2 } from 'lucide-react'

import {
  AlertDialog, AlertDialogContent, AlertDialogDescription, AlertDialogFooter, AlertDialogHeader, AlertDialogTitle,
} from '@/components/ui/alert-dialog'
import { Button } from '@/components/ui/button'
import { DISCARD, SAVE, STAY } from '../page-copy'

export interface LeaveDialogProps {
  readonly open: boolean
  readonly title: string
  readonly question: string
  readonly saving: boolean
  /** `leave-dialog` by default. */
  readonly testId?: string
  onSave(): void
  onDiscard(): void
  onStay(): void
}

export function LeaveDialog({ open, title, question, saving, testId = 'leave-dialog', onSave, onDiscard, onStay }: LeaveDialogProps) {
  const saveRef = useRef<HTMLButtonElement>(null)
  return (
    <AlertDialog open={open} onOpenChange={(next) => { if (!next && !saving) onStay() }}>
      <AlertDialogContent
        data-testid={testId}
        onOpenAutoFocus={(event) => { event.preventDefault(); saveRef.current?.focus() }}
      >
        <AlertDialogHeader>
          <AlertDialogTitle className="font-serif text-xl font-medium">{title}</AlertDialogTitle>
          <AlertDialogDescription>{question}</AlertDialogDescription>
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
