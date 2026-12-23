'use client'

/**
 * PRD-287 R16 — a key's result in a dialog of its own, for the Test button (Settings → Models, a provider's
 * block), which has no form to show it in. Open while it holds an answer; "Done" or closing forgets it.
 */
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { KEY_RESULT_LABEL, KEY_WORKS } from './agent-move-copy'
import type { KeyFollowUpFields } from './agent-move-types'
import { KeyFollowUp } from './key-follow-up'

export interface KeyFollowUpDialogProps {
  answer: KeyFollowUpFields | null
  onClose: () => void
}

export function KeyFollowUpDialog({ answer, onClose }: KeyFollowUpDialogProps) {
  return (
    <Dialog open={answer !== null} onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="rounded-2xl sm:max-w-md" data-testid="key-follow-up-dialog">
        <DialogHeader>
          <DialogTitle>{KEY_WORKS}</DialogTitle>
          <DialogDescription>{KEY_RESULT_LABEL}</DialogDescription>
        </DialogHeader>
        {answer && <KeyFollowUp answer={answer} onDone={onClose} />}
      </DialogContent>
    </Dialog>
  )
}
