'use client'

/** PRD-315 8.5: the question before a draft with something in it is thrown away, naming it by its subject. */
import { DeleteConfirmation } from '@/components/shared/delete-confirmation'

interface DiscardDraftProps {
  readonly open: boolean
  readonly subject: string
  readonly onOpenChange: (open: boolean) => void
  readonly onDiscard: () => void
}

export function DiscardDraft({ open, subject, onOpenChange, onDiscard }: DiscardDraftProps) {
  const named = subject.trim()
  return (
    <DeleteConfirmation
      open={open}
      onOpenChange={onOpenChange}
      title={named ? `Discard the draft "${named}"?` : 'Discard this draft?'}
      description="What is written in it is lost. This cannot be undone."
      confirmLabel="Discard"
      cancelLabel="Keep writing"
      onConfirm={onDiscard}
    />
  )
}
