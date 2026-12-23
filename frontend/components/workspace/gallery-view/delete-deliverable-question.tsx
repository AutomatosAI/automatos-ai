'use client'

/**
 * PRD-315 8.5: Delete in a Deliverable's panel asks first. Nothing in the app brings one back: the server marks it
 * deleted and leaves it out of every list (orchestrator services/deliverable_service.py soft_delete).
 */
import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { useDeleteDeliverable, type Deliverable } from '@/hooks/use-deliverables-api'

export interface DeleteDeliverableQuestionProps {
  deliverable: Pick<Deliverable, 'id' | 'title'>
  open: boolean
  onOpenChange: (open: boolean) => void
  onDeleted: () => void
}

export function DeleteDeliverableQuestion({ deliverable, open, onOpenChange, onDeleted }: DeleteDeliverableQuestionProps) {
  const remove = useDeleteDeliverable()  // it says why when the server refuses

  const deleteIt = async () => {
    const answer = await remove.mutateAsync(deliverable.id)
    // The panel stays as it was: the Deliverable is still there.
    if (answer?.success === false) throw new Error(answer.error || 'The Deliverable was not deleted')
    onDeleted()
  }

  return (
    <DeleteConfirmation
      open={open}
      onOpenChange={onOpenChange}
      title={`Delete “${deliverable.title}”?`}
      description="It leaves Deliverables for everyone in this workspace. This cannot be undone."
      onConfirm={deleteIt}
    />
  )
}
