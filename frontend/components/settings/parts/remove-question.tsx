'use client'

/**
 * PRD-315 8.5: Remove on a model a person named (an Azure deployment, a model of their own server) asks first. The
 * server refuses while agents use it and names them, so its sentence is shown in the question, which stays open.
 */
import { useState } from 'react'

import { DeleteConfirmation } from '@/components/shared/delete-confirmation'

const NOT_REMOVED = 'It was not removed. Try again.'

export interface RemoveQuestionProps {
  title: string
  description: string
  /** The test id of the line that says why the server refused. */
  refusalTestId: string
  /** Removes it; what it throws is why the server refused. */
  onRemove: () => Promise<void>
  onClose: () => void
}

export function RemoveQuestion({ title, description, refusalTestId, onRemove, onClose }: RemoveQuestionProps) {
  const [refusal, setRefusal] = useState<string | null>(null)

  const remove = async () => {
    setRefusal(null)
    try {
      await onRemove()
    } catch (error) {
      setRefusal(error instanceof Error && error.message ? error.message : NOT_REMOVED)
      throw error
    }
  }

  return (
    <DeleteConfirmation
      open
      onOpenChange={(next) => !next && onClose()}
      title={title}
      description={description}
      confirmLabel="Remove"
      onConfirm={remove}
    >
      {refusal && <p role="alert" className="text-sm text-destructive" data-testid={refusalTestId}>{refusal}</p>}
    </DeleteConfirmation>
  )
}
