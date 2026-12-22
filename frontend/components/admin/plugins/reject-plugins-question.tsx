'use client'

/**
 * PRD-315 8.5: rejecting plugins that wait for review asks for the reason in the shared dialog, where it was the
 * browser's own box. The server wants a reason and keeps it with each plugin (orchestrator/api/admin_plugins.py).
 * Drawn only while it asks, so a reason never carries over to the next question.
 */
import { useId, useState } from 'react'

import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { Textarea } from '@/components/ui/textarea'
import { apiClient } from '@/lib/api-client'

const NOT_REJECTED = 'It was not rejected. Try again.'

export interface RejectPluginsQuestionProps {
  ids: readonly string[]
  onClose: () => void
  /** All of them are rejected. */
  onRejected: () => void
  /** One was refused; those before it are rejected. */
  onRefused?: () => void
}

export function RejectPluginsQuestion({ ids, onClose, onRejected, onRefused }: RejectPluginsQuestionProps) {
  const [left, setLeft] = useState(ids)
  const [reason, setReason] = useState('')
  const [refusal, setRefusal] = useState<string | null>(null)
  const fieldId = useId()

  const reject = async () => {
    setRefusal(null)
    try {
      for (const id of left) {
        await apiClient.post(`/api/admin/plugins/${id}/reject`, { reason: reason.trim() })
        setLeft((now) => now.filter((other) => other !== id))
      }
    } catch (error) {
      setRefusal(error instanceof Error && error.message ? error.message : NOT_REJECTED)
      onRefused?.()
      throw error  // the question stays open, for those that are left
    }
    onRejected()
  }

  return (
    <DeleteConfirmation
      open
      onOpenChange={(next) => !next && onClose()}
      title={left.length === 1 ? 'Reject this plugin?' : `Reject ${left.length} plugins?`}
      description="The reason is kept with it. A rejected plugin does not reach the Marketplace."
      confirmLabel="Reject"
      confirmDisabled={reason.trim() === ''}
      onConfirm={reject}
    >
      <div className="flex flex-col gap-1.5">
        <label htmlFor={fieldId} className="text-sm font-medium text-foreground">Reason</label>
        <Textarea id={fieldId} rows={3} value={reason} onChange={(event) => setReason(event.target.value)} />
      </div>
      {refusal && <p role="alert" className="m-0 text-sm text-destructive">{refusal}</p>}
    </DeleteConfirmation>
  )
}
