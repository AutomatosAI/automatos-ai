'use client'

/**
 * A Delete that asks first, since a delete cannot be undone, in the shared dialog (PRD-315 8.5). A post's
 * (delete-post-button.tsx) and a plan's (its page).
 */
import { useState } from 'react'
import { Trash2 } from 'lucide-react'

import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { Button } from '@/components/ui/button'

const DESTRUCTIVE_OUTLINE = 'text-destructive hover:bg-destructive/10 hover:text-destructive'

interface DeleteAskedFirstProps {
  /** What is deleted, "post" or "plan": the question is "Delete this post?". */
  noun: string
  /** What goes with it, under the question. */
  line: string
  /** Says why itself when the server refuses, then throws, which keeps the question open. */
  onConfirm: () => Promise<void>
}

export function DeleteAskedFirst({ noun, line, onConfirm }: DeleteAskedFirstProps) {
  const [asking, setAsking] = useState(false)
  return (
    <>
      <Button type="button" variant="outline" size="sm" className={DESTRUCTIVE_OUTLINE} onClick={() => setAsking(true)}>
        <Trash2 className="mr-1.5 h-4 w-4" aria-hidden />
        Delete
      </Button>
      <DeleteConfirmation open={asking} onOpenChange={setAsking} title={`Delete this ${noun}?`} description={line} onConfirm={onConfirm} />
    </>
  )
}
