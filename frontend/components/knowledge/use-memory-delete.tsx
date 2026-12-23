'use client'

/** PRD-315 8.5: a memory, and every memory ticked, is deleted only after the shared question. */
import { useState, type ReactNode } from 'react'

import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { useDeleteMemories } from '@/hooks/use-memory-explorer-api'

export interface MemoryDelete {
  /** Asks about these memories; nothing is deleted before the answer. */
  readonly ask: (memoryIds: readonly string[]) => void
  /** The question, for the page to draw. */
  readonly question: ReactNode
}

/** `onDeleted` hears which memories went, for the page to let go of them. */
export function useMemoryDelete(onDeleted: (memoryIds: readonly string[]) => void): MemoryDelete {
  const deleteMemories = useDeleteMemories()
  const [asked, setAsked] = useState<readonly string[]>([])
  const [open, setOpen] = useState(false)
  const many = asked.length > 1

  const deleteThem = async () => {
    const { deleted, kept } = await deleteMemories.mutateAsync(asked)
    onDeleted(deleted)
    if (kept.length === 0) return
    setAsked(kept)
    throw new Error(`${kept.length} not deleted`)  // the dialog stays open on the ones left, so the person can try again
  }

  return {
    ask: (memoryIds) => {
      if (memoryIds.length === 0) return
      setAsked(memoryIds)
      setOpen(true)
    },
    question: (
      <DeleteConfirmation
        open={open}
        onOpenChange={setOpen}
        title={many ? `Delete ${asked.length} memories?` : 'Delete this memory?'}
        description={`Your agents will no longer recall ${many ? 'them' : 'it'}. This cannot be undone.`}
        onConfirm={deleteThem}
      />
    ),
  }
}
