'use client'

/**
 * PRD-315 8.5: the bin on a ticket's card (the Classic board) asks first. The server removes the ticket for good
 * (orchestrator services/board_task_delete.py); a cancel, cancel-ticket.tsx, keeps it on the board.
 */
import { useCallback, useRef, useState, type ReactNode } from 'react'
import { toast } from 'sonner'

import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { useDeleteTask } from '@/hooks/use-board-tasks-api'
import { ticketCalled } from '@/lib/ticket-number'
import type { BoardTask } from '@/types/board'

export interface TicketDelete {
  /** Asks about the ticket with this id. */
  readonly ask: (taskId: string) => void
  /** The question, for the board to draw. */
  readonly question: ReactNode
}

export function useTicketDelete(tasks: readonly BoardTask[]): TicketDelete {
  const remove = useDeleteTask()
  const [asked, setAsked] = useState<BoardTask | null>(null)

  const deleteIt = async (task: BoardTask) => {
    try {
      await remove.mutateAsync(task.id)
    } catch (error) {
      toast.error(error instanceof Error && error.message ? error.message : 'Could not delete the ticket')
      throw error  // the question stays open, so the person can try again
    }
  }

  const question = asked && (
    <DeleteConfirmation
      open
      onOpenChange={(next) => !next && setAsked(null)}
      title={`Delete ${ticketCalled(asked)}?`}
      description={`"${asked.name}" leaves the board, and its result goes with it. This cannot be undone.`}
      onConfirm={() => deleteIt(asked)}
    />
  )
  // Always the same function, which every card is handed: a changed ticket draws its own card again and no other.
  const latest = useRef(tasks)
  latest.current = tasks
  const ask = useCallback((taskId: string) => setAsked(latest.current.find((task) => task.id === taskId) ?? null), [])
  return { ask, question }
}
