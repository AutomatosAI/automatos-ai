'use client'

/**
 * PRD-315 7.4: a ticket is cancelled from its card's menu, from its viewer, and by a drag to the Cancelled column, in
 * both styles. All of them ask first, and say what is lost.
 */
import { useState, type ReactNode } from 'react'
import { toast } from 'sonner'

import { CancelConfirm } from '@/components/command-center/cancel-confirm'
import { cancelTicketWords } from '@/components/command-center/cancel-words'
import { useUpdateTaskStatus } from '@/hooks/use-board-tasks'
import { useCancelTask } from '@/hooks/use-board-tasks-api'
import { ticketCalled } from '@/lib/ticket-number'
import type { BoardStatus, BoardTask } from '@/types/board'

const CANCELLED: BoardStatus = 'cancelled'
const OVER: ReadonlySet<BoardStatus> = new Set<BoardStatus>([CANCELLED, 'closed'])
/** A Mission's step (orchestrator services/run_cancel.py MISSION_STEP): the server refuses to cancel one by itself. */
const MISSION_STEP = 'orchestration_task'

export interface CancelTicketProps {
  readonly task: BoardTask
  readonly open: boolean
  readonly onOpenChange: (open: boolean) => void
}

/** The question a ticket's own Cancel asks, and the cancel. */
export function CancelTicketConfirm({ task, open, onOpenChange }: CancelTicketProps) {
  const cancel = useCancelTask()
  const cancelIt = async () => {
    try {
      await cancel.mutateAsync(task.id)
      toast.success(`${ticketCalled(task, true)} is cancelled.`)
    } catch (error) {
      toast.error(error instanceof Error && error.message ? error.message : 'Could not cancel the ticket')
      throw error  // the dialog stays open, so the person can try again
    }
  }
  return <CancelConfirm words={cancelTicketWords(task)} open={open} onOpenChange={onOpenChange} onConfirm={cancelIt} />
}

/** Whether a drop on Cancelled cancels something: not one already over, nor a Mission's step, which the server refuses. */
function dropCancels(task: BoardTask, status: BoardStatus): boolean {
  return status === CANCELLED && !OVER.has(task.status) && task.source_type !== MISSION_STEP
}

export interface TicketMoves {
  /** Moves a dropped ticket to its new column; a drop on Cancelled asks first, and the card stays where it was. */
  readonly move: (taskId: string, status: BoardStatus) => void
  /** The question, for the board to draw. */
  readonly question: ReactNode
}

export function useTicketMoves(tasks: readonly BoardTask[]): TicketMoves {
  const updateStatus = useUpdateTaskStatus()
  const [dropped, setDropped] = useState<BoardTask | null>(null)
  const [asking, setAsking] = useState(false)

  const move = (taskId: string, status: BoardStatus) => {
    const task = tasks.find((candidate) => candidate.id === taskId)
    if (!task || !dropCancels(task, status)) {
      updateStatus.mutate({ taskId, status })
      return
    }
    setDropped(task)
    setAsking(true)
  }

  const question = dropped && (
    <CancelConfirm
      words={cancelTicketWords(dropped)}
      open={asking}
      onOpenChange={setAsking}
      onConfirm={() => updateStatus.mutate({ taskId: dropped.id, status: CANCELLED })}
    />
  )
  return { move, question }
}
