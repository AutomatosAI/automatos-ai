'use client'

/**
 * The place of a result the viewer knows of but does not hold yet: a board card says that its ticket has a result and
 * leaves the result out, and the full ticket brings it a moment later.
 */
import { hasResult } from '@/hooks/card-result'
import type { BoardTask } from '@/types/board'

export interface ReadFailure {
  /** The full ticket could not be read, so only the card's fields are known. */
  readonly read_failed?: boolean
}

/** Said where Approve is, while nobody can have read what they would approve. */
export const APPROVE_WAITS = 'You can approve it once the result has loaded.'

/** Whether the ticket has a result that is not here (yet). */
export function awaitsResult(task: BoardTask): boolean {
  return hasResult(task) && !task.result
}

export function AwaitedResult({ task }: { readonly task: BoardTask & ReadFailure }) {
  if (!awaitsResult(task)) return null
  return (
    <div className="glass-card rounded-lg p-5 text-sm text-muted-foreground" role="status" data-testid="awaited-result">
      {task.read_failed ? 'The result could not be loaded. Close the ticket and open it again.' : 'Loading the result…'}
    </div>
  )
}
