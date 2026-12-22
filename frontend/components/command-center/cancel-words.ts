/**
 * PRD-315 7.4: what the question says before a ticket or a Mission is cancelled, in the shape a watch's says it: what
 * stops, what is lost, and what is kept. What each cancel really does: services/run_cancel.py, services/board_cancel.py
 * and `cancel_mission` (services/coordinator_service.py).
 */
import { ticketCalled } from '@/lib/ticket-number'
import type { BoardStatus, BoardTask } from '@/types/board'

export interface CancelWords {
  readonly title: string
  readonly description: string
  readonly confirmLabel: string
  readonly cancelLabel: string
}

const UNDER_CANCELLED = 'The ticket stays on the board, under Cancelled.'
const KEEPS_ITS_RESULT = 'Its result stays on the ticket, under Cancelled.'
const NOT_HANDED_IN = 'What its agent has not handed in is lost.'

/** What cancelling does to a ticket at each stage; one that has not started is the rest. */
const AT_STAGE: Partial<Record<BoardStatus, (name: string) => string>> = {
  in_progress: (name) => `${name} stops now. ${NOT_HANDED_IN} ${UNDER_CANCELLED}`,
  blocked: (name) => `${name} goes no further. ${NOT_HANDED_IN} ${UNDER_CANCELLED}`,
  review: (name) => `${name} is closed without being approved. ${KEEPS_ITS_RESULT}`,
  failed: (name) => `${name} is closed without being done. ${UNDER_CANCELLED}`,
  done: (name) => `${name} no longer counts as done. ${KEEPS_ITS_RESULT}`,
}

export function cancelMissionWords(name: string): CancelWords {
  return {
    title: 'Cancel this Mission?',
    description: `"${name}" stops now. Steps that are running or waiting do not finish, and what they have done so far is lost. `
      + 'Finished steps keep their results.',
    confirmLabel: 'Cancel Mission',
    cancelLabel: 'Keep Mission',
  }
}

/** The work behind the ticket has ended, so cancelling closes the ticket and stops nothing. */
const ENDED: ReadonlySet<BoardStatus> = new Set<BoardStatus>(['done', 'failed'])

/** The ticket is a Playbook's run that has not ended: cancelling one stops the other. */
function isLivePlaybookRun(task: BoardTask): boolean {
  return task.type === 'playbook' && Boolean(task.planning_data?.execution_id) && !ENDED.has(task.status)
}

function whatIsLost(task: BoardTask): string {
  const name = `"${task.name}"`
  if (isLivePlaybookRun(task)) {
    return `The Playbook run ${name} stops now. The step running now is lost, and the steps after it do not run. ${UNDER_CANCELLED}`
  }
  const says = AT_STAGE[task.status]
  return says ? says(name) : `${name} will not run. ${UNDER_CANCELLED}`
}

/** The ticket of a Mission that has not ended cancels the Mission, so it asks as the Mission does. */
export function cancelTicketWords(task: BoardTask): CancelWords {
  if (task.type === 'mission' && !ENDED.has(task.status)) return cancelMissionWords(task.name)
  return {
    title: `Cancel ${ticketCalled(task)}?`,
    description: whatIsLost(task),
    confirmLabel: 'Cancel ticket',
    cancelLabel: 'Keep ticket',
  }
}
