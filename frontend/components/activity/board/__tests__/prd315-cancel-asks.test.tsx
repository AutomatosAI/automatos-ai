/**
 * PRD-315 7.4: cancelling a ticket asks first, wherever it is done from, and says what is lost.
 *
 * The card's menu and the viewer called the cancel route on the click; a card dropped on Cancelled moved there at
 * once, in both styles. Each asks now, in the dialog a watch asks in. "Keep ticket" changes nothing.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import type { ReactNode } from 'react'
import type { BoardTask } from '@/types/board'

type DropEnd = (result: unknown) => void

const dnd = vi.hoisted(() => ({ onDragEnd: null as DropEnd | null }))
const calls = vi.hoisted(() => ({ status: vi.fn(), cancel: vi.fn(), opened: vi.fn() }))
const toasts = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))
const board = vi.hoisted(() => ({ tasks: [] as BoardTask[] }))

vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => null }))
vi.mock('@hello-pangea/dnd', () => ({
  DragDropContext: ({ children, onDragEnd }: { children: ReactNode; onDragEnd: DropEnd }) => {
    dnd.onDragEnd = onDragEnd
    return <>{children}</>
  },
  Droppable: () => null,
  Draggable: () => null,
}))
vi.mock('@/hooks/use-board-tasks', () => ({
  useBoardTasks: () => ({
    columns: [{ status: 'assigned', label: 'Assigned', count: board.tasks.length, tasks: board.tasks }],
    isLoading: false,
    data: { tasks: board.tasks, total: board.tasks.length },
  }),
  useUpdateTaskStatus: () => ({ mutate: calls.status, isLoading: false }),
  useRunTask: () => ({ mutateAsync: vi.fn(), mutate: vi.fn(), isLoading: false }),
}))
vi.mock('@/hooks/use-board-tasks-api', () => ({
  useUpdateTask: () => ({ mutate: vi.fn(), isLoading: false }),
  useCancelTask: () => ({ mutateAsync: calls.cancel, isLoading: false }),
  useDeleteTask: () => ({ mutateAsync: vi.fn(), isLoading: false }),
}))
vi.mock('@/hooks/use-agent-api', () => ({ useAssignableAgents: () => ({ data: [] }) }))
vi.mock('@/hooks/use-ticket-deep-link', () => ({ useTicketDeepLink: () => () => {} }))
// Classic's board follows the live stream (classic-board.test.tsx).
vi.mock('@/hooks/use-board-event-stream', () => ({ useBoardEventStream: () => undefined }))
vi.mock('../host-offline-banner', () => ({ HostOfflineBanner: () => null }))
vi.mock('../board-filters', () => ({ BoardFiltersBar: () => null }))
vi.mock('../board-task-viewer', () => ({ BoardTaskViewer: () => null }))
vi.mock('../create-task-dialog', () => ({ CreateTaskDialog: () => null }))
vi.mock('@/components/shared', () => ({ PremiumIcon: () => null }))
vi.mock('sonner', () => ({ toast: toasts }))

import { cancelTicketWords } from '@/components/command-center/cancel-words'
import { BoardTab } from '@/components/command-center/board-tab'
import { BoardView } from '../board-view'
import { TicketActionsMenu } from '../ticket-actions-menu'

function ticket(over: Partial<BoardTask> = {}): BoardTask {
  return {
    id: '612', type: 'task', name: 'Update the price list', number: '#0612', status: 'assigned', priority: 'medium', tags: [],
    review_mode: 'auto', source_id: '612', ...over,
  }
}

const question = () => screen.getByRole('alertdialog')
const answer = (name: string) => fireEvent.click(within(question()).getByRole('button', { name }))

beforeEach(() => {
  for (const spy of [...Object.values(calls), ...Object.values(toasts)]) spy.mockReset()
  dnd.onDragEnd = null
  board.tasks = []
})
afterEach(cleanup)

describe("the card's menu", () => {
  const openMenu = async () => {
    // The card opens its ticket on any click it hears.
    render(<div role="presentation" onClick={calls.opened}><TicketActionsMenu task={ticket()} /></div>)
    fireEvent.keyDown(screen.getByRole('button', { name: 'Actions for ticket #0612' }), { key: 'Enter' })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Cancel ticket' }))
  }

  it('asks, naming the ticket and what happens to it, and cancels on yes', async () => {
    calls.cancel.mockResolvedValue({ status: 'cancelled', applied: true })
    await openMenu()
    expect(question()).toHaveAccessibleName('Cancel ticket #0612?')
    expect(question()).toHaveTextContent('"Update the price list" will not run.')
    expect(calls.cancel).not.toHaveBeenCalled()
    answer('Cancel ticket')
    expect(calls.cancel).toHaveBeenCalledWith('612')
    await waitFor(() => expect(toasts.success).toHaveBeenCalledWith('Ticket #0612 is cancelled.'))
  })

  it('"Keep ticket" cancels nothing, and answering does not open the card behind', async () => {
    await openMenu()
    calls.opened.mockReset()
    answer('Keep ticket')
    await waitFor(() => expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument())
    expect(calls.cancel).not.toHaveBeenCalled()
    expect(calls.opened).not.toHaveBeenCalled()
  })

  it('stays open and says why when the cancel is refused', async () => {
    calls.cancel.mockRejectedValue(new Error('Only an editor can cancel it'))
    await openMenu()
    answer('Cancel ticket')
    await waitFor(() => expect(toasts.error).toHaveBeenCalledWith('Only an editor can cancel it'))
    expect(question()).toBeInTheDocument()
  })
})

const BOARDS = [
  ['Classic', () => <BoardView period="7d" />, 'assigned', 'cancelled'],
  ['Studio', () => <BoardTab />, 'assigned', 'cancelled'],
  ['Studio by agent', () => <BoardTab />, 'Words::assigned', 'Words::cancelled'],
] as const

describe.each(BOARDS)('a card dropped on Cancelled (%s)', (_style, Board, from, to) => {
  const drop = (onto: string) => act(() => dnd.onDragEnd?.({
    draggableId: '612', source: { droppableId: from, index: 0 }, destination: { droppableId: onto, index: 0 },
  }))

  it('asks first, and moves on yes', () => {
    board.tasks = [ticket()]
    render(<Board />)
    drop(to)
    expect(calls.status).not.toHaveBeenCalled()
    answer('Cancel ticket')
    expect(calls.status).toHaveBeenCalledWith({ taskId: '612', status: 'cancelled' })
  })

  it('leaves the card where it was on "Keep ticket"', () => {
    board.tasks = [ticket()]
    render(<Board />)
    drop(to)
    answer('Keep ticket')
    expect(calls.status).not.toHaveBeenCalled()
  })

  it('moves to any other column at once', () => {
    board.tasks = [ticket()]
    render(<Board />)
    drop(to.replace('cancelled', 'blocked'))
    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument()
    expect(calls.status).toHaveBeenCalledWith({ taskId: '612', status: 'blocked' })
  })

  it("asks about the Mission for a Mission's own ticket, and lets the server refuse one of its steps", () => {
    board.tasks = [ticket({ type: 'mission', source_type: 'orchestration', status: 'in_progress' })]
    render(<Board />)
    drop(to)
    expect(question()).toHaveAccessibleName('Cancel this Mission?')
    cleanup()
    board.tasks = [ticket({ type: 'mission', source_type: 'orchestration_task', status: 'in_progress' })]
    render(<Board />)
    drop(to)
    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument()
    expect(calls.status).toHaveBeenCalledWith({ taskId: '612', status: 'cancelled' })
  })
})

describe('what the question says is lost', () => {
  const says = (over: Partial<BoardTask>) => cancelTicketWords(ticket(over)).description
  const CASES: [Partial<BoardTask>, string][] = [
    [{ status: 'in_progress' }, 'What its agent has not handed in is lost.'],
    [{ status: 'review' }, 'closed without being approved. Its result stays on the ticket'],
    [{ status: 'failed' }, 'closed without being done'],
    [{ status: 'done' }, 'Its result stays on the ticket'],
    [{ status: 'in_progress', type: 'playbook', planning_data: { execution_id: 'run-1' } }, 'The Playbook run "Update the price list" stops now.'],
    [{ status: 'failed', type: 'playbook', planning_data: { execution_id: 'run-1' } }, 'closed without being done'],
    [{ status: 'failed', type: 'mission' }, 'closed without being done'],
  ]

  it.each(CASES)('%o', (over, expected) => {
    expect(says(over)).toContain(expected)
  })
})
