/**
 * PRD-292 §4.10 (US-208, D11) — a viewer's board, in both styles, is read-only.
 *
 * The drag library is replaced by its render output, recording what each card hands it: a viewer's card passes
 * `isDragDisabled`, an editor's does not, and a drop a viewer could still fire moves nothing. A viewer's board draws
 * no Create Task or New ticket, no card menu (Assign, Cancel), no Delete and no Try again; an editor's draws all of them.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { ComponentType, ReactElement, ReactNode } from 'react'
import type { BoardTask } from '@/types/board'

type Role = 'owner' | 'editor' | 'viewer'
type WorkspaceState = { workspace: { role: Role } | null; isLoading: boolean; canEdit: boolean } | null
type DropEnd = (result: unknown) => void
type DragChildren = (provided: unknown, snapshot: unknown) => ReactNode

const host = vi.hoisted(() => ({ state: null as WorkspaceState }))
const dnd = vi.hoisted(() => ({ disabled: {} as Record<string, boolean | undefined>, onDragEnd: null as DropEnd | null }))
const calls = vi.hoisted(() => ({ status: vi.fn(), runTask: vi.fn(() => Promise.resolve({})), remove: vi.fn() }))
const toasts = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))
const board = vi.hoisted(() => ({ tasks: [] as BoardTask[] }))

vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => host.state }))
vi.mock('@hello-pangea/dnd', () => ({
  DragDropContext: ({ children, onDragEnd }: { children: ReactNode; onDragEnd: DropEnd }) => {
    dnd.onDragEnd = onDragEnd
    return <>{children}</>
  },
  Droppable: ({ children }: { children: DragChildren }) =>
    children({ innerRef: () => {}, droppableProps: {}, placeholder: null }, { isDraggingOver: false }),
  Draggable: ({ children, draggableId, isDragDisabled }: { children: DragChildren; draggableId: string; isDragDisabled?: boolean }) => {
    dnd.disabled[draggableId] = isDragDisabled
    return children({ innerRef: () => {}, draggableProps: { style: {} }, dragHandleProps: {} }, { isDragging: false })
  },
}))
vi.mock('@/hooks/use-board-tasks', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/hooks/use-board-tasks')>()),
  useBoardTasks: () => ({
    columns: [{ status: 'failed', label: 'Failed', count: board.tasks.length, tasks: board.tasks }],
    isLoading: false,
    data: { tasks: board.tasks, total: board.tasks.length },
  }),
  useUpdateTaskStatus: () => ({ mutate: calls.status, isLoading: false }),
  useRunTask: () => ({ mutateAsync: calls.runTask, mutate: vi.fn(), isLoading: false }),
}))
vi.mock('@/hooks/use-missions-api', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/hooks/use-missions-api')>()),
  useReplanMission: () => ({ mutateAsync: vi.fn() }),
  useRerunMission: () => ({ mutateAsync: vi.fn() }),
}))
vi.mock('@/hooks/use-board-tasks-api', () => ({
  useUpdateTask: () => ({ mutate: vi.fn(), isLoading: false }),
  useCancelTask: () => ({ mutate: vi.fn(), isLoading: false }),
  useDeleteTask: () => ({ mutateAsync: calls.remove, isLoading: false }),
}))
vi.mock('@/hooks/use-agent-api', () => ({ useAssignableAgents: () => ({ data: [{ id: 7, name: 'Words' }] }) }))
vi.mock('@/hooks/use-ticket-deep-link', () => ({ useTicketDeepLink: () => () => {} }))
// Classic's board follows the live stream (classic-board.test.tsx).
vi.mock('@/hooks/use-board-event-stream', () => ({ useBoardEventStream: () => undefined }))
vi.mock('../host-offline-banner', () => ({ HostOfflineBanner: () => null }))
vi.mock('../board-filters', () => ({ BoardFiltersBar: () => null }))
vi.mock('../board-task-viewer', () => ({ BoardTaskViewer: () => null }))
// next/dynamic as React.lazy: the Studio board loads the dialog when it is asked for.
vi.mock('next/dynamic', async () => {
  const React = await import('react')
  return {
    default: (load: () => Promise<ComponentType<Record<string, unknown>>>) => {
      const Lazy = React.lazy(async () => ({ default: await load() }))
      return function Dynamic(props: Record<string, unknown>) {
        return React.createElement(React.Suspense, { fallback: null }, React.createElement(Lazy, props))
      }
    },
  }
})
vi.mock('../create-task-dialog', () => ({ CreateTaskDialog: () => <div data-testid="create-task-dialog" /> }))
vi.mock('@/components/shared', () => ({ PremiumIcon: () => null }))
vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: unknown; children: ReactNode }) => <a href={String(href)} {...rest}>{children}</a>,
}))
vi.mock('sonner', () => ({ toast: toasts }))

import { BoardView } from '../board-view'
import { BoardTab } from '@/components/command-center/board-tab'

const FAILED_STEP = "It couldn't finish: try again, or close it if it's no longer needed."

function ticket(over: Partial<BoardTask> = {}): BoardTask {
  return {
    id: '1201', type: 'task', name: 'Price list for Tidewater', status: 'failed', priority: 'medium', tags: [],
    review_mode: 'auto', source_id: '1201', display_state: 'failed', next_step: FAILED_STEP, retry: 'retry_ticket', ...over,
  }
}

function as(role: Role): WorkspaceState {
  return { workspace: { role }, isLoading: false, canEdit: role !== 'viewer' }
}

/** Renders inside a query client, as the app does: Try again reads the query client. */
function draw(ui: ReactElement) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(ui, { wrapper: ({ children }) => <QueryClientProvider client={client}>{children}</QueryClientProvider> })
}

/** Drops ticket 1201 from Failed onto Assigned, as the drag library would after a drag. */
function dropOnAssigned() {
  act(() => dnd.onDragEnd?.({
    draggableId: '1201', source: { droppableId: 'failed', index: 0 }, destination: { droppableId: 'assigned', index: 0 },
  }))
}

afterEach(() => {
  cleanup()
  host.state = null
  dnd.disabled = {}
  dnd.onDragEnd = null
  calls.status.mockReset()
  calls.remove.mockReset()
  toasts.error.mockReset()
  board.tasks = []
})

const BOARDS = [
  ['Classic', () => <BoardView period="7d" />],
  ['Studio', () => <BoardTab />],
] as const

describe.each(BOARDS)('%s board', (_style, Board) => {
  it('an editor drags a card, and the drop moves the ticket', () => {
    host.state = as('editor')
    board.tasks = [ticket()]
    draw(<Board />)
    expect(dnd.disabled['1201']).toBe(false)
    dropOnAssigned()
    expect(calls.status).toHaveBeenCalledWith({ taskId: '1201', status: 'assigned' })
  })

  it("a viewer's card does not drag (the library's own switch), and a drop moves nothing", () => {
    host.state = as('viewer')
    board.tasks = [ticket()]
    draw(<Board />)
    expect(dnd.disabled['1201']).toBe(true)
    dropOnAssigned()
    expect(calls.status).not.toHaveBeenCalled()
  })

  it('an editor gets the card menu and Try again; a viewer reads the card without them', () => {
    host.state = as('editor')
    board.tasks = [ticket()]
    draw(<Board />)
    expect(screen.getByRole('button', { name: /^Actions for/ })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Try again: Price list for Tidewater' })).toBeInTheDocument()
    cleanup()
    host.state = as('viewer')
    draw(<Board />)
    expect(screen.getAllByText('Price list for Tidewater').length).toBeGreaterThan(0)
    expect(screen.queryByRole('button', { name: /^Actions for/ })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Try again/ })).not.toBeInTheDocument()
  })

  it('nothing drags while the workspace is first loading', () => {
    host.state = { workspace: null, isLoading: true, canEdit: true }
    board.tasks = [ticket()]
    draw(<Board />)
    expect(dnd.disabled['1201']).toBe(true)
  })

  it("an editor's cards keep dragging while a known workspace is fetched again", () => {
    host.state = { workspace: { role: 'editor' }, isLoading: true, canEdit: true }
    board.tasks = [ticket()]
    draw(<Board />)
    expect(dnd.disabled['1201']).toBe(false)
  })
})

describe('Classic board: create and delete', () => {
  it('an editor gets Create Task and its dialog, and Delete on a card', () => {
    host.state = as('editor')
    board.tasks = [ticket()]
    draw(<BoardView period="7d" />)
    expect(screen.getByRole('button', { name: /Create Ticket/ })).toBeInTheDocument()
    expect(screen.getByTestId('create-task-dialog')).toBeInTheDocument()
    expect(screen.getByTitle('Delete ticket')).toBeInTheDocument()
  })

  it('a viewer gets neither Create Task, its dialog nor Delete', () => {
    host.state = as('viewer')
    board.tasks = [ticket()]
    draw(<BoardView period="7d" />)
    expect(screen.queryByRole('button', { name: /Create Ticket/ })).not.toBeInTheDocument()
    expect(screen.queryByTestId('create-task-dialog')).not.toBeInTheDocument()
    expect(screen.queryByTitle('Delete ticket')).not.toBeInTheDocument()
  })

  /** The question the bin on ticket #1201 asks (PRD-315 8.5). */
  const askToDelete = () => {
    host.state = as('editor')
    board.tasks = [ticket({ number: '#1201' })]
    draw(<BoardView period="7d" />)
    fireEvent.click(screen.getByTitle('Delete ticket'))
    return screen.getByRole('alertdialog', { name: 'Delete ticket #1201?' })
  }

  it('asks before a ticket is deleted, saying what goes with it, and Cancel deletes nothing', () => {
    const question = askToDelete()
    expect(question).toHaveTextContent('"Price list for Tidewater" leaves the board, and its result goes with it. This cannot be undone.')
    fireEvent.click(within(question).getByRole('button', { name: 'Cancel' }))
    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument()
    expect(calls.remove).not.toHaveBeenCalled()
  })

  it('deletes the ticket on Delete, and the question closes', async () => {
    calls.remove.mockResolvedValue({ success: true, deleted_id: 1201 })
    fireEvent.click(within(askToDelete()).getByRole('button', { name: 'Delete' }))
    expect(calls.remove).toHaveBeenCalledWith('1201')
    await waitFor(() => expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument())
  })

  it('stays open and says why when the server refuses', async () => {
    calls.remove.mockRejectedValue(new Error('Permission denied: missions:delete'))
    fireEvent.click(within(askToDelete()).getByRole('button', { name: 'Delete' }))
    await waitFor(() => expect(toasts.error).toHaveBeenCalledWith('Permission denied: missions:delete'))
    expect(screen.getByRole('alertdialog')).toBeInTheDocument()
  })
})

describe('Studio board: New ticket (PRD-315 4.10)', () => {
  it('an editor opens the same dialog as Classic and Assignments, once asked for', async () => {
    host.state = as('editor')
    draw(<BoardTab />)
    expect(screen.queryByTestId('create-task-dialog')).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'New ticket' }))
    expect(await screen.findByTestId('create-task-dialog')).toBeInTheDocument()
  })

  it('a viewer, who may not make a ticket, gets no button', () => {
    host.state = as('viewer')
    draw(<BoardTab />)
    expect(screen.queryByRole('button', { name: 'New ticket' })).not.toBeInTheDocument()
    expect(screen.queryByTestId('create-task-dialog')).not.toBeInTheDocument()
  })
})
