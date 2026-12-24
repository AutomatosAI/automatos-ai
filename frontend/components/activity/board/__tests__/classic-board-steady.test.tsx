/**
 * The Classic board stays steady: a change to one ticket draws that ticket's card again and no other, and a card's bin
 * still asks about the ticket as it is now.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { ReactNode } from 'react'
import type { BoardTask } from '@/types/board'

type DragChildren = (provided: unknown, snapshot: unknown) => ReactNode

const request = vi.hoisted(() => vi.fn())
const drawn = vi.hoisted(() => vi.fn())
const workspace = vi.hoisted(() => ({ workspace: { id: 'ws-1', role: 'editor' }, isLoading: false, canEdit: true }))

vi.mock('@/lib/api-client', () => ({ apiClient: { request: (...args: unknown[]) => request(...args) } }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => workspace }))
vi.mock('@hello-pangea/dnd', () => ({
  DragDropContext: ({ children }: { children: ReactNode }) => <>{children}</>,
  Droppable: ({ children }: { children: DragChildren }) =>
    children({ innerRef: () => {}, droppableProps: {}, placeholder: null }, { isDraggingOver: false }),
  Draggable: ({ children }: { children: DragChildren }) =>
    children({ innerRef: () => {}, draggableProps: { style: {} }, dragHandleProps: {} }, { isDragging: false }),
}))
vi.mock('@/hooks/use-agent-api', () => ({ useAssignableAgents: () => ({ data: undefined }) }))
vi.mock('@/hooks/use-board-event-stream', () => ({ useBoardEventStream: () => undefined }))
vi.mock('@/hooks/use-ticket-deep-link', () => {
  const clear = () => undefined
  return { useTicketDeepLink: () => clear }
})
vi.mock('@/components/shared', () => ({ PremiumIcon: () => null }))
vi.mock('@/components/proactive/row-status', () => ({ RowStatusLabel: () => null }))
vi.mock('../host-offline-banner', () => ({ HostOfflineBanner: () => null }))
vi.mock('../board-filters', () => ({ BoardFiltersBar: () => null }))
vi.mock('../board-task-viewer', () => ({ BoardTaskViewer: () => null }))
vi.mock('../create-task-dialog', () => ({ CreateTaskDialog: () => null }))
vi.mock('../ticket-actions-menu', () => ({
  TicketActionsMenu: ({ task }: { task: BoardTask }) => { drawn(task.name); return null },
}))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))

import { boardQueryKeys } from '@/hooks/use-board-tasks'
import { BoardView } from '../board-view'

const MENU = { id: 1, title: 'Menu', status: 'inbox' }
const PRICES = { id: 2, title: 'Prices', status: 'inbox' }

beforeEach(() => {
  request.mockReset().mockResolvedValue({ tasks: [MENU, PRICES], total: 2 })
  drawn.mockReset()
})
afterEach(cleanup)

describe('the Classic board', () => {
  it('draws again only the card that changed, whose bin asks about the ticket as it is now', async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(<QueryClientProvider client={client}><BoardView period="7d" /></QueryClientProvider>)
    await screen.findByText('Menu')
    drawn.mockClear()

    request.mockResolvedValue({ tasks: [MENU, { ...PRICES, title: 'Autumn prices' }], total: 2 })
    await act(() => client.invalidateQueries({ queryKey: boardQueryKeys.all }))
    await screen.findByText('Autumn prices')
    expect(new Set(drawn.mock.calls.map(([name]) => name))).toEqual(new Set(['Autumn prices']))

    fireEvent.click(screen.getAllByRole('button', { name: 'Delete ticket' })[1])
    expect(await screen.findByText(/"Autumn prices" leaves the board/)).toBeInTheDocument()
  })
})
