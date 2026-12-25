/**
 * Studio's board stays steady: typing sends one search once it stops, the cards stay on screen while it loads, and a
 * change to one ticket draws that ticket's card again and no other.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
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
vi.mock('@/hooks/use-agent-api', () => ({ useAssignableAgents: () => ({ data: [] }) }))
vi.mock('@/hooks/use-ticket-deep-link', () => {
  const clear = () => undefined
  return { useTicketDeepLink: () => clear }
})
vi.mock('@/components/activity/board/host-offline-banner', () => ({ HostOfflineBanner: () => null }))
vi.mock('@/components/activity/board/board-task-viewer', () => ({ BoardTaskViewer: () => null }))
vi.mock('@/components/activity/board/ticket-actions-menu', () => ({
  TicketActionsMenu: ({ task }: { task: BoardTask }) => { drawn(task.name); return null },
}))
vi.mock('@/components/proactive/row-status', () => ({ RowStatusLabel: () => null }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))

import { boardQueryKeys } from '@/hooks/use-board-tasks'
import { BoardTab } from '../board-tab'

const MENU = { id: 1, title: 'Menu', status: 'inbox' }
const PRICES = { id: 2, title: 'Prices', status: 'inbox' }
const lists = () => request.mock.calls.map(([url]) => String(url)).filter((url) => url.startsWith('/api/v1/tasks?'))
const type = (value: string) => fireEvent.change(screen.getByPlaceholderText('Search tickets…'), { target: { value } })

async function openBoard() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(<QueryClientProvider client={client}><BoardTab /></QueryClientProvider>)
  await screen.findByText('Menu')
  drawn.mockClear()
  return client
}

beforeEach(() => {
  request.mockReset().mockResolvedValue({ tasks: [MENU, PRICES], total: 2 })
  drawn.mockReset()
})
afterEach(cleanup)

describe("Studio's board", () => {
  it('sends one search once the typing stops, and keeps its cards meanwhile', async () => {
    await openBoard()
    let answer: (value: unknown) => void = () => undefined
    request.mockReturnValueOnce(new Promise((resolve) => { answer = resolve }))
    type('p')
    type('pr')
    type('pri')
    expect(lists()).toHaveLength(1)
    expect(drawn).not.toHaveBeenCalled()  // a keystroke draws no card again

    await waitFor(() => expect(lists()).toHaveLength(2))
    expect(lists()[1]).toContain('search=pri&')
    expect(screen.queryByText('Loading tickets…')).not.toBeInTheDocument()
    expect(screen.getByText('Menu')).toBeInTheDocument()

    await act(async () => answer({ tasks: [PRICES], total: 1 }))
    await waitFor(() => expect(screen.queryByText('Menu')).not.toBeInTheDocument())
    expect(screen.getByText('Prices')).toBeInTheDocument()
  })

  it('draws again only the card that changed', async () => {
    const client = await openBoard()
    request.mockResolvedValue({ tasks: [MENU, { ...PRICES, title: 'Autumn prices' }], total: 2 })
    await act(() => client.invalidateQueries({ queryKey: boardQueryKeys.all }))
    await screen.findByText('Autumn prices')
    expect(new Set(drawn.mock.calls.map(([name]) => name))).toEqual(new Set(['Autumn prices']))
  })
})
