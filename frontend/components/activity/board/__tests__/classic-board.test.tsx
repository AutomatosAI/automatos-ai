/** The Classic board follows the live stream, as Studio's does, and counts each working agent once. */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { BoardTask } from '@/types/board'

const stream = vi.hoisted(() => vi.fn())
const bar = vi.hoisted(() => vi.fn())
const board = vi.hoisted(() => ({ columns: [] as unknown[] }))

vi.mock('@/lib/api-client', () => ({ apiClient: { request: vi.fn() } }))
vi.mock('@/hooks/use-board-event-stream', () => ({ useBoardEventStream: (enabled: boolean) => stream(enabled) }))
vi.mock('@/hooks/use-board-tasks', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/hooks/use-board-tasks')>()),
  useBoardTasks: () => ({ columns: board.columns, isLoading: false, data: { tasks: [], total: 3 } }),
}))
vi.mock('@/hooks/use-ticket-deep-link', () => ({ useTicketDeepLink: () => () => {} }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => null }))
vi.mock('../host-offline-banner', () => ({ HostOfflineBanner: () => null }))
vi.mock('../board-filters', () => ({ BoardFiltersBar: (props: { agentCount: number }) => { bar(props.agentCount); return null } }))
vi.mock('../board-column', () => ({ BoardColumn: () => null }))
vi.mock('../board-task-viewer', () => ({ BoardTaskViewer: () => null }))
vi.mock('../create-task-dialog', () => ({ CreateTaskDialog: () => null }))
vi.mock('@hello-pangea/dnd', () => ({ DragDropContext: () => null }))

import { BoardView } from '../board-view'

function ticket(id: string, agent?: number): BoardTask {
  return {
    id, type: 'task', name: `Ticket ${id}`, status: 'assigned', priority: 'medium', tags: [], review_mode: 'auto', source_id: id,
    assignee: agent === undefined ? undefined : { agent_id: agent, agent_name: `Agent ${agent}` },
  }
}

afterEach(cleanup)

describe('BoardView', () => {
  it('opens the live stream and counts an agent with tickets in two columns once', () => {
    board.columns = [
      { status: 'assigned', label: 'Assigned', count: 2, tasks: [ticket('1', 7), ticket('2', 9)] },
      { status: 'review', label: 'Review', count: 2, tasks: [ticket('3', 7), ticket('4')] },
    ]
    render(<QueryClientProvider client={new QueryClient()}><BoardView period="7d" /></QueryClientProvider>)
    expect(stream).toHaveBeenCalledWith(true)
    expect(bar).toHaveBeenLastCalledWith(2)
  })
})
