/**
 * The viewer reads its ticket in full each time it opens. The card it was opened from has no result and a cut
 * description, so until the full ticket lands the viewer shows the card's fields and says that a result is coming,
 * never that there is none.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, render, renderHook, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { ReactNode } from 'react'

const request = vi.hoisted(() => vi.fn())
const host = vi.hoisted(() => ({ agents: undefined as unknown[] | undefined }))
vi.mock('@/lib/api-client', () => ({ apiClient: { request: (...args: unknown[]) => request(...args) } }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => null }))
vi.mock('@/hooks/use-agent-api', () => ({ useAssignableAgents: () => ({ data: host.agents }) }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))

import { boardQueryKeys } from '@/hooks/use-board-tasks'
import type { BoardTask } from '@/types/board'
import { AwaitedResult, awaitsResult } from '../awaited-result'
import { offersKnowledge } from '../card-knowledge-button'
import { FinishedContent } from '../ticket-finished'
import { useLiveTask } from '../use-live-task'

const RESULT = 'Coffee 3.20, tea 2.80.'
const SERVED = { id: 1139, title: 'Price list', status: 'done', description: 'The whole description.', result: RESULT }

/** A ticket as the board's light answer gives it. */
function card(over: Partial<BoardTask> = {}): BoardTask & { has_result?: boolean } {
  return {
    id: '1139', type: 'task', name: 'Price list', status: 'done', priority: 'medium', tags: [], review_mode: 'auto',
    source_id: 'run-77', description: 'The whole…', has_result: true, ...over,
  } as BoardTask & { has_result?: boolean }
}

function opening(task: BoardTask | null) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return { client, ...renderHook((shown: BoardTask | null) => useLiveTask(shown), { wrapper, initialProps: task }) }
}

beforeEach(() => {
  host.agents = undefined
  request.mockReset()
  request.mockResolvedValue(SERVED)
})
afterEach(cleanup)

describe('useLiveTask', () => {
  it("reads the ticket by its own id, showing the card's fields until it lands", async () => {
    const task = card()
    const { result } = opening(task)
    expect(result.current).toBe(task)
    await waitFor(() => expect(result.current?.result).toBe(RESULT))
    expect(result.current?.description).toBe('The whole description.')
    expect(request).toHaveBeenCalledWith('/api/v1/tasks/1139')
  })

  it('reads again when it is opened again, and never shows what the ticket was last time', async () => {
    const { client, result, rerender } = opening(card())
    await waitFor(() => expect(result.current?.result).toBe(RESULT))
    rerender(null)
    expect(result.current).toBeNull()
    await waitFor(() => expect(client.getQueryData(boardQueryKeys.opened('1139'))).toBeUndefined())

    request.mockReturnValue(new Promise(() => undefined))
    const reopened = card({ status: 'review' })
    rerender(reopened)
    expect(result.current).toBe(reopened)
    await waitFor(() => expect(request).toHaveBeenCalledTimes(2))
  })

  it('follows a change to the board', async () => {
    const { client, result } = opening(card({ status: 'review' }))
    await waitFor(() => expect(result.current?.result).toBe(RESULT))
    request.mockResolvedValue({ ...SERVED, status: 'cancelled' })
    await act(() => client.invalidateQueries({ queryKey: boardQueryKeys.all }))
    await waitFor(() => expect(result.current?.status).toBe('cancelled'))
  })

  it("shows the agent's icon at once, and keeps it when the ticket lands, whose answer has none", async () => {
    host.agents = [{ id: 7, name: 'Words', premium_icon: 'pen' }]
    request.mockResolvedValue({ ...SERVED, agent: { id: 7, name: 'Words' } })
    const { result } = opening(card({ assignee: { agent_id: 7, agent_name: 'Words' } }))
    expect(result.current?.assignee?.agent_icon).toBe('pen')
    await waitFor(() => expect(result.current?.result).toBe(RESULT))
    expect(result.current?.assignee).toEqual({ agent_id: 7, agent_name: 'Words', agent_icon: 'pen' })
  })

  it('keeps the card when the ticket cannot be read, and says so', async () => {
    request.mockRejectedValue(new Error('offline'))
    const { result } = opening(card())
    await waitFor(() => expect(result.current?.read_failed).toBe(true))
    expect(result.current?.name).toBe('Price list')
  })
})

describe('a result that is known of but not here yet', () => {
  it('is awaited only when the card says there is one', () => {
    expect(awaitsResult(card())).toBe(true)
    expect(awaitsResult(card({ result: RESULT }))).toBe(false)
    expect(awaitsResult({ ...card(), has_result: false } as BoardTask)).toBe(false)
  })

  it('says it is loading, or that it could not be loaded', () => {
    const { rerender } = render(<AwaitedResult task={card()} />)
    expect(screen.getByRole('status')).toHaveTextContent('Loading the result…')
    rerender(<AwaitedResult task={{ ...card(), read_failed: true }} />)
    expect(screen.getByRole('status')).toHaveTextContent('The result could not be loaded. Close the ticket and open it again.')
    rerender(<AwaitedResult task={card({ result: RESULT })} />)
    expect(screen.queryByRole('status')).not.toBeInTheDocument()
  })

  it('holds back the kept draft, which shows only when the run made nothing', () => {
    const failed = card({ status: 'failed', kept_draft: 'The first list' })
    render(<FinishedContent task={failed} onStatusChange={vi.fn()} />)
    expect(screen.getByTestId('awaited-result')).toBeInTheDocument()
    expect(screen.queryByText('The first list')).not.toBeInTheDocument()
  })

  it('offers Add to Knowledge from the card, and not once the answer turns out empty', () => {
    expect(offersKnowledge(card())).toBe(true)
    expect(offersKnowledge(card({ result: '  ' }))).toBe(false)
  })
})
