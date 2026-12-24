/**
 * #1094: a refused status change says why.
 *
 * The board moves the card at once and moves it back when the server refuses the
 * change. It now also shows the server's reason, e.g. "Assign an agent first…".
 */
import { describe, it, expect, vi } from 'vitest'
import { renderHook, act, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import React from 'react'

const requestMock = vi.hoisted(() => vi.fn())
const toastError = vi.hoisted(() => vi.fn())

vi.mock('@/lib/api-client', () => ({
  apiClient: { request: (...args: unknown[]) => requestMock(...args) },
}))
vi.mock('sonner', () => ({ toast: { error: toastError, success: vi.fn() } }))

import { boardQueryKeys, useUpdateTaskStatus } from '@/hooks/use-board-tasks'

const REFUSAL = 'Assign an agent first: a ticket with no agent cannot be in progress.'

function wrapper(client: QueryClient) {
  return function Wrapper({ children }: { children: React.ReactNode }) {
    return React.createElement(QueryClientProvider, { client }, children)
  }
}

describe('useUpdateTaskStatus', () => {
  it("shows the server's reason when it refuses the move", async () => {
    requestMock.mockRejectedValueOnce(Object.assign(new Error(REFUSAL), { status: 409 }))
    const client = new QueryClient({ defaultOptions: { mutations: { retry: false } } })
    const { result } = renderHook(() => useUpdateTaskStatus(), { wrapper: wrapper(client) })

    act(() => {
      result.current.mutate({ taskId: '1094', status: 'in_progress' })
    })

    await waitFor(() => expect(toastError).toHaveBeenCalledWith(REFUSAL))
  })

  it('moves the ticket in the lists and sends the change when a single ticket is cached too', async () => {
    toastError.mockReset()
    requestMock.mockReset()
    let answer: (value: unknown) => void = () => undefined
    requestMock.mockReturnValueOnce(new Promise((resolve) => { answer = resolve }))
    const client = new QueryClient({ defaultOptions: { mutations: { retry: false } } })
    const list = boardQueryKeys.tasks({ search: null })
    const single = { id: '1094', name: 'Price list', status: 'assigned' }
    client.setQueryData(list, { tasks: [single, { id: '7', name: 'Menu', status: 'inbox' }], total: 2 })
    client.setQueryData(boardQueryKeys.task('1094'), single)
    client.setQueryData(boardQueryKeys.opened('1094'), single)
    const { result } = renderHook(() => useUpdateTaskStatus(), { wrapper: wrapper(client) })

    act(() => {
      result.current.mutate({ taskId: '1094', status: 'review' })
    })

    await waitFor(() => expect(requestMock).toHaveBeenCalledWith('/api/v1/tasks/1094/status', expect.objectContaining({ method: 'PATCH' })))
    const moved = client.getQueryData<{ tasks: { id: string; status: string }[] }>(list)
    expect(moved?.tasks.map((t) => t.status)).toEqual(['review', 'inbox'])
    expect(client.getQueryData(boardQueryKeys.task('1094'))).toBe(single)
    expect(client.getQueryData(boardQueryKeys.opened('1094'))).toBe(single)
    await act(async () => answer({}))
    expect(toastError).not.toHaveBeenCalled()
  })
})
