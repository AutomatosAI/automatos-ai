/**
 * The board asks for the light list, keeps its cards on screen while a changed search loads, asks nothing for a filter
 * it applies itself, and keeps the object of every ticket that did not change, so only the changed cards are redrawn.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { act, renderHook, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import React from 'react'

const request = vi.hoisted(() => vi.fn())
const host = vi.hoisted(() => ({ workspace: 'ws-1' as string | null, agents: undefined as unknown[] | undefined }))
vi.mock('@/lib/api-client', () => ({ apiClient: { request: (...args: unknown[]) => request(...args) } }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => ({ workspace: host.workspace ? { id: host.workspace } : null }) }))
vi.mock('@/hooks/use-agent-api', () => ({ useAssignableAgents: () => ({ data: host.agents }) }))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

import { hasResult } from '@/hooks/card-result'
import { boardQueryKeys, useBoardTasks, type BoardFilters } from '@/hooks/use-board-tasks'

const MENU = { id: 1, title: 'Menu', status: 'inbox' }
const PRICES = { id: 2, title: 'Prices', status: 'inbox' }
const STEP = { id: 3, title: 'Print it', status: 'inbox', parent_task_id: 1 }

function board(first: BoardFilters = {}) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const wrapper = ({ children }: { children: React.ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  const hook = renderHook((filters: BoardFilters) => useBoardTasks(filters), { wrapper, initialProps: first })
  const inbox = () => hook.result.current.columns.find((column) => column.status === 'inbox')?.tasks ?? []
  return { ...hook, client, inbox, names: () => inbox().map((t) => t.name) }
}

/** The next answer, given when the test says so. */
function heldAnswer() {
  let give: (value: unknown) => void = () => undefined
  request.mockReturnValueOnce(new Promise((resolve) => { give = resolve }))
  return (tasks: unknown[]) => act(async () => give({ tasks, total: tasks.length }))
}

beforeEach(() => {
  host.workspace = 'ws-1'
  host.agents = undefined
  request.mockReset()
  request.mockResolvedValue({ tasks: [MENU, PRICES], total: 2 })
})

describe('useBoardTasks', () => {
  it('asks for the light list, and knows a result by either answer', async () => {
    request.mockResolvedValue({ tasks: [{ ...MENU, has_result: true }, { ...PRICES, result: 'Done.' }, { id: 4, title: 'None', status: 'inbox', has_result: false }], total: 3 })
    const { inbox } = board({ search: 'menu' })
    await waitFor(() => expect(inbox()).toHaveLength(3))
    expect(request).toHaveBeenCalledWith('/api/v1/tasks?search=menu&finished_limit=200&view=card')
    expect(inbox().map(hasResult)).toEqual([true, true, false])
  })

  it('keeps its cards on screen while a changed search loads', async () => {
    const { result, rerender, names } = board()
    await waitFor(() => expect(names()).toEqual(['Menu', 'Prices']))
    const answer = heldAnswer()
    rerender({ search: 'pri' })
    expect(result.current.isLoading).toBe(false)
    expect(names()).toEqual(['Menu', 'Prices'])
    await answer([PRICES])
    await waitFor(() => expect(names()).toEqual(['Prices']))
  })

  it('never shows the tickets of another workspace while a list loads', async () => {
    const { result, rerender, names } = board()
    await waitFor(() => expect(names()).toEqual(['Menu', 'Prices']))
    heldAnswer()
    host.workspace = 'ws-2'
    rerender({ search: 'pri' })
    expect(result.current.isLoading).toBe(true)
    expect(result.current.data).toBeUndefined()
    expect(names()).toEqual([])
  })

  it('keeps its cards on screen when they were read before the workspace was known', async () => {
    host.workspace = null
    const { result, rerender, names } = board()
    await waitFor(() => expect(names()).toEqual(['Menu', 'Prices']))
    heldAnswer()
    host.workspace = 'ws-1'
    rerender({ search: 'pri' })
    expect(result.current.isLoading).toBe(false)
    expect(names()).toEqual(['Menu', 'Prices'])
  })

  it('never shows tickets read before the workspace was known once another workspace is opened', async () => {
    host.workspace = null
    const { client, result, rerender, names } = board()
    await waitFor(() => expect(names()).toEqual(['Menu', 'Prices']))
    host.workspace = 'ws-1'
    request.mockResolvedValueOnce({ tasks: [PRICES], total: 1 })
    rerender({ search: 'pri' })
    await waitFor(() => expect(names()).toEqual(['Prices']))

    heldAnswer()
    host.workspace = 'ws-2'
    rerender({ search: 'pri' })
    act(() => void client.resetQueries())  // as the workspace provider does on a switch
    await waitFor(() => expect(result.current.isLoading).toBe(true))
    expect(names()).toEqual([])
  })

  it('applies the type and "From suggestions" filters without asking again', async () => {
    const { rerender, names } = board()
    await waitFor(() => expect(names()).toEqual(['Menu', 'Prices']))
    rerender({ type: 'mission' })
    expect(names()).toEqual([])
    rerender({ from_suggestions: true })
    expect(names()).toEqual([])
    expect(request).toHaveBeenCalledTimes(1)
  })

  it('keeps the object of each unchanged ticket when one is added and another changes', async () => {
    request.mockResolvedValue({ tasks: [MENU, STEP, PRICES], total: 3 })
    const { client, inbox } = board()
    await waitFor(() => expect(inbox()).toHaveLength(2))
    const [menu, prices] = inbox()
    expect(menu.child_count).toBe(1)

    request.mockResolvedValue({ tasks: [{ id: 9, title: 'New', status: 'inbox' }, MENU, STEP, { ...PRICES, title: 'Autumn prices' }], total: 4 })
    await act(() => client.invalidateQueries({ queryKey: boardQueryKeys.all }))
    await waitFor(() => expect(inbox()).toHaveLength(3))
    expect(inbox()[1]).toBe(menu)
    expect(inbox()[2]).not.toBe(prices)
    expect(inbox()[2].name).toBe('Autumn prices')
  })

  it("shows each agent's icon once the agents are read, and keeps the tickets that have none", async () => {
    const assigned = { ...MENU, agent: { id: 7, name: 'Words' } }
    request.mockResolvedValue({ tasks: [assigned, PRICES], total: 2 })
    const { rerender, inbox, client } = board()
    await waitFor(() => expect(inbox()).toHaveLength(2))
    const prices = inbox()[1]
    expect(inbox()[0].assignee?.agent_icon).toBeUndefined()

    host.agents = [{ id: 7, name: 'Words', premium_icon: 'pen' }, { id: 8, name: 'Figures', premium_icon: null }]
    rerender({})
    const menu = inbox()[0]
    expect(menu.assignee).toEqual({ agent_id: 7, agent_name: 'Words', agent_icon: 'pen' })
    expect(inbox()[1]).toBe(prices)

    await act(() => client.invalidateQueries({ queryKey: boardQueryKeys.all }))
    expect(inbox()[0]).toBe(menu)
  })

  it('hands back the same columns when a refresh changes nothing', async () => {
    const { client, result, names } = board()
    await waitFor(() => expect(names()).toEqual(['Menu', 'Prices']))
    const { columns } = result.current
    await act(() => client.invalidateQueries({ queryKey: boardQueryKeys.all }))
    expect(request).toHaveBeenCalledTimes(2)
    expect(result.current.columns).toBe(columns)
  })
})
