/** A card's menu reads the agents only when "Assign to" is open, and still says how the assignment went once it has closed. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { BoardTask } from '@/types/board'

const agents = vi.hoisted(() => vi.fn())
const request = vi.hoisted(() => vi.fn())
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn(), warning: vi.fn() }))

vi.mock('@/hooks/use-agent-api', () => ({ useAssignableAgents: () => agents() }))
vi.mock('@/lib/api-client', () => ({ apiClient: { request: (...args: unknown[]) => request(...args) } }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => null }))
vi.mock('sonner', () => ({ toast }))

import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { TicketActionsMenu } from '../ticket-actions-menu'

const TICKET: BoardTask = {
  id: '1139', type: 'task', name: 'Price list', status: 'inbox', priority: 'medium', tags: [], review_mode: 'auto', source_id: '1139',
}

beforeEach(() => {
  vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} })
  agents.mockReset().mockReturnValue({ data: [{ id: 7, name: 'Words' }] })
  request.mockReset()
  toast.success.mockReset()
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe("a card's menu", () => {
  it('asks for the agents when "Assign to" opens, and says the ticket is assigned after the menu has closed', async () => {
    let answer: (value: unknown) => void = () => undefined
    request.mockReturnValueOnce(new Promise((resolve) => { answer = resolve }))
    render(<QueryClientProvider client={new QueryClient()}><TicketActionsMenu task={TICKET} /></QueryClientProvider>)
    fireEvent.keyDown(screen.getByRole('button', { name: /^Actions for/ }), { key: 'Enter' })
    const assign = await screen.findByRole('menuitem', { name: 'Assign to' })
    expect(agents).not.toHaveBeenCalled()

    fireEvent.click(assign)
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Words' }))
    await waitFor(() => expect(screen.queryByRole('menuitem')).not.toBeInTheDocument())
    await waitFor(() => expect(request).toHaveBeenCalled())
    expect(toast.success).not.toHaveBeenCalled()
    await act(async () => answer({ id: 1139 }))
    await waitFor(() => expect(toast.success).toHaveBeenCalledWith(expect.stringContaining('is assigned to Words.')))
  })
})
