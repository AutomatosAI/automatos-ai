/**
 * PRD-291 US-106, US-108, D9 — the head's controls: the status control offers Active and Paused only, reads a
 * stored odd status as Paused, asks once only when the agent has tasks in progress (the board's count),
 * saves at once and reads the agent again, and keeps the old status when the change fails. Chat opens the
 * chat with the agent picked, for everyone; Pin and Unpin use the pinned-agents hook, off at six; a viewer
 * has no Pin.
 */
import type { ReactNode } from 'react'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { agentStatusOf } from '../../cannot-run-model'

const world = vi.hoisted(() => ({
  agent: { id: 12, name: 'Invoice Desk', status: 'active' },
  canEdit: true,
  cannotRun: false,
  pinned: [] as number[],
  request: vi.fn(),
  update: vi.fn(),
  refetch: vi.fn(),
  pin: vi.fn(),
  unpin: vi.fn(),
}))

vi.mock('next/link', async () => {
  const { forwardRef } = await import('react')
  return {
    default: forwardRef<HTMLAnchorElement, { href: string; children: ReactNode }>(function Link({ href, children, ...rest }, ref) {
      return <a ref={ref} href={href} {...rest}>{children}</a>
    }),
  }
})
vi.mock('@/lib/api-client', () => ({ apiClient: { request: world.request } }))
vi.mock('@/hooks/use-agent-api', () => ({
  useUpdateAgentConfig: () => ({ mutateAsync: world.update }),
  useAgents: () => ({ data: [] }),
}))
vi.mock('@/hooks/use-pinned-agents', () => ({
  MAX_PINNED: 6,
  usePinnedAgents: () => ({ pinnedIds: world.pinned, pin: world.pin, unpin: world.unpin }),
}))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1' }, canEdit: world.canEdit }),
  useWorkspaceOptional: () => null,
}))
vi.mock('../../agent-page-context', () => ({
  useAgentPage: () => ({
    agentId: world.agent.id,
    agent: world.agent,
    canEdit: world.canEdit,
    status: agentStatusOf(world.agent.status, world.cannotRun),
    refetch: world.refetch,
  }),
}))

import { AgentHeadActions, AgentStatusControl, chatHref } from '../../agent-head-actions'
import { pinIsFull } from '../pin-button'

const IN_PROGRESS_READ = '/api/v1/tasks?agent_id=12&status=in_progress&limit=1'

function openStatus() {
  fireEvent.click(screen.getByTestId('agent-status-control'))
  return within(screen.getByTestId('agent-status-options'))
}

function choose(word: string) {
  fireEvent.click(openStatus().getByRole('button', { name: word }))
}

beforeEach(() => {
  Object.assign(world, { agent: { id: 12, name: 'Invoice Desk', status: 'active' }, canEdit: true, cannotRun: false, pinned: [] })
  world.request.mockReset().mockResolvedValue({ tasks: [], total: 0 })
  world.update.mockReset().mockResolvedValue({})
  world.refetch.mockReset()
  world.pin.mockReset()
  world.unpin.mockReset()
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('the status control', () => {
  it('offers exactly two choices, Active and Paused, the stored one selected', () => {
    render(<AgentStatusControl />)
    expect(screen.getByTestId('agent-status-control')).toHaveTextContent('Active')
    const options = openStatus().getAllByRole('option')
    expect(options.map((option) => option.textContent)).toEqual(['Active', 'Paused'])
    expect(options.map((option) => option.getAttribute('aria-selected'))).toEqual(['true', 'false'])
  })

  it('reads a stored status that is neither as Paused', () => {
    world.agent = { ...world.agent, status: 'maintenance' }
    render(<AgentStatusControl />)
    expect(screen.getByTestId('agent-status-control')).toHaveTextContent('Paused')
    const options = openStatus().getAllByRole('option')
    expect(options.map((option) => option.getAttribute('aria-selected'))).toEqual(['false', 'true'])
  })

  it('shows Error while the agent cannot run, and still offers only the two choices', () => {
    world.cannotRun = true
    render(<AgentStatusControl />)
    expect(screen.getByTestId('agent-status-control')).toHaveTextContent('Error')
    expect(openStatus().getAllByRole('option').map((option) => option.textContent)).toEqual(['Active', 'Paused'])
  })

  it('changes an agent with no tasks in progress at once, then reads the agent again', async () => {
    render(<AgentStatusControl />)
    choose('Paused')
    await waitFor(() => expect(world.refetch).toHaveBeenCalled())
    expect(world.request).toHaveBeenCalledWith(IN_PROGRESS_READ)
    expect(world.update).toHaveBeenCalledWith({ agentId: '12', config: { status: 'inactive' } })
    expect(screen.queryByTestId('agent-status-confirm')).toBeNull()
  })

  it('writes active when Active is chosen for a paused agent', async () => {
    world.agent = { ...world.agent, status: 'inactive' }
    render(<AgentStatusControl />)
    choose('Active')
    await waitFor(() => expect(world.update).toHaveBeenCalledWith({ agentId: '12', config: { status: 'active' } }))
  })

  it('asks once, with how many, when the agent has tasks in progress', async () => {
    world.request.mockResolvedValue({ tasks: [{ id: 1 }], total: 2 })
    render(<AgentStatusControl />)
    choose('Paused')
    const dialog = await screen.findByTestId('agent-status-confirm')
    expect(dialog).toHaveTextContent('Pause Invoice Desk?')
    expect(dialog).toHaveTextContent('Invoice Desk has 2 tickets in progress.')
    expect(world.update).not.toHaveBeenCalled()
    await act(async () => { fireEvent.click(within(dialog).getByRole('button', { name: 'Pause agent' })) })
    await waitFor(() => expect(world.update).toHaveBeenCalledWith({ agentId: '12', config: { status: 'inactive' } }))
    expect(world.update).toHaveBeenCalledTimes(1)
  })

  it('changes nothing when the question is cancelled', async () => {
    world.request.mockResolvedValue({ tasks: [], total: 1 })
    render(<AgentStatusControl />)
    choose('Paused')
    const dialog = await screen.findByTestId('agent-status-confirm')
    expect(dialog).toHaveTextContent('Invoice Desk has 1 ticket in progress.')
    fireEvent.click(within(dialog).getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.queryByTestId('agent-status-confirm')).toBeNull())
    expect(world.update).not.toHaveBeenCalled()
  })

  it("asks, saying the count is not known, when the board does not answer", async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    world.request.mockRejectedValue(new Error('Service Unavailable'))
    render(<AgentStatusControl />)
    choose('Paused')
    const dialog = await screen.findByTestId('agent-status-confirm')
    expect(dialog).toHaveTextContent('The board did not say whether Invoice Desk has tickets in progress.')
    expect(world.update).not.toHaveBeenCalled()
  })

  it('does nothing when the chosen status is the one it has', () => {
    render(<AgentStatusControl />)
    choose('Active')
    expect(world.request).not.toHaveBeenCalled()
    expect(world.update).not.toHaveBeenCalled()
  })

  it('says a failed change failed and leaves the status as it was', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    world.update.mockRejectedValue(Object.assign(new Error('Agent not found'), { status: 404 }))
    render(<AgentStatusControl />)
    choose('Paused')
    expect(await screen.findByTestId('agent-status-failure')).toHaveTextContent('The status was not changed: Agent not found.')
    expect(world.refetch).not.toHaveBeenCalled()
    expect(screen.getByTestId('agent-status-control')).toHaveTextContent('Active')
  })

  it("keeps a server failure's internals out of the sentence", async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    world.update.mockRejectedValue(Object.assign(new Error('Internal server error'), { status: 500 }))
    render(<AgentStatusControl />)
    choose('Paused')
    expect(await screen.findByTestId('agent-status-failure')).toHaveTextContent('The status was not changed. Try again.')
  })
})

describe('Chat and Pin', () => {
  it('opens the chat with this agent picked', () => {
    render(<AgentHeadActions />)
    expect(chatHref(12)).toBe('/chat?agent=12')
    expect(screen.getByTestId('agent-chat')).toHaveAttribute('href', '/chat?agent=12')
  })

  it('pins an agent that is not pinned', () => {
    render(<AgentHeadActions />)
    const pin = screen.getByTestId('agent-pin')
    expect(pin).toHaveTextContent('Pin to Chat')
    fireEvent.click(pin)
    expect(world.pin).toHaveBeenCalledWith(12)
    expect(world.unpin).not.toHaveBeenCalled()
  })

  it('unpins a pinned agent, even with six pinned', () => {
    world.pinned = [12, 1, 2, 3, 4, 5]
    render(<AgentHeadActions />)
    const pin = screen.getByTestId('agent-pin')
    expect(pin).toHaveTextContent('Unpin from Chat')
    expect(pin).toBeEnabled()
    fireEvent.click(pin)
    expect(world.unpin).toHaveBeenCalledWith(12)
  })

  it('turns Pin off at six pinned, with "Max 6 agents"', () => {
    world.pinned = [1, 2, 3, 4, 5, 6]
    render(<AgentHeadActions />)
    const pin = screen.getByTestId('agent-pin')
    expect(pin).toBeDisabled()
    expect(pin.parentElement).toHaveAttribute('title', 'Max 6 agents')
    expect(pin).toHaveAccessibleDescription('Max 6 agents are pinned to Chat. Unpin one to pin this agent.')
  })

  it('gives a viewer Chat and no Pin', () => {
    world.canEdit = false
    render(<AgentHeadActions />)
    expect(screen.getByTestId('agent-chat')).toHaveAttribute('href', '/chat?agent=12')
    expect(screen.queryByTestId('agent-pin')).toBeNull()
  })

  it('refuses a pin only when the list is full and the agent is not on it', () => {
    expect(pinIsFull([1, 2, 3, 4, 5], 12)).toBe(false)
    expect(pinIsFull([1, 2, 3, 4, 5, 6], 12)).toBe(true)
    expect(pinIsFull([1, 2, 3, 4, 5, 12], 12)).toBe(false)
  })
})
