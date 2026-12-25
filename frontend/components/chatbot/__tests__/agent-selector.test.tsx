/**
 * PRD-315 5.2 — the agent picker: pinned agents are its first group and are pinned and unpinned there, a pinned agent
 * is listed once, and the picked agent's tools are in the menu, not in the message box's row. Its agents are the
 * active ones of the roster the chat reads, never a read of its own.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import React from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { MAX_PINNED } from '@/hooks/use-pinned-agents'

const { getAgents } = vi.hoisted(() => ({ getAgents: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: { getAgents, getSystemConfigKey: async () => ({ config_value: {} }) } }))
vi.mock('@/components/workspace-provider', () => {
  const workspace = { id: 'ws-1' }
  return { useWorkspace: () => ({ workspace, isLoading: false }) }
})

import { AgentSelector } from '../agent-selector'

const PINS_KEY = 'pinned_chat_agents_ws-1'

function agent(id: number, name: string, extra: Record<string, unknown> = {}) {
  return { id, name, agent_type: 'custom', description: `${name} helps`, status: 'active', is_default: false, tags: [], ...extra }
}

const RESEARCH = agent(1, 'Research Desk', {
  tools: ['Gmail', 'Slack', 'GitHub', 'Notion', 'Linear'].map((name, index) => ({ id: index + 1, name })),
})
const WRITER = agent(2, 'Writer')
const BUILDER = agent(3, 'Auto CTO', { is_system_agent: true, slug: 'auto-cto' })

function draw(props: Partial<React.ComponentProps<typeof AgentSelector>> = {}) {
  const onAgentChange = vi.fn()
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const picker = (key: string) => (
    <QueryClientProvider client={client}>
      <AgentSelector key={key} selectedAgentId={null} onAgentChange={onAgentChange} {...props} />
    </QueryClientProvider>
  )
  const view = render(picker('first chat'))
  return { ...view, onAgentChange, switchChat: () => view.rerender(picker('next chat')) }
}

/** Opens the picker from the keyboard, once its agents are in. */
async function openPicker(): Promise<HTMLElement> {
  fireEvent.keyDown(await screen.findByRole('button', { name: 'Select agent' }), { key: 'Enter' })
  return screen.findByRole('menu')
}

function choose(item: HTMLElement): void {
  act(() => {
    fireEvent.click(item)
  })
}

const groupNames = (menu: HTMLElement) => within(menu).getAllByRole('group').map((group) => group.getAttribute('aria-label'))

beforeEach(() => {
  window.localStorage.clear()
  getAgents.mockResolvedValue([RESEARCH, WRITER, BUILDER])
})

afterEach(() => {
  cleanup()
  getAgents.mockReset()
})

describe('the agent picker', () => {
  it('lists Auto, then the groups; with nothing pinned there is no Pinned group', async () => {
    const { onAgentChange } = draw()
    const menu = await openPicker()
    expect(within(menu).getByRole('menuitemradio', { name: /^Auto\s?Picks/ })).toHaveAttribute('aria-checked', 'true')
    expect(groupNames(menu)).toEqual(['Platform Builder', 'Workspace Agents'])
    choose(within(menu).getByRole('menuitemradio', { name: /^Writer/ }))
    expect(onAgentChange).toHaveBeenCalledWith(WRITER.id)
  })

  it('is ready at once in the next chat, without reading the agents again', async () => {
    const { switchChat } = draw()
    await screen.findByRole('button', { name: 'Select agent' })
    switchChat()
    expect(screen.getByRole('button', { name: 'Select agent' })).toBeInTheDocument()
    expect(getAgents).toHaveBeenCalledTimes(1)
  })

  it('offers only the active agents', async () => {
    getAgents.mockResolvedValue([WRITER, agent(4, 'Resting', { status: 'inactive' })])
    draw()
    const menu = await openPicker()
    expect(within(menu).getByRole('menuitemradio', { name: /^Writer/ })).toBeInTheDocument()
    expect(within(menu).queryByRole('menuitemradio', { name: /^Resting/ })).toBeNull()
  })

  it('pins an agent without closing: it moves to the first group and is listed once', async () => {
    draw()
    const menu = await openPicker()
    choose(within(menu).getByRole('menuitem', { name: 'Pin Writer' }))
    expect(groupNames(menu)).toEqual(['Pinned', 'Platform Builder', 'Workspace Agents'])
    expect(within(within(menu).getByRole('group', { name: 'Pinned' })).getByRole('menuitemradio', { name: /^Writer/ })).toBeInTheDocument()
    expect(within(menu).getAllByRole('menuitemradio', { name: /^Writer/ })).toHaveLength(1)
    expect(JSON.parse(window.localStorage.getItem(PINS_KEY) ?? '[]')).toEqual([WRITER.id])
  })

  it("keeps the keyboard on an agent's pin when its row moves to the other group", async () => {
    draw()
    const menu = await openPicker()
    const pin = within(menu).getByRole('menuitem', { name: 'Pin Writer' })
    act(() => pin.focus())
    choose(pin)
    await waitFor(() => expect(within(menu).getByRole('menuitem', { name: 'Unpin Writer' })).toHaveFocus())
  })

  it('unpins an agent, which goes back to its own group', async () => {
    window.localStorage.setItem(PINS_KEY, JSON.stringify([WRITER.id]))
    draw()
    const menu = await openPicker()
    choose(within(menu).getByRole('menuitem', { name: 'Unpin Writer' }))
    expect(within(menu).queryByRole('group', { name: 'Pinned' })).toBeNull()
    expect(within(within(menu).getByRole('group', { name: 'Workspace Agents' })).getByRole('menuitemradio', { name: /^Writer/ })).toBeInTheDocument()
  })

  it('says when every pin is taken, and holds the other pins back', async () => {
    const many = Array.from({ length: MAX_PINNED + 1 }, (_, index) => agent(index + 1, `Agent ${index + 1}`))
    getAgents.mockResolvedValue(many)
    window.localStorage.setItem(PINS_KEY, JSON.stringify(many.slice(0, MAX_PINNED).map(({ id }) => id)))
    draw()
    const menu = await openPicker()
    expect(within(menu).getByText(new RegExp(`You have ${MAX_PINNED} pinned`))).toBeInTheDocument()
    expect(within(menu).getByRole('menuitem', { name: `Pin Agent ${MAX_PINNED + 1}` })).toHaveAttribute('aria-disabled', 'true')
    expect(within(menu).getByRole('menuitem', { name: 'Unpin Agent 1' })).not.toHaveAttribute('aria-disabled')
  })

  it("lists every tool of the picked agent in the menu, and asks for a tool's suggestions", async () => {
    const onToolIconClick = vi.fn()
    draw({ selectedAgentId: RESEARCH.id, onToolIconClick })
    expect(screen.queryByRole('button', { name: /Show suggestions/ })).toBeNull()
    const tools = within(await openPicker()).getByRole('group', { name: 'Tools Research Desk can use' })
    expect(within(tools).getAllByRole('menuitem').map((item) => item.textContent)).toEqual(
      expect.arrayContaining([expect.stringContaining('Gmail'), expect.stringContaining('Linear')]),
    )
    expect(within(tools).getAllByRole('menuitem')).toHaveLength(5)
    choose(within(tools).getByRole('menuitem', { name: 'Show suggestions for Slack' }))
    expect(onToolIconClick).toHaveBeenCalledWith('Slack')
  })
})
