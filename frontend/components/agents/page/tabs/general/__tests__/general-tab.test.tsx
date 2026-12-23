/**
 * PRD-291 US-103, US-106, US-108 — the General tab over the page's real draft registry, leave guard, agent
 * context and settings form, with doubles for the data hooks: each field writes the settings form, a blank
 * name says so, a viewer reads text with Copy and no Share or Delete, Copy copies the id, Delete needs the
 * tick, deletes and goes to the Roster without the leave question, Share asks once in place and sends
 * today's call, and the rooms section follows the rooms switch.
 */
import type { ReactNode } from 'react'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const world = vi.hoisted(() => ({
  canEdit: true,
  rooms: false,
  push: vi.fn(),
  submit: vi.fn(),
  deleteAgent: vi.fn(),
  listAgentRooms: vi.fn(),
  writeText: vi.fn(),
  toast: { error: vi.fn(), success: vi.fn(), loading: vi.fn() },
}))

vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: world.push, replace: vi.fn() }),
  usePathname: () => '/agents/12',
}))
vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: string; children: ReactNode }) => <a href={href} {...rest}>{children}</a>,
}))
vi.mock('@/lib/api-client', () => ({ apiClient: { get: vi.fn(() => Promise.reject(new Error('offline'))) } }))
vi.mock('sonner', () => ({ toast: world.toast }))
vi.mock('@/components/shared', () => ({ PremiumIcon: () => <span data-testid="premium-icon" /> }))
vi.mock('@/hooks/use-system-config-api', () => ({ useSystemIcons: () => ({ data: {} }) }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', rooms: world.rooms }, canEdit: world.canEdit }),
}))
vi.mock('@/hooks/use-agent-api', () => ({
  useAgent: () => ({ data: { id: 12, name: 'Invoice Desk' }, isLoading: false }),
  useDeleteAgent: () => ({ mutateAsync: world.deleteAgent, isLoading: false }),
  useUpdateAgentConfig: () => ({ mutateAsync: vi.fn() }),
}))
vi.mock('@/hooks/use-model-api', () => ({ useUpdateAgentModelConfig: () => ({ mutateAsync: vi.fn() }) }))
vi.mock('@/hooks/use-marketplace-api', () => ({
  useSubmitToMarketplace: () => ({ mutate: world.submit, isLoading: false }),
}))
vi.mock('@/lib/rooms/api', () => ({ listAgentRooms: world.listAgentRooms }))
// Radix's select needs layout jsdom lacks: its items stand in as always-visible options.
vi.mock('@/components/ui/select', async () => {
  const { createContext, useContext } = await import('react')
  const Ctx = createContext<{ value: string; set: (v: string) => void }>({ value: '', set: () => {} })
  return {
    Select: ({ value, onValueChange, children }: { value: string; onValueChange: (v: string) => void; children: ReactNode }) => (
      <Ctx.Provider value={{ value, set: onValueChange }}>{children}</Ctx.Provider>
    ),
    SelectTrigger: () => null,
    SelectValue: () => null,
    SelectContent: ({ children }: { children: ReactNode }) => <div>{children}</div>,
    SelectItem: ({ value, children }: { value: string; children: ReactNode }) => {
      const ctx = useContext(Ctx)
      return <button type="button" role="option" aria-selected={ctx.value === value} onClick={() => ctx.set(value)}>{children}</button>
    },
  }
})

import { AgentPageProvider } from '../../../agent-page-context'
import type { AgentPageContextValue } from '../../../agent-page-context'
import { asPageAgent } from '../../../agent-page-types'
import type { PageAgent } from '../../../agent-page-types'
import { AgentDraftProvider, AgentLeaveGuard } from '../../../agent-draft'
import { SettingsDraftProvider, useSettingsDraft } from '../../../draft/settings-draft'
import GeneralTab from '../../general-tab'

const AGENT = asPageAgent({
  id: 12, public_id: 'agt_7f3c9a21', name: 'Invoice Desk', job_title: 'Clerk', description: 'Reads invoices',
  agent_type: 'custom', status: 'active', marketplace_category: 'business', tags: ['ap'],
  configuration: { runtime: 'api' }, created_at: '2026-03-12T09:00:00Z', updated_at: '2026-11-28T09:00:00Z',
}) as PageAgent
const MODEL = { model_config: { provider: 'openai', model_id: 'gpt-4o' } }
const ROOM = {
  id: 'room-1', title: 'Finance ops', roomKind: 'channel', createdAt: null, updatedAt: null, myRole: 'member',
  memberCount: 3, peopleCount: 2, agentCount: 1, lastMessage: null,
}

function contextValue(canEdit: boolean): Omit<AgentPageContextValue, 'navigate'> {
  return {
    agentId: 12, agent: AGENT, canEdit, tab: 'general', cannotRun: [], status: { word: 'Active', tone: 'active' }, refetch: vi.fn(),
  }
}

/** The settings form as the tab left it. */
function FormProbe() {
  const { form } = useSettingsDraft()
  const shown = { name: form.name, job_title: form.job_title, description: form.description, agent_type: form.agent_type, tags: form.tags }
  return <pre data-testid="form">{JSON.stringify(shown)}</pre>
}

function formNow(): Record<string, unknown> {
  return JSON.parse(screen.getByTestId('form').textContent ?? '{}') as Record<string, unknown>
}

function renderTab() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <AgentDraftProvider>
        <AgentLeaveGuard agentName={AGENT.name}>
          <AgentPageProvider value={contextValue(world.canEdit)}>
            <SettingsDraftProvider agent={AGENT} modelRead={MODEL}>
              <GeneralTab active />
              <FormProbe />
            </SettingsDraftProvider>
          </AgentPageProvider>
        </AgentLeaveGuard>
      </AgentDraftProvider>
    </QueryClientProvider>,
  )
}

beforeEach(() => {
  world.canEdit = true
  world.rooms = false
  world.push.mockReset()
  world.submit.mockReset()
  world.deleteAgent.mockReset().mockResolvedValue({})
  world.listAgentRooms.mockReset().mockResolvedValue([])
  world.writeText.mockReset().mockResolvedValue(undefined)
  world.toast.success.mockReset()
  world.toast.error.mockReset()
  Object.defineProperty(window.navigator, 'clipboard', { value: { writeText: world.writeText }, configurable: true })
  vi.spyOn(console, 'error').mockImplementation(() => {})
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('the General tab: fields', () => {
  it('writes each field to the settings form and marks it Changed', () => {
    renderTab()
    expect(screen.queryByTestId('field-changed')).toBeNull()
    fireEvent.change(screen.getByLabelText('Agent name'), { target: { value: 'Invoices' } })
    fireEvent.change(screen.getByLabelText('Job title'), { target: { value: 'AP clerk' } })
    fireEvent.change(screen.getByLabelText('Description'), { target: { value: 'Matches invoices' } })
    fireEvent.click(screen.getByRole('option', { name: 'Research' }))
    expect(formNow()).toMatchObject({ name: 'Invoices', job_title: 'AP clerk', description: 'Matches invoices', agent_type: 'research' })
    expect(screen.getAllByTestId('field-changed')).toHaveLength(4)
  })

  it('adds tags as a list on Enter, skips one already there, and removes one with its ×', () => {
    renderTab()
    const box = screen.getByLabelText('Tags')
    fireEvent.change(box, { target: { value: 'invoices, AP' } })
    fireEvent.keyDown(box, { key: 'Enter' })
    expect(formNow().tags).toEqual(['ap', 'invoices'])
    expect(box).toHaveValue('')
    fireEvent.click(screen.getByRole('button', { name: 'Remove tag ap' }))
    expect(formNow().tags).toEqual(['invoices'])
  })

  it('says a blank name is required, beside the field', () => {
    renderTab()
    expect(screen.queryByText('Agent name is required')).toBeNull()
    fireEvent.change(screen.getByLabelText('Agent name'), { target: { value: '  ' } })
    expect(screen.getByText('Agent name is required')).toBeInTheDocument()
    expect(screen.getByLabelText('Agent name')).toHaveAttribute('aria-invalid', 'true')
  })
})

describe('the General tab: facts and a viewer', () => {
  it('shows the facts, and Copy copies the agent id', async () => {
    renderTab()
    const facts = within(screen.getByTestId('agent-facts'))
    expect(facts.getByText('Type').nextElementSibling).toHaveTextContent('Custom')
    expect(facts.getByText('Created').nextElementSibling).not.toHaveTextContent('—')
    expect(screen.getByTestId('agent-id')).toHaveTextContent('agt_7f3c9a21')
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Copy agent ID' })) })
    expect(world.writeText).toHaveBeenCalledWith('agt_7f3c9a21')
    expect(world.toast.success).toHaveBeenCalledWith('Agent ID copied')
  })

  it('says so when the clipboard refuses', async () => {
    world.writeText.mockRejectedValue(new Error('denied'))
    renderTab()
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Copy agent ID' })) })
    expect(world.toast.error).toHaveBeenCalledWith('The agent ID could not be copied.')
  })

  it('gives a viewer text, Copy, and no Share and no Delete', async () => {
    world.canEdit = false
    renderTab()
    expect(screen.queryAllByRole('textbox')).toHaveLength(0)
    expect(screen.queryByLabelText('Agent name')).toBeNull()
    expect(screen.getByText('Invoice Desk')).toBeInTheDocument()
    expect(screen.getByText('Reads invoices')).toBeInTheDocument()
    expect(screen.getByText('Business')).toBeInTheDocument()
    expect(screen.getByText('ap')).toBeInTheDocument()
    expect(screen.queryByTestId('agent-share')).toBeNull()
    expect(screen.queryByTestId('agent-delete')).toBeNull()
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Copy agent ID' })) })
    expect(world.writeText).toHaveBeenCalledWith('agt_7f3c9a21')
  })
})

describe('the General tab: Share and Delete', () => {
  it('asks once in place before sharing, then sends the Marketplace call', () => {
    world.submit.mockImplementation((_request: unknown, options: { onSuccess: () => void }) => options.onSuccess())
    renderTab()
    fireEvent.click(screen.getByRole('button', { name: 'Share to Marketplace' }))
    expect(screen.getByText('Share Invoice Desk to the Marketplace?')).toBeInTheDocument()
    expect(world.submit).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Share' }))
    expect(world.submit).toHaveBeenCalledTimes(1)
    expect(world.submit.mock.calls[0][0]).toEqual({
      item_type: 'agent', category: 'business', metadata: { agent_id: 12, icon: '🤖' },
    })
    expect(screen.queryByText('Share Invoice Desk to the Marketplace?')).toBeNull()
  })

  it('Cancel leaves without sharing', () => {
    renderTab()
    fireEvent.click(screen.getByRole('button', { name: 'Share to Marketplace' }))
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(world.submit).not.toHaveBeenCalled()
    expect(screen.getByRole('button', { name: 'Share to Marketplace' })).toBeInTheDocument()
  })

  it('deletes only after the tick, then goes to the Roster without the leave question', async () => {
    renderTab()
    fireEvent.change(screen.getByLabelText('Agent name'), { target: { value: 'Unsaved name' } })
    fireEvent.click(screen.getByRole('button', { name: 'Delete agent' }))
    const confirm = screen.getByRole('button', { name: 'Delete' })
    expect(confirm).toBeDisabled()
    fireEvent.click(screen.getByRole('checkbox'))
    expect(confirm).toBeEnabled()
    await act(async () => { fireEvent.click(confirm) })
    expect(world.deleteAgent).toHaveBeenCalledWith('12')
    await waitFor(() => expect(world.push).toHaveBeenCalledWith('/agents'))
    expect(world.push).toHaveBeenCalledTimes(1)
    expect(formNow().name).toBe('Invoice Desk')
  })

  it('stays on the agent when the delete fails', async () => {
    world.deleteAgent.mockRejectedValue(new Error('refused'))
    renderTab()
    fireEvent.click(screen.getByRole('button', { name: 'Delete agent' }))
    fireEvent.click(screen.getByRole('checkbox'))
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Delete' })) })
    expect(world.push).not.toHaveBeenCalled()
    expect(screen.getByRole('alertdialog', { name: 'Delete the agent Invoice Desk?' })).toBeInTheDocument()
  })
})

describe('the General tab: rooms', () => {
  it('has no rooms section, and reads nothing, while rooms are off', () => {
    renderTab()
    expect(screen.queryByTestId('agent-rooms')).toBeNull()
    expect(world.listAgentRooms).not.toHaveBeenCalled()
  })

  it("lists the agent's rooms, each a link to the room, while rooms are on", async () => {
    world.rooms = true
    world.listAgentRooms.mockResolvedValue([ROOM])
    renderTab()
    const link = await screen.findByRole('link', { name: /Finance ops/ })
    expect(link).toHaveAttribute('href', '/rooms?room=room-1')
    expect(link).toHaveTextContent('3 members')
    expect(world.listAgentRooms).toHaveBeenCalledWith(12)
  })

  it('says so quietly when the agent is in none of your rooms', async () => {
    world.rooms = true
    renderTab()
    expect(await screen.findByText('This agent is not in any of your rooms.')).toBeInTheDocument()
  })

  it('says a failed read plainly and keeps the rest of the tab', async () => {
    world.rooms = true
    world.listAgentRooms.mockRejectedValue(new Error('Service Unavailable'))
    renderTab()
    expect(await screen.findByText('The rooms could not be loaded.')).toBeInTheDocument()
    expect(screen.getByLabelText('Agent name')).toHaveValue('Invoice Desk')
  })
})

/** The ids of the test-id'd sections inside an area, in document order. */
function sectionsIn(area: HTMLElement): string[] {
  return Array.from(area.querySelectorAll<HTMLElement>('section')).map((section) => section.getAttribute('aria-labelledby') ?? '')
}

describe('the General tab: main and side columns (PRD-291 §4.9a)', () => {
  it('puts About in the main column and Facts, Share, Rooms, Delete in the side, in that order', async () => {
    world.rooms = true
    renderTab()
    await screen.findByText('This agent is not in any of your rooms.')
    expect(sectionsIn(screen.getByTestId('tab-main'))).toEqual(['agent-general-about'])
    expect(sectionsIn(screen.getByTestId('tab-side'))).toEqual([
      'agent-general-facts', 'agent-general-share', 'agent-general-rooms', 'agent-general-delete',
    ])
    expect(within(screen.getByTestId('tab-main')).getByLabelText('Agent name')).toBeInTheDocument()
  })

  it('leaves Rooms out of the side while rooms are off', () => {
    renderTab()
    expect(sectionsIn(screen.getByTestId('tab-side'))).toEqual([
      'agent-general-facts', 'agent-general-share', 'agent-general-delete',
    ])
  })

  it('gives a viewer Facts, and Rooms where rooms are on, with no Share and no Delete', async () => {
    world.canEdit = false
    world.rooms = true
    renderTab()
    await screen.findByText('This agent is not in any of your rooms.')
    expect(sectionsIn(screen.getByTestId('tab-main'))).toEqual(['agent-general-about'])
    expect(sectionsIn(screen.getByTestId('tab-side'))).toEqual(['agent-general-facts', 'agent-general-rooms'])
  })

  it('gives a viewer only Facts while rooms are off', () => {
    world.canEdit = false
    renderTab()
    expect(sectionsIn(screen.getByTestId('tab-side'))).toEqual(['agent-general-facts'])
  })

  it('pairs Name with Job title and Category with Tags by the main column\'s room, not the window\'s', () => {
    renderTab()
    const identity = within(screen.getByTestId('agent-general-identity-pair'))
    expect(identity.getByLabelText('Agent name')).toBeInTheDocument()
    expect(identity.getByLabelText('Job title')).toBeInTheDocument()
    const filing = within(screen.getByTestId('agent-general-filing-pair'))
    expect(filing.getByRole('option', { name: 'Research' })).toBeInTheDocument()
    expect(filing.getByLabelText('Tags')).toBeInTheDocument()
    const about = screen.getByTestId('tab-main')
    expect(about.innerHTML).not.toMatch(/(?:^|[\s"])(?:sm|md|lg|xl|2xl):/)
  })

  it('reads Facts as rows with no viewport breakpoint, every fact and the id with its Copy', () => {
    renderTab()
    const facts = screen.getByTestId('agent-facts')
    expect(facts.outerHTML).not.toMatch(/(?:^|[\s"])(?:sm|md|lg|xl|2xl):/)
    const within_ = within(facts)
    for (const label of ['Type', 'Created', 'Last updated', 'Agent ID']) {
      expect(within_.getByText(label)).toBeInTheDocument()
    }
    const id = screen.getByTestId('agent-id')
    expect(id).toHaveAttribute('title', 'agt_7f3c9a21')
    expect(within_.getByRole('button', { name: 'Copy agent ID' })).toBeInTheDocument()
  })

  it('stacks Share and Delete: no viewport breakpoint, the button after the words', () => {
    renderTab()
    for (const id of ['agent-share', 'agent-delete']) {
      const section = screen.getByTestId(id)
      expect(section.className).not.toMatch(/(?:^|\s)(?:sm|md|lg|xl|2xl):/)
      expect(section).toHaveClass('flex-col')
    }
  })
})
