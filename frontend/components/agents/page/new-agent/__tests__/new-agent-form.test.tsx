/**
 * PRD-291 US-107, US-108, O4 — the New agent form inside the page's draft registry and leave guard: required
 * fields say so beside themselves, the create's body for an API and a session agent, the Runtime choice only
 * while session mode is on, the new agent opened on General without the leave question, a refused create
 * that keeps what was typed, the leave question with typed values, and a viewer.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const world = vi.hoisted(() => ({
  session: false as boolean | null,
  create: vi.fn(),
  push: vi.fn(),
}))

vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: world.push, replace: vi.fn() }),
  usePathname: () => '/agents/new',
}))
vi.mock('next/link', async () => {
  const { forwardRef } = await import('react')
  return {
    default: forwardRef<HTMLAnchorElement, { href: string; children: ReactNode }>(function Link({ href, children, ...rest }, ref) {
      return <a ref={ref} href={href} {...rest}>{children}</a>
    }),
  }
})
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))
vi.mock('@/lib/api-client', () => ({ apiClient: { createAgent: world.create } }))
vi.mock('@/hooks/use-agent-api', () => ({ agentQueryKeys: { agents: ['agents'] } }))
vi.mock('@/hooks/use-system-config-api', () => ({ useSystemIcons: () => ({ data: {} }) }))
vi.mock('@/components/shared', () => ({ PremiumIcon: () => <span data-testid="icon" /> }))
vi.mock('@/components/agents/use-session-mode', () => ({ useSessionModeOn: () => world.session }))

import { DEFAULT_RUNTIME_FIELDS, runtimeConfiguration } from '@/components/agents/runtime-section'
import { DraftProvider } from '../../draft/draft-registry'
import { LeaveGuard } from '../../draft/leave-guard'
import { NewAgentForm } from '../../new-agent-form'

function renderForm(canEdit = true) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <DraftProvider>
        <LeaveGuard agentName="">
          <NewAgentForm canEdit={canEdit} />
        </LeaveGuard>
      </DraftProvider>
    </QueryClientProvider>,
  )
}

function fill({ category = 'Research', name = 'Ledger Watch', tags = '' } = {}) {
  fireEvent.click(screen.getByRole('radio', { name: category }))
  fireEvent.change(screen.getByLabelText(/Agent name/), { target: { value: name } })
  if (tags) fireEvent.change(screen.getByLabelText('Tags'), { target: { value: tags } })
}

async function pressCreate() {
  await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Create agent' })) })
}

beforeEach(() => {
  world.session = false
  world.create.mockReset().mockResolvedValue({ id: 42, name: 'Ledger Watch' })
  world.push.mockReset()
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('the New agent form', () => {
  it('offers Agent name, Description and Tags, then Category, then Runtime, then Create', () => {
    world.session = true
    renderForm()
    const form = screen.getByTestId('new-agent-form')
    expect(within(form).getAllByRole('radio').length).toBeGreaterThan(0)
    const ordered = [
      screen.getByLabelText(/Agent name/),
      screen.getByLabelText('Description'),
      screen.getByLabelText('Tags'),
      screen.getByTestId('new-agent-category'),
      screen.getByTestId('new-agent-runtime'),
      screen.getByRole('button', { name: 'Create agent' }),
    ]
    ordered.slice(1).forEach((element, index) => {
      expect(ordered[index].compareDocumentPosition(element) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    })
  })

  it('has a narrow side, a 10rem category tile, and a Description field that fills its column', () => {
    renderForm()
    expect(screen.getByTestId('tab-side')).toHaveClass('basis-[22rem]')
    expect(screen.getByTestId('tab-side')).not.toHaveClass('basis-[28rem]')
    const grid = within(screen.getByTestId('new-agent-category')).getByTestId('tile-grid')
    expect(grid.style.gridTemplateColumns).toBe('repeat(auto-fill, minmax(min(100%, 10rem), 1fr))')
    expect(screen.getByLabelText('Description')).not.toHaveClass('max-w-prose')
  })

  it('puts the fields in the main column and the category in the side, with Create after both inside the form', () => {
    renderForm()
    const form = screen.getByTestId('new-agent-form')
    const main = screen.getByTestId('tab-main')
    const side = screen.getByTestId('tab-side')
    expect(within(main).getByLabelText(/Agent name/)).toBeInTheDocument()
    expect(within(main).getByLabelText('Description')).toBeInTheDocument()
    expect(within(main).getByLabelText('Tags')).toBeInTheDocument()
    expect(within(side).getByTestId('new-agent-category')).toBeInTheDocument()
    expect(within(main).queryByTestId('new-agent-category')).toBeNull()
    const create = screen.getByRole('button', { name: 'Create agent' })
    expect(form).toContainElement(create)
    expect(main).not.toContainElement(create)
    expect(side).not.toContainElement(create)
    const after = Node.DOCUMENT_POSITION_FOLLOWING
    expect(main.compareDocumentPosition(side) & after).toBeTruthy()
    expect(side.compareDocumentPosition(create) & after).toBeTruthy()
  })

  it('puts the Runtime choice in the side column where session mode is on', () => {
    world.session = true
    renderForm()
    expect(within(screen.getByTestId('tab-side')).getByTestId('new-agent-runtime')).toBeInTheDocument()
  })

  it('keeps a refusal and Create after both columns', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    world.create.mockRejectedValue(Object.assign(new Error('Agent with this name already exists'), { status: 400 }))
    renderForm()
    fill()
    await pressCreate()
    const refusal = screen.getByTestId('new-agent-refusal')
    expect(screen.getByTestId('tab-side').compareDocumentPosition(refusal) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })

  it('draws the categories as a tile grid, with no viewport breakpoint', () => {
    renderForm()
    const grid = within(screen.getByTestId('new-agent-category')).getByTestId('tile-grid')
    expect(within(grid).getAllByRole('radio').length).toBeGreaterThan(1)
    expect(grid.className).not.toMatch(/(?:^|\s)(?:sm|md|lg|xl|2xl):/)
  })

  it('says beside each required field that it is required, and creates nothing', async () => {
    renderForm()
    await pressCreate()
    expect(screen.getByText('Choose a category')).toBeInTheDocument()
    expect(screen.getByText('Agent name is required')).toBeInTheDocument()
    expect(screen.getByLabelText(/Agent name/)).toHaveAttribute('aria-invalid', 'true')
    expect(world.create).not.toHaveBeenCalled()
  })

  it("creates an API agent with today's body, minus what nothing reads, and no model", async () => {
    renderForm()
    fill({ tags: 'ap, finance' })
    fireEvent.change(screen.getByLabelText('Description'), { target: { value: 'Reads the ledger' } })
    await pressCreate()
    expect(world.create).toHaveBeenCalledTimes(1)
    const body = world.create.mock.calls[0][0]
    expect(body).toEqual({
      name: 'Ledger Watch',
      agent_type: 'custom',
      marketplace_category: 'research',
      description: 'Reads the ledger',
      tags: ['ap', 'finance'],
      configuration: { category: 'research', runtime: 'api' },
    })
    for (const key of ['priority_level', 'auto_start', 'resource_limits', 'logging_level', 'model_config']) {
      expect(body).not.toHaveProperty(key)
    }
  })

  it('draws no Runtime choice while session mode is off', () => {
    world.session = false
    renderForm()
    expect(screen.queryByTestId('new-agent-runtime')).toBeNull()
  })

  it('draws no Runtime choice while session mode is not known yet', () => {
    world.session = null
    renderForm()
    expect(screen.queryByTestId('new-agent-runtime')).toBeNull()
  })

  it('creates a session agent with only the runtime set, where session mode is on', async () => {
    world.session = true
    renderForm()
    const runtime = within(screen.getByTestId('new-agent-runtime'))
    expect(runtime.getByRole('radio', { name: 'API model' })).toBeChecked()
    fill()
    fireEvent.click(runtime.getByRole('radio', { name: 'CLI session' }))
    await pressCreate()
    expect(world.create.mock.calls[0][0].configuration).toEqual({
      category: 'research',
      ...runtimeConfiguration({ ...DEFAULT_RUNTIME_FIELDS, runtime: 'cli' }),
    })
  })

  it('opens the new agent on General, without asking to leave', async () => {
    renderForm()
    fill()
    await pressCreate()
    await waitFor(() => expect(world.push).toHaveBeenCalledWith('/agents/42'))
    expect(world.push).toHaveBeenCalledTimes(1)
    expect(screen.queryByTestId('agent-leave-dialog')).toBeNull()
  })

  it("shows the server's sentence for a refused create and keeps what was typed", async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    world.create.mockRejectedValue(Object.assign(new Error('Agent with this name already exists'), { status: 400 }))
    renderForm()
    fill()
    await pressCreate()
    expect(screen.getByTestId('new-agent-refusal')).toHaveTextContent('The agent was not created: Agent with this name already exists.')
    expect(screen.getByLabelText(/Agent name/)).toHaveValue('Ledger Watch')
    expect(screen.getByRole('radio', { name: 'Research' })).toBeChecked()
    expect(world.push).not.toHaveBeenCalled()
  })

  it('asks before leaving with typed values, and its Save creates then goes where the person was going', async () => {
    renderForm()
    fill()
    fireEvent.click(screen.getByRole('link', { name: 'Cancel' }))
    const dialog = screen.getByTestId('agent-leave-dialog')
    expect(world.push).not.toHaveBeenCalled()
    await act(async () => { fireEvent.click(within(dialog).getByRole('button', { name: 'Save' })) })
    expect(world.create).toHaveBeenCalledTimes(1)
    await waitFor(() => expect(world.push).toHaveBeenCalledWith('/agents'))
    expect(world.push).not.toHaveBeenCalledWith('/agents/42')
  })

  it('does not ask before leaving an empty form', () => {
    renderForm()
    fireEvent.click(screen.getByRole('link', { name: 'Cancel' }))
    expect(screen.queryByTestId('agent-leave-dialog')).toBeNull()
  })

  it('gives a viewer no form: one read-only line with a link back to the Roster', () => {
    renderForm(false)
    expect(screen.queryByTestId('new-agent-form')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Create agent' })).toBeNull()
    const line = screen.getByTestId('new-agent-read-only')
    expect(line).toHaveTextContent('You have read-only access.')
    expect(within(line).getByRole('link')).toHaveAttribute('href', '/agents')
  })
})
