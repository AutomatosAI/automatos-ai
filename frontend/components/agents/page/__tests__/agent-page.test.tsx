/**
 * PRD-291 US-101, US-102, US-105, US-108, US-109 — the agent page's shell, rendered through the route's
 * layout over stand-ins for the data hooks: an unknown tab shows General, tabs stay mounted, a viewer has
 * no Save and reads "You have read-only access.", the not-found, failed and loading states, the cannot-run
 * band, and one Save for the settings part that keeps the page open.
 *
 * The tabs are stand-ins too (they have their own tests): General edits the agent's name through the
 * settings draft, so the shell's marks, bar and Save can be driven from it.
 */
import type { ReactNode } from 'react'
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const world = vi.hoisted(() => ({
  params: { agentId: '12', tab: undefined as string[] | undefined },
  agent: undefined as unknown,
  agentError: null as unknown,
  model: undefined as unknown,
  list: [] as unknown[],
  canEdit: true,
  role: 'editor',
  push: vi.fn(),
  refetch: vi.fn(),
  updateAgent: vi.fn(),
  updateModel: vi.fn(),
}))

vi.mock('next/navigation', () => ({
  useParams: () => world.params,
  useRouter: () => ({ push: world.push, replace: vi.fn() }),
  usePathname: () => `/agents/${world.params.agentId}${world.params.tab ? `/${world.params.tab.join('/')}` : ''}`,
}))
vi.mock('next/link', async () => {
  const { forwardRef } = await import('react')
  return {
    default: forwardRef<HTMLAnchorElement, { href: string; children: ReactNode }>(function Link({ href, children, ...rest }, ref) {
      return <a ref={ref} href={href} {...rest}>{children}</a>
    }),
  }
})
vi.mock('@/lib/api-client', () => ({ apiClient: { get: vi.fn(() => Promise.reject(new Error('offline'))) } }))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), loading: vi.fn() } }))
vi.mock('@/components/layout/main-layout', () => ({ MainLayout: ({ children }: { children: ReactNode }) => <div>{children}</div> }))
vi.mock('@/hooks/use-page-api', () => ({ usePageAPI: () => {} }))
vi.mock('@/hooks/use-pinned-agents', () => ({ MAX_PINNED: 6, usePinnedAgents: () => ({ pinnedIds: [] }) }))
vi.mock('@/components/shared', () => ({ PremiumIcon: () => <span data-testid="icon" /> }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', role: world.role }, canEdit: world.canEdit }),
  useWorkspaceOptional: () => ({ workspace: { id: 'ws-1', role: world.role } }),
}))
vi.mock('@/hooks/use-agent-api', () => ({
  useAgent: () => ({ data: world.agent, error: world.agentError, refetch: world.refetch }),
  useAgents: () => ({ data: world.list, error: null }),
  useUpdateAgentConfig: () => ({ mutateAsync: world.updateAgent }),
}))
vi.mock('@/hooks/use-model-api', () => ({
  useAgentModelConfig: () => ({ data: world.model, error: null, refetch: world.refetch }),
  useUpdateAgentModelConfig: () => ({ mutateAsync: world.updateModel }),
}))
vi.mock('@/components/settings/models/agents/use-agents-cannot-run', () => ({
  useAgentsCannotRun: () => ({ data: undefined }),
  useFixMove: () => ({ movingId: null, notMoved: {}, press: vi.fn() }),
}))
vi.mock('../tabs/tab-registry', async () => {
  const { useSettingsDraft } = await import('../draft/settings-draft')
  const { useAgentPage } = await import('../agent-page-context')
  function General() {
    const { form, setField } = useSettingsDraft()
    const { canEdit } = useAgentPage()
    return <input aria-label="Agent name" value={form.name} readOnly={!canEdit} onChange={(e) => setField('name', e.target.value)} />
  }
  const stub = (id: string) => function Stub() { return <div data-testid={`stub-${id}`} /> }
  return {
    AGENT_TAB_COMPONENTS: {
      general: General, persona: stub('persona'), capabilities: stub('capabilities'), model: stub('model'),
      tools: stub('tools'), heartbeat: stub('heartbeat'), activity: stub('activity'),
    },
  }
})

import AgentPageLayout from '@/app/agents/[agentId]/layout'

const AGENT = {
  id: 12, name: 'Invoice Desk', job_title: 'Clerk', agent_type: 'custom', status: 'active', marketplace_category: 'business',
  tags: ['ap'], configuration: { runtime: 'api' }, tools: [{ id: 5, name: 'GMAIL' }],
  agent_model_config: { provider: 'openai', model_id: 'gpt-4o' },
}
const MODEL = { model_config: { provider: 'openai', model_id: 'gpt-4o', temperature: 0.4 } }
const CREDIT = "Can't run now: your AI credit ran out. Top up the AI provider account, or give the card to a CLI session agent."

function renderPage() {
  return render(<AgentPageLayout>{null}</AgentPageLayout>)
}

function panel(tab: string): HTMLElement {
  return screen.getAllByTestId('agent-tab-panel').find((el) => el.dataset.tab === tab) as HTMLElement
}

beforeEach(() => {
  Object.assign(world, {
    params: { agentId: '12', tab: undefined }, agent: AGENT, agentError: null, model: MODEL,
    list: [AGENT, { id: 13, name: 'Research', status: 'inactive' }], canEdit: true, role: 'editor',
  })
  world.push.mockReset()
  world.refetch.mockReset()
  world.updateAgent.mockReset().mockResolvedValue(AGENT)
  world.updateModel.mockReset().mockResolvedValue({})
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('the agent page', () => {
  it('shows General for an unknown tab', () => {
    world.params = { agentId: '12', tab: ['resources'] }
    renderPage()
    expect(panel('general')).toBeVisible()
    const row = screen.getByTestId('agent-tab-row')
    expect(within(row).getByText('General').closest('a')).toHaveAttribute('aria-current', 'page')
  })

  it('draws the head, the seven tabs and the list, the open agent marked', () => {
    renderPage()
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('Invoice Desk')
    expect(screen.getByText('Clerk · Business')).toBeInTheDocument()
    expect(screen.getByTestId('agent-model-line')).toHaveTextContent('gpt-4o on openai')
    expect(within(screen.getByTestId('agent-tab-row')).getAllByRole('link').map((a) => a.getAttribute('href'))).toEqual([
      '/agents/12', '/agents/12/persona', '/agents/12/capabilities', '/agents/12/model', '/agents/12/tools',
      '/agents/12/heartbeat', '/agents/12/activity',
    ])
    const rows = within(screen.getByTestId('agent-list')).getAllByTestId('agent-list-row')
    expect(rows.map((r) => [r.textContent, r.getAttribute('aria-current')])).toEqual([
      [expect.stringContaining('Invoice Desk'), 'page'],
      [expect.stringContaining('Research'), null],
    ])
    expect(within(rows[1]).getByTestId('agent-list-status')).toHaveTextContent('Paused')
  })

  it('gives an admin the way to the agent\'s history, and nobody else (PRD-313)', () => {
    renderPage()
    expect(screen.queryByTestId('agent-history')).toBeNull() // an editor
    cleanup()
    world.role = 'admin'
    renderPage()
    expect(screen.getByTestId('agent-history')).toHaveAttribute(
      'href', '/command-center/governance?pane=audit&resource_type=agent&resource_id=12&resource_name=Invoice+Desk')
  })

  it('keeps an opened tab mounted, hidden, when another tab opens', () => {
    const view = renderPage()
    fireEvent.change(screen.getByLabelText('Agent name'), { target: { value: 'Invoices' } })
    world.params = { agentId: '12', tab: ['model'] }
    view.rerender(<AgentPageLayout>{null}</AgentPageLayout>)
    expect(panel('model')).toBeVisible()
    expect(panel('general')).not.toBeVisible()
    expect(screen.getByLabelText('Agent name')).toHaveValue('Invoices')
  })

  it('marks the changed tab, shows the bar, and saves the settings part with the page left open', async () => {
    renderPage()
    expect(screen.queryByTestId('agent-save-bar')).toBeNull()
    expect(screen.getByTestId('agent-save')).toBeDisabled()
    fireEvent.change(screen.getByLabelText('Agent name'), { target: { value: 'Invoices' } })
    expect(screen.getByTestId('agent-tab-row').querySelector('[data-tab="general"]')).toHaveAttribute('data-dirty', 'true')
    expect(screen.getByTestId('agent-save-bar')).toHaveTextContent('Unsaved changes')
    expect(screen.getByTestId('agent-save-bar')).toHaveTextContent('on General')
    await act(async () => { fireEvent.click(screen.getByTestId('agent-save')) })
    expect(world.updateAgent).toHaveBeenCalledWith({ agentId: '12', config: { name: 'Invoices' } })
    expect(world.updateAgent.mock.calls[0][0].config).not.toHaveProperty('configuration')
    expect(world.updateModel).not.toHaveBeenCalled()
    expect(screen.queryByTestId('agent-save-bar')).toBeNull()
    expect(world.push).not.toHaveBeenCalled()
    expect(screen.getByRole('heading', { level: 1 })).toBeInTheDocument()
  })

  it('names the part that failed and keeps it unsaved', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    world.updateAgent.mockRejectedValue(Object.assign(new Error('Agent with this name already exists'), { status: 400 }))
    renderPage()
    fireEvent.change(screen.getByLabelText('Agent name'), { target: { value: 'Research' } })
    await act(async () => { fireEvent.click(screen.getByTestId('agent-save')) })
    expect(screen.getByTestId('agent-save-bar')).toHaveTextContent('General was not saved: Agent with this name already exists.')
  })

  it('gives a viewer no Save, no bar, and the read-only line', () => {
    world.canEdit = false
    world.role = 'viewer'
    renderPage()
    expect(screen.getByText('You have read-only access.')).toBeInTheDocument()
    expect(screen.queryByTestId('agent-save')).toBeNull()
    expect(screen.queryByTestId('agent-save-bar')).toBeNull()
    expect(screen.getByLabelText('Agent name')).toHaveAttribute('readonly')
    expect(screen.getByTestId('agent-status-pill')).toHaveTextContent('Active')
    expect(within(screen.getByTestId('agent-list')).getByRole('button', { name: /New agent/ })).toBeDisabled()
  })

  it("draws the cannot-run band from the list's sentence, and the agent reads Error", () => {
    world.canEdit = false
    world.list = [{ ...AGENT, unavailable: CREDIT }]
    renderPage()
    expect(screen.getByTestId('cannot-run-band')).toHaveTextContent(CREDIT)
    expect(screen.getByTestId('agent-status-pill')).toHaveTextContent('Error')
    expect(within(screen.getByTestId('agent-list')).getByTestId('agent-list-status')).toHaveTextContent('Error')
  })

  it('says an address that is not an agent number does not exist, with a link to the Roster', () => {
    world.params = { agentId: 'invoice-desk', tab: undefined }
    renderPage()
    expect(screen.getByText('This agent no longer exists')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Go to the Roster' })).toHaveAttribute('href', '/agents')
  })

  it('says an agent the server no longer has does not exist', () => {
    world.agent = undefined
    world.agentError = Object.assign(new Error('Agent not found'), { status: 404 })
    renderPage()
    expect(screen.getByTestId('agent-not-found')).toBeInTheDocument()
  })

  it('says a failed load changed nothing, and Retry reads again', () => {
    world.agent = undefined
    world.agentError = Object.assign(new Error('Service Unavailable'), { status: 503 })
    renderPage()
    expect(screen.getByTestId('agent-load-failed')).toHaveTextContent('Nothing was changed.')
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(world.refetch).toHaveBeenCalled()
  })

  it('holds the shape while the agent loads', () => {
    world.agent = undefined
    renderPage()
    expect(screen.getByTestId('agent-page-loading')).toHaveAttribute('aria-busy', 'true')
    expect(screen.getByTestId('agent-list')).toBeInTheDocument()
  })
})
