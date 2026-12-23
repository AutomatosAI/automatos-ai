/**
 * PRD-286 Wave 3 (US-301, US-302) — the agent Tools tab, one component for the three agent forms.
 *
 * Rendered for real inside a small form (an agent name field and the ticked ids) over an apiClient
 * double that answers the routes in their wire shapes: `GET /api/tools/connected`, the catalogue
 * search (`GET /api/tools/marketplace`) and the connect route.
 */
import { useCallback, useState } from 'react'
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn() }))
const ws = vi.hoisted(() => ({ role: 'owner', loading: false }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/lib/auth-hooks', () => ({ useAuth: () => ({ isLoaded: true, isSignedIn: true }) }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: ws.loading ? null : { role: ws.role }, isLoading: ws.loading }),
}))

import { ASK_TO_CONNECT } from '@/components/tools/copy'
import { stableToolId } from '@/lib/tools/stable-tool-id'
import { AgentToolsPicker } from '../agent-tools-picker'
import type { IdsUpdater } from '../agent-tools-picker'
import type { AgentAssignedTool } from '../agent-tool'
import {
  NO_APPS_CONNECTED, NOT_CONNECTED, SEARCH_HINT, SEARCH_PLACEHOLDER, SEARCHING, nowConnected, popUpsBlocked,
} from '../picker-copy'
import { SEARCH_DEBOUNCE_MS } from '../use-picker-search'

const GMAIL = {
  id: 3, app_name: 'GMAIL', status: 'active', display_name: 'Gmail', description: 'Email by Google.',
  logo_url: null, categories: ['Communication'], action_count: 12, trigger_count: 2, agents: [],
}
/** Connected, but the catalogue has no row for it: saved by the stable id of its name. */
const ACME = { ...GMAIL, id: null, app_name: 'ACME', display_name: 'Acme', description: null }
const NOTION = { id: 100, app_name: 'NOTION', display_name: 'Notion', description: 'Docs and wikis.', categories: ['Productivity'] }
const SLACK_ASSIGNED: AgentAssignedTool = { id: 9, name: 'SLACK', description: 'Team chat.', provider: 'Composio', connected: false }

/** The card with the apps the agent does not have is open here; agent-tools-picker-fold.test.tsx has it closed. */
const OPEN_CARD = { open: true, onOpenChange: () => undefined }

let workspaceApps: { apps: unknown[]; total: number; needs_connecting: unknown[] }

function answer(path: string): unknown {
  const url = new URL(path, 'http://core.test')
  if (url.pathname === '/api/tools/connected') return workspaceApps
  if (url.pathname === '/api/tools/marketplace') {
    const search = url.searchParams.get('search') ?? ''
    return { apps: 'notion'.startsWith(search.toLowerCase()) ? [NOTION] : [], total_apps: 1 }
  }
  return null
}

function catalogueCalls(): string[] {
  return api.get.mock.calls.map(([path]) => String(path)).filter((path) => path.startsWith('/api/tools/marketplace'))
}

function AgentForm({ initial, agentTools }: { initial: number[]; agentTools?: readonly AgentAssignedTool[] }) {
  const [ids, setIds] = useState<number[]>(initial)
  const [name, setName] = useState('Draft agent')
  const onChange = useCallback((update: IdsUpdater) => setIds((prev) => update(prev)), [])
  return (
    <div>
      <input aria-label="Agent name" value={name} onChange={(event) => setName(event.target.value)} />
      <output data-testid="tool-ids">{JSON.stringify(ids)}</output>
      <AgentToolsPicker selectedIds={ids} onChange={onChange} fold={{ savedIds: initial, opening: OPEN_CARD }} agentTools={agentTools} />
    </div>
  )
}

function renderForm(initial: number[] = [], agentTools?: readonly AgentAssignedTool[]) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return render(<AgentForm initial={initial} agentTools={agentTools} />, { wrapper })
}

function toolIds(): number[] {
  return JSON.parse(screen.getByTestId('tool-ids').textContent ?? '[]') as number[]
}

/** Waits for this app's own row: another row being drawn first is not enough. */
async function row(app: string): Promise<HTMLElement> {
  return waitFor(() => {
    const found = screen.queryAllByTestId('picker-app').find((element) => element.getAttribute('data-app') === app)
    if (!found) throw new Error(`no row for ${app}`)
    return found
  })
}

function searchLine(): string | null {
  return screen.queryByTestId('picker-search-line')?.textContent ?? null
}

/** Moves fake time on, running the debounce and the query's own timers. */
async function advance(ms: number) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms)
  })
}

const SETTLE_STEP_MS = 20
const SETTLE_MAX_STEPS = 50

/**
 * Moves fake time on in small steps until the element is drawn. A search result reaches the page
 * through the fetch's promise and then the query library's own zero-delay timers, each scheduled
 * only after the one before it has run, so one jump of the clock does not carry it all the way.
 */
async function advanceUntilShown(testId: string) {
  for (let step = 0; step < SETTLE_MAX_STEPS && !screen.queryByTestId(testId); step += 1) {
    await advance(SETTLE_STEP_MS)
  }
}

function typeSearch(value: string) {
  fireEvent.change(screen.getByLabelText(SEARCH_PLACEHOLDER), { target: { value } })
}

beforeEach(() => {
  ws.role = 'owner'
  ws.loading = false
  workspaceApps = { apps: [GMAIL, ACME], total: 2, needs_connecting: [] }
  api.get.mockImplementation(async (path: string) => answer(path))
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  api.get.mockReset()
  api.post.mockReset()
})

describe('the connected apps', () => {
  it('lists them with tick boxes by display name; a tick adds or removes the app’s id in tool_ids', async () => {
    renderForm()

    fireEvent.click(within(await row('GMAIL')).getByRole('checkbox', { name: 'Gmail' }))
    expect(toolIds()).toEqual([3])
    fireEvent.click(within(await row('ACME')).getByRole('checkbox', { name: 'Acme' }))
    expect(toolIds()).toEqual([3, stableToolId('ACME')])
    fireEvent.click(within(await row('GMAIL')).getByRole('checkbox', { name: 'Gmail' }))

    expect(toolIds()).toEqual([stableToolId('ACME')])
    expect(await row('GMAIL')).toHaveTextContent('Email by Google.')
  })

  it('says so in one line when nothing is connected, pointing at the search and Tools & Integrations', async () => {
    workspaceApps = { apps: [], total: 0, needs_connecting: [] }
    renderForm()

    expect(await screen.findByTestId('picker-empty')).toHaveTextContent(NO_APPS_CONNECTED)
    expect(NO_APPS_CONNECTED).toMatch(/Search above/)
    expect(NO_APPS_CONNECTED).toMatch(/Tools & Integrations/)
    expect(screen.queryByText(/No active tools/)).not.toBeInTheDocument()
  })
})

describe('this agent’s apps that are not connected', () => {
  it('are listed ticked, marked "Not connected", with Connect, and can be unticked', async () => {
    renderForm([9], [SLACK_ASSIGNED])

    const slack = await row('SLACK')
    expect(slack).toHaveAttribute('data-connected', 'false')
    expect(slack).toHaveTextContent(NOT_CONNECTED)
    expect(within(slack).getByRole('button', { name: 'Connect SLACK' })).toBeInTheDocument()
    const box = within(slack).getByRole('checkbox', { name: 'SLACK' })
    expect(box).toBeChecked()

    fireEvent.click(box)
    expect(toolIds()).toEqual([])
  })
})

describe('Search apps to connect', () => {
  it('asks the catalogue for eight that are not connected once two letters are typed, and lists them', async () => {
    renderForm()
    await row('GMAIL')

    typeSearch('no')

    const matches = await screen.findByTestId('picker-matches')
    expect(within(matches).getByText('Notion')).toBeInTheDocument()
    expect(catalogueCalls()).toEqual(['/api/tools/marketplace?limit=8&offset=0&exclude_connected=true&search=no'])
  })

  it('asks nothing for one letter', async () => {
    renderForm()
    await row('GMAIL')

    vi.useFakeTimers()
    typeSearch('n')
    await advance(SEARCH_DEBOUNCE_MS * 2)

    expect(catalogueCalls()).toEqual([])
    expect(searchLine()).toBe(SEARCH_HINT)
    expect(screen.queryByTestId('picker-matches')).not.toBeInTheDocument()
  })

  it('the second letter drops the hint at once and shows searching until the debounced search lands', async () => {
    renderForm()
    await row('GMAIL')
    vi.useFakeTimers()

    typeSearch('n')
    expect(searchLine()).toBe(SEARCH_HINT)
    typeSearch('no')
    expect(searchLine()).toBe(SEARCHING)
    expect(screen.queryByTestId('picker-matches')).not.toBeInTheDocument()

    await advance(SEARCH_DEBOUNCE_MS + 50)
    await advanceUntilShown('picker-matches')
    expect(within(screen.getByTestId('picker-matches')).getByText('Notion')).toBeInTheDocument()
    expect(searchLine()).toBeNull()
  })

  it('back to one letter shows the hint at once, with no matches left over; two again shows no stale matches', async () => {
    renderForm()
    await row('GMAIL')
    typeSearch('no')
    await screen.findByTestId('picker-matches')
    vi.useFakeTimers()

    typeSearch('n')
    expect(searchLine()).toBe(SEARCH_HINT)
    expect(screen.queryByTestId('picker-matches')).not.toBeInTheDocument()
    await advance(SEARCH_DEBOUNCE_MS + 50)
    expect(catalogueCalls()).toHaveLength(1)

    typeSearch('nx')
    expect(searchLine()).toBe(SEARCHING)
    expect(screen.queryByTestId('picker-matches')).not.toBeInTheDocument()
  })
})

describe('Connect', () => {
  let popup: { closed: boolean; close: () => void; location: { href: string } }

  beforeEach(() => {
    popup = { closed: false, close: () => { popup.closed = true }, location: { href: 'about:blank' } }
  })

  async function connectNotion() {
    typeSearch('no')
    const matches = await screen.findByTestId('picker-matches')
    fireEvent.click(within(matches).getByRole('button', { name: 'Connect Notion' }))
  }

  /** Connects Notion from the search: the sign-in window opens, then the callback says it worked. */
  async function connectNotionAndFinish() {
    vi.spyOn(window, 'open').mockImplementation(() => popup as unknown as Window)
    api.post.mockResolvedValue({ redirect_url: 'https://auth.example/notion' })
    await connectNotion()
    await waitFor(() => expect(popup.location.href).toBe('https://auth.example/notion'))
    workspaceApps = { apps: [GMAIL, ACME, { ...NOTION, status: 'active', agents: [] }], total: 3, needs_connecting: [] }
    act(() => {
      window.dispatchEvent(new MessageEvent('message', {
        data: { type: 'COMPOSIO_CONNECTED', app: 'NOTION', connected: true },
        origin: window.location.origin,
      }))
    })
    expect(await screen.findByTestId('picker-notice')).toHaveTextContent(nowConnected('Notion'))
  }

  it('ticks the app for this agent after it connects, moves it to the connected list, says so, and keeps the form', async () => {
    renderForm([3])
    await row('GMAIL')
    fireEvent.change(screen.getByLabelText('Agent name'), { target: { value: 'Research desk' } })

    await connectNotionAndFinish()

    expect(toolIds()).toEqual([3, 100])
    expect(await screen.findByRole('checkbox', { name: 'Notion' })).toBeChecked()
    expect(await row('NOTION')).toHaveAttribute('data-connected', 'true')
    expect(screen.getByLabelText('Agent name')).toHaveValue('Research desk')
    expect(api.post).toHaveBeenCalledWith('/api/composio/connect/NOTION', expect.objectContaining({
      callback_url: expect.stringContaining('/tools/callback?connected=NOTION'),
    }))
  })

  it('a blocked sign-in window asks for pop-ups and never leaves the page', async () => {
    vi.spyOn(window, 'open').mockReturnValue(null)
    api.post.mockResolvedValue({ redirect_url: 'https://auth.example/notion' })
    const before = 'http://localhost:3000/agents'
    vi.stubGlobal('location', { ...window.location, href: before })
    renderForm([3])
    await row('GMAIL')

    await connectNotion()

    expect(await screen.findByTestId('picker-notice')).toHaveTextContent(popUpsBlocked('Notion'))
    expect(api.post).not.toHaveBeenCalled()
    expect(window.location.href).toBe(before)
    expect(toolIds()).toEqual([3])
    expect(within(screen.getByTestId('picker-matches')).getByRole('button', { name: 'Connect Notion' })).not.toBeDisabled()
  })

  it('the "now connected" line goes once the person types in the search box', async () => {
    renderForm([3])
    await row('GMAIL')
    await connectNotionAndFinish()

    typeSearch('s')

    expect(screen.queryByTestId('picker-notice')).not.toBeInTheDocument()
  })

  it('the "now connected" line goes once the person changes a tick', async () => {
    renderForm([3])
    await row('GMAIL')
    await connectNotionAndFinish()

    fireEvent.click(within(await row('GMAIL')).getByRole('checkbox', { name: 'Gmail' }))

    expect(screen.queryByTestId('picker-notice')).not.toBeInTheDocument()
    expect(toolIds()).toEqual([100])
  })

  it('an editor reads who can connect, with no button, on a match and on the agent’s own app', async () => {
    ws.role = 'editor'
    renderForm([9], [SLACK_ASSIGNED])
    const slack = await row('SLACK')

    typeSearch('no')
    const matches = await screen.findByTestId('picker-matches')

    expect(within(matches).queryByRole('button', { name: /Connect/ })).not.toBeInTheDocument()
    expect(within(matches).getByTestId('ask-to-connect')).toHaveTextContent(ASK_TO_CONNECT)
    expect(within(slack).queryByRole('button', { name: /Connect/ })).not.toBeInTheDocument()
    expect(within(slack).getByTestId('ask-to-connect')).toHaveTextContent(ASK_TO_CONNECT)
  })

  it('while the role is not known, neither the button nor the ask line shows', async () => {
    ws.loading = true
    renderForm([9], [SLACK_ASSIGNED])
    const slack = await row('SLACK')

    expect(within(slack).queryByRole('button', { name: /Connect/ })).not.toBeInTheDocument()
    expect(within(slack).queryByTestId('ask-to-connect')).not.toBeInTheDocument()
    expect(within(slack).getByTestId('connect-pending')).toBeInTheDocument()
  })
})
