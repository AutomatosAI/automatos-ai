/**
 * PRD-286 Wave 5 (US-504) — a connection that died at the provider, on Tools & Integrations.
 *
 * `GET /api/tools/connected` lists such an app under `needs_connecting` with `reason: "expired"`, first, whether or
 * not an agent has it. PRD-315 4.3: those apps share one row, "2 apps need you to sign in again", which names each
 * ("Sign-in expired", or the agents that use it) with Reconnect, the same connect as Connect; its popup says the
 * sign-in expired. An entry with no reason (an older server) or `"agents"` is in the row of the apps agents need. The
 * page is rendered for real over an apiClient double, as tools-page.test.tsx renders it.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  get: vi.fn(), post: vi.fn(), delete: vi.fn(),
  syncToolsCache: vi.fn(), getIntegrationsStatus: vi.fn(),
  getSystemConfigKey: vi.fn(), getAgents: vi.fn(),
}))
const ws = vi.hoisted(() => ({ role: 'owner', loading: false }))
const nav = vi.hoisted(() => ({ params: new URLSearchParams() }))
const toast = vi.hoisted(() => Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('@/lib/auth-hooks', () => ({ useAuth: () => ({ isLoaded: true, isSignedIn: true }) }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: ws.loading ? null : { role: ws.role }, isLoading: ws.loading }),
}))
vi.mock('@/hooks/use-workspace', () => ({
  useWorkspace: () => ({ workspaceId: ws.loading ? null : 'ws-1', loading: ws.loading, error: null }),
}))
vi.mock('@/contexts/role-context', () => {
  const role = () => ({ systemRole: 'user', isAdmin: false, isLoading: false })
  return { useSystemRoleOptional: role, useSystemRole: role }
})
vi.mock('next/navigation', () => ({ useSearchParams: () => nav.params }))
vi.mock('sonner', () => ({ toast }))

import { ToolsDashboard } from '../tools-dashboard'
import { ASK_TO_CONNECT, DISCONNECTED, expiredDetail, expiredNote } from '../copy'

const GMAIL_DESCRIBED = {
  display_name: 'Gmail', description: 'Email by Google.', logo_url: null, categories: ['Communication'],
  action_count: 12, trigger_count: 2, auth_schemes: ['OAUTH2'], triggers: [],
}
/** Expired, and no agent has it. */
const GMAIL_EXPIRED = { app_name: 'GMAIL', reason: 'expired', agents: [], ...GMAIL_DESCRIBED }
const SLACK_NEEDED = {
  app_name: 'SLACK', reason: 'agents', display_name: 'Slack', description: 'Team chat.', categories: ['Communication'],
  action_count: 30, trigger_count: 1, agents: [{ id: 2, name: 'Writer' }],
}
const NOTION_CONNECTED = {
  id: 7, app_name: 'NOTION', status: 'active', display_name: 'Notion', categories: ['Productivity'], action_count: 40,
  trigger_count: 0, agents: [],
}

let workspaceApps: { apps: unknown[]; total: number; needs_connecting: unknown[] }

function answer(path: string): unknown {
  const url = new URL(path, 'http://core.test')
  if (url.pathname === '/api/tools/connected') return workspaceApps
  if (url.pathname === '/api/tools/stats') return { total_apps: 900, last_synced: null, categories: {} }
  if (url.pathname === '/api/tools/marketplace') return { apps: [], total_apps: 0, last_synced: null }
  return []
}

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return render(<ToolsDashboard variant="studio" />, { wrapper })
}

async function neededCards() {
  return within(await screen.findByTestId('needs-connecting')).findAllByTestId('needs-connecting-app')
}

function connectedReads(): number {
  return api.get.mock.calls.filter(([path]) => String(path) === '/api/tools/connected').length
}

async function neededCard(app: string) {
  const card = (await neededCards()).find((element) => element.getAttribute('data-app') === app)
  if (!card) throw new Error(`no Needs connecting entry for ${app}`)
  return card
}

beforeEach(() => {
  window.localStorage.clear()
  ws.role = 'owner'
  ws.loading = false
  nav.params = new URLSearchParams()
  workspaceApps = { apps: [NOTION_CONNECTED], total: 1, needs_connecting: [GMAIL_EXPIRED, SLACK_NEEDED] }
  api.get.mockImplementation(async (path: string) => answer(path))
  api.getIntegrationsStatus.mockResolvedValue({ available: true, reason: null, key_configured: true, apps_cached: 900, last_sync: null, sync_status: null, sync_error: null })
  api.getSystemConfigKey.mockResolvedValue({ config_value: {} })
  api.getAgents.mockResolvedValue([])
  vi.spyOn(window, 'open').mockImplementation(() => ({ closed: false, close: () => undefined, location: { href: 'about:blank' } }) as unknown as Window)
  vi.stubGlobal('IntersectionObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
    takeRecords() {
      return []
    }
  })
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  Object.values(api).forEach((spy) => spy.mockReset())
  toast.mockReset()
})

describe('Needs connecting, with an app whose sign-in expired', () => {
  it('draws it first, as the server sends it, reading "Sign-in expired" with Reconnect', async () => {
    renderPage()

    const cards = await neededCards()
    expect(cards.map((card) => card.getAttribute('data-app'))).toEqual(['GMAIL', 'SLACK'])
    expect(cards[0]).toHaveAttribute('data-expired', 'true')
    expect(within(cards[0]).getByText('Sign-in expired')).toBeInTheDocument()
    expect(within(cards[0]).getByRole('button', { name: 'Reconnect Gmail' })).toHaveTextContent('Reconnect')
  })

  it('names the agents that use it, and says both in full on hover', async () => {
    workspaceApps = { ...workspaceApps, needs_connecting: [{ ...GMAIL_EXPIRED, agents: [{ id: 1, name: 'Research Assistant' }, { id: 3, name: 'Writer' }] }] }
    renderPage()

    const gmail = await neededCard('GMAIL')
    expect(within(gmail).getByText('Used by Research Assistant, Writer')).toBeInTheDocument()
    expect(expiredNote(['Research Assistant', 'Writer'])).toBe('Sign-in expired. Used by Research Assistant, Writer.')
    expect(within(gmail).getByTitle('Sign-in expired. Used by Research Assistant, Writer.')).toBeInTheDocument()
    expect(screen.getByTestId('sign-in-again')).toContainElement(gmail)
  })

  it('draws an app agents need as before: "Needed by …" and Connect', async () => {
    renderPage()

    const slack = await neededCard('SLACK')
    expect(slack).not.toHaveAttribute('data-expired')
    expect(within(slack).getByText('Needed by Writer')).toBeInTheDocument()
    expect(within(slack).getByRole('button', { name: 'Connect Slack' })).toHaveTextContent('Connect')
  })

  it('draws an entry with no reason (an older server) or an unknown one as one agents need', async () => {
    const slackWithout = Object.fromEntries(Object.entries(SLACK_NEEDED).filter(([key]) => key !== 'reason'))
    workspaceApps = { ...workspaceApps, needs_connecting: [slackWithout, { ...GMAIL_EXPIRED, reason: 'revoked', agents: [{ id: 1, name: 'Research Assistant' }] }] }
    renderPage()

    expect(within(await neededCard('SLACK')).getByText('Needed by Writer')).toBeInTheDocument()
    const gmail = await neededCard('GMAIL')
    expect(within(gmail).getByText('Needed by Research Assistant')).toBeInTheDocument()
    expect(within(gmail).getByRole('button', { name: 'Connect Gmail' })).toBeInTheDocument()
  })

  it('draws both kinds in the Needs connecting section and no number cards', async () => {
    renderPage()

    const needed = await screen.findByTestId('needs-connecting')
    await waitFor(() => expect(within(needed).getAllByText(/Gmail|Slack/).length).toBeGreaterThanOrEqual(2))
    expect(screen.queryByLabelText('Integration statistics')).not.toBeInTheDocument()
    expect(screen.queryByText('NEEDS CONNECTING')).not.toBeInTheDocument()
  })

  it('an editor reads who can connect once in each row, with no Reconnect or Connect', async () => {
    ws.role = 'editor'
    renderPage()

    const gmail = await neededCard('GMAIL')
    expect(within(gmail).queryByRole('button', { name: /Reconnect/ })).not.toBeInTheDocument()
    expect(within(await neededCard('SLACK')).queryByRole('button', { name: /^Connect/ })).not.toBeInTheDocument()
    for (const row of ['sign-in-again', 'agents-need']) {
      expect(within(screen.getByTestId(row)).getByTestId('ask-to-connect'), row).toHaveTextContent(ASK_TO_CONNECT)
    }
  })
})

describe('Reconnect', () => {
  it('starts the same connect, and the app moves to Your apps without a reload', async () => {
    api.post.mockImplementation(async () => {
      workspaceApps = {
        apps: [NOTION_CONNECTED, { id: 3, app_name: 'GMAIL', status: 'active', ...GMAIL_DESCRIBED, agents: [] }],
        total: 2,
        needs_connecting: [SLACK_NEEDED],
      }
      return { redirect_url: '' }
    })
    renderPage()

    fireEvent.click(within(await neededCard('GMAIL')).getByRole('button', { name: 'Reconnect Gmail' }))

    await waitFor(() => expect(api.post).toHaveBeenCalledWith('/api/composio/connect/GMAIL', expect.objectContaining({
      callback_url: expect.stringContaining('/tools/callback?connected=GMAIL'),
    })))
    expect(await within(screen.getByTestId('your-apps')).findByText('Gmail')).toBeInTheDocument()
    await waitFor(async () => expect((await neededCards()).map((card) => card.getAttribute('data-app'))).toEqual(['SLACK']))
  })
})

describe('the details popup of an expired app', () => {
  it('opens in the not-connected mode, says the sign-in expired, and offers Reconnect', async () => {
    renderPage()

    fireEvent.click(within(await neededCard('GMAIL')).getByText('Gmail'))

    const details = await screen.findByTestId('tool-details')
    expect(details).toHaveAttribute('data-mode', 'catalogue')
    expect(within(details).getByTestId('sign-in-expired')).toHaveTextContent(expiredDetail('Gmail'))
    expect(within(details).getByRole('button', { name: /Reconnect/ })).toBeInTheDocument()
    expect(within(details).queryByRole('button', { name: /^Connect$/ })).not.toBeInTheDocument()
  })

  it('the bell’s link, /tools?app=gmail, opens it the same way', async () => {
    nav.params = new URLSearchParams('app=gmail')
    renderPage()

    const details = await screen.findByTestId('tool-details')
    expect(within(details).getByTestId('sign-in-expired')).toBeInTheDocument()
    expect(within(details).getByRole('button', { name: /Reconnect/ })).toBeInTheDocument()
  })

  it('an app agents need has no expired line and offers Connect', async () => {
    renderPage()

    fireEvent.click(within(await neededCard('SLACK')).getByText('Slack'))

    const details = await screen.findByTestId('tool-details')
    expect(within(details).queryByTestId('sign-in-expired')).not.toBeInTheDocument()
    expect(within(details).getByRole('button', { name: /Connect/ })).toHaveTextContent('Connect')
    expect(within(details).queryByRole('button', { name: 'Disconnect' })).not.toBeInTheDocument()
  })
})

describe('Disconnect, for an expired app nobody wants any more', () => {
  async function openGmail() {
    renderPage()
    fireEvent.click(within(await neededCard('GMAIL')).getByText('Gmail'))
    return screen.findByTestId('tool-details')
  }

  async function confirmDisconnect() {
    fireEvent.click(within(await openGmail()).getByRole('button', { name: 'Disconnect' }))
    return screen.findByRole('alertdialog')
  }

  it('an owner sees Reconnect and Disconnect side by side', async () => {
    const details = await openGmail()

    expect(within(details).getByRole('button', { name: /Reconnect/ })).toBeInTheDocument()
    expect(within(details).getByRole('button', { name: 'Disconnect' })).toBeInTheDocument()
  })

  it('asks first, then disconnects that app; the list is read again and the app leaves Needs connecting', async () => {
    api.delete.mockImplementation(async () => {
      workspaceApps = { ...workspaceApps, needs_connecting: [SLACK_NEEDED] }
      return { status: 'disconnected', app_name: 'GMAIL' }
    })
    const confirm = await confirmDisconnect()
    expect(confirm).toHaveTextContent('No agent has Gmail assigned. You can connect it again at any time.')
    const reads = connectedReads()

    fireEvent.click(within(confirm).getByRole('button', { name: 'Disconnect' }))

    await waitFor(() => expect(api.delete).toHaveBeenCalledWith('/api/composio/connections/GMAIL'))
    await waitFor(() => expect(toast).toHaveBeenCalledWith(DISCONNECTED, expect.anything()))
    await waitFor(() => expect(connectedReads()).toBeGreaterThan(reads))
    await waitFor(async () => expect((await neededCards()).map((card) => card.getAttribute('data-app'))).toEqual(['SLACK']))
  })

  it('an app an agent still has stays, as an ordinary "Needed by" entry', async () => {
    const used = { ...GMAIL_EXPIRED, agents: [{ id: 1, name: 'Research Assistant' }] }
    workspaceApps = { ...workspaceApps, needs_connecting: [used, SLACK_NEEDED] }
    api.delete.mockImplementation(async () => {
      workspaceApps = { ...workspaceApps, needs_connecting: [{ ...used, reason: 'agents' }, SLACK_NEEDED] }
      return { status: 'disconnected', app_name: 'GMAIL' }
    })
    const confirm = await confirmDisconnect()
    expect(confirm).toHaveTextContent('They keep it assigned but cannot use it until Gmail is connected again.')

    fireEvent.click(within(confirm).getByRole('button', { name: 'Disconnect' }))

    await waitFor(async () => expect(await neededCard('GMAIL')).not.toHaveAttribute('data-expired'))
    const gmail = await neededCard('GMAIL')
    expect(within(gmail).getByText('Needed by Research Assistant')).toBeInTheDocument()
    expect(within(gmail).getByRole('button', { name: 'Connect Gmail' })).toBeInTheDocument()
  })

  it('an editor sees neither button, only who can connect', async () => {
    ws.role = 'editor'
    const details = await openGmail()

    expect(within(details).queryByRole('button', { name: /Reconnect/ })).not.toBeInTheDocument()
    expect(within(details).queryByRole('button', { name: 'Disconnect' })).not.toBeInTheDocument()
    expect(within(details).getByTestId('ask-to-connect')).toHaveTextContent(ASK_TO_CONNECT)
  })
})
