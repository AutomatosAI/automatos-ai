/**
 * PRD-286 Wave 2 — Tools & Integrations is where apps are found, connected and disconnected.
 *
 * The page is rendered for real (Studio frame; the Classic frame mounts the same sections, see
 * tools-studio-variant.test.ts) over an apiClient double that answers the routes in their wire
 * shapes: `GET /api/tools/connected` (connected apps + needs_connecting), the catalogue
 * (`GET /api/tools/marketplace`), the per-app actions, connect and disconnect.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  get: vi.fn(), post: vi.fn(), delete: vi.fn(),
  syncToolsCache: vi.fn(), getIntegrationsStatus: vi.fn(), getAgents: vi.fn(),
}))
const ws = vi.hoisted(() => ({ role: 'owner', loading: false }))
const sys = vi.hoisted(() => ({ isAdmin: false }))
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
  const role = () => ({ systemRole: sys.isAdmin ? 'admin' : 'user', isAdmin: sys.isAdmin, isLoading: false })
  return { useSystemRoleOptional: role, useSystemRole: role }
})
vi.mock('next/navigation', () => ({ useSearchParams: () => nav.params }))
vi.mock('sonner', () => ({ toast }))

import { SHOW_MORE, shownOf } from '@/components/shared/fold/fold-copy'
import { CATALOGUE_FIRST } from '../catalogue-section'
import { ToolsDashboard } from '../tools-dashboard'
import { connectPermission } from '../use-tools-connect'
import {
  AGENTS_CANNOT_USE_ACTION,
  ASK_TO_CONNECT,
  ASK_TO_MANAGE,
  APP_NOT_FOUND,
  DISCONNECTED,
  LEGACY_SWITCHES_REVIEW,
  NEW_ACTIONS_START_ON,
  NOT_DISCONNECTED,
  NO_CONNECTED_MATCH,
  SIGN_IN_UNFINISHED,
} from '../copy'

const CONNECTED_PATH = '/api/tools/connected'
const STATS_PATH = '/api/tools/stats'
const FIRST_PAGE = '/api/tools/marketplace?limit=60&offset=0&exclude_connected=true'
const SECOND_PAGE = '/api/tools/marketplace?limit=60&offset=60&exclude_connected=true'
const PAGE_SIZE = 60
const CATALOGUE_SIZE = 70

const GMAIL = {
  id: 3, app_name: 'GMAIL', status: 'active', connected_at: '2026-11-30T10:00:00+00:00', display_name: 'Gmail',
  description: 'Email by Google.', logo_url: null, categories: ['Communication'], action_count: 12, trigger_count: 2,
  triggers: [{ name: 'GMAIL_NEW_MESSAGE', display_name: 'New message' }],
  agents: [{ id: 1, name: 'Research Assistant' }],
}
const SLACK_NEEDED = {
  app_name: 'SLACK', display_name: 'Slack', description: 'Team chat.', logo_url: null, categories: ['Communication'],
  action_count: 30, trigger_count: 1, auth_schemes: ['OAUTH2'], agents: [{ id: 2, name: 'Writer' }],
  triggers: [{ name: 'SLACK_NEW_MESSAGE', display_name: 'New channel message' }],
}

function catalogueApp(index: number) {
  if (index === 0) {
    return { id: 100, app_name: 'NOTION', display_name: 'Notion', description: 'Docs and wikis.', categories: ['Productivity'], auth_schemes: ['OAUTH2', 'API_KEY'], action_count: 40, trigger_count: 3, triggers: [] }
  }
  return { id: 100 + index, app_name: `APP${index}`, display_name: `App ${index}`, categories: ['Other'], auth_schemes: [], action_count: 40 - (index % 40), trigger_count: 0, triggers: [] }
}

function cataloguePage(offset: number, search: string | null) {
  if (search === 'linear') {
    return { apps: [{ app_name: 'LINEAR', display_name: 'Linear', categories: ['Productivity'], action_count: 9, trigger_count: 0 }], total_apps: 1 }
  }
  const indexes = Array.from({ length: Math.max(0, Math.min(60, CATALOGUE_SIZE - offset)) }, (_, i) => offset + i)
  return { apps: indexes.map(catalogueApp), total_apps: CATALOGUE_SIZE, last_synced: null }
}

/** What `GET /api/tools/stats` answers. */
let stats: unknown
let workspaceApps: { apps: unknown[]; total: number; needs_connecting: unknown[] }
/** What a search for `mail` matches, in the server's order (most actions first), or null. */
let mailMatches: unknown[] | null
const LOOKUP_PAGE = '/api/tools/marketplace?limit=1000&offset=0&exclude_connected=true'

/** `count` apps that match "mail" (in their descriptions), the app named MAIL last. */
function mailSearch(count: number) {
  return Array.from({ length: count }, (_, i) => (i === count - 1
    ? { app_name: 'MAIL', display_name: 'The Mail App', categories: ['Communication'], action_count: 1 }
    : { app_name: `MAILER${i}`, display_name: `Mailer ${i}`, description: 'Sends mail.', categories: [], action_count: 99 }))
}

function slice(apps: unknown[], url: URL) {
  const offset = Number(url.searchParams.get('offset'))
  return { apps: apps.slice(offset, offset + Number(url.searchParams.get('limit'))), total_apps: apps.length }
}

function answer(path: string): unknown {
  const url = new URL(path, 'http://core.test')
  if (url.pathname === CONNECTED_PATH) return workspaceApps
  if (url.pathname === STATS_PATH) return stats
  if (url.pathname === '/api/tools/marketplace' && mailMatches && url.searchParams.get('search') === 'mail') return slice(mailMatches, url)
  if (url.pathname === '/api/tools/marketplace') return cataloguePage(Number(url.searchParams.get('offset')), url.searchParams.get('search'))
  if (url.pathname === '/api/tools/GMAIL/actions') return [{ name: 'GMAIL_SEND', display_name: 'Send email', enabled: true }]
  if (url.pathname === '/api/tools/NOTION/actions') return [{ name: 'NOTION_CREATE_PAGE', display_name: 'Create page', enabled: false }]
  return []
}

function getCalls(): string[] {
  return api.get.mock.calls.map(([path]) => String(path))
}

interface FakeWindow {
  closed: boolean
  close: () => void
  location: { href: string }
}

let popup: FakeWindow

function renderPage(variant: 'studio' | 'classic' = 'studio') {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return { ...render(<ToolsDashboard variant={variant} />, { wrapper }), queryClient: client }
}

async function catalogueCards() {
  return within(await screen.findByTestId('all-apps')).findAllByTestId('catalogue-app-card')
}

beforeEach(() => {
  window.localStorage.clear()
  ws.role = 'owner'
  ws.loading = false
  sys.isAdmin = false
  nav.params = new URLSearchParams()
  workspaceApps = { apps: [GMAIL], total: 1, needs_connecting: [SLACK_NEEDED] }
  mailMatches = null
  api.get.mockImplementation(async (path: string) => answer(path))
  stats = { total_apps: 900, last_synced: '2026-12-01T08:00:00+00:00', categories: { Productivity: 40 } }
  api.getIntegrationsStatus.mockResolvedValue({ available: true, reason: null, key_configured: true, apps_cached: 900, last_sync: null, sync_status: null, sync_error: null })
  api.syncToolsCache.mockResolvedValue({ job_id: 1, status: 'completed' })
  api.getAgents.mockResolvedValue([])
  popup = { closed: false, close: () => { popup.closed = true }, location: { href: 'about:blank' } }
  vi.spyOn(window, 'open').mockImplementation(() => popup as unknown as Window)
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
  toast.error.mockReset()
})

describe('the page, top to bottom', () => {
  it.each(['studio', 'classic'] as const)('%s: says the catalogue’s size and draws no number cards', async (variant) => {
    renderPage(variant)

    expect(await screen.findAllByText(/900 apps/)).not.toHaveLength(0)
    await screen.findByTestId('needs-connecting')
    expect(screen.queryByLabelText('Integration statistics')).not.toBeInTheDocument()
    const cardLabels = ['CONNECTED APPS', 'NEEDS CONNECTING', 'TOOLS AVAILABLE', 'TRIGGERS', 'Connected Apps', 'Needs Connecting', 'Tools Available', 'Triggers']
    for (const label of cardLabels) {
      expect(screen.queryByText(label), label).not.toBeInTheDocument()
    }
  })

  it('shows Last synced and Sync to system admins only', async () => {
    renderPage()
    await catalogueCards()
    expect(screen.queryByTestId('tools-sync')).not.toBeInTheDocument()
    cleanup()

    sys.isAdmin = true
    renderPage()
    const sync = await screen.findByTestId('tools-sync')
    expect(sync).toHaveTextContent('Last synced')
    fireEvent.click(within(sync).getByRole('button', { name: 'Sync' }))
    await waitFor(() => expect(api.syncToolsCache).toHaveBeenCalledWith('full'))
  })

  it('draws Needs connecting with the agents that need each app, and not at all when nothing is needed', async () => {
    renderPage()
    const needed = await screen.findByTestId('needs-connecting')
    expect(within(needed).getByText('Slack')).toBeInTheDocument()
    expect(within(needed).getByText('Needed by Writer')).toBeInTheDocument()
    cleanup()

    workspaceApps = { apps: [GMAIL], total: 1, needs_connecting: [] }
    renderPage()
    await within(await screen.findByTestId('your-apps')).findByText('Gmail')
    expect(screen.queryByTestId('needs-connecting')).not.toBeInTheDocument()
  })

  it('lists the connected apps under Your apps, each with View and Manage', async () => {
    renderPage()
    const yours = await screen.findByTestId('your-apps')
    const card = await within(yours).findByTestId('connected-app-card')
    expect(card).toHaveAttribute('data-app', 'GMAIL')
    expect(within(card).getByRole('button', { name: 'View' })).toBeInTheDocument()
    expect(within(card).getByRole('button', { name: /Manage/ })).toBeInTheDocument()
  })
})

describe('All apps, the catalogue', () => {
  it.each(['studio', 'classic'] as const)(
    '%s: asks the server for 60 at a time without the connected apps, in its order; Show more draws them, then asks for the next 60',
    async (variant) => {
      renderPage(variant)
      const showMore = () => within(screen.getByTestId('all-apps-more')).getByRole('button', { name: SHOW_MORE })

      expect(await catalogueCards()).toHaveLength(CATALOGUE_FIRST.grid)
      expect((await catalogueCards())[0]).toHaveAttribute('data-app', 'NOTION')
      expect(getCalls()).toContain(FIRST_PAGE)
      expect(screen.getByTestId('all-apps-more')).toHaveTextContent(shownOf(CATALOGUE_FIRST.grid, CATALOGUE_SIZE))

      fireEvent.click(showMore())
      expect(await catalogueCards()).toHaveLength(PAGE_SIZE)
      expect(getCalls()).not.toContain(SECOND_PAGE)

      fireEvent.click(showMore())
      await waitFor(async () => expect(await catalogueCards()).toHaveLength(CATALOGUE_SIZE))
      expect(getCalls()).toContain(SECOND_PAGE)
      expect(screen.queryByTestId('all-apps-more')).not.toBeInTheDocument()
    },
  )

  it('draws the top categories as pills and asks the server for the one picked', async () => {
    renderPage()
    await catalogueCards()

    fireEvent.click(await screen.findByRole('button', { name: /Productivity/ }))

    await waitFor(() => expect(getCalls()).toContain(`${FIRST_PAGE}&category=Productivity`))
  })

  it('leaves out an app agents need: it is drawn once, under Needs connecting', async () => {
    api.get.mockImplementation(async (path: string) => {
      const reply = answer(path)
      if (!path.startsWith('/api/tools/marketplace')) return reply
      const page = reply as { apps: unknown[]; total_apps: number }
      return { ...page, apps: [{ app_name: 'SLACK', display_name: 'Slack', categories: ['Communication'] }, ...page.apps] }
    })
    renderPage()
    expect(within(await screen.findByTestId('needs-connecting')).getByText('Slack')).toBeInTheDocument()

    const shown = (await catalogueCards()).map((card) => card.getAttribute('data-app'))
    expect(shown).not.toContain('SLACK')
    expect(shown[0]).toBe('NOTION')
    expect(screen.getByText(/900 apps/)).toBeInTheDocument()
  })

  it('shows each card’s first category, counts and sign-in methods', async () => {
    renderPage()
    const notion = (await catalogueCards())[0]
    expect(notion).toHaveTextContent('Productivity')
    expect(notion).toHaveTextContent('40 Tools')
    expect(notion).toHaveTextContent('3 Triggers')
    expect(notion).toHaveTextContent('OAuth2')
    expect(notion).toHaveTextContent('API Key')
  })
})

describe('one search box', () => {
  it('searches the catalogue on the server and filters Your apps in the browser', async () => {
    renderPage()
    await catalogueCards()
    const search = screen.getByPlaceholderText('Search apps…')

    fireEvent.change(search, { target: { value: 'gma' } })
    await waitFor(() => expect(getCalls()).toContain(`${FIRST_PAGE}&search=gma`))
    expect(within(screen.getByTestId('your-apps')).getByText('Gmail')).toBeInTheDocument()

    fireEvent.change(search, { target: { value: 'nothing-like-it' } })
    expect(within(screen.getByTestId('your-apps')).getByText(NO_CONNECTED_MATCH)).toBeInTheDocument()
    expect(screen.queryByTestId('needs-connecting')).not.toBeInTheDocument()
  })
})

describe('Connect', () => {
  it('a card’s Connect connects at once, without opening the popup; the app moves to Your apps', async () => {
    api.post.mockImplementation(async () => {
      workspaceApps = { ...workspaceApps, apps: [GMAIL, { ...catalogueApp(0), status: 'active', agents: [] }] }
      return { redirect_url: '' }
    })
    renderPage()
    const notion = (await catalogueCards())[0]
    const connectedReads = () => getCalls().filter((path) => path === CONNECTED_PATH).length
    const before = connectedReads()

    fireEvent.click(within(notion).getByRole('button', { name: 'Connect Notion' }))

    await waitFor(() => expect(api.post).toHaveBeenCalledWith('/api/composio/connect/NOTION', expect.objectContaining({
      callback_url: expect.stringContaining('/tools/callback?connected=NOTION'),
    })))
    expect(screen.queryByTestId('tool-details')).not.toBeInTheDocument()
    await waitFor(() => expect(toast).toHaveBeenCalledWith('Connected!', expect.anything()))
    await waitFor(() => expect(connectedReads()).toBeGreaterThan(before))
    expect(await within(screen.getByTestId('your-apps')).findByText('Notion')).toBeInTheDocument()
  })

  it('a sign-in window closed without connecting says the sign-in did not finish', async () => {
    api.post.mockResolvedValue({ redirect_url: 'https://auth.example/notion' })
    renderPage()
    const notion = (await catalogueCards())[0]

    fireEvent.click(within(notion).getByRole('button', { name: 'Connect Notion' }))
    await waitFor(() => expect(popup.location.href).toBe('https://auth.example/notion'))
    popup.closed = true

    await waitFor(() => expect(toast).toHaveBeenCalledWith(SIGN_IN_UNFINISHED, expect.anything()), { timeout: 3000 })
    expect(within(notion).getByRole('button', { name: 'Connect Notion' })).not.toBeDisabled()
  })

  it('an owner or admin gets Connect; anyone else reads who can connect', async () => {
    ws.role = 'editor'
    renderPage()
    const notion = (await catalogueCards())[0]

    expect(within(notion).queryByRole('button', { name: /Connect/ })).not.toBeInTheDocument()
    expect(within(notion).getByTestId('ask-to-connect')).toHaveTextContent(ASK_TO_CONNECT)
  })

  it('while the role is not known yet, neither Connect nor the ask line shows; the space is kept', async () => {
    ws.loading = true
    renderPage()
    const notion = (await catalogueCards())[0]

    expect(within(notion).getByTestId('connect-pending')).toBeInTheDocument()
    expect(within(notion).queryByRole('button', { name: /Connect/ })).not.toBeInTheDocument()
    expect(within(notion).queryByTestId('ask-to-connect')).not.toBeInTheDocument()

    fireEvent.click(within(notion).getByText('Notion'))
    const dialog = await screen.findByTestId('tool-details')
    expect(within(dialog).getByTestId('connect-pending')).toBeInTheDocument()
    expect(within(dialog).queryByRole('button', { name: 'Connect' })).not.toBeInTheDocument()
    expect(within(dialog).queryByTestId('ask-to-connect')).not.toBeInTheDocument()
  })

  it('who may connect: yes for an owner or admin, no for anyone else, not known while the workspace loads', () => {
    expect(connectPermission('owner', false)).toBe('yes')
    expect(connectPermission('admin', false)).toBe('yes')
    expect(connectPermission('editor', false)).toBe('no')
    expect(connectPermission('viewer', false)).toBe('no')
    expect(connectPermission(undefined, false)).toBe('no')
    expect(connectPermission(undefined, true)).toBe('unknown')
    expect(connectPermission('owner', true)).toBe('unknown')
  })
})

describe('the details popup', () => {
  it('not connected: read-only, with the counts, the sign-in methods, the features and Connect', async () => {
    renderPage()
    fireEvent.click(within((await catalogueCards())[0]).getByText('Notion'))

    const dialog = await screen.findByTestId('tool-details')
    expect(dialog).toHaveAttribute('data-mode', 'catalogue')
    expect(within(dialog).getByText('Authentication Methods')).toBeInTheDocument()
    expect(within(dialog).getByText('Features Available')).toBeInTheDocument()
    expect(await within(dialog).findByText('Create page')).toBeInTheDocument()
    expect(within(dialog).queryByRole('switch')).not.toBeInTheDocument()
    expect(within(dialog).getByRole('button', { name: 'Connect' })).toBeInTheDocument()
    expect(getCalls()).toContain('/api/tools/NOTION/actions?include_meta=true')
  })

  it('an app agents need: its description and its Triggers tab, as for any other app', async () => {
    renderPage()
    fireEvent.click(within(await screen.findByTestId('needs-connecting')).getByText('Slack'))

    const dialog = await screen.findByTestId('tool-details')
    expect(dialog).toHaveAttribute('data-mode', 'catalogue')
    expect(within(dialog).getByText('Team chat.')).toBeInTheDocument()
    fireEvent.click(within(dialog).getByRole('tab', { name: 'Triggers (1)' }))
    expect(within(dialog).getByText('New channel message')).toBeInTheDocument()
  })

  it('lists a trigger given as a plain string by that string, beside the ones given as objects', async () => {
    const triggers = ['GMAIL_NEW_LABEL', 'GMAIL_NEW_LABEL', { name: 'GMAIL_NEW_MESSAGE', display_name: 'New message', description: 'A message arrives.' }]
    workspaceApps = { apps: [{ ...GMAIL, triggers }], total: 1, needs_connecting: [] }
    renderPage()
    fireEvent.click(await within(await screen.findByTestId('your-apps')).findByText('Gmail'))
    const dialog = await screen.findByTestId('tool-details')

    fireEvent.click(within(dialog).getByRole('tab', { name: 'Triggers (3)' }))

    const rows = within(dialog).getAllByTestId('app-trigger')
    expect(rows.map((row) => row.textContent)).toEqual(['GMAIL_NEW_LABEL', 'GMAIL_NEW_LABEL', 'New messageA message arrives.'])
  })

  it('not connected, for someone who may not connect: the line that says who can', async () => {
    ws.role = 'viewer'
    renderPage()
    fireEvent.click(within((await catalogueCards())[0]).getByText('Notion'))

    const dialog = await screen.findByTestId('tool-details')
    expect(within(dialog).getByTestId('ask-to-connect')).toHaveTextContent(ASK_TO_CONNECT)
    expect(within(dialog).queryByRole('button', { name: 'Connect' })).not.toBeInTheDocument()
  })

  it('connected: the switches and Disconnect; no Remove from Workspace', async () => {
    renderPage()
    fireEvent.click(await within(await screen.findByTestId('your-apps')).findByText('Gmail'))

    const dialog = await screen.findByTestId('tool-details')
    expect(dialog).toHaveAttribute('data-mode', 'connected')
    expect(await within(dialog).findByRole('switch', { name: 'Send email' })).toBeChecked()
    expect(within(dialog).getByRole('button', { name: 'Disconnect' })).toBeInTheDocument()
    expect(within(dialog).queryByText(/Remove from Workspace/)).not.toBeInTheDocument()
    expect(getCalls()).toContain('/api/tools/GMAIL/actions?include_meta=true')
  })

  it('connected, for an owner: Disconnect, Save Changes, Enable/Disable All, and switches that change', async () => {
    renderPage()
    fireEvent.click(await within(await screen.findByTestId('your-apps')).findByText('Gmail'))
    const dialog = await screen.findByTestId('tool-details')

    expect(await within(dialog).findByRole('switch', { name: 'Send email' })).not.toBeDisabled()
    expect(within(dialog).getByRole('button', { name: 'Disconnect' })).toBeInTheDocument()
    expect(within(dialog).getByRole('button', { name: 'Save Changes' })).toBeInTheDocument()
    expect(within(dialog).getByRole('button', { name: 'Disable All' })).toBeInTheDocument()
  })

  it('connected, for an editor: read-only switches and who can change it; nothing that would be refused', async () => {
    ws.role = 'editor'
    renderPage()
    fireEvent.click(await within(await screen.findByTestId('your-apps')).findByText('Gmail'))
    const dialog = await screen.findByTestId('tool-details')

    const send = await within(dialog).findByRole('switch', { name: 'Send email' })
    expect(send).toBeDisabled()
    fireEvent.click(send)
    expect(send).toBeChecked()
    expect(within(dialog).queryByRole('button', { name: 'Disconnect' })).not.toBeInTheDocument()
    expect(within(dialog).queryByRole('button', { name: 'Save Changes' })).not.toBeInTheDocument()
    expect(within(dialog).queryByRole('button', { name: /Enable All|Disable All/ })).not.toBeInTheDocument()
    expect(within(dialog).getByTestId('ask-to-connect')).toHaveTextContent(ASK_TO_MANAGE)
  })

  it('connected: a switch changes nothing until Save Changes writes disabled_actions and shows agents cannot use it', async () => {
    api.post.mockResolvedValue({ ok: true })
    renderPage()
    fireEvent.click(await within(await screen.findByTestId('your-apps')).findByText('Gmail'))
    const dialog = await screen.findByTestId('tool-details')
    expect(within(dialog).getByText(NEW_ACTIONS_START_ON)).toBeInTheDocument()

    fireEvent.click(await within(dialog).findByRole('switch', { name: 'Send email' }))
    expect(within(dialog).getByText(AGENTS_CANNOT_USE_ACTION)).toBeInTheDocument()
    expect(api.post).not.toHaveBeenCalled()
    fireEvent.click(within(dialog).getByRole('button', { name: 'Save Changes' }))

    await waitFor(() => expect(api.post).toHaveBeenCalledWith('/api/tools/GMAIL/actions', {
      actions: [],
      disabled_actions: ['GMAIL_SEND'],
    }))
  })

  it('connected: legacy enabled_actions list shows review banner even with 0 cached actions and clears after save', async () => {
    let legacy = true
    api.get.mockImplementation(async (path: string) => {
      if (path.startsWith('/api/tools/GMAIL/actions')) {
        return { actions: [], legacy_switches_unreviewed: legacy }
      }
      return answer(path)
    })
    api.post.mockImplementation(async () => {
      legacy = false
      return { ok: true }
    })
    renderPage()
    fireEvent.click(await within(await screen.findByTestId('your-apps')).findByText('Gmail'))
    const dialog = await screen.findByTestId('tool-details')

    expect(await within(dialog).findByTestId('legacy-switches-review')).toHaveTextContent(LEGACY_SWITCHES_REVIEW)
    fireEvent.click(within(dialog).getByRole('button', { name: 'Save Changes' }))
    await waitFor(() => expect(api.post).toHaveBeenCalledWith('/api/tools/GMAIL/actions', {
      actions: [],
      disabled_actions: [],
    }))
    await waitFor(() => expect(within(dialog).queryByTestId('legacy-switches-review')).not.toBeInTheDocument())
  })

  it('connected: preserves stored disabled actions not present in the displayed page when saving', async () => {
    api.get.mockImplementation(async (path: string) => {
      if (path.startsWith('/api/tools/GMAIL/actions')) {
        return {
          actions: [{ name: 'GMAIL_SEND', display_name: 'Send email', enabled: true }],
          legacy_switches_unreviewed: false,
          disabled_actions: ['GMAIL_HIDDEN_ACTION_5001'],
        }
      }
      return answer(path)
    })
    renderPage()
    fireEvent.click(await within(await screen.findByTestId('your-apps')).findByText('Gmail'))
    const dialog = await screen.findByTestId('tool-details')

    fireEvent.click(await within(dialog).findByRole('switch', { name: 'Send email' }))
    fireEvent.click(within(dialog).getByRole('button', { name: 'Save Changes' }))
    await waitFor(() => expect(api.post).toHaveBeenCalledWith('/api/tools/GMAIL/actions', {
      actions: [],
      disabled_actions: ['GMAIL_HIDDEN_ACTION_5001', 'GMAIL_SEND'],
    }))
  })

  it('connected: failed actions load disables Save Changes so switched-off actions cannot be wiped', async () => {
    api.get.mockImplementation(async (path: string) => {
      if (path.startsWith('/api/tools/GMAIL/actions')) {
        throw new Error('500 Server Error')
      }
      return answer(path)
    })
    const { queryClient } = renderPage()
    fireEvent.click(await within(await screen.findByTestId('your-apps')).findByText('Gmail'))
    const dialog = await screen.findByTestId('tool-details')

    await waitFor(() => expect(queryClient.getQueryState(['tools', 'actions', 'GMAIL'])?.status).toBe('error'))
    expect(within(dialog).getByRole('button', { name: 'Save Changes' })).toBeDisabled()
  })
})

describe('Disconnect', () => {
  async function askToDisconnectGmail() {
    renderPage()
    fireEvent.click(await within(await screen.findByTestId('your-apps')).findByText('Gmail'))
    fireEvent.click(within(await screen.findByTestId('tool-details')).getByRole('button', { name: 'Disconnect' }))
    return screen.findByRole('alertdialog')
  }

  it('asks first, naming the agents that use the app, then disconnects it', async () => {
    api.delete.mockImplementation(async () => {
      workspaceApps = { apps: [], total: 0, needs_connecting: [SLACK_NEEDED] }
      return { status: 'disconnected', app_name: 'GMAIL' }
    })
    const confirm = await askToDisconnectGmail()
    expect(confirm).toHaveTextContent('Research Assistant')
    expect(confirm).toHaveTextContent('They keep it assigned but cannot use it until Gmail is connected again.')

    fireEvent.click(within(confirm).getByRole('button', { name: 'Disconnect' }))

    await waitFor(() => expect(api.delete).toHaveBeenCalledWith('/api/composio/connections/GMAIL'))
    await waitFor(() => expect(toast).toHaveBeenCalledWith(DISCONNECTED, expect.anything()))
    await waitFor(() => expect(within(screen.getByTestId('your-apps')).queryByText('Gmail')).not.toBeInTheDocument())
  })

  it('a refusal (503) shows the server’s words once, changes nothing, and leaves the confirmation open to retry', async () => {
    const refusal = 'Composio could not be reached. Gmail is still connected.'
    api.delete.mockRejectedValue(Object.assign(new Error(refusal), { status: 503 }))
    const confirm = await askToDisconnectGmail()
    const reads = getCalls().filter((path) => path === CONNECTED_PATH).length

    fireEvent.click(within(confirm).getByRole('button', { name: 'Disconnect' }))

    await waitFor(() => expect(toast.error).toHaveBeenCalledWith(NOT_DISCONNECTED, { description: refusal }))
    expect(toast.error).toHaveBeenCalledTimes(1)
    expect(getCalls().filter((path) => path === CONNECTED_PATH)).toHaveLength(reads)
    expect(within(screen.getByTestId('your-apps')).getByText('Gmail')).toBeInTheDocument()
    // The confirmation stays open, ready to try again.
    await waitFor(() => expect(within(screen.getByRole('alertdialog')).getByRole('button', { name: 'Disconnect' })).not.toBeDisabled())
    fireEvent.click(within(screen.getByRole('alertdialog')).getByRole('button', { name: 'Disconnect' }))
    await waitFor(() => expect(api.delete).toHaveBeenCalledTimes(2))
  })
})

describe('/tools?app=<slug>', () => {
  it('opens a connected app’s popup', async () => {
    nav.params = new URLSearchParams('app=gmail')
    renderPage()

    expect(await screen.findByTestId('tool-details')).toHaveAttribute('data-mode', 'connected')
  })

  it('opens a catalogue app the page has not loaded, read from the catalogue by name', async () => {
    nav.params = new URLSearchParams('app=linear')
    renderPage()

    const dialog = await screen.findByTestId('tool-details')
    expect(dialog).toHaveAttribute('data-mode', 'catalogue')
    expect(dialog).toHaveTextContent('Linear')
    expect(getCalls()).toContain(`${LOOKUP_PAGE}&search=linear`)
  })

  it('finds the app by its exact name when 60 other apps match its name first', async () => {
    mailMatches = mailSearch(61)
    nav.params = new URLSearchParams('app=mail')
    renderPage()

    expect(await screen.findByTestId('tool-details')).toHaveTextContent('The Mail App')
    expect(toast).not.toHaveBeenCalledWith(APP_NOT_FOUND, expect.anything())
  })

  it('reads on past the first 1,000 matches until the exact name turns up', async () => {
    mailMatches = mailSearch(1001)
    nav.params = new URLSearchParams('app=mail')
    renderPage()

    expect(await screen.findByTestId('tool-details')).toHaveTextContent('The Mail App')
    expect(getCalls()).toContain('/api/tools/marketplace?limit=1000&offset=1000&exclude_connected=true&search=mail')
  })

  it('says so when no app has that name', async () => {
    nav.params = new URLSearchParams('app=nothing-here')
    renderPage()

    await waitFor(() => expect(toast).toHaveBeenCalledWith(APP_NOT_FOUND, expect.anything()))
    expect(screen.queryByTestId('tool-details')).not.toBeInTheDocument()
  })
})

describe('the sort of Your apps', () => {
  it('sits in Your apps’ heading in both styles, and only there', async () => {
    renderPage('studio')
    const studioYours = await screen.findByTestId('your-apps')
    expect(within(studioYours).getByRole('group', { name: 'Sort' })).toBeInTheDocument()
    expect(screen.getAllByRole('group', { name: 'Sort' })).toHaveLength(1)
    cleanup()

    renderPage('classic')
    const classicYours = await screen.findByTestId('your-apps')
    expect(within(classicYours).getByRole('combobox', { name: 'Sort' })).toBeInTheDocument()
    expect(screen.getAllByRole('combobox', { name: 'Sort' })).toHaveLength(1)
  })

  it('Name orders Your apps A to Z; Updated puts the most recently connected first', async () => {
    const asana = { ...GMAIL, id: 4, app_name: 'ASANA', display_name: 'Asana', connected_at: '2026-11-01T10:00:00+00:00', agents: [] }
    workspaceApps = { apps: [GMAIL, asana], total: 2, needs_connecting: [] }
    renderPage('studio')
    const yours = await screen.findByTestId('your-apps')
    await within(yours).findByText('Asana')
    const order = () => within(yours).getAllByTestId('connected-app-card').map((card) => card.getAttribute('data-app'))
    expect(order()).toEqual(['ASANA', 'GMAIL'])

    fireEvent.click(within(yours).getByRole('button', { name: 'Updated' }))

    expect(order()).toEqual(['GMAIL', 'ASANA'])
  })
})

describe('the Classic frame', () => {
  it('draws the same sections', async () => {
    renderPage('classic')

    expect(await screen.findByTestId('your-apps')).toBeInTheDocument()
    expect(await screen.findByTestId('needs-connecting')).toBeInTheDocument()
    expect(await catalogueCards()).toHaveLength(CATALOGUE_FIRST.grid)
  })
})

describe('Enterprise edition_disabled (#1813 / #1816 & PRD-318 D2)', () => {
  it.each(['studio', 'classic'] as const)(
    '%s: keeps unified search visible while hiding Composio banner, Sync, empty catalogue sections, and skipping /api/partner-packs',
    async (variant) => {
      sys.isAdmin = true
      workspaceApps = { apps: [], total: 0, needs_connecting: [] }
      stats = { total_apps: 0, last_synced: null, categories: {} }
      api.getIntegrationsStatus.mockResolvedValue({
        available: false,
        edition_disabled: true,
        partner_tools_enabled: false,
        reason: 'Composio is disabled on this install.',
        key_configured: false,
        apps_cached: 0,
        last_sync: null,
        sync_status: null,
        sync_error: null,
      })

      renderPage(variant)

      await waitFor(() => expect(api.getIntegrationsStatus).toHaveBeenCalled())
      expect(screen.queryByTestId('integrations-disabled-card')).not.toBeInTheDocument()
      expect(screen.queryByTestId('tools-sync')).not.toBeInTheDocument()
      expect(screen.getByPlaceholderText('Search apps…')).toBeInTheDocument()
      expect(screen.queryByText(/GitHub, Slack, Stripe/)).not.toBeInTheDocument()
      expect(screen.queryByTestId('needs-connecting')).not.toBeInTheDocument()
      expect(screen.queryByTestId('your-apps')).not.toBeInTheDocument()
      expect(screen.queryByTestId('all-apps')).not.toBeInTheDocument()
      expect(screen.queryByText('No apps found.')).not.toBeInTheDocument()
      expect(screen.queryByText(/0 apps/)).not.toBeInTheDocument()
      expect(getCalls().filter((path) => path.startsWith('/api/partner-packs'))).toEqual([])
    },
  )
})
