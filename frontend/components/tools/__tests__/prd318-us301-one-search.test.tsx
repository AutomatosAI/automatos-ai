/**
 * PRD-318 US-301 (One search, D2) — unit + full `<ToolsDashboard />` integration tests:
 *   301.1 Unified search matches installed connectors, MCP servers, and telemetry datasources (Prometheus/Loki only)
 *   301.2 "Somewhere else" links for Knowledge ("postgres"), Channels ("telegram"), Models ("openai"),
 *         strict word/prefix matching (zero false positives on "sandbox"/"google"/"report"), and
 *         never sends an editor to a managers-only page (Settings → Credentials)
 *   301.3 No-match fallback offers "Not listed? Add your own API" carrying the typed name over into
 *         #custom-connectors, never fires when Your apps / On this page / Somewhere else matched,
 *         and handles loadError / disabled / non-admin honestly
 *   301.4 Search stays visible when the app catalogue is off; honest lede names what this install has;
 *         `/tools?q=postgres` populates the search input and lets the user clear/edit freely
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const nav = vi.hoisted(() => ({ params: new URLSearchParams() }))
const ws = vi.hoisted(() => ({ role: 'owner' as string }))
const api = vi.hoisted(() => ({
  get: vi.fn(),
  post: vi.fn(),
  put: vi.fn(),
  patch: vi.fn(),
  delete: vi.fn(),
  request: vi.fn(),
  getAgents: vi.fn(),
  syncToolsCache: vi.fn(),
  getIntegrationsStatus: vi.fn(),
}))

vi.mock('next/navigation', () => ({ useSearchParams: () => nav.params }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/lib/auth-hooks', () => ({ useAuth: () => ({ isLoaded: true, isSignedIn: true }) }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ workspace: { role: ws.role }, isLoading: false }) }))
vi.mock('@/hooks/use-workspace', () => ({ useWorkspace: () => ({ workspaceId: 'ws-1', loading: false, error: null }) }))
vi.mock('@/contexts/role-context', () => {
  const role = () => ({ systemRole: 'user', isAdmin: false, isLoading: false })
  return { useSystemRoleOptional: role, useSystemRole: role }
})
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn() }) }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))

import { toolsSearchPath } from '@/lib/tools/links'
import { matchOtherPlaces } from '../other-places'
import { AddOwnApiPrompt, findOnPageMatches, ToolsSearchResults } from '../search-results'
import { ToolsDashboard } from '../tools-dashboard'
import { toolsLedeOf } from '../tools-header'
import type { DeveloperBlocksState } from '../use-developer-blocks'

function fakeDeveloper(overrides: {
  connectorsAvailable?: boolean
  packs?: Array<{ name: string; title: string; description?: string }>
  serversAvailable?: boolean
  servers?: Array<{ name: string; display_name?: string }>
  datasourcesAvailable?: boolean
  datasources?: Array<{ id: string; name: string; engine?: string }>
} = {}): DeveloperBlocksState {
  return {
    connectors: { available: overrides.connectorsAvailable ?? true, loadError: null, packs: overrides.packs ?? [] },
    servers: { available: overrides.serversAvailable ?? true, loadError: null, servers: overrides.servers ?? [] },
    datasources: { available: overrides.datasourcesAvailable ?? true, loadError: null, datasources: overrides.datasources ?? [] },
    openings: {
      connectors: { open: false, onOpenChange: vi.fn() },
      servers: { open: false, onOpenChange: vi.fn() },
      datasources: { open: false, onOpenChange: vi.fn() },
      sandboxes: { open: false, onOpenChange: vi.fn() },
    },
    add: {
      connector: vi.fn(),
      connectorWithName: vi.fn(),
      connection: vi.fn(),
      server: vi.fn(),
      datasource: vi.fn(),
    },
  } as unknown as DeveloperBlocksState
}

function wireDashboardMocks({
  editionDisabled = false,
  partnerToolsEnabled = true,
  connectedApps = [{ id: 1, app_name: 'GMAIL', display_name: 'Gmail', status: 'active', categories: ['Email'], action_count: 5, trigger_count: 0, triggers: [], agents: [] }],
  packs = [{ name: 'acmeerp', title: 'Acme ERP', version: '1.0.0', schema: 'automatos-partner-pack/v2', auth_driver: 'generic_api', description: 'Inventory API', credential_id: 1, agents: [], tools: [] }],
  datasources = [{ id: 'ds-1', name: 'Prod Metrics', engine: 'prometheus', base_url: 'http://prom:9090', tenant_label: 'namespace', tenant_values: ['prod'], status: 'healthy', agent_count: 1 }],
}: {
  editionDisabled?: boolean
  partnerToolsEnabled?: boolean
  connectedApps?: unknown[]
  packs?: unknown[]
  datasources?: unknown[]
} = {}) {
  api.getIntegrationsStatus.mockResolvedValue({
    available: !editionDisabled,
    edition_disabled: editionDisabled,
    partner_tools_enabled: partnerToolsEnabled,
    key_configured: !editionDisabled,
    apps_cached: editionDisabled ? 0 : 10,
  })
  api.getAgents.mockResolvedValue([])
  api.get.mockImplementation(async (path: string) => {
    if (path === '/api/tools/connected') return { apps: connectedApps, total: connectedApps.length, needs_connecting: [] }
    if (path === '/api/tools/stats') return { total_apps: editionDisabled ? 0 : 10, last_synced: null, categories: {} }
    if (path.startsWith('/api/tools/marketplace')) return { apps: [], total_apps: 0 }
    if (path === '/api/partner-packs') {
      if (!partnerToolsEnabled) throw Object.assign(new Error('404'), { status: 404 })
      return { packs }
    }
    if (path === '/api/partner-packs/connections') return { connections: [] }
    if (path === '/api/partner-packs/catalog') return { starters: [] }
    if (path === '/api/mcp-connectors') return { servers: [] }
    if (path === '/api/dashboards/datasources') return { datasources }
    if (path === '/api/code-sandbox/status') return { enabled: false, sessions: [] }
    return {}
  })
}

function renderDashboard() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <ToolsDashboard variant="classic" />
    </QueryClientProvider>,
  )
}

beforeEach(() => {
  nav.params = new URLSearchParams()
  ws.role = 'owner'
  window.localStorage.clear()
  vi.clearAllMocks()
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe('PRD-318 US-301 — keyword matching, telemetry engines, and fallback guards', () => {
  it('301.2: maps postgres, telegram, openai without false positives on unrelated words and guards editors', () => {
    expect(toolsSearchPath('postgres')).toBe('/tools?q=postgres')
    expect(matchOtherPlaces('postgres', { canManage: false }).map((m) => [m.id, m.href])).toEqual([['knowledge', '/documents']])
    expect(matchOtherPlaces('telegram', { canManage: true }).map((m) => [m.id, m.href])).toEqual([['channels', '/settings/channels']])
    expect(matchOtherPlaces('openai', { canManage: true }).map((m) => [m.id, m.href])).toEqual([['models', '/settings/models']])

    // No false positives from short substring overlaps or unsupported DBs
    for (const unrelated of ['sandbox', 'mongodb', 'report', 'google', 'microsoft', 'aws', 'app', 'ok']) {
      expect(matchOtherPlaces(unrelated, { canManage: true })).toEqual([])
    }

    // Editor is NEVER sent to managers-only Settings → Credentials
    const sshEditor = matchOtherPlaces('ssh', { canManage: false })
    expect(sshEditor).toHaveLength(1)
    expect(sshEditor[0].href).toBeNull()
    expect(sshEditor[0].accessNote).toMatch(/owner or admin/i)
    expect(matchOtherPlaces('ssh', { canManage: true })[0].href).toBe('/settings/credentials')
  })

  it('301.1: advertises only supported telemetry engines (Prometheus/Loki), never Datadog/Azure Monitor', () => {
    const dev = fakeDeveloper({ datasources: [] })
    expect(findOnPageMatches('prometheus', dev).map((m) => m.label)).toEqual(['Prometheus (Telemetry datasources)'])
    expect(findOnPageMatches('loki', dev).map((m) => m.label)).toEqual(['Loki (Telemetry datasources)'])
    expect(findOnPageMatches('datadog', dev)).toEqual([])
    expect(findOnPageMatches('azure monitor', dev)).toEqual([])
    expect(findOnPageMatches('blogs', dev)).toEqual([])
  })

  it('301.3: AddOwnApiPrompt handles loadError, disabled, unknown permission, and non-admin honestly', () => {
    render(
      <AddOwnApiPrompt
        query="CustomCRM"
        connectorsAvailable={true}
        connectorsLoading={false}
        connectorsLoadError={true}
        partnerToolsEnabled={true}
        permission="yes"
        onAddOwnApi={vi.fn()}
      />,
    )
    expect(screen.getByTestId('add-own-api-disabled')).toHaveTextContent(/could not be loaded/i)
    cleanup()

    // While permission is unknown, renders nothing (no premature admin-only flash)
    const { container } = render(
      <AddOwnApiPrompt
        query="CustomCRM"
        connectorsAvailable={false}
        connectorsLoading={true}
        connectorsLoadError={false}
        partnerToolsEnabled={undefined}
        permission="unknown"
        onAddOwnApi={vi.fn()}
      />,
    )
    expect(container).toBeEmptyDOMElement()

    // ToolsSearchResults never renders a link for managers-only pages when canManage is false
    render(
      <ToolsSearchResults
        query="ssh"
        onPage={[]}
        somewhereElse={matchOtherPlaces('ssh', { canManage: false })}
      />,
    )
    const row = screen.getByTestId('somewhere-else-credentials')
    expect(within(row).queryByRole('link')).toBeNull()
  })

  it('301.4: toolsLedeOf names what the install actually has when the catalogue is off', () => {
    const offLede = toolsLedeOf({ appsShown: false, hasConnectors: true, hasServers: true, hasDatasources: false })
    expect(offLede).toContain('custom API connectors')
    expect(offLede).toContain('MCP servers')
    expect(offLede).not.toContain('Slack')
  })
})

describe('PRD-318 US-301 — ToolsDashboard end-to-end integration', () => {
  it('opens /tools?q=postgres with search populated, lets user clear/edit freely, and never triggers fallback for connected apps', async () => {
    nav.params = new URLSearchParams('q=postgres')
    wireDashboardMocks({ editionDisabled: false, partnerToolsEnabled: true })
    renderDashboard()

    const input = await screen.findByPlaceholderText('Search apps…')
    await waitFor(() => expect(input).toHaveValue('postgres'))
    expect(await screen.findByTestId('somewhere-else-knowledge')).toBeInTheDocument()
    // Must NOT show AddOwnApiPrompt when Somewhere else matched!
    expect(screen.queryByTestId('add-own-api-fallback')).toBeNull()

    // Clearing works cleanly (SearchQuerySync does not fight user edits)
    fireEvent.change(input, { target: { value: '' } })
    expect(input).toHaveValue('')

    // Searching an already-connected app ("gmail") must NOT show AddOwnApiPrompt even with 0 catalogue matches
    fireEvent.change(input, { target: { value: 'gmail' } })
    await waitFor(() => expect(screen.getByTestId('your-apps')).toHaveTextContent('Gmail'))
    expect(screen.queryByTestId('add-own-api-fallback')).toBeNull()
  })

  it('catalogue OFF: keeps search visible, finds installed connectors/prometheus/telegram/openai, and carries unknown name to Add your own API', async () => {
    wireDashboardMocks({ editionDisabled: true, partnerToolsEnabled: true, connectedApps: [] })
    renderDashboard()

    const input = await screen.findByPlaceholderText('Search apps…')
    await waitFor(() => expect(api.get).toHaveBeenCalledWith('/api/partner-packs'))

    fireEvent.change(input, { target: { value: 'acme' } })
    expect(await screen.findByTestId('search-on-this-page')).toHaveTextContent('Acme ERP')

    fireEvent.change(input, { target: { value: 'prometheus' } })
    expect(await screen.findByTestId('search-on-this-page')).toHaveTextContent('Prod Metrics')

    fireEvent.change(input, { target: { value: 'telegram' } })
    expect(await screen.findByTestId('somewhere-else-channels')).toBeInTheDocument()

    fireEvent.change(input, { target: { value: 'openai' } })
    expect(await screen.findByTestId('somewhere-else-models')).toBeInTheDocument()

    // 1-char query must NOT show AddOwnApiPrompt
    fireEvent.change(input, { target: { value: 'a' } })
    expect(screen.queryByTestId('add-own-api-fallback')).toBeNull()

    // Unknown name offers "Add your own API" (after debounce) and carries the typed query into the connector editor
    fireEvent.change(input, { target: { value: 'My Internal ERP' } })
    const fallback = await screen.findByTestId('add-own-api-fallback')
    fireEvent.click(within(fallback).getByRole('button', { name: /Add your own API/i }))

    const packTextarea = await screen.findByLabelText('Pack JSON')
    expect((packTextarea as HTMLTextAreaElement).value).toContain('My Internal ERP')

    // Editing the open draft and clicking the fallback again preserves the edited draft
    fireEvent.change(packTextarea, { target: { value: '{"custom":"edited"}' } })
    fireEvent.click(within(fallback).getByRole('button', { name: /Add your own API/i }))
    expect((packTextarea as HTMLTextAreaElement).value).toBe('{"custom":"edited"}')
  })

  it('guards against reserved pack names and installed connector name collisions in scaffolded JSON', async () => {
    wireDashboardMocks({ editionDisabled: true, partnerToolsEnabled: true, connectedApps: [] })
    renderDashboard()

    const input = await screen.findByPlaceholderText('Search apps…')
    await waitFor(() => expect(api.get).toHaveBeenCalledWith('/api/partner-packs'))

    // "Acme-ERP" misses substring match for "Acme ERP" / "acmeerp", so scaffold must suffix to avoid overwriting acmeerp
    fireEvent.change(input, { target: { value: 'Acme-ERP' } })
    const fallback = await screen.findByTestId('add-own-api-fallback')
    fireEvent.click(within(fallback).getByRole('button', { name: /Add your own API/i }))

    const packTextarea = await screen.findByLabelText('Pack JSON')
    const parsed = JSON.parse((packTextarea as HTMLTextAreaElement).value)
    expect(parsed.name).toBe('acmeerp_2')
  })
})
