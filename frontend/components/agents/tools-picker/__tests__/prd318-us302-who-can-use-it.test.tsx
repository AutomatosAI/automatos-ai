/**
 * PRD-318 US-302 — "Who can use it" frontend contract tests:
 *   302.1 Connected app cards & details modal name every agent that can use the app
 *   302.2 Post-connect "Which agents should use <App>?" dialog lets the admin pick agents
 *   302.3 Disconnect dialog warns with agent names including every-app agents
 *   302.4 Agent Tools tab explicit D1 radio ("Every connected app" vs "Only the apps ticked here"),
 *         Q2 hiding the radio when 0 apps are connected, narrowing warning before first tick, and
 *         all four settings-draft states
 *   302.5 Read-only Connectors & MCP servers card on an agent's Tools tab for editors
 */
import { useState } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const state = vi.hoisted(() => ({
  connectedApps: [
    { app: 'SLACK', id: 1, display_name: 'Slack', status: 'ACTIVE' },
    { app: 'GITHUB', id: 2, display_name: 'GitHub', status: 'ACTIVE' },
  ] as Array<{ app: string; id: number; display_name: string; status: string }>,
  apiGet: vi.fn(),
  getAgents: vi.fn(),
  updateAgent: vi.fn(),
}))

vi.mock('@/lib/api-client', () => ({
  apiClient: {
    get: (...args: unknown[]) => state.apiGet(...args),
    getAgents: (...args: unknown[]) => state.getAgents(...args),
    updateAgent: (...args: unknown[]) => state.updateAgent(...args),
    put: vi.fn(),
    post: vi.fn(),
    delete: vi.fn(),
  },
}))

vi.mock('@/components/tools/use-tools-connect', () => ({
  useCanConnectApps: () => 'yes',
}))

vi.mock('../use-picker-lists', () => ({
  usePickerLists: () => ({
    loading: false,
    connected: state.connectedApps.map((a) => ({ id: a.id, name: a.app, displayName: a.display_name })),
    notConnected: [],
    expiredNames: new Set<string>(),
    listedNames: new Set(state.connectedApps.map((a) => a.app)),
  }),
}))

vi.mock('../use-picker-search', () => ({
  MIN_SEARCH_LENGTH: 2,
  usePickerSearch: () => ({
    search: '',
    setSearch: vi.fn(),
    matches: [],
    loading: false,
    error: null,
  }),
}))

vi.mock('../use-picker-connect', () => ({
  usePickerConnect: () => ({
    connecting: null,
    connect: vi.fn(),
    notice: null,
    clearNotice: vi.fn(),
  }),
}))

import { AgentToolsPicker } from '../agent-tools-picker'
import { EVERY_APP_LABEL, EVERY_APP_STATUS, NARROW_ACCESS_WARNING, NO_APP_TICKED, SELECTED_APPS_LABEL } from '../picker-copy'
import { agentUpdatePayload, settingsFormOf } from '../../page/draft/settings-draft-model'
import type { AppAccessMode } from '../../page/draft/settings-draft-model'
import type { PageAgent } from '../../page/agent-page-types'
import { AgentConnectorsMcpSection } from '../../page/tabs/tools/agent-connectors-mcp-section'
import { ConnectedAppCard } from '@/components/tools/connected-app-card'
import { DisconnectDialog } from '@/components/tools/disconnect-dialog'
import { PostConnectAgentsDialog } from '@/components/tools/post-connect-agents-dialog'
import { ToolDetailsModal } from '@/components/tools/tool-details-modal'
import type { AppView } from '@/components/tools/app-view'

function wrapper({ children }: { children: React.ReactNode }) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return <QueryClientProvider client={client}>{children}</QueryClientProvider>
}

function Harness({
  initialMode = 'all',
  initialIds = [],
}: {
  initialMode?: AppAccessMode
  initialIds?: number[]
}) {
  const [mode, setMode] = useState<AppAccessMode>(initialMode)
  const [ids, setIds] = useState<number[]>(initialIds)
  return (
    <AgentToolsPicker
      selectedIds={ids}
      onChange={(update) => setIds((prev) => update(prev))}
      fold={{ savedIds: initialIds, opening: { open: true, onOpenChange: () => undefined } }}
      appAccessMode={mode}
      savedAppAccessMode={initialMode}
      onAppAccessModeChange={setMode}
    />
  )
}

function makeAgent(overrides: Partial<PageAgent> = {}): PageAgent {
  return {
    id: 7,
    name: 'Ops',
    description: '',
    job_title: '',
    tags: [],
    agent_type: 'custom',
    marketplace_category: 'custom',
    is_system_agent: false,
    configuration: {},
    raw: { id: 7, app_access_mode: 'all', tools: [] },
    ...overrides,
  } as PageAgent
}

beforeEach(() => {
  state.connectedApps = [
    { app: 'SLACK', id: 1, display_name: 'Slack', status: 'ACTIVE' },
    { app: 'GITHUB', id: 2, display_name: 'GitHub', status: 'ACTIVE' },
  ]
  state.apiGet.mockReset()
  state.getAgents.mockReset()
  state.updateAgent.mockReset()
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe('PRD-318 US-302.4 — AgentToolsPicker access mode (D1 & Q2)', () => {
  it('shows Every connected app mode and status instead of "no app on" when agent inherits all apps', () => {
    render(<Harness initialMode="all" initialIds={[]} />)
    expect(screen.getByTestId('app-access-mode')).toBeInTheDocument()
    expect(screen.getByLabelText(new RegExp(EVERY_APP_LABEL))).toBeChecked()
    expect(screen.getByTestId('picker-every-app')).toHaveTextContent(EVERY_APP_STATUS)
    expect(screen.queryByTestId('picker-none-ticked')).toBeNull()
    expect(screen.queryByTestId('narrow-access-warning')).toBeNull()
  })

  it('shows narrowing warning when switching from Every connected app to Only the apps ticked here or ticking an app', () => {
    render(<Harness initialMode="all" initialIds={[]} />)
    fireEvent.click(screen.getByLabelText(new RegExp(SELECTED_APPS_LABEL)))
    expect(screen.getByTestId('narrow-access-warning')).toHaveTextContent(NARROW_ACCESS_WARNING)
    expect(screen.getByTestId('picker-none-ticked')).toHaveTextContent(NO_APP_TICKED)

    // Switch back to all, then tick Slack directly — auto-switches to selected + shows warning.
    fireEvent.click(screen.getByLabelText(new RegExp(EVERY_APP_LABEL)))
    expect(screen.queryByTestId('narrow-access-warning')).toBeNull()
    fireEvent.click(screen.getByRole('checkbox', { name: /Slack/i }))
    expect(screen.getByLabelText(new RegExp(SELECTED_APPS_LABEL))).toBeChecked()
    expect(screen.getByTestId('narrow-access-warning')).toHaveTextContent(NARROW_ACCESS_WARNING)
  })

  it('hides the radio when zero apps are connected and mode is all (Q2)', () => {
    state.connectedApps = []
    render(<Harness initialMode="all" initialIds={[]} />)
    expect(screen.queryByTestId('app-access-mode')).toBeNull()
    expect(screen.getByTestId('picker-empty')).toBeInTheDocument()
  })

  it('produces exact update payloads across all four D1 transitions', () => {
    const savedAll = settingsFormOf(makeAgent({ raw: { id: 7, app_access_mode: 'all', tools: [] } }), null)
    // State 2: all -> selected with 0 apps ticked
    const toSelectedEmpty = agentUpdatePayload({ ...savedAll, app_access_mode: 'selected', assigned_tools: [] }, savedAll, 'custom')
    expect(toSelectedEmpty).toEqual({ app_access_mode: 'selected', tool_ids: [] })

    // State 3: all -> selected with Slack ticked
    const toSelectedOne = agentUpdatePayload({ ...savedAll, app_access_mode: 'selected', assigned_tools: [1] }, savedAll, 'custom')
    expect(toSelectedOne).toEqual({ app_access_mode: 'selected', tool_ids: [1] })

    // State 4: selected -> all clears tool_ids
    const savedSelected = settingsFormOf(
      makeAgent({ raw: { id: 7, app_access_mode: 'selected', tools: [{ id: 1, name: 'SLACK', connected: true }] } }),
      null,
    )
    const backToAll = agentUpdatePayload({ ...savedSelected, app_access_mode: 'all' }, savedSelected, 'custom')
    expect(backToAll).toEqual({ app_access_mode: 'all', tool_ids: [] })
  })
})

describe('PRD-318 US-302.5 — AgentConnectorsMcpSection (D12)', () => {
  it('renders workspace connectors and MCP servers with reaching status for an editor', async () => {
    state.apiGet.mockResolvedValue({
      connectors: [{ name: 'acme_api', title: 'Acme API', reaching: true }],
      mcp_servers: [{ name: 'githubmcp', display_name: 'GitHub MCP', reaching: false }],
    })
    render(
      <AgentConnectorsMcpSection agentId={7} opening={{ open: true, onOpenChange: () => undefined }} />,
      { wrapper },
    )
    await waitFor(() => expect(screen.getByTestId('agent-connectors-mcp-card')).toBeInTheDocument())
    expect(state.apiGet).toHaveBeenCalledWith('/api/agents/7/integrations')
    expect(screen.getByText('Acme API')).toBeInTheDocument()
    expect(screen.getByText('Reaches this agent')).toBeInTheDocument()
    expect(screen.getByText('GitHub MCP')).toBeInTheDocument()
    expect(screen.getByText('Does not reach this agent')).toBeInTheDocument()
  })
})

describe('PRD-318 US-302.1, 302.2, 302.3 — Tools page cards, details, disconnect & post-connect dialog', () => {
  const slackApp: AppView = {
    id: 42,
    name: 'SLACK',
    displayName: 'Slack',
    description: 'Team chat',
    categories: ['Communication'],
    logo: undefined,
    actionCount: 10,
    triggerCount: 2,
    authSchemes: ['OAUTH2'],
    triggers: [],
    connected: true,
    connectedAt: '2026-12-23T00:00:00Z',
    expired: false,
    agents: [
      { id: 1, name: 'Auto' },
      { id: 2, name: 'Triage' },
    ],
  }

  it('names every agent that can use the app on ConnectedAppCard, ToolDetailsModal and DisconnectDialog', () => {
    render(
      <ConnectedAppCard app={slackApp} viewMode="grid" index={0} onOpen={vi.fn()} />,
    )
    expect(screen.getByTestId('connected-app-agents')).toHaveTextContent('Used by Auto, Triage')
    cleanup()

    state.apiGet.mockResolvedValue({ actions: [], triggers: [], disabled_actions: [] })
    render(
      <ToolDetailsModal
        app={slackApp}
        onClose={vi.fn()}
        permission="yes"
        connecting={null}
        onConnect={vi.fn()}
        onDisconnect={vi.fn()}
      />,
      { wrapper },
    )
    expect(screen.getByTestId('tool-details-agents')).toHaveTextContent('Auto, Triage')
    cleanup()

    render(<DisconnectDialog app={slackApp} onClose={vi.fn()} />, { wrapper })
    expect(screen.getByText(/Agents that use Slack: Auto, Triage/)).toBeInTheDocument()
  })

  it('PostConnectAgentsDialog lets the admin grant the new app to selected-mode agents while noting every-app agents', async () => {
    state.getAgents.mockResolvedValue([
      { id: 1, name: 'Auto', app_access_mode: 'all', tools: [] },
      { id: 2, name: 'Restricted', app_access_mode: 'selected', tools: [{ id: 9, name: 'GITHUB' }] },
    ])
    state.updateAgent.mockResolvedValue({})

    const onClose = vi.fn()
    render(
      <PostConnectAgentsDialog
        target={{ appName: 'SLACK', label: 'Slack' }}
        connectedApp={{ ...slackApp, agents: [{ id: 1, name: 'Auto' }] }}
        onClose={onClose}
      />,
      { wrapper },
    )

    await waitFor(() => expect(screen.getByTestId('post-connect-agents-dialog')).toBeInTheDocument())
    expect(await screen.findByText(/uses every connected app/i)).toBeInTheDocument()
    const restrictedBox = screen.getByRole('checkbox', { name: /Restricted/i })
    expect(restrictedBox).not.toBeChecked()
    fireEvent.click(restrictedBox)
    fireEvent.click(screen.getByRole('button', { name: /Grant to 1 agent/i }))

    await waitFor(() =>
      expect(state.updateAgent).toHaveBeenCalledWith('2', {
        app_access_mode: 'selected',
        tool_ids: [9, 42],
      }),
    )
    expect(onClose).toHaveBeenCalled()
  })

  it('PostConnectAgentsDialog offers every agent of a workspace with more than 100', async () => {
    const roster = Array.from({ length: 101 }, (_, i) => ({ id: i + 1, name: `Agent ${i + 1}`, app_access_mode: 'selected', tools: [] }))
    state.getAgents.mockImplementation(async (skip: number, limit: number) => roster.slice(skip, skip + limit))
    render(<PostConnectAgentsDialog target={{ appName: 'SLACK', label: 'Slack' }} connectedApp={slackApp} onClose={vi.fn()} />, { wrapper })

    expect(await screen.findByTestId('post-connect-agent-101')).toHaveTextContent('Agent 101')
  })

  it('PostConnectAgentsDialog keeps ticks when connectedApp refetches and shows error + Retry on load failure', async () => {
    state.getAgents.mockResolvedValueOnce([
      { id: 2, name: 'Restricted', app_access_mode: 'selected', tools: [{ id: 9, name: 'GITHUB' }] },
      { id: 3, name: 'Paused Bot', status: 'paused', app_access_mode: 'selected', tools: [] },
    ])
    const { rerender } = render(
      <PostConnectAgentsDialog
        target={{ appName: 'SLACK', label: 'Slack' }}
        connectedApp={undefined}
        onClose={vi.fn()}
      />,
      { wrapper },
    )
    await waitFor(() => expect(screen.getByRole('checkbox', { name: /Restricted/i })).toBeInTheDocument())
    expect(screen.queryByText('Paused Bot')).toBeNull()
    fireEvent.click(screen.getByRole('checkbox', { name: /Restricted/i }))
    expect(screen.getByRole('checkbox', { name: /Restricted/i })).toBeChecked()

    // Background refetch updates connectedApp object identity: tick MUST be preserved!
    rerender(
      <PostConnectAgentsDialog
        target={{ appName: 'SLACK', label: 'Slack' }}
        connectedApp={{ ...slackApp, agents: [] }}
        onClose={vi.fn()}
      />,
    )
    expect(screen.getByRole('checkbox', { name: /Restricted/i })).toBeChecked()
    cleanup()

    state.getAgents.mockRejectedValueOnce(new Error('500'))
    render(
      <PostConnectAgentsDialog target={{ appName: 'SLACK', label: 'Slack' }} connectedApp={slackApp} onClose={vi.fn()} />,
      { wrapper },
    )
    await waitFor(() => expect(screen.getByTestId('post-connect-agents-error')).toBeInTheDocument())
    expect(screen.getByRole('button', { name: /Try again/i })).toBeInTheDocument()
  })
})
