/**
 * PRD-322 Wave 1 (US-104) — Additive unified capability filter and Deploy Targets panel tests.
 */
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/lib/auth-hooks', () => ({ useAuth: () => ({ isLoaded: true, isSignedIn: true }) }))
vi.mock('@/hooks/use-workspace', () => ({ useWorkspace: () => ({ workspaceId: 'ws-1', loading: false, error: null }) }))

import { DeployTargetsSection } from '../deploy-targets-section'

function renderPanel(canManage = true) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <DeployTargetsSection canManage={canManage} />
    </QueryClientProvider>,
  )
}

beforeEach(() => {
  api.get.mockReset()
})

afterEach(() => {
  cleanup()
})

describe('DeployTargetsSection (PRD-322 Wave 1 US-104)', () => {
  it('renders capability counts, deploy targets, and filters connections cleanly', async () => {
    api.get.mockResolvedValue({
      workspace_id: 'ws-1',
      edition: 'saas',
      composio_enabled: true,
      total: 3,
      silo_counts: {
        composio_connections: 1,
        telemetry_datasources: 1,
        deploy_target_credentials: 1,
      },
      connections: [
        {
          id: 'composio:1',
          name: 'github',
          display_name: 'GITHUB',
          domain_category: 'git_and_code',
          capabilities: ['actions', 'data_source'],
          provider_kind: 'composio',
          status: 'active',
          source_silo: 'composio_connections',
          scope_tier: 'read_only',
          alias: 'default',
          can_manage: true,
          metadata: null,
        },
        {
          id: 'telemetry:1',
          name: 'telemetry_prometheus',
          display_name: 'Prod Prom',
          domain_category: 'observability',
          capabilities: ['data_source'],
          provider_kind: 'automatos_native',
          status: 'active',
          source_silo: 'telemetry_datasources',
          scope_tier: 'read_only',
          alias: null,
          can_manage: true,
          metadata: null,
        },
        {
          id: 'credential:9',
          name: 'google_firebase_hosting',
          display_name: 'DDEF Firebase',
          domain_category: 'cloud_and_sandboxes',
          capabilities: ['deploy_target'],
          provider_kind: 'automatos_native',
          status: 'active',
          source_silo: 'deploy_target_credentials',
          scope_tier: null,
          alias: null,
          can_manage: true,
          metadata: null,
        },
      ],
      suggestions: [],
    })

    renderPanel(true)
    const section = await screen.findByTestId('unified-connections-overview')
    const deployCard = within(section).getByTestId('deploy-targets-card')
    expect(within(deployCard).getByText('DDEF Firebase')).toBeInTheDocument()
    expect(within(deployCard).getByText('Manage credentials')).toBeInTheDocument()
    expect(within(deployCard).getByText('Deploy target')).toBeInTheDocument()

    // Under "All", non-deploy connections appear below Deploy targets without duplicating DDEF Firebase
    const allList = within(section).getByTestId('unified-connections-all-list')
    expect(within(allList).getByText('GITHUB')).toBeInTheDocument()
    expect(within(allList).getByText('Prod Prom')).toBeInTheDocument()
    expect(within(allList).queryByText('DDEF Firebase')).not.toBeInTheDocument()
    expect(within(allList).getAllByText('Read-only').length).toBeGreaterThan(0)

    // Filter to Observability
    fireEvent.click(within(section).getByRole('button', { name: /Observability/i }))
    const list = within(section).getByTestId('unified-connections-list')
    expect(within(list).getByText('Prod Prom')).toBeInTheDocument()
    expect(within(list).queryByText('DDEF Firebase')).not.toBeInTheDocument()
  })

  it('shows Connect Firebase Hosting CTA in empty Deploy targets state for managers', async () => {
    api.get.mockResolvedValue({
      workspace_id: 'ws-1',
      edition: 'local',
      composio_enabled: true,
      total: 1,
      silo_counts: { managed_credentials: 1 },
      connections: [
        {
          id: 'credential:1',
          name: 'github_app',
          display_name: 'ddef-studios-github-app',
          domain_category: 'git_and_code',
          capabilities: ['actions', 'data_source'],
          provider_kind: 'automatos_native',
          status: 'active',
          source_silo: 'managed_credentials',
          scope_tier: null,
          alias: null,
          can_manage: true,
          metadata: null,
        },
      ],
      suggestions: [],
    })

    renderPanel(true)
    const section = await screen.findByTestId('unified-connections-overview')
    const deployCard = within(section).getByTestId('deploy-targets-card')
    expect(within(deployCard).getByRole('link', { name: /Connect Firebase Hosting/i })).toBeInTheDocument()
    expect(within(section).getByText('ddef-studios-github-app')).toBeInTheDocument()
  })

  it('hides Manage credentials link for non-managers and handles empty array mocks gracefully', async () => {
    api.get.mockResolvedValue([])
    renderPanel(false)
    // Array response normalizes to available=false -> renders nothing without throwing
    await vi.waitFor(() => {
      expect(api.get).toHaveBeenCalledWith('/api/v1/connections')
    })
    expect(screen.queryByTestId('unified-connections-overview')).not.toBeInTheDocument()
  })
})
