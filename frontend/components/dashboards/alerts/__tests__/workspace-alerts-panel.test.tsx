/**
 * PRD-309 Wave 3 — Workspace Alerts panel & Telemetry Datasource discovery tests.
 */
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  get: vi.fn().mockResolvedValue({ datasources: [] }),
  listWorkspaceAlerts: vi.fn(),
  getDashboardSources: vi.fn(),
}))

const workspaceState = vi.hoisted(() => ({
  workspace: { id: 'ws-1', name: 'Acme', role: 'owner' as string, dashboards: true },
}))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => workspaceState,
  useWorkspaceOptional: () => workspaceState,
}))

import { ConnectedLine } from '@/components/dashboards/draft/draft-parts'
import { exampleChips } from '@/components/dashboards/draft/example-chips'
import { AI_ASSISTED_TRIAGE, CONNECT_TELEMETRY_CTA } from '@/lib/dashboards/labels'
import { newIdeaFromDatasource } from '@/lib/dashboards/labels-tell-auto'
import { WorkspaceAlertsPanel } from '../workspace-alerts-panel'

function renderWithQuery(ui: React.ReactElement) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<QueryClientProvider client={client}>{ui}</QueryClientProvider>)
}

afterEach(() => {
  cleanup()
  api.get.mockReset()
  api.get.mockResolvedValue({ datasources: [] })
  api.listWorkspaceAlerts.mockReset()
  api.getDashboardSources.mockReset()
  workspaceState.workspace.role = 'owner'
})

describe('WorkspaceAlertsPanel (PRD-309 Wave 3)', () => {
  it('renders workspace alerts with observed vs threshold, safe deep links, EU AI Act pill, and filters', async () => {
    api.listWorkspaceAlerts.mockResolvedValue({
      count: 2,
      alerts: [
        {
          id: 101, fingerprint: 'fp-1', alertname: 'HighErrorRate', severity: 'critical', status: 'firing',
          service: 'checkout', instance: 'checkout-7b9',
          labels: { dashboard_id: 'dash-9', source: 'dashboard_threshold' },
          annotations: {
            summary: '5xx exceeded 5%',
            observed_value: '0.082',
            op: 'gt',
            threshold: '0.05',
            query: 'rate(http_5xx[5m])',
            task_id: '77',
            room_id: 'room-4',
          },
          starts_at: '2026-12-15T10:00:00Z', ends_at: null, generator_url: null,
          created_at: '2026-12-15T10:00:00Z', updated_at: null, resolved_at: null,
        },
        {
          id: 102, fingerprint: 'fp-2', alertname: 'DeterministicNotify', severity: 'warn', status: 'resolved',
          service: 'worker', instance: null,
          labels: { dashboard_id: '..', source: 'dashboard_threshold' },
          annotations: { on_fire: 'notify' },
          starts_at: '2026-12-15T08:00:00Z', ends_at: '2026-12-15T09:00:00Z', generator_url: null,
          created_at: '2026-12-15T08:00:00Z', updated_at: null, resolved_at: '2026-12-15T09:00:00Z',
        },
      ],
    })

    renderWithQuery(<WorkspaceAlertsPanel />)
    expect(await screen.findByTestId('workspace-alert-101')).toBeInTheDocument()
    expect(screen.getByText('HighErrorRate')).toBeInTheDocument()
    expect(screen.getByTestId('alert-threshold-summary')).toHaveTextContent('Observed 0.082 > threshold 0.05')
    expect(screen.getByTestId('alert-threshold-summary')).toHaveTextContent('rate(http_5xx[5m])')
    // Only alert 101 (with AI task/room handoff) carries the AI provenance pill — alert 102 (notify-only) does not.
    expect(screen.getAllByTestId('alert-ai-provenance-pill')).toHaveLength(1)
    expect(screen.getByTestId('alert-ai-provenance-pill')).toHaveTextContent(AI_ASSISTED_TRIAGE)
    // Unsafe dashboard_id '..' on alert 102 is suppressed; valid 'dash-9' on alert 101 renders.
    expect(screen.getAllByRole('link', { name: /Open Dashboard/i })).toHaveLength(1)
    expect(screen.getByRole('link', { name: /Open Dashboard/i })).toHaveAttribute('href', '/dashboards/dash-9')
    expect(screen.getByRole('link', { name: /Board ticket #77/i })).toHaveAttribute('href', '/command-center/board?task_id=77')
    expect(screen.getByRole('link', { name: /War Room/i })).toHaveAttribute('href', '/rooms?room=room-4')

    fireEvent.click(screen.getByRole('button', { name: 'Firing' }))
    await waitFor(() =>
      expect(api.listWorkspaceAlerts).toHaveBeenCalledWith({ status: 'firing', limit: 100 }),
    )
    fireEvent.change(screen.getByLabelText('Severity filter'), { target: { value: 'warning' } })
    await waitFor(() =>
      expect(api.listWorkspaceAlerts).toHaveBeenCalledWith({ status: 'firing', severity: 'warning', limit: 100 }),
    )
  })

  it('hides alerts from non-manager roles without calling the manager endpoint', () => {
    workspaceState.workspace.role = 'viewer'
    renderWithQuery(<WorkspaceAlertsPanel />)
    expect(screen.getByTestId('workspace-alerts-forbidden')).toBeInTheDocument()
    expect(api.listWorkspaceAlerts).not.toHaveBeenCalled()
  })
})

describe('ConnectedLine & telemetry example chips (PRD-309 Wave 3)', () => {
  it('shows connected telemetry datasources and hides empty CTA when present', async () => {
    api.getDashboardSources.mockResolvedValue({
      apps: [{ app: 'SHOP', label: 'Shop', read_actions: 2 }],
      datasources: [
        { connection_id: 'ds-1', name: 'Cluster Prometheus', engine: 'prometheus', name_label: 'Cluster Prometheus (prometheus)' },
      ],
      telemetry_enabled: true,
    })
    renderWithQuery(<ConnectedLine />)
    const line = await screen.findByTestId('connected-line')
    expect(line).toHaveTextContent('Shop, Cluster Prometheus (prometheus)')
    expect(screen.queryByTestId('connect-telemetry-cta')).toBeNull()
  })

  it('shows quiet Tools & Integrations CTA only when telemetry is enabled and zero datasources exist', async () => {
    api.getDashboardSources.mockResolvedValue({ apps: [], datasources: [], telemetry_enabled: true })
    renderWithQuery(<ConnectedLine />)
    const cta = await screen.findByTestId('connect-telemetry-cta')
    expect(cta).toHaveTextContent(CONNECT_TELEMETRY_CTA)
    expect(cta).toHaveAttribute('href', '/tools#telemetry-datasources')
  })

  it('hides telemetry CTA when telemetry is switched off on the install', async () => {
    api.getDashboardSources.mockResolvedValue({ apps: [], datasources: [], telemetry_enabled: false })
    renderWithQuery(<ConnectedLine />)
    await screen.findByTestId('connected-line')
    expect(screen.queryByTestId('connect-telemetry-cta')).toBeNull()
  })

  it('includes telemetry datasource ideas in exampleChips', () => {
    const chips = exampleChips(
      null,
      [],
      [{ app: 'SHOP', label: 'Shop' }],
      [{ connection_id: 'ds-1', name: 'Cluster Prometheus', engine: 'prometheus', name_label: 'Cluster Prometheus (prometheus)' }],
    )
    expect(chips.sentences).toContain(newIdeaFromDatasource('Cluster Prometheus'))
  })
})
