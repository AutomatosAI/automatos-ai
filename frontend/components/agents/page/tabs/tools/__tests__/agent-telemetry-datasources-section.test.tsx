/**
 * PRD-311 Wave 1 — AgentTelemetryDatasourcesSection unit tests.
 */
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { TelemetryDatasource } from '@/lib/api/datasources'

const state = vi.hoisted(() => ({
  rows: [] as TelemetryDatasource[],
  canManage: true,
  isLoading: false,
  isError: false,
  isUnavailable: false,
}))

vi.mock('@/hooks/use-telemetry-datasources-catalog', () => ({
  useTelemetryDatasourcesCatalog: () => ({
    data: state.rows,
    canManage: state.canManage,
    isLoading: state.isLoading,
    isError: state.isError,
    isUnavailable: state.isUnavailable,
  }),
}))

import { AgentTelemetryDatasourcesSection } from '../agent-telemetry-datasources-section'
import {
  TELEMETRY_DS_AUTO_NOTE,
  TELEMETRY_DS_DISABLED_BADGE,
  TELEMETRY_DS_EMPTY,
  TELEMETRY_DS_LIMIT,
  TELEMETRY_DS_MANAGE_NOTE,
  TELEMETRY_DS_UNAVAILABLE_BADGE,
  telemetryDsLimitNote,
} from '../tools-copy'

function dsOf(overrides: Partial<TelemetryDatasource> & { id: string; name: string }): TelemetryDatasource {
  return {
    workspace_id: 'ws-1',
    engine: 'prometheus',
    base_url: 'http://prom.internal:9090',
    auth_mode: 'none',
    credential_id: null,
    credential_name: null,
    credential_source_kind: null,
    has_credential: false,
    tenant_label: 'namespace',
    tenant_values: ['payments'],
    min_interval_seconds: null,
    is_enabled: true,
    allow_agent_read: true,
    created_at: null,
    updated_at: null,
    ...overrides,
  }
}

/** Open, so its rows can be read and pressed. */
const OPEN = { open: true, onOpenChange: () => undefined }
const CLOSED = { open: false, onOpenChange: () => undefined }

beforeEach(() => {
  state.rows = [
    dsOf({ id: 'ds-prom', name: 'Cluster Prometheus', allow_agent_read: true }),
    dsOf({ id: 'ds-loki', name: 'Cluster Loki', engine: 'loki', allow_agent_read: false }),
    dsOf({ id: 'ds-off', name: 'Staging Prom', is_enabled: false, allow_agent_read: false }),
  ]
  state.canManage = true
  state.isLoading = false
  state.isError = false
  state.isUnavailable = false
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe('AgentTelemetryDatasourcesSection', () => {
  it('lists enabled datasources with allow_agent_read badges and lets managers toggle them', () => {
    const onChange = vi.fn()
    render(<AgentTelemetryDatasourcesSection opening={OPEN} selectedIds={[]} onChange={onChange} readOnly={false} />)
    expect(screen.getByTestId('agent-telemetry-ds-ds-prom')).toBeInTheDocument()
    expect(screen.getByTestId('agent-telemetry-ds-ds-loki')).toBeInTheDocument()
    expect(screen.queryByTestId('agent-telemetry-ds-ds-off')).toBeNull()
    expect(screen.getByText('Agent Q&A on')).toBeInTheDocument()
    expect(screen.getByText('Dashboards only (D7)')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('checkbox', { name: 'Cluster Prometheus' }))
    expect(onChange).toHaveBeenCalledWith(['ds-prom'])
  })

  it('keeps previously granted disabled or deleted datasources visible so they can be unchecked', () => {
    const onChange = vi.fn()
    render(
      <AgentTelemetryDatasourcesSection
        opening={OPEN}
        selectedIds={['ds-off', 'ds-deleted']}
        onChange={onChange}
        readOnly={false}
      />,
    )
    expect(screen.getByText(TELEMETRY_DS_DISABLED_BADGE)).toBeInTheDocument()
    expect(screen.getByText(TELEMETRY_DS_UNAVAILABLE_BADGE)).toBeInTheDocument()

    fireEvent.click(screen.getByRole('checkbox', { name: 'Staging Prom' }))
    expect(onChange).toHaveBeenCalledWith(['ds-deleted'])
  })

  it('disables granting new datasources for editors without workspace:manage while allowing removal', () => {
    state.canManage = false
    const onChange = vi.fn()
    render(<AgentTelemetryDatasourcesSection opening={OPEN} selectedIds={['ds-prom']} onChange={onChange} readOnly={false} />)
    expect(screen.getByTestId('agent-telemetry-ds-manage-note')).toHaveTextContent(TELEMETRY_DS_MANAGE_NOTE)
    expect(screen.getByRole('checkbox', { name: 'Cluster Loki' })).toBeDisabled()
    expect(screen.getByRole('checkbox', { name: 'Cluster Prometheus' })).not.toBeDisabled()

    fireEvent.click(screen.getByRole('checkbox', { name: 'Cluster Prometheus' }))
    expect(onChange).toHaveBeenCalledWith([])
  })

  it('stays completely read-only for viewers', () => {
    const onChange = vi.fn()
    render(<AgentTelemetryDatasourcesSection opening={OPEN} selectedIds={['ds-prom']} onChange={onChange} readOnly />)
    expect(screen.getByRole('checkbox', { name: 'Cluster Prometheus' })).toBeDisabled()
    expect(screen.getByRole('checkbox', { name: 'Cluster Loki' })).toBeDisabled()
  })

  it('enforces the 10-datasource cap and shows the limit note', () => {
    const ids = Array.from({ length: TELEMETRY_DS_LIMIT }, (_, i) => `ds-${i}`)
    state.rows = [
      ...ids.map((id) => dsOf({ id, name: id })),
      dsOf({ id: 'ds-extra', name: 'Extra Prom' }),
    ]
    render(<AgentTelemetryDatasourcesSection opening={OPEN} selectedIds={ids} onChange={vi.fn()} readOnly={false} />)
    expect(screen.getByTestId('agent-telemetry-ds-limit-note')).toHaveTextContent(
      telemetryDsLimitNote(TELEMETRY_DS_LIMIT),
    )
    expect(screen.getByRole('checkbox', { name: 'Extra Prom' })).toBeDisabled()
  })

  it('shows empty state and Auto note when isAuto is true', () => {
    state.rows = []
    render(<AgentTelemetryDatasourcesSection opening={OPEN} selectedIds={[]} onChange={vi.fn()} readOnly={false} isAuto />)
    expect(screen.getByTestId('agent-telemetry-ds-empty')).toHaveTextContent(TELEMETRY_DS_EMPTY)
    expect(screen.getByTestId('agent-telemetry-ds-auto-note')).toHaveTextContent(TELEMETRY_DS_AUTO_NOTE)
  })

  it('hides the section cleanly when dashboards/telemetry are unavailable (404 / off) and nothing is granted', () => {
    state.rows = []
    state.isUnavailable = true
    const { container } = render(<AgentTelemetryDatasourcesSection opening={OPEN} selectedIds={[]} onChange={vi.fn()} readOnly={false} />)
    expect(container.firstChild).toBeNull()
  })

  // PRD-315 6.4: closed, the card says what is on, and keeps its rows.
  it('says in a line how many datasources are on and which while it is closed', () => {
    render(<AgentTelemetryDatasourcesSection opening={CLOSED} selectedIds={['ds-prom']} onChange={vi.fn()} readOnly={false} />)
    expect(screen.getByTestId('card-summary')).toHaveTextContent('1 on of 2: Cluster Prometheus')
    expect(screen.getByTestId('agent-telemetry-ds-ds-prom')).not.toBeVisible()
    expect(screen.queryByTestId('unsaved-chip')).toBeNull()
  })
})
