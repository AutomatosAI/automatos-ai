/**
 * PRD-309 Wave 2 — `/tools` TelemetryDatasourcesSection & MCP Credential Picker tests.
 */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const dsApi = vi.hoisted(() => ({
  list: vi.fn(),
  clusterDefaults: vi.fn(),
  create: vi.fn(),
  update: vi.fn(),
  del: vi.fn(),
  test: vi.fn(),
}))

const credApi = vi.hoisted(() => ({
  list: vi.fn(),
  types: vi.fn(),
  create: vi.fn(),
}))

const toastError = vi.hoisted(() => vi.fn())
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { success: vi.fn(), error: toastError }) }))

vi.mock('@/lib/api/datasources', () => ({
  listTelemetryDatasources: dsApi.list,
  getClusterProxyDefaults: dsApi.clusterDefaults,
  createTelemetryDatasource: dsApi.create,
  updateTelemetryDatasource: dsApi.update,
  deleteTelemetryDatasource: dsApi.del,
  testTelemetryDatasource: dsApi.test,
}))

vi.mock('@/lib/api/credentials', () => ({
  listCredentials: credApi.list,
  listCredentialTypes: credApi.types,
  createCredential: credApi.create,
  updateCredential: vi.fn(),
  deleteCredential: vi.fn(),
}))
// Saving goes through useStepUp (`useCredentialRequests`); credential-create-step-up.test.tsx proves the prompt.
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))

vi.mock('@/hooks/use-workspace', () => ({
  useWorkspace: () => ({ workspaceId: '11111111-1111-1111-1111-111111111111', loading: false, error: null }),
}))

import { TelemetryDatasourcesSection } from '../telemetry-datasources-section'
import { ADD_DATASOURCE } from '../developer-copy'
import { McpServerForm } from '../mcp-server-form'
import { useTelemetryDatasources } from '../use-telemetry-datasources'
import { drawWithQueries } from './draw-with-queries'
import { OPEN } from './open-block'

/** The block, open, with its state from the hook the page uses, for someone who may add a datasource. */
function DatasourcesBlock() {
  const state = useTelemetryDatasources()
  return <TelemetryDatasourcesSection state={state} opening={OPEN} onAdd={state.openAddForm} />
}

describe('TelemetryDatasourcesSection (PRD-309 Wave 2)', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    dsApi.clusterDefaults.mockResolvedValue({
      available: false,
      engine: 'prometheus',
      base_url: null,
      tenant_label: null,
      allowed_tenant_values: [],
    })
    credApi.list.mockResolvedValue([
      {
        id: 42,
        name: 'AWS Prom Token',
        source_kind: 'aws_secrets_manager',
      },
    ])
  })

  afterEach(() => {
    cleanup()
  })

  it('shows 1-click Cluster Prometheus card when cluster-defaults is available and connects with cluster_proxy', async () => {
    dsApi.list.mockResolvedValue([])
    dsApi.clusterDefaults.mockResolvedValue({
      available: true,
      engine: 'prometheus',
      base_url: 'http://telemetry-proxy.automatos.svc:8090',
      tenant_label: 'namespace',
      allowed_tenant_values: ['automatos', 'payments'],
    })
    dsApi.create.mockResolvedValue({ id: 'ds-cluster' })

    drawWithQueries(<DatasourcesBlock />)

    const quickCard = await screen.findByTestId('cluster-prometheus-quick-connect')
    expect(quickCard).toBeInTheDocument()

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Connect Cluster Prometheus' }))
    })

    await waitFor(() =>
      expect(dsApi.create).toHaveBeenCalledWith({
        name: 'Cluster Prometheus',
        engine: 'prometheus',
        base_url: 'http://telemetry-proxy.automatos.svc:8090',
        auth_mode: 'cluster_proxy',
        tenant_label: 'namespace',
        tenant_values: ['automatos', 'payments'],
        is_enabled: true,
      }),
    )
  })

  it('adds a datasource bound to a Credential Store external vault entry and runs Test Connection', async () => {
    dsApi.list.mockResolvedValueOnce([]).mockResolvedValueOnce([
      {
        id: 'ds-1',
        workspace_id: '11111111-1111-1111-1111-111111111111',
        name: 'Prod Prom',
        engine: 'prometheus',
        base_url: 'https://prom.example.com',
        auth_mode: 'bearer',
        credential_id: 42,
        credential_name: 'AWS Prom Token',
        credential_source_kind: 'aws_secrets_manager',
        has_credential: true,
        tenant_label: 'namespace',
        tenant_values: ['prod'],
        min_interval_seconds: null,
        is_enabled: true,
        allow_agent_read: false,
        created_at: null,
        updated_at: null,
      },
    ])
    dsApi.create.mockResolvedValue({ id: 'ds-1' })
    dsApi.test.mockResolvedValue({
      ok: true,
      engine: 'prometheus',
      metric_count: 14,
      label_count: 6,
      values_hidden: true,
      took_ms: 82,
      error: null,
    })

    drawWithQueries(<DatasourcesBlock />)
    fireEvent.click(await screen.findByRole('button', { name: ADD_DATASOURCE }))

    fireEvent.change(screen.getByPlaceholderText('e.g. Prod Prometheus'), { target: { value: 'Prod Prom' } })
    fireEvent.change(screen.getByPlaceholderText('https://prometheus.internal.corp'), {
      target: { value: 'https://prom.example.com' },
    })
    await screen.findByRole('option', { name: /AWS Prom Token/ })
    fireEvent.change(screen.getByLabelText('Credential'), { target: { value: '42' } })
    fireEvent.change(screen.getByPlaceholderText('automatos, payments'), { target: { value: 'prod' } })

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Connect Datasource' }))
    })

    await waitFor(() =>
      expect(dsApi.create).toHaveBeenCalledWith(
        expect.objectContaining({
          name: 'Prod Prom',
          engine: 'prometheus',
          auth_mode: 'bearer',
          credential_id: 42,
          tenant_values: ['prod'],
        }),
      ),
    )

    const credLink = await screen.findByRole('link', { name: /AWS Prom Token \(AWS Vault\)/ })
    expect(credLink).toHaveAttribute('href', '/settings/credentials?open=42')

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Test Connection' }))
    })
    expect(await screen.findByRole('status')).toHaveTextContent(/14 metrics/)
  })

  describe('Delete', () => {
    const CLUSTER_PROM = {
      id: 'ds-9',
      workspace_id: '11111111-1111-1111-1111-111111111111',
      name: 'Cluster Prom',
      engine: 'prometheus',
      base_url: 'http://telemetry-proxy.automatos.svc:8090',
      auth_mode: 'cluster_proxy',
      credential_id: null,
      credential_name: null,
      credential_source_kind: null,
      has_credential: true,
      tenant_label: 'namespace',
      tenant_values: ['automatos'],
      min_interval_seconds: null,
      is_enabled: true,
      allow_agent_read: false,
      created_at: null,
      updated_at: null,
    }

    /** The question the row's Delete asks, by the datasource's name. */
    async function askToDelete(): Promise<HTMLElement> {
      dsApi.list.mockResolvedValue([CLUSTER_PROM])
      drawWithQueries(<DatasourcesBlock />)
      fireEvent.click(await screen.findByRole('button', { name: 'Delete Cluster Prom' }))
      return screen.findByRole('alertdialog', { name: 'Delete the datasource Cluster Prom?' })
    }

    const press = (name: string) => fireEvent.click(within(screen.getByRole('alertdialog')).getByRole('button', { name }))

    it('asks first, by name, and Cancel deletes nothing', async () => {
      const question = await askToDelete()
      expect(question).toHaveTextContent('If a dashboard reads it, you are asked again first.')
      press('Cancel')

      await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
      expect(dsApi.del).not.toHaveBeenCalled()
    })

    it('deletes it once confirmed, closes and says so', async () => {
      dsApi.del.mockResolvedValue({ deleted: true, id: 'ds-9', affected_feeds: 0 })
      await askToDelete()
      press('Delete')

      await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
      expect(dsApi.del).toHaveBeenCalledWith('ds-9', undefined)
      expect(screen.getByRole('status')).toHaveTextContent('Removed datasource "Cluster Prom".')
    })

    it('asks again with the dashboards that read it (409), and sends force=true on that yes', async () => {
      const inUse = Object.assign(new Error('Conflict'), {
        status: 409,
        body: {
          detail: {
            message: 'Telemetry datasource is referenced by 1 dashboard(s)',
            dependent_dashboards: [{ id: 'dash-1', title: 'Cluster Health' }],
          },
        },
      })
      dsApi.del.mockRejectedValueOnce(inUse).mockResolvedValueOnce({ deleted: true, id: 'ds-9', affected_feeds: 1 })
      await askToDelete()
      press('Delete')

      const list = await screen.findByTestId('datasource-delete-conflict')
      expect(within(list).getByText('Cluster Health')).toBeInTheDocument()
      expect(screen.getByRole('alertdialog', { name: 'Delete the datasource Cluster Prom? 1 dashboard uses it' })).toBeInTheDocument()
      expect(toastError).not.toHaveBeenCalled()

      await waitFor(() => expect(screen.getByRole('button', { name: 'Delete' })).toBeEnabled())
      press('Delete')
      await waitFor(() => expect(dsApi.del).toHaveBeenLastCalledWith('ds-9', { force: true }))
      await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    })

    it('Cancel on the second question deletes nothing', async () => {
      dsApi.del.mockRejectedValueOnce(
        Object.assign(new Error('Conflict'), {
          status: 409,
          body: { detail: { message: 'in use', dependent_dashboards: [{ id: 'dash-1', title: 'Cluster Health' }] } },
        }),
      )
      await askToDelete()
      press('Delete')
      await screen.findByTestId('datasource-delete-conflict')
      await waitFor(() => expect(screen.getByRole('button', { name: 'Cancel' })).toBeEnabled())
      press('Cancel')

      await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
      expect(dsApi.del).toHaveBeenCalledTimes(1)
    })

    it('stays open and says why when the server refuses', async () => {
      dsApi.del.mockRejectedValue(Object.assign(new Error('Only a manager may do that.'), { status: 403, body: {} }))
      await askToDelete()
      press('Delete')

      await waitFor(() => expect(toastError).toHaveBeenCalledWith('Only a manager may do that.'))
      await waitFor(() => expect(screen.getByRole('button', { name: 'Delete' })).toBeEnabled())
      expect(screen.getByRole('alertdialog')).toBeInTheDocument()
    })
  })

  it('groups recommended telemetry credentials separately from unrelated credentials in the picker', async () => {
    dsApi.list.mockResolvedValue([])
    credApi.list.mockResolvedValue([
      {
        id: 10,
        name: 'Git Repo Token',
        credential_type_name: 'githubApi',
        credential_type_display_name: 'GitHub API',
        source_kind: 'internal_encrypted',
      },
      {
        id: 42,
        name: 'Prom Bearer',
        credential_type_name: 'telemetry_bearer_token',
        credential_type_display_name: 'Telemetry Bearer Token',
        source_kind: 'internal_encrypted',
      },
    ])

    drawWithQueries(<DatasourcesBlock />)
    fireEvent.click(await screen.findByRole('button', { name: ADD_DATASOURCE }))

    await screen.findByText('Prom Bearer — Telemetry Bearer Token (Encrypted)')
    const select = screen.getByLabelText('Credential')
    const groups = Array.from(select.querySelectorAll('optgroup')).map((g) => g.getAttribute('label'))
    expect(groups).toEqual(['Recommended telemetry credentials', 'Other credentials'])
  })

  it('sends allow_agent_read when toggled in the datasource form and shows D7 badge on cards (PRD-311)', async () => {
    dsApi.list.mockResolvedValueOnce([
      {
        id: 'ds-d7',
        workspace_id: '11111111-1111-1111-1111-111111111111',
        name: 'Enterprise Prom',
        engine: 'prometheus',
        base_url: 'https://prom.corp',
        auth_mode: 'none',
        credential_id: null,
        credential_name: null,
        credential_source_kind: null,
        has_credential: false,
        tenant_label: 'namespace',
        tenant_values: ['payments'],
        min_interval_seconds: null,
        is_enabled: true,
        allow_agent_read: false,
        created_at: null,
        updated_at: null,
      },
    ])
    dsApi.update.mockResolvedValue({ id: 'ds-d7', allow_agent_read: true })

    drawWithQueries(<DatasourcesBlock />)
    expect(await screen.findByText('Dashboards & alerts only (D7)')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Edit Enterprise Prom' }))
    const checkbox = screen.getByLabelText(/Allow agents to read query values in chat/i)
    expect(checkbox).not.toBeChecked()
    fireEvent.click(checkbox)

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Save Datasource' }))
    })
    await waitFor(() =>
      expect(dsApi.update).toHaveBeenCalledWith(
        'ds-d7',
        expect.objectContaining({ allow_agent_read: true }),
      ),
    )
  })

  it('McpServerForm renders Credential Store picker with external vault badges', () => {
    const onCredChange = vi.fn()
    render(
      <McpServerForm
        slug="github"
        displayName="GitHub MCP"
        endpointUrl="https://mcp.example.com"
        credentialId={null}
        credentials={[
          { id: 7, name: 'GH Vault Token', source_kind: 'aws_secrets_manager' } as never,
        ]}
        allowToolsInput=""
        agentsInput=""
        trustHints={false}
        readOnlyTools={[]}
        busy={false}
        onSlugChange={vi.fn()}
        onDisplayNameChange={vi.fn()}
        onEndpointUrlChange={vi.fn()}
        onCredentialIdChange={onCredChange}
        onAllowToolsChange={vi.fn()}
        onAgentsChange={vi.fn()}
        onTrustHintsChange={vi.fn()}
        onReadOnlyToolsChange={vi.fn()}
        onSave={vi.fn()}
      />,
    )
    const select = screen.getByLabelText('MCP Server Credential')
    fireEvent.change(select, { target: { value: '7' } })
    expect(onCredChange).toHaveBeenCalledWith(7)
    expect(screen.getByText('GH Vault Token (AWS Vault)')).toBeInTheDocument()
  })
})
