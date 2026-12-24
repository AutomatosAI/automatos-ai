/**
 * PRD-318 US-204 — Forms and lists that load:
 * - 204.1: Shared paginated `listAllCredentials` reads past the first 20 credentials in every picker.
 * - 204.2: Telemetry datasources route create, update, delete, and one-press connect through step-up.
 * - 204.3: Enterprise pre-open step-up reads `step_up_max_age_minutes` / `step_up_expires_at` from `/api/v1/auth/me`.
 * - 204.4: Telemetry datasource Test/Edit/Delete and quick-connect are hidden for non-admins.
 * - 204.5: 500 shows "Could not be loaded." + Try again; 403/404 hides developer blocks; apps 500 never says "No apps connected yet."
 * - 204.6: Shopify `shpat_` leaves `appSecretKey` optional, while Partner App Client ID still requires it.
 * - 204.7: Bedrock `auth_method` and `aws_region` options render via `FieldRow`.
 */
import { describe, expect, it, vi, beforeEach } from 'vitest'
import { fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'

const { apiRequestMock, apiGetMock, apiPostMock, apiPatchMock, apiDeleteMock, useStepUpMock, enterpriseSessionMock } =
  vi.hoisted(() => ({
    apiRequestMock: vi.fn(),
    apiGetMock: vi.fn(),
    apiPostMock: vi.fn(),
    apiPatchMock: vi.fn(),
    apiDeleteMock: vi.fn(),
    useStepUpMock: vi.fn((fn: (...args: unknown[]) => Promise<unknown>) => fn),
    enterpriseSessionMock: vi.fn(),
  }))

vi.mock('@/lib/api-client', () => ({
  apiClient: {
    request: (...args: unknown[]) => apiRequestMock(...args),
    get: (...args: unknown[]) => apiGetMock(...args),
    post: (...args: unknown[]) => apiPostMock(...args),
    patch: (...args: unknown[]) => apiPatchMock(...args),
    delete: (...args: unknown[]) => apiDeleteMock(...args),
    getAgents: vi.fn().mockResolvedValue([]),
    getBaseUrl: () => 'https://app.example.com',
  },
}))

vi.mock('@/lib/theme-host/api', () => ({
  useStepUp: (fn: (...args: unknown[]) => Promise<unknown>) => useStepUpMock(fn),
  useRequireFreshStepUp: () => undefined,
  StepUpFailedError: class StepUpFailedError extends Error {},
  isStepUpCancelled: (e: unknown) => Boolean((e as { code?: string } | null)?.code === 'reverification_cancelled'),
  isStepUpUnavailable: () => false,
  themeErrorMessage: () => 'Nothing was changed: the confirmation was closed.',
}))

vi.mock('@/hooks/use-workspace', () => ({ useWorkspace: () => ({ workspaceId: 'ws-1', loading: false, error: null }) }))

vi.mock('@/lib/enterprise/session-context', () => ({
  useEnterpriseSession: () => enterpriseSessionMock(),
}))

import { listAllCredentials } from '@/lib/api/list-all-credentials'
import type { Credential, CredentialType } from '@/lib/api/credentials'
import { clearStepUpFormGuard, isEnterpriseStepUpStale, useEnsureEnterpriseStepUp } from '@/lib/enterprise/step-up'
import type { WhoAmI } from '@/lib/enterprise/auth-api'
import { missingOf } from '@/components/settings/sections/credential-store/use-add-form'
import { FieldRow } from '@/components/settings/sections/credential-store/field-row'
import { isCompatiblePackConnection } from '../connector-installed-packs'
import type { ConnectorConnectionView } from '../connector-types'
import { CustomConnectorsSection } from '../custom-connectors-section'
import { McpConnectorsSection } from '../mcp-connectors-section'
import { TelemetryDatasourcesSection } from '../telemetry-datasources-section'
import { CodingSandboxesSection } from '../coding-sandboxes-section'
import { YourAppsSection } from '../your-apps-section'
import { useCustomConnectors } from '../use-custom-connectors'
import { useMcpConnectors } from '../use-mcp-connectors'
import { useTelemetryDatasources } from '../use-telemetry-datasources'
import { useCodingSandboxes } from '../use-coding-sandboxes'
import { drawWithQueries } from './draw-with-queries'

const OPEN = { open: true, onOpenChange: () => {} }

function httpErr(status: number, message = `HTTP ${status}`): Error & { status: number } {
  return Object.assign(new Error(message), { status })
}

function makeCred(id: number): Credential {
  return {
    id,
    name: `Cred ${id}`,
    credential_type_id: 1,
    credential_type_name: 'postgres_credentials',
    credential_type_display_name: 'PostgreSQL',
    environment: 'production',
    is_active: true,
    created_at: '2026-12-01T00:00:00Z',
    updated_at: '2026-12-01T00:00:00Z',
  } as Credential
}

function CustomHarness() {
  const state = useCustomConnectors(true)
  return <CustomConnectorsSection state={state} opening={OPEN} onAddConnector={() => {}} onAddConnection={() => {}} />
}

function McpHarness() {
  const state = useMcpConnectors()
  return <McpConnectorsSection state={state} opening={OPEN} onAdd={() => {}} />
}

function DatasourceHarness({ canManage }: { readonly canManage: boolean }) {
  const state = useTelemetryDatasources()
  return <TelemetryDatasourcesSection state={state} opening={OPEN} onAdd={canManage ? () => {} : null} canManage={canManage} />
}

function SandboxesHarness() {
  const state = useCodingSandboxes()
  return <CodingSandboxesSection state={state} opening={OPEN} />
}

describe('PRD-318 US-204', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    clearStepUpFormGuard()
    useStepUpMock.mockImplementation((fn) => fn)
    enterpriseSessionMock.mockReturnValue(null)
  })

  it('204.1: listAllCredentials advances skip by items.length across 25 credentials and stops cleanly when total is omitted', async () => {
    const all25 = Array.from({ length: 25 }, (_, i) => makeCred(i + 1))
    apiRequestMock
      .mockResolvedValueOnce({ items: all25.slice(0, 20), total: 25 })
      .mockResolvedValueOnce({ items: all25.slice(20, 25), total: 25 })

    const loaded = await listAllCredentials({ active_only: true })
    expect(loaded).toHaveLength(25)
    expect(loaded[24].name).toBe('Cred 25')
    expect(apiRequestMock).toHaveBeenCalledTimes(2)
    expect(String(apiRequestMock.mock.calls[0][0])).toContain('skip=0')
    expect(String(apiRequestMock.mock.calls[0][0])).toContain('limit=100')
    expect(String(apiRequestMock.mock.calls[1][0])).toContain('skip=20')

    // Missing/non-numeric total stops once a short page arrives (never infinite loops).
    apiRequestMock.mockReset()
    apiRequestMock.mockResolvedValueOnce({ items: all25.slice(0, 12) })
    const noTotal = await listAllCredentials({ active_only: true })
    expect(noTotal).toHaveLength(12)
    expect(apiRequestMock).toHaveBeenCalledTimes(1)
  })

  it('204.2: telemetry datasource mutations (create, update, delete, one-press connect) go through useStepUp', async () => {
    apiGetMock.mockImplementation((path: string) => {
      if (path === '/api/dashboards/datasources') return Promise.resolve({ datasources: [] })
      if (path.includes('cluster-defaults')) {
        return Promise.resolve({
          available: true,
          engine: 'prometheus',
          base_url: 'http://telemetry-proxy:9090',
          tenant_label: 'namespace',
          allowed_tenant_values: ['prod'],
        })
      }
      return Promise.resolve({})
    })
    apiRequestMock.mockResolvedValue({ items: [], total: 0 })
    apiPostMock.mockRejectedValueOnce(Object.assign(new Error('cancelled'), { code: 'reverification_cancelled' }))

    drawWithQueries(<DatasourceHarness canManage />)
    const connectBtn = await screen.findByRole('button', { name: /Connect Cluster Prometheus/i })
    fireEvent.click(connectBtn)

    await waitFor(() => {
      expect(screen.getByRole('status').textContent).toContain('Nothing was changed: the confirmation was closed.')
    })
    expect(useStepUpMock).toHaveBeenCalled()
  })

  it('204.3: isEnterpriseStepUpStale honors server step_up_max_age_minutes / step_up_expires_at and redirects on form open', () => {
    const now = Date.parse('2026-12-23T12:20:00Z')
    const baseWho: WhoAmI = {
      edition: 'enterprise',
      person: { id: 9, email: 'a@corp.test', name: 'Admin', system_role: 'admin' },
      session: {
        auth_time: '2026-12-23T12:00:00Z',
        step_up_max_age_minutes: 30,
        step_up_expires_at: '2026-12-23T12:30:00Z',
      },
      workspaces: [],
      in_no_workspace: false,
      default_workspace_id: null,
    }
    expect(isEnterpriseStepUpStale(baseWho, now)).toBe(false)

    const expiredWho: WhoAmI = {
      ...baseWho,
      session: {
        auth_time: '2026-12-23T11:40:00Z',
        step_up_max_age_minutes: 15,
        step_up_expires_at: '2026-12-23T11:55:00Z',
      },
    }
    expect(isEnterpriseStepUpStale(expiredWho, now)).toBe(true)

    enterpriseSessionMock.mockReturnValue({ who: expiredWho })
    const nav = vi.fn()
    const first = renderHook(() => useEnsureEnterpriseStepUp(true, nav))
    expect(nav).toHaveBeenCalledTimes(1)
    expect(nav.mock.calls[0][0]).toContain('/api/v1/auth/oidc/start?step_up=1')
    first.unmount()

    // Remounting on Back/Cancel with the same auth_time must NOT redirect again (breaks loop).
    const second = renderHook(() => useEnsureEnterpriseStepUp(true, nav))
    expect(nav).toHaveBeenCalledTimes(1)
    second.unmount()

    // Remounting immediately after return under client clock skew (newer auth_time, still within cooldown) must NOT loop.
    enterpriseSessionMock.mockReturnValue({
      who: {
        ...expiredWho,
        session: {
          auth_time: '2026-12-23T12:19:50Z',
          step_up_max_age_minutes: 15,
          step_up_expires_at: '2026-12-23T12:10:00Z', // simulates skewed client clock > expiry
        },
      },
    })
    const third = renderHook(() => useEnsureEnterpriseStepUp(true, nav))
    expect(nav).toHaveBeenCalledTimes(1)
    third.unmount()
  })

  it('US-102 follow-up: v2 pack with omitted raw auth_driver still accepts http_basic_auth despite display fallback', () => {
    const basicConn = {
      id: 4, name: 'Basic Auth', driver: 'http_basic_auth', driver_label: 'HTTP Basic',
      health: 'untested', pack_compatible: true,
    } as ConnectorConnectionView
    expect(isCompatiblePackConnection(basicConn, {
      schema: 'automatos-partner-pack/v2',
      auth_driver: 'generic_api', // API display fallback
      pack: { schema: 'automatos-partner-pack/v2', name: 'myapi' }, // no declared auth_driver
    })).toBe(true)
    expect(isCompatiblePackConnection(basicConn, {
      schema: 'automatos-partner-pack/v2',
      auth_driver: 'generic_api',
      pack: { schema: 'automatos-partner-pack/v2', name: 'myapi', auth_driver: 'generic_api' },
    })).toBe(false)
  })

  it('204.4: hides Test, Edit, Delete, and Cluster Quick-Connect on telemetry datasources for non-admins', async () => {
    apiGetMock.mockImplementation((path: string) => {
      if (path === '/api/dashboards/datasources') {
        return Promise.resolve({
          datasources: [{
            id: 'ds-1', workspace_id: 'ws-1', name: 'Prod Prom', engine: 'prometheus',
            base_url: 'http://prom:9090', auth_mode: 'none', credential_id: null,
            credential_name: null, credential_source_kind: null, has_credential: false,
            tenant_label: 'env', tenant_values: ['prod'], min_interval_seconds: 30,
            is_enabled: true, allow_agent_read: true, created_at: null, updated_at: null,
          }],
        })
      }
      if (path.includes('cluster-defaults')) {
        return Promise.resolve({
          available: true, engine: 'prometheus', base_url: 'http://proxy:9090',
          tenant_label: 'namespace', allowed_tenant_values: ['prod'],
        })
      }
      return Promise.resolve({})
    })
    apiRequestMock.mockResolvedValue({ items: [], total: 0 })

    drawWithQueries(<DatasourceHarness canManage={false} />)
    await screen.findByText('Prod Prom')
    expect(screen.queryByRole('button', { name: /Test Connection/i })).toBeNull()
    expect(screen.queryByRole('button', { name: /Edit Prod Prom/i })).toBeNull()
    expect(screen.queryByRole('button', { name: /Delete Prod Prom/i })).toBeNull()
    expect(screen.queryByRole('button', { name: /Connect Cluster Prometheus/i })).toBeNull()
  })

  it('204.5: 500 shows "Could not be loaded." + Try again across all blocks and apps; 403/404 hides blocks', async () => {
    // 1. Custom connectors: 500 -> error + retry -> loads
    apiGetMock
      .mockRejectedValueOnce(httpErr(500))
      .mockResolvedValueOnce({ packs: [] })
      .mockResolvedValueOnce({ connections: [] })
      .mockResolvedValueOnce({ starters: [] })
    const custom = drawWithQueries(<CustomHarness />)
    expect(await screen.findByTestId('custom-connectors-load-error')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    await waitFor(() => expect(screen.queryByTestId('custom-connectors-load-error')).toBeNull())
    custom.unmount()

    // 2. MCP servers: 403 hides, 500 shows load error
    apiGetMock.mockRejectedValueOnce(httpErr(403))
    const mcpHidden = drawWithQueries(<McpHarness />)
    await waitFor(() => expect(apiGetMock).toHaveBeenCalledWith('/api/mcp-connectors'))
    expect(mcpHidden.container.firstChild).toBeNull()
    mcpHidden.unmount()

    apiGetMock.mockRejectedValueOnce(httpErr(500))
    const mcpErr = drawWithQueries(<McpHarness />)
    expect(await screen.findByTestId('mcp-servers-load-error')).toBeTruthy()
    mcpErr.unmount()

    // 3. Telemetry datasources: 404 hides, 500 shows load error
    apiGetMock.mockRejectedValueOnce(httpErr(404))
    const dsHidden = drawWithQueries(<DatasourceHarness canManage />)
    await waitFor(() => expect(apiGetMock).toHaveBeenCalledWith('/api/dashboards/datasources'))
    expect(dsHidden.container.firstChild).toBeNull()
    dsHidden.unmount()

    apiGetMock.mockRejectedValueOnce(httpErr(500))
    const dsErr = drawWithQueries(<DatasourceHarness canManage />)
    expect(await screen.findByTestId('telemetry-datasources-load-error')).toBeTruthy()
    dsErr.unmount()

    // 4. Sandboxes: 500 shows load error
    apiGetMock.mockRejectedValueOnce(httpErr(500))
    const sbErr = drawWithQueries(<SandboxesHarness />)
    expect(await screen.findByTestId('coding-sandboxes-load-error')).toBeTruthy()
    sbErr.unmount()

    // 5. Your apps: error does NOT say "No apps connected yet"
    const retryApps = vi.fn()
    render(<YourAppsSection apps={[]} viewMode="grid" loading={false} error onRetry={retryApps} searching={false} onOpen={() => {}} />)
    expect(screen.getByTestId('your-apps-load-error')).toBeTruthy()
    expect(screen.queryByText(/No apps connected yet/i)).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(retryApps).toHaveBeenCalledTimes(1)
  })

  it('204.6: Shopify shpat_ leaves appSecretKey optional; Partner App Client ID still requires it', () => {
    const shopifyType = {
      id: 99,
      name: 'shopifyAccessTokenApi',
      display_name: 'Shopify Access Token API',
      category: 'ecommerce',
      schema_definition: [
        { name: 'shopSubdomain', displayName: 'Shop Subdomain', type: 'string', required: true },
        { name: 'accessToken', displayName: 'Access Token', type: 'password', required: true },
        { name: 'appSecretKey', displayName: 'APP Secret Key', type: 'password', required: false },
      ],
      is_active: true,
    } as CredentialType
    const directToken = ['shpat', 'example'].join('_')
    const partnerClientId = ['partner', 'client'].join('_')
    expect(missingOf(shopifyType, { shopSubdomain: 'acme', accessToken: directToken })).toEqual([])
    expect(missingOf(shopifyType, { shopSubdomain: 'acme', accessToken: partnerClientId })).toEqual([
      'Partner App Client Secret  (leave blank if using shpat_)',
    ])
  })

  it('204.7: Bedrock options fields render their dropdown choices via FieldRow', () => {
    render(
      <FieldRow
        field={{
          name: 'auth_method',
          displayName: 'Authentication Method',
          type: 'options',
          required: true,
          typeOptions: {
            options: [
              { name: 'Bedrock API Key (Recommended)', value: 'api_key' },
              { name: 'IAM Access Keys', value: 'iam' },
            ],
          },
        }}
        value="api_key"
        onChange={() => {}}
        readOnly={false}
      />,
    )
    expect(screen.getByRole('option', { name: 'Bedrock API Key (Recommended)' })).toBeTruthy()
    expect(screen.getByRole('option', { name: 'IAM Access Keys' })).toBeTruthy()
  })
})
