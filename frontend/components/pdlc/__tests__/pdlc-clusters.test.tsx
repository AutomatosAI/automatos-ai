/**
 * PRD-326 Wave 2B (US-206) — Vitest unit tests for Studio Private Cluster Agents Panel:
 * - Cluster listing with status badges, key_id, allowed_namespaces, managed_secret_names
 * - "Connect Private Cluster" bootstrap token form + one-time Helm install snippet + Copy + no localStorage
 * - Per-cluster View Jobs (`GET .../jobs`), Rotate Keys (`POST .../rotate-keys`), and inline-confirmed Revoke (`POST .../revoke`)
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'

const api = vi.hoisted(() => ({
  get: vi.fn(),
  post: vi.fn(),
  put: vi.fn(),
  patch: vi.fn(),
  delete: vi.fn(),
}))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))

import type { PdlcClusterAgentRecord, PdlcClusterJobRecord } from '@/lib/api/pdlc-clusters'
import { PdlcClustersPanel } from '../pdlc-clusters-panel'

const CLUSTER_ID_1 = '11111111-1111-4111-8111-111111111111'
const CLUSTER_ID_2 = '22222222-2222-4222-8222-222222222222'
const CLUSTER_ID_NEW = '33333333-3333-4333-8333-333333333333'
const JOB_ID_1 = '44444444-4444-4444-8444-444444444444'

const CLUSTER_ONLINE: PdlcClusterAgentRecord = {
  id: CLUSTER_ID_1,
  name: 'Prod k3s East',
  cluster_slug: 'prod-k3s-east',
  allowed_namespaces: ['acme-dev', 'acme-stg', 'acme-prod'],
  managed_secret_names: ['automatos-managed-webhook'],
  sandbox_namespace: 'automatos-sandbox',
  key_id: 'kid-v1-east',
  status: 'online',
  agent_version: '0.2.1',
  last_heartbeat_at: '2026-12-30T15:00:00Z',
  capabilities: ['deploy', 'secret_sync'],
}

const CLUSTER_DEGRADED: PdlcClusterAgentRecord = {
  id: CLUSTER_ID_2,
  name: 'Staging EKS West',
  cluster_slug: 'stg-eks-west',
  allowed_namespaces: ['acme-stg'],
  managed_secret_names: ['automatos-managed-stg'],
  key_id: 'kid-v1-west',
  status: 'degraded',
  last_heartbeat_at: '2026-12-30T14:40:00Z',
}

const SAMPLE_JOB: PdlcClusterJobRecord = {
  id: JOB_ID_1,
  cluster_agent_id: CLUSTER_ID_1,
  job_type: 'deploy',
  target_namespace: 'acme-prod',
  key_id: 'kid-v1-east',
  status: 'succeeded',
  completed_at: '2026-12-30T14:58:00Z',
  envelope_purged: true,
}

beforeEach(() => {
  api.get.mockReset()
  api.post.mockReset()
  api.put.mockReset()
  api.patch.mockReset()
  api.delete.mockReset()
})

afterEach(cleanup)

describe('PdlcClustersPanel', () => {
  it('lists registered clusters with heartbeat status badges, key_id, namespaces, and managed secrets', async () => {
    api.get.mockResolvedValueOnce({ clusters: [CLUSTER_ONLINE, CLUSTER_DEGRADED] })

    render(<PdlcClustersPanel canManage />)

    expect(await screen.findByTestId(`cluster-row-${CLUSTER_ID_1}`)).toBeInTheDocument()
    expect(api.get).toHaveBeenCalledWith('/api/v1/pdlc/clusters')

    const row1 = screen.getByTestId(`cluster-row-${CLUSTER_ID_1}`)
    expect(row1.textContent).toContain('Prod k3s East')
    expect(row1.textContent).toContain('online')
    expect(row1.textContent).toContain('kid-v1-east')
    expect(row1.textContent).toContain('acme-dev, acme-stg, acme-prod')
    expect(row1.textContent).toContain('automatos-managed-webhook')

    const row2 = screen.getByTestId(`cluster-row-${CLUSTER_ID_2}`)
    expect(row2.textContent).toContain('Staging EKS West')
    expect(row2.textContent).toContain('degraded')
  })

  it('connects a private cluster, displays one-time Helm install command with copy button, and never writes token to localStorage', async () => {
    const bootstrapToken = 'ab_once_secret_token_xyz123'
    const helmCmd = `helm install automatos-agent oci://ghcr.io/automatosai/charts/automatos-cluster-agent --set auth.bootstrapToken=${bootstrapToken}`
    const createdCluster: PdlcClusterAgentRecord = {
      id: CLUSTER_ID_NEW,
      name: 'EU Private GKE',
      cluster_slug: 'eu-private-gke',
      allowed_namespaces: ['eu-dev', 'eu-prod'],
      managed_secret_names: ['automatos-managed-eu'],
      sandbox_namespace: 'automatos-sandbox',
      key_id: 'kid-pending',
      status: 'pending_registration',
    }
    const writeText = vi.fn().mockResolvedValue(undefined)
    Object.defineProperty(navigator, 'clipboard', {
      value: { writeText },
      configurable: true,
    })

    const setItemSpy = vi.fn()
    Object.defineProperty(window, 'localStorage', {
      value: { setItem: setItemSpy, getItem: vi.fn(), removeItem: vi.fn(), clear: vi.fn(), length: 0 },
      configurable: true,
    })

    api.get.mockResolvedValueOnce({ clusters: [] })
    api.post.mockResolvedValueOnce({
      cluster: createdCluster,
      bootstrap_token: bootstrapToken,
      expires_at: '2026-12-30T15:15:00Z',
      helm_install_command: helmCmd,
    })

    render(<PdlcClustersPanel canManage />)
    await waitFor(() => expect(screen.getByText('No private cluster agents connected')).toBeInTheDocument())

    fireEvent.click(screen.getByRole('button', { name: 'Connect Private Cluster' }))
    const form = screen.getByTestId('pdlc-cluster-bootstrap-form')

    fireEvent.change(within(form).getByLabelText('Cluster name'), { target: { value: 'EU Private GKE' } })
    fireEvent.change(within(form).getByLabelText('Cluster slug'), { target: { value: 'eu-private-gke' } })
    fireEvent.change(within(form).getByLabelText('Allowed namespaces'), { target: { value: 'eu-dev, eu-prod' } })
    fireEvent.change(within(form).getByLabelText('Managed secret names'), { target: { value: 'automatos-managed-eu' } })
    fireEvent.change(within(form).getByLabelText('Sandbox namespace'), { target: { value: 'automatos-sandbox' } })

    fireEvent.click(within(form).getByRole('button', { name: 'Generate Helm Install Command' }))

    await waitFor(() =>
      expect(api.post).toHaveBeenCalledWith('/api/v1/pdlc/clusters/bootstrap-token', {
        name: 'EU Private GKE',
        cluster_slug: 'eu-private-gke',
        allowed_namespaces: ['eu-dev', 'eu-prod'],
        managed_secret_names: ['automatos-managed-eu'],
        sandbox_namespace: 'automatos-sandbox',
      }),
    )

    const snippet = await screen.findByTestId('pdlc-cluster-helm-snippet')
    expect(snippet.textContent).toContain(helmCmd)
    expect(snippet.textContent).toContain('single-use')
    expect(snippet.textContent).toContain('15 minutes')
    expect(screen.getByTestId(`cluster-row-${CLUSTER_ID_NEW}`).textContent).toContain('pending registration')

    fireEvent.click(within(snippet).getByRole('button', { name: 'Copy command' }))
    await waitFor(() => expect(writeText).toHaveBeenCalledWith(helmCmd))

    // Security invariant: bootstrap token is never persisted in localStorage
    expect(setItemSpy).not.toHaveBeenCalled()
  })

  it('loads per-cluster jobs, rotates keys, and revokes only after inline confirmation (never window.confirm)', async () => {
    const confirmSpy = vi.spyOn(window, 'confirm')
    api.get
      .mockResolvedValueOnce({ clusters: [CLUSTER_ONLINE] })
      .mockResolvedValueOnce({ jobs: [SAMPLE_JOB] })
    api.post
      .mockResolvedValueOnce({
        cluster: { ...CLUSTER_ONLINE, key_id: 'kid-v1-east' },
        key_id: 'kid-v1-east',
        rotation_requested: true,
      })
      .mockResolvedValueOnce({
        cluster: { ...CLUSTER_ONLINE, key_id: 'kid-v1-east', status: 'revoked', revoked_at: '2026-12-30T15:10:00Z' },
      })

    render(<PdlcClustersPanel canManage />)
    const row = await screen.findByTestId(`cluster-row-${CLUSTER_ID_1}`)

    // View Jobs
    fireEvent.click(within(row).getByRole('button', { name: 'View Jobs' }))
    await waitFor(() =>
      expect(api.get).toHaveBeenCalledWith(`/api/v1/pdlc/clusters/${encodeURIComponent(CLUSTER_ID_1)}/jobs`),
    )
    const jobsBox = await screen.findByTestId(`cluster-jobs-${CLUSTER_ID_1}`)
    expect(jobsBox.textContent).toContain('deploy')
    expect(jobsBox.textContent).toContain('acme-prod')
    expect(jobsBox.textContent).toContain('envelope purged')

    // Rotate Keys (human-triggered rotation_requested signal)
    fireEvent.click(within(row).getByRole('button', { name: 'Rotate Keys' }))
    await waitFor(() =>
      expect(api.post).toHaveBeenCalledWith(
        `/api/v1/pdlc/clusters/${encodeURIComponent(CLUSTER_ID_1)}/rotate-keys`,
        {},
      ),
    )
    expect(screen.getByRole('status').textContent).toContain('Key rotation requested')
    expect(screen.getByRole('status').textContent).toContain('next poll')

    // Revoke requires inline confirmation
    fireEvent.click(within(row).getByRole('button', { name: 'Revoke' }))
    const confirmBox = screen.getByTestId(`cluster-revoke-confirm-${CLUSTER_ID_1}`)
    fireEvent.click(within(confirmBox).getByRole('button', { name: 'Cancel' }))
    expect(screen.queryByTestId(`cluster-revoke-confirm-${CLUSTER_ID_1}`)).not.toBeInTheDocument()
    expect(api.post).toHaveBeenCalledTimes(1)

    fireEvent.click(within(row).getByRole('button', { name: 'Revoke' }))
    fireEvent.click(
      within(screen.getByTestId(`cluster-revoke-confirm-${CLUSTER_ID_1}`)).getByRole('button', {
        name: 'Confirm Revoke',
      }),
    )
    await waitFor(() =>
      expect(api.post).toHaveBeenCalledWith(
        `/api/v1/pdlc/clusters/${encodeURIComponent(CLUSTER_ID_1)}/revoke`,
        {},
      ),
    )
    expect(row.textContent).toContain('revoked')
    expect(confirmSpy).not.toHaveBeenCalled()
    confirmSpy.mockRestore()
  })

  it('hides management actions when canManage is false while still allowing View Jobs', async () => {
    api.get.mockResolvedValueOnce({ clusters: [CLUSTER_ONLINE] })

    render(<PdlcClustersPanel canManage={false} />)
    const row = await screen.findByTestId(`cluster-row-${CLUSTER_ID_1}`)

    expect(screen.queryByRole('button', { name: 'Connect Private Cluster' })).not.toBeInTheDocument()
    expect(within(row).queryByRole('button', { name: 'Rotate Keys' })).not.toBeInTheDocument()
    expect(within(row).queryByRole('button', { name: 'Revoke' })).not.toBeInTheDocument()
    expect(within(row).getByRole('button', { name: 'View Jobs' })).toBeInTheDocument()
  })

  it('does not let an older request that failed hide the jobs a newer one found', async () => {
    let failFirst: (error: Error) => void = () => {}
    api.get
      .mockResolvedValueOnce({ clusters: [CLUSTER_ONLINE] })
      .mockImplementationOnce(() => new Promise((_, reject) => { failFirst = reject }))
      .mockResolvedValueOnce({ jobs: [] })
    render(<PdlcClustersPanel canManage />)
    const row = await screen.findByTestId(`cluster-row-${CLUSTER_ID_1}`)
    fireEvent.click(within(row).getByRole('button', { name: 'View Jobs' }))
    fireEvent.click(within(row).getByRole('button', { name: 'Hide Jobs' }))
    fireEvent.click(within(row).getByRole('button', { name: 'View Jobs' }))
    await screen.findByText('No jobs dispatched to this cluster yet.')
    await act(async () => failFirst(new Error('Internal Server Error')))
    expect(screen.getByText('No jobs dispatched to this cluster yet.')).toBeInTheDocument()
    expect(within(row).queryByRole('button', { name: 'Try again' })).not.toBeInTheDocument()
  })
})
