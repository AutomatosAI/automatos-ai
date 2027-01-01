/**
 * PRD-327 Wave 1 (US-104) — Vitest unit tests for Unified PDLC Deploy Targets Panel,
 * tab unification (`Clusters` -> `Deploy Targets`), and `/pdlc/clusters` redirect.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'

const nav = vi.hoisted(() => ({
  push: vi.fn(),
  replace: vi.fn(),
  redirect: vi.fn(),
}))
const api = vi.hoisted(() => ({
  get: vi.fn(),
  post: vi.fn(),
  put: vi.fn(),
  patch: vi.fn(),
  delete: vi.fn(),
}))

vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: nav.push, replace: nav.replace }),
  usePathname: () => window.location.pathname,
  redirect: (url: string) => nav.redirect(url),
}))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspaceOptional: () => ({ workspace: { id: 'ws-1', role: 'admin' } }),
}))
vi.mock('@/hooks/use-studio-theme', () => ({ useIsStudio: () => false }))
vi.mock('@/components/theme-host/placement-slot', async (importOriginal) => {
  const actual = await importOriginal<Record<string, unknown>>()
  return { ...actual, PlacementSlot: () => null, usePlacementBase: () => 'classic' }
})

import PdlcClustersRedirectPage from '@/app/pdlc/clusters/page'
import type { PdlcClusterAgentRecord } from '@/lib/api/pdlc-clusters'
import type {
  PdlcDeployTargetProviderRecord,
  PdlcDeployTargetRecord,
} from '@/lib/api/pdlc-deploy-targets'
import { PdlcHostingPage } from '../front/hosting-page'
import { PdlcDeployTargetsPanel } from '../pdlc-deploy-targets-panel'

const FIREBASE_ID = 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa'
const AMPLIFY_ID = 'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb'
const CLUSTER_ID = 'cccccccc-cccc-4ccc-8ccc-cccccccccccc'

const PROVIDERS: readonly PdlcDeployTargetProviderRecord[] = [
  {
    provider_id: 'google_firebase_hosting',
    display_name: 'Google Firebase Hosting',
    kind: 'cloud_hosting',
    supports_static_bundle: true,
    connect_href: '/settings/credentials?open=new&type=google_firebase_hosting',
  },
  {
    provider_id: 'aws_amplify_hosting',
    display_name: 'AWS Amplify Hosting',
    kind: 'cloud_hosting',
    supports_static_bundle: true,
    connect_href: '/settings/credentials?open=new&type=aws_amplify_hosting',
  },
  {
    provider_id: 'k8s_cluster_agent',
    display_name: 'Kubernetes Cluster Agent',
    kind: 'cluster_agent',
    supports_static_bundle: false,
    connect_href: null,
  },
]

const TARGET_FIREBASE: PdlcDeployTargetRecord = {
  id: FIREBASE_ID,
  provider: 'google_firebase_hosting',
  kind: 'cloud_hosting',
  name: 'DDEF Firebase Prod',
  status: 'active',
  region_or_location: 'us-central1',
  url_or_endpoint: 'https://ddef-prod.web.app',
  capabilities: ['deploy_target'],
  metadata: { project_id: 'ddef-prod' },
}

const TARGET_AMPLIFY: PdlcDeployTargetRecord = {
  id: AMPLIFY_ID,
  provider: 'aws_amplify_hosting',
  kind: 'cloud_hosting',
  name: 'Marketing Amplify',
  status: 'pending',
  region_or_location: 'eu-north-1',
  url_or_endpoint: 'https://main.d1234.amplifyapp.com',
  capabilities: ['deploy_target'],
  metadata: { custom_domain: 'ddefstudios.com' },
}

const TARGET_CLUSTER: PdlcDeployTargetRecord = {
  id: CLUSTER_ID,
  provider: 'k8s_cluster_agent',
  kind: 'cluster_agent',
  name: 'Prod k3s East',
  status: 'online',
  region_or_location: 'prod-k3s-east',
  url_or_endpoint: null,
  capabilities: ['deploy_target'],
  metadata: { allowed_namespaces: ['acme-prod'] },
}

const CLUSTER_AGENT: PdlcClusterAgentRecord = {
  id: CLUSTER_ID,
  name: 'Prod k3s East',
  cluster_slug: 'prod-k3s-east',
  allowed_namespaces: ['acme-prod'],
  managed_secret_names: ['automatos-managed-webhook'],
  key_id: 'kid-v1-east',
  status: 'online',
}

beforeEach(() => {
  nav.push.mockReset()
  nav.replace.mockReset()
  nav.redirect.mockReset()
  api.get.mockReset()
  api.post.mockReset()
  api.put.mockReset()
  api.patch.mockReset()
  api.delete.mockReset()
})

afterEach(cleanup)

describe('PdlcDeployTargetsPanel (PRD-327 Wave 1 US-104)', () => {
  it('renders Cloud Hosting and Kubernetes Cluster targets with filter pills and embedded cluster management', async () => {
    api.get.mockImplementation(async (path: string) => {
      if (path === '/api/v1/pdlc/deploy-targets') {
        return { targets: [TARGET_FIREBASE, TARGET_AMPLIFY, TARGET_CLUSTER], providers: PROVIDERS }
      }
      if (path === '/api/v1/pdlc/clusters') {
        return { clusters: [CLUSTER_AGENT] }
      }
      throw new Error(`Unexpected GET ${path}`)
    })

    render(<PdlcDeployTargetsPanel canManage />)

    const list = await screen.findByTestId('pdlc-deploy-targets-list')
    expect(within(list).getByTestId(`deploy-target-row-${FIREBASE_ID}`).textContent).toContain('DDEF Firebase Prod')
    expect(within(list).getByTestId(`deploy-target-row-${FIREBASE_ID}`).textContent).toContain('Google Firebase Hosting')
    expect(within(list).getByTestId(`deploy-target-row-${FIREBASE_ID}`).textContent).toContain('us-central1')
    expect(within(list).getByTestId(`deploy-target-row-${AMPLIFY_ID}`).textContent).toContain('Marketing Amplify')
    expect(within(list).getByTestId(`deploy-target-row-${CLUSTER_ID}`).textContent).toContain('Prod k3s East')

    // Embedded Day-2 cluster panel is visible under All
    expect(await screen.findByTestId('pdlc-clusters-panel')).toBeInTheDocument()
    expect(screen.getByTestId(`cluster-row-${CLUSTER_ID}`)).toBeInTheDocument()

    // Quick connect Firebase Hosting & AWS Amplify CTAs point to provider connect_href
    const fbLink = screen.getByRole('link', { name: /Connect Firebase Hosting/i })
    expect(fbLink).toHaveAttribute('href', '/settings/credentials?open=new&type=google_firebase_hosting')
    const amplifyLink = screen.getByRole('link', { name: /Connect AWS Amplify/i })
    expect(amplifyLink).toHaveAttribute('href', '/settings/credentials?open=new&type=aws_amplify_hosting')

    // Filter to Cloud Hosting: hides cluster targets and embedded cluster panel
    fireEvent.click(screen.getByRole('button', { name: /Cloud Hosting/i }))
    expect(screen.getByTestId(`deploy-target-row-${FIREBASE_ID}`)).toBeInTheDocument()
    expect(screen.getByTestId(`deploy-target-row-${AMPLIFY_ID}`)).toBeInTheDocument()
    expect(screen.queryByTestId(`deploy-target-row-${CLUSTER_ID}`)).not.toBeInTheDocument()
    expect(screen.queryByTestId('pdlc-clusters-panel')).not.toBeInTheDocument()

    // Filter to Kubernetes Clusters: shows only cluster target + embedded cluster panel
    fireEvent.click(screen.getByRole('button', { name: /Kubernetes Clusters/i }))
    expect(screen.queryByTestId(`deploy-target-row-${FIREBASE_ID}`)).not.toBeInTheDocument()
    expect(screen.getByTestId(`deploy-target-row-${CLUSTER_ID}`)).toBeInTheDocument()
    expect(await screen.findByTestId('pdlc-clusters-panel')).toBeInTheDocument()
  })

  it('probes a deploy target via POST /api/v1/pdlc/deploy-targets/{id}/probe and displays ok and failure messages', async () => {
    api.get.mockImplementation(async (path: string) => {
      if (path === '/api/v1/pdlc/deploy-targets') {
        return { targets: [TARGET_FIREBASE, TARGET_CLUSTER], providers: PROVIDERS }
      }
      if (path === '/api/v1/pdlc/clusters') return { clusters: [] }
      throw new Error(`Unexpected GET ${path}`)
    })
    api.post
      .mockResolvedValueOnce({
        target_id: FIREBASE_ID,
        provider: 'google_firebase_hosting',
        kind: 'cloud_hosting',
        ok: true,
        status: 'active',
        message: 'Firebase Hosting project reachable.',
        details: { site: 'ddef-prod' },
      })
      .mockResolvedValueOnce({
        target_id: CLUSTER_ID,
        provider: 'k8s_cluster_agent',
        kind: 'cluster_agent',
        ok: false,
        status: 'offline',
        message: 'No heartbeat received in the last 10 minutes.',
        details: {},
      })

    render(<PdlcDeployTargetsPanel canManage />)

    const fbRow = await screen.findByTestId(`deploy-target-row-${FIREBASE_ID}`)
    fireEvent.click(within(fbRow).getByRole('button', { name: 'Test connection' }))

    await waitFor(() =>
      expect(api.post).toHaveBeenCalledWith(
        `/api/v1/pdlc/deploy-targets/${encodeURIComponent(FIREBASE_ID)}/probe`,
        {},
      ),
    )
    const fbProbe = await screen.findByTestId(`deploy-target-probe-${FIREBASE_ID}`)
    expect(fbProbe).toHaveAttribute('role', 'status')
    expect(fbProbe.textContent).toContain('Firebase Hosting project reachable.')

    const clusterRow = screen.getByTestId(`deploy-target-row-${CLUSTER_ID}`)
    fireEvent.click(within(clusterRow).getByRole('button', { name: 'Test connection' }))
    const clusterProbe = await screen.findByTestId(`deploy-target-probe-${CLUSTER_ID}`)
    expect(clusterProbe).toHaveAttribute('role', 'alert')
    expect(clusterProbe.textContent).toContain('No heartbeat received in the last 10 minutes.')
  })

  it('opens the embedded Connect Private Cluster Helm bootstrap form from the unified header button', async () => {
    api.get.mockImplementation(async (path: string) => {
      if (path === '/api/v1/pdlc/deploy-targets') return { targets: [TARGET_FIREBASE], providers: PROVIDERS }
      if (path === '/api/v1/pdlc/clusters') return { clusters: [] }
      throw new Error(`Unexpected GET ${path}`)
    })

    render(<PdlcDeployTargetsPanel canManage />)
    await screen.findByTestId(`deploy-target-row-${FIREBASE_ID}`)

    // Even when filtered to Cloud Hosting, clicking Connect Private Cluster reveals the Helm bootstrap form
    fireEvent.click(screen.getByRole('button', { name: /Cloud Hosting/i }))
    expect(screen.queryByTestId('pdlc-cluster-bootstrap-form')).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Connect Private Cluster' }))
    expect(await screen.findByTestId('pdlc-cluster-bootstrap-form')).toBeInTheDocument()
  })

  it('fetches and displays copyable ACM & subdomain CNAME records for AWS Amplify targets with custom_domain', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined)
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText },
    })

    api.get.mockImplementation(async (path: string) => {
      if (path === '/api/v1/pdlc/deploy-targets') {
        return { targets: [TARGET_FIREBASE, TARGET_AMPLIFY], providers: PROVIDERS }
      }
      if (path === '/api/v1/pdlc/clusters') return { clusters: [] }
      if (path === `/api/v1/pdlc/deploy-targets/${encodeURIComponent(AMPLIFY_ID)}/custom-domain`) {
        return {
          target_id: AMPLIFY_ID,
          domain_name: 'ddefstudios.com',
          domain_status: 'PENDING_VERIFICATION',
          records: [
            {
              type: 'CNAME',
              name: '_abc123.ddefstudios.com',
              target: '_xyz789.acm-validations.aws.',
              purpose: 'acm_verification',
            },
            {
              type: 'CNAME',
              name: 'www.ddefstudios.com',
              target: 'd1234.cloudfront.net',
              purpose: 'subdomain_routing',
            },
          ],
        }
      }
      throw new Error(`Unexpected GET ${path}`)
    })

    render(<PdlcDeployTargetsPanel canManage />)

    const amplifyRow = await screen.findByTestId(`deploy-target-row-${AMPLIFY_ID}`)
    const fbRow = screen.getByTestId(`deploy-target-row-${FIREBASE_ID}`)
    expect(within(fbRow).queryByRole('button', { name: /DNS \/ CNAMEs/i })).not.toBeInTheDocument()

    const dnsToggle = within(amplifyRow).getByRole('button', { name: /DNS \/ CNAMEs/i })
    fireEvent.click(dnsToggle)

    const drawer = await screen.findByTestId(`deploy-target-dns-${AMPLIFY_ID}`)
    expect(drawer.textContent).toContain('ddefstudios.com')
    expect(drawer.textContent).toContain('PENDING_VERIFICATION')
    expect(drawer.textContent).toContain('_abc123.ddefstudios.com')
    expect(drawer.textContent).toContain('_xyz789.acm-validations.aws.')
    expect(drawer.textContent).toContain('www.ddefstudios.com')
    expect(drawer.textContent).toContain('d1234.cloudfront.net')

    const copyBtn = within(drawer).getByRole('button', {
      name: /Copy CNAME target for _abc123\.ddefstudios\.com/i,
    })
    fireEvent.click(copyBtn)
    await waitFor(() => expect(writeText).toHaveBeenCalledWith('_xyz789.acm-validations.aws.'))
  })
})

describe('one Refresh, and what an empty list means', () => {
  const empty = async (path: string) => {
    if (path === '/api/v1/pdlc/deploy-targets') return { targets: [], providers: PROVIDERS }
    if (path === '/api/v1/pdlc/clusters') return { clusters: [] }
    throw new Error(`Unexpected GET ${path}`)
  }
  const asked = (wanted: string) => api.get.mock.calls.filter(([path]) => path === wanted)

  it('has one Refresh, which loads both lists again', async () => {
    api.get.mockImplementation(empty)
    render(<PdlcDeployTargetsPanel canManage />)
    await screen.findByText('No private cluster agents connected')
    const refresh = screen.getAllByRole('button', { name: 'Refresh' })
    expect(refresh).toHaveLength(1)
    await waitFor(() => expect(refresh[0]).toBeEnabled())
    expect(asked('/api/v1/pdlc/clusters')).toHaveLength(1)

    fireEvent.click(refresh[0])
    await waitFor(() => expect(asked('/api/v1/pdlc/clusters')).toHaveLength(2))
    expect(asked('/api/v1/pdlc/deploy-targets')).toHaveLength(2)
  })

  it.each([
    [true, 'To add hosting here, use one of the Connect buttons above.'],
    [false, 'To add hosting here, ask an owner or admin.'],
  ])('says a change can be Released with nothing connected here (can manage: %s)', async (canManage, then) => {
    api.get.mockImplementation(empty)
    render(<PdlcDeployTargetsPanel canManage={canManage} />)
    const title = await screen.findByText('No hosting connected')
    expect(title.parentElement?.textContent).toContain(
      'Releases can also go out through a system that is not listed here, so a change can say Released while this is empty.',
    )
    expect(title.parentElement?.textContent).toContain(then)
  })
})

describe('the Hosting page and the legacy /pdlc/clusters redirect', () => {
  it('is a page of its own, called what the menu calls it, that does not say the menu again', async () => {
    api.get.mockImplementation(async (path: string) => {
      if (path === '/api/v1/pdlc/deploy-targets') return { targets: [TARGET_FIREBASE], providers: PROVIDERS }
      if (path === '/api/v1/pdlc/clusters') return { clusters: [] }
      throw new Error(`Unexpected GET ${path}`)
    })
    render(<PdlcHostingPage />)

    expect(await screen.findByTestId('pdlc-deploy-targets-panel')).toBeInTheDocument()
    expect(screen.getByRole('heading', { level: 1, name: 'Hosting' })).toBeInTheDocument()
    expect(screen.queryByRole('tab', { name: /Apps|Reviews|Lessons|Deploy Targets/ })).not.toBeInTheDocument()
  })

  it('redirects legacy /pdlc/clusters route cleanly to /pdlc/targets', () => {
    PdlcClustersRedirectPage()
    expect(nav.redirect).toHaveBeenCalledWith('/pdlc/targets')
  })
})
