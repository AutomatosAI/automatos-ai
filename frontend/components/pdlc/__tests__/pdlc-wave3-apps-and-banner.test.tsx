/** PRD-321 Wave 3C: PdlcIncidentContextBanner, PdlcAppsView Wave 3 editor/verification, and adversarial regressions. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'

const workspaceState = vi.hoisted(() => ({
  id: 'ws-1',
  role: 'admin' as 'owner' | 'admin' | 'editor' | 'viewer',
}))
const api = vi.hoisted(() => ({
  get: vi.fn(),
  post: vi.fn(),
  put: vi.fn(),
  patch: vi.fn(),
  delete: vi.fn(),
}))

vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => window.location.pathname,
}))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspaceOptional: () => ({ workspace: { id: workspaceState.id, role: workspaceState.role } }),
}))
vi.mock('@/hooks/use-studio-theme', () => ({ useIsStudio: () => false }))
vi.mock('@/components/theme-host/placement-slot', async (importOriginal) => {
  const actual = await importOriginal<Record<string, unknown>>()
  return { ...actual, PlacementSlot: () => null, usePlacementBase: () => 'classic' }
})

import type { PdlcApp, PdlcIncidentContextItem } from '@/lib/api/pdlc'
import { PdlcAppsView } from '../pdlc-apps-view'
import { PdlcIncidentContextBanner } from '../pdlc-incident-context-banner'

const COMMIT_A = 'a'.repeat(40)
const DIGEST_A = `sha256:${'1'.repeat(64)}`
const ROOM_UUID = '11111111-2222-3333-4444-555555555555'

function makeApp(overrides: Partial<PdlcApp> = {}): PdlcApp {
  return {
    id: 'app-w3',
    workspace_id: 'ws-1',
    name: 'Checkout API',
    repository: 'acme/checkout',
    folder: '.',
    default_branch: 'main',
    setup_command: 'pip install -e .',
    check_command: 'pytest',
    junit_report_path: 'junit.xml',
    sandbox_image: 'python:3.12-slim',
    timeout_seconds: 600,
    owner_user_id: 1,
    level: 'checkable',
    allow_forks: false,
    package_mirror_url: null,
    allow_public_registries: false,
    sensitive_paths: [],
    main_baseline: null,
    detected_config: null,
    created_at: '2026-12-26T00:00:00Z',
    updated_at: '2026-12-26T00:00:00Z',
    ...overrides,
  }
}

function mockAppsViewGets(app: PdlcApp) {
  api.get.mockImplementation(async (path: string) => {
    if (path === '/api/v1/pdlc/apps') return { items: [app], total: 1 }
    if (path === `/api/v1/pdlc/apps/${app.id}/protection`) {
      return {
        app_id: app.id,
        repository: app.repository,
        branch: app.default_branch,
        status: 'protected',
        protected: true,
        requires_check: true,
        requires_our_app: true,
        expected_check_name: 'automatos/approved (main)',
        expected_app_id: 1,
        missing_reasons: [],
      }
    }
    if (path.startsWith('/api/v1/pdlc/changes')) return { items: [], total: 0 }
    if (path === '/api/v1/pdlc/approval-policy') {
      return {
        policy: 'separate',
        is_default: true,
        updated_by: null,
        updated_at: null,
        asker_may_approve_standard: false,
        asker_may_approve_sensitive: false,
        sensitive_approvals_needed: 2,
      }
    }
    if (path === '/api/v1/pdlc/github-link') return { linked: false, link: null }
    if (path.includes('/environments')) return { environments: [] }
    if (path.includes('/blueprints')) return { blueprints: [] }
    throw new Error(`Unexpected GET ${path}`)
  })
}

beforeEach(() => {
  workspaceState.role = 'admin'
  api.get.mockReset()
  api.post.mockReset()
  api.put.mockReset()
  api.patch.mockReset()
  api.delete.mockReset()
})

afterEach(cleanup)

describe('PdlcIncidentContextBanner (US-303)', () => {
  it('renders one-click What changed? link with tests, approvers, signers, and match reason', async () => {
    const item: PdlcIncidentContextItem = {
      link_id: 'link-1',
      link_kind: 'auto',
      match_reason: 'service_label:checkout-api',
      linked_at: '2026-12-26T00:30:00Z',
      release_id: 'rel-1',
      run_id: 'run-proof-77',
      source_run_id: 'run-proof-77',
      release_run_id: 'run-rel-88',
      change_proof_url: '/pdlc/changes/run-proof-77',
      app_id: 'app-1',
      app_name: 'Checkout API',
      repository: 'acme/checkout',
      commit_sha: COMMIT_A,
      image_digest: DIGEST_A,
      image_ref: `ghcr.io/acme/checkout@${DIGEST_A}`,
      release_status: 'released',
      released_at: '2026-12-26T00:15:00Z',
      rolled_back_at: null,
      approved_by: ['Alice'],
      signed_by: ['Bob'],
      tests_summary: { outcome: 'passed', passed: true, tests_run: 4, failed_count: 0 },
      pr_url: 'https://github.com/acme/checkout/pull/88',
    }
    api.get.mockResolvedValueOnce({ room_id: ROOM_UUID, task_id: null, items: [item] })

    render(<PdlcIncidentContextBanner roomId={ROOM_UUID} />)

    const banner = await screen.findByTestId('pdlc-incident-context-banner')
    expect(banner.textContent).toContain('Checkout API')
    expect(banner.textContent).toContain('Released')
    expect(banner.textContent).toContain('4/4 passed')
    expect(banner.textContent).toContain('Alice')
    expect(banner.textContent).toContain('Bob')
    expect(banner.textContent).toContain('service_label:checkout-api')

    const link = screen.getByRole('link', { name: 'What changed?' })
    expect(link).toHaveAttribute('href', '/pdlc/changes/run-proof-77')
    expect(api.get).toHaveBeenCalledWith(`/api/v1/pdlc/incidents/context?room_id=${ROOM_UUID}`)
  })

  it('renders nothing when no linked releases exist or endpoint fails with 404', async () => {
    api.get.mockResolvedValueOnce({ room_id: null, task_id: 55, items: [] })
    const { rerender } = render(<PdlcIncidentContextBanner taskId={55} />)
    await waitFor(() => expect(api.get).toHaveBeenCalledWith('/api/v1/pdlc/incidents/context?task_id=55'))
    expect(screen.queryByTestId('pdlc-incident-context-banner')).toBeNull()

    api.get.mockRejectedValueOnce(Object.assign(new Error('Not Found'), { status: 404 }))
    rerender(<PdlcIncidentContextBanner taskId={56} />)
    await waitFor(() => expect(api.get).toHaveBeenCalledWith('/api/v1/pdlc/incidents/context?task_id=56'))
    expect(screen.queryByTestId('pdlc-incident-context-banner')).toBeNull()
  })

  it('Finding #3 & Polish #5/#6: clears stale incident banner immediately on target switch, supports verifying status, and rejects unsafe change_proof_url', async () => {
    const itemA: PdlcIncidentContextItem = {
      link_id: 'link-a',
      link_kind: 'auto',
      match_reason: 'app_name:Checkout API',
      linked_at: '2026-12-26T00:30:00Z',
      release_id: 'rel-a',
      run_id: 'run-a',
      source_run_id: 'run-a',
      release_run_id: 'rel-run-a',
      change_proof_url: '/pdlc/changes/run-a',
      app_id: 'app-1',
      app_name: 'Checkout API',
      repository: 'acme/checkout',
      commit_sha: COMMIT_A,
      image_digest: DIGEST_A,
      image_ref: null,
      release_status: 'verifying',
      released_at: null,
      rolled_back_at: null,
      approved_by: [],
      signed_by: [],
      tests_summary: null,
      pr_url: null,
    }
    let resolveRoomB!: (value: unknown) => void
    const pendingRoomB = new Promise((resolve) => {
      resolveRoomB = resolve
    })
    api.get
      .mockResolvedValueOnce({ room_id: ROOM_UUID, task_id: null, items: [itemA] })
      .mockReturnValueOnce(pendingRoomB)

    const { rerender } = render(<PdlcIncidentContextBanner roomId={ROOM_UUID} />)
    const bannerA = await screen.findByTestId('pdlc-incident-context-banner')
    expect(bannerA.textContent).toContain('Verifying')

    rerender(<PdlcIncidentContextBanner roomId="99999999-2222-3333-4444-555555555555" />)
    expect(screen.queryByTestId('pdlc-incident-context-banner')).toBeNull()

    resolveRoomB({
      room_id: '99999999-2222-3333-4444-555555555555',
      task_id: null,
      items: [{ ...itemA, link_id: 'link-b', change_proof_url: '/pdlc/changes/../admin?x=1' }],
    })
    await screen.findByTestId('pdlc-incident-context-banner')
    expect(screen.queryByRole('link', { name: 'What changed?' })).toBeNull()
  })
})

describe('PdlcAppsView Wave 3 level verification, editor fields, and regressions', () => {
  it('supports Verify traceable, Verify releasable, and Wave 3 editor fields for admins', async () => {
    const appReady = makeApp({
      runbook_path: 'docs/runbook.md',
      alert_rules_path: 'monitoring/alerts',
      service_labels: ['checkout-api'],
      provenance_mode: 'github_attestations',
      release_executor_name: 'prod-k8s',
      release_template_name: 'rollout-image',
    })
    mockAppsViewGets(appReady)

    api.post
      .mockResolvedValueOnce({ status: 'running', run_id: 'tr-1', app_id: 'app-w3', commit: COMMIT_A })
      .mockResolvedValueOnce({
        status: 'completed',
        run_id: 'tr-1',
        verified: true,
        promoted: true,
        app: { ...appReady, level: 'traceable' },
      })
      .mockResolvedValueOnce({
        verified: true,
        promoted: true,
        reasons: [],
        checks: {
          level_eligible: true,
          provenance_configured: true,
          executor_ready: true,
          rollback_enforced_by_contract: true,
        },
        app: { ...appReady, level: 'releasable' },
      })

    render(<PdlcAppsView baselinePollMs={0} />)
    fireEvent.click(await screen.findByRole('button', { name: 'Verify traceable' }))
    await waitFor(() => {
      expect(api.post).toHaveBeenNthCalledWith(1, '/api/v1/pdlc/apps/app-w3/verify-traceable', {})
      expect(api.post).toHaveBeenNthCalledWith(2, '/api/v1/pdlc/apps/app-w3/verify-traceable', {
        run_id: 'tr-1',
        commit: COMMIT_A,
      })
    })
    expect(await screen.findByText(/app promoted to traceable/i)).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Verify releasable' }))
    await waitFor(() => {
      expect(api.post).toHaveBeenNthCalledWith(3, '/api/v1/pdlc/apps/app-w3/verify-releasable', {})
    })
    expect(await screen.findByText(/app promoted to releasable/i)).toBeTruthy()
  })

  it('populates Wave 3 observability and release fields from /detect and saves diffs on edit', async () => {
    const appBase = makeApp({ id: 'app-edit-w3' })
    mockAppsViewGets(appBase)
    api.post.mockResolvedValueOnce({
      repository: 'acme/checkout',
      branch: 'main',
      folder: '.',
      setup_command: 'pip install -e .',
      check_command: 'pytest',
      junit_report_path: 'junit.xml',
      sandbox_image: 'python:3.12-slim',
      dockerfile_path: 'Dockerfile',
      observability: {
        runbook: 'docs/runbook.md',
        alert_rules: 'monitoring/alerts',
        service_labels: ['checkout-api', 'tier=critical'],
      },
      release: {
        image_repository: 'ghcr.io/acme/checkout',
        provenance_mode: 'both',
        executor: 'prod-k8s',
        template: 'rollout-image',
        digest_field: 'image',
        resource: 'deployment/checkout-api',
        paths: ['deploy/prod/checkout.yaml'],
        pass_if: 'lt 0.01',
        window_seconds: 300,
      },
    })
    api.patch.mockResolvedValueOnce({ ...appBase, runbook_path: 'docs/runbook.md' })

    render(<PdlcAppsView />)
    fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
    fireEvent.click(screen.getByRole('button', { name: 'Detect from protected branch' }))

    await waitFor(() => {
      expect((screen.getByLabelText('Runbook path') as HTMLInputElement).value).toBe('docs/runbook.md')
      expect((screen.getByLabelText('Release Executor name') as HTMLInputElement).value).toBe('prod-k8s')
      expect((screen.getByLabelText('Dockerfile path') as HTMLInputElement).value).toBe('Dockerfile')
    })

    fireEvent.click(screen.getByRole('button', { name: 'Save app' }))
    await waitFor(() => {
      expect(api.patch).toHaveBeenCalledWith(
        '/api/v1/pdlc/apps/app-edit-w3',
        expect.objectContaining({
          dockerfile_path: 'Dockerfile',
          runbook_path: 'docs/runbook.md',
          alert_rules_path: 'monitoring/alerts',
          service_labels: ['checkout-api', 'tier=critical'],
          image_repository: 'ghcr.io/acme/checkout',
          provenance_mode: 'both',
          release_executor_name: 'prod-k8s',
          release_template_name: 'rollout-image',
          release_digest_field: 'image',
          release_resource: 'deployment/checkout-api',
          release_paths: ['deploy/prod/checkout.yaml'],
          release_pass_if: 'lt 0.01',
          release_window_seconds: 300,
        }),
      )
    })
  })

  it('Finding #2: clears pending verify-traceable poll timer on unmount without issuing follow-up polls', async () => {
    const appReady = makeApp({
      id: 'app-unmount',
      runbook_path: 'docs/runbook.md',
      alert_rules_path: 'monitoring/alerts',
    })
    mockAppsViewGets(appReady)
    api.post.mockResolvedValue({ status: 'running', run_id: 'tr-unmount', app_id: 'app-unmount', commit: COMMIT_A })

    const { unmount } = render(<PdlcAppsView baselinePollMs={50} />)
    fireEvent.click(await screen.findByRole('button', { name: 'Verify traceable' }))
    await waitFor(() => expect(api.post).toHaveBeenCalledTimes(1))
    unmount()
    await new Promise((resolve) => setTimeout(resolve, 120))
    expect(api.post).toHaveBeenCalledTimes(1)
  })

  it('Finding #4: warns inline and blocks form submission when a private key PEM is pasted', async () => {
    const appBase = makeApp({ id: 'app-priv-guard' })
    mockAppsViewGets(appBase)

    render(<PdlcAppsView />)
    fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
    fireEvent.change(screen.getByLabelText('Cosign public key PEM (optional)'), {
      target: { value: '-----BEGIN EC PRIVATE KEY-----\nFAKE\n-----END EC PRIVATE KEY-----' },
    })

    expect(screen.getByRole('alert').textContent).toContain('Private keys are forbidden')
    fireEvent.click(screen.getByRole('button', { name: 'Save app' }))
    expect(api.patch).not.toHaveBeenCalled()
    expect(api.post).not.toHaveBeenCalled()
  })
})
