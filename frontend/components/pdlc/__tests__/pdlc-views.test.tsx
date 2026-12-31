/** PRD-321 Wave 1C (US-109): PDLC Apps view, Change Proof view (leads with risk), and PDLC Gate. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'

const workspaceState = vi.hoisted(() => ({ id: 'ws-1', role: 'admin' as 'owner' | 'admin' | 'editor' | 'viewer' }))
const nav = vi.hoisted(() => ({ push: vi.fn(), replace: vi.fn() }))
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

import type {
  PdlcApp,
  PdlcApprovalPolicy,
  PdlcBranchProtection,
  PdlcChangeProof,
  PdlcGithubLinkResponse,
  PdlcModuleStatus,
} from '@/lib/api/pdlc'
import { PdlcAppsView } from '../pdlc-apps-view'
import { PdlcChangeProofView } from '../pdlc-change-proof-view'
import { PdlcGate } from '../pdlc-gate'

const COMMIT_A = 'a'.repeat(40)
const COMMIT_B = 'b'.repeat(40)

const APP_CHECKABLE: PdlcApp = {
  id: 'app-1',
  workspace_id: 'ws-1',
  name: 'Checkout API',
  repository: 'acme/checkout',
  folder: 'services/api',
  default_branch: 'main',
  setup_command: 'pip install -r requirements.txt',
  check_command: 'pytest --junitxml=junit.xml',
  junit_report_path: 'junit.xml',
  sandbox_image: 'python:3.12-slim',
  timeout_seconds: 600,
  owner_user_id: 1,
  level: 'checkable',
  allow_forks: false,
  package_mirror_url: null,
  allow_public_registries: false,
  sensitive_paths: ['auth/'],
  main_baseline: {
    commit: COMMIT_A,
    outcome: 'passed',
    passed: true,
    counted: true,
    tests_run: 42,
    failing_tests: [],
    checked_at: '2026-12-25T12:00:00Z',
  },
  detected_config: null,
  created_at: '2026-12-25T10:00:00Z',
  updated_at: '2026-12-25T12:00:00Z',
}

const PROTECTION_MISSING: PdlcBranchProtection = {
  app_id: 'app-1',
  repository: 'acme/checkout',
  branch: 'main',
  status: 'not protected',
  protected: false,
  requires_check: true,
  requires_our_app: false,
  expected_check_name: 'automatos/approved (main)',
  expected_app_id: 777001,
  missing_reasons: ["Required check 'automatos/approved (main)' is not locked to the Automatos GitHub App (app_id=777001)."],
}

const POLICY_SEPARATE: PdlcApprovalPolicy = {
  policy: 'separate',
  is_default: true,
  updated_by: null,
  updated_at: null,
  asker_may_approve_standard: false,
  asker_may_approve_sensitive: false,
  sensitive_approvals_needed: 2,
}

const GITHUB_UNLINKED: PdlcGithubLinkResponse = { linked: false, link: null }

function makeProof(overrides: Partial<PdlcChangeProof> = {}): PdlcChangeProof {
  return {
    run_id: 'run-42',
    definition_id: 'def-1',
    version: 1,
    title: 'Prove a pull request',
    about: 'acme/checkout#42 (main)',
    state: 'running',
    outcome: null,
    started_at: '2026-12-25T18:00:00Z',
    ended_at: null,
    started_by: 'Alice',
    pr_url: 'https://github.com/acme/checkout/pull/42',
    repo: 'acme/checkout',
    pull: 42,
    commit: COMMIT_A,
    branch: 'main',
    is_fork: false,
    newer_commit_available: true,
    latest_pr_commit: COMMIT_B,
    app: {
      id: 'app-1',
      name: 'Checkout API',
      repository: 'acme/checkout',
      folder: 'services/api',
      default_branch: 'main',
      level: 'checkable',
    },
    risk: {
      state: 'done',
      tier: 'sensitive',
      is_sensitive: true,
      reasons: ['Changed or removed test file(s): tests/test_billing.py.'],
      changed_tests: ['tests/test_billing.py'],
      error: null,
    },
    check: {
      state: 'done',
      outcome: 'failed',
      passed: false,
      counted: true,
      commit: COMMIT_A,
      tests_run: 42,
      failed_count: 2,
      failed_tests: ['test_flaky_main', 'test_discount_calc'],
      main_failed_tests: ['test_flaky_main'],
      new_failed_tests: ['test_discount_calc'],
      log: 'FAILED test_discount_calc',
      why: null,
      error: null,
    },
    policy: {
      policy: 'separate',
      asker_may_approve_standard: false,
      asker_may_approve_sensitive: false,
      sensitive_approvals_needed: 2,
    },
    approvals: {
      completed: [
        {
          card_id: 10,
          step: 'approve-flexible',
          by_id: 1,
          by_name: 'Alice',
          at: '2026-12-25T18:05:00Z',
          reason: 'Reviewed',
          self_approved: true,
          policy_at_time: 'flexible',
          confirmed_not_author: false,
        },
      ],
      pending: [],
      unlinked_authors: ['external-dev'],
    },
    github_check: {
      posted: false,
      state: 'off',
      name: 'automatos/approved (main)',
      check_run_id: null,
      commit: COMMIT_A,
      branch: 'main',
      conclusion: null,
      html_url: '',
      why: null,
      error: null,
    },
    audit_trail: [
      {
        id: 1,
        action: 'pdlc_change:prove_started',
        actor_type: 'user',
        actor_id: 1,
        actor_name: 'Alice',
        created_at: '2026-12-25T18:00:00Z',
        details: {},
      },
    ],
    ...overrides,
  }
}

beforeEach(() => {
  workspaceState.id = 'ws-1'
  workspaceState.role = 'admin'
  nav.push.mockReset()
  api.get.mockReset()
  api.post.mockReset()
  api.put.mockReset()
  api.patch.mockReset()
  api.delete.mockReset()
})

afterEach(cleanup)

describe('PdlcGate', () => {
  it('explains plainly when PDLC is disabled for the workspace', async () => {
    const disabled: PdlcModuleStatus = {
      enabled: false,
      module_id: 'automatos.pdlc',
      source: 'module',
      reason: 'The PDLC module is switched off in this workspace.',
      sandboxes_enabled: false,
      webhook_triggers_allowed: false,
      workflow: { installed: false, definition_id: null, version: null, runs_version: null, waits_for_confirmation: false },
    }
    api.get.mockResolvedValueOnce(disabled)

    render(
      <PdlcGate>
        <div>Hidden content</div>
      </PdlcGate>,
    )

    expect(await screen.findByText('PDLC is not enabled for this workspace')).toBeTruthy()
    expect(screen.getByText('The PDLC module is switched off in this workspace.')).toBeTruthy()
    expect(screen.queryByText('Hidden content')).toBeNull()
  })
})

describe('PdlcAppsView', () => {
  it('renders connected/checkable badge, branch protection warning, policy selector, GitHub link, and Prove PR bar', async () => {
    api.get.mockImplementation(async (path: string) => {
      if (path === '/api/v1/pdlc/apps') return { items: [APP_CHECKABLE], total: 1 }
      if (path === '/api/v1/pdlc/apps/app-1/protection') return PROTECTION_MISSING
      if (path.startsWith('/api/v1/pdlc/changes')) return { items: [], total: 0 }
      if (path === '/api/v1/pdlc/approval-policy') return POLICY_SEPARATE
      if (path === '/api/v1/pdlc/github-link') return GITHUB_UNLINKED
      throw new Error(`Unexpected GET ${path}`)
    })
    api.put.mockResolvedValueOnce({ ...POLICY_SEPARATE, policy: 'flexible', is_default: false })
    api.post.mockResolvedValueOnce(makeProof({ run_id: 'run-new-99' }))

    render(<PdlcAppsView />)

    expect(await screen.findByText('Checkout API')).toBeTruthy()
    expect(screen.getByText('Checkable')).toBeTruthy()
    expect(screen.getByText('Not protected')).toBeTruthy()
    expect(screen.getByText(/not locked to the Automatos GitHub App/i)).toBeTruthy()

    // Approval policy selector updates via PUT
    fireEvent.click(screen.getByRole('radio', { name: /Flexible/i }))
    await waitFor(() => {
      expect(api.put).toHaveBeenCalledWith('/api/v1/pdlc/approval-policy', { policy: 'flexible' })
    })

    // GitHub account link control renders
    expect(screen.getByLabelText('GitHub username')).toBeTruthy()

    // Prove PR bar submits PR URL and navigates to change proof page
    fireEvent.change(screen.getByLabelText('Pull request URL'), {
      target: { value: 'https://github.com/acme/checkout/pull/42' },
    })
    fireEvent.click(screen.getByRole('button', { name: 'Prove PR' }))
    await waitFor(() => {
      expect(api.post).toHaveBeenCalledWith('/api/v1/pdlc/changes/prove', {
        pr_url: 'https://github.com/acme/checkout/pull/42',
        app_id: undefined,
      })
      expect(nav.push).toHaveBeenCalledWith('/pdlc/changes/run-new-99')
    })
  })
})

describe('PdlcChangeProofView', () => {
  it('leads with risk tier, reasons, and changed tests before check outcome, separates main vs new failures, and offers newer commit rerun', async () => {
    api.get.mockResolvedValueOnce(makeProof())
    api.post.mockResolvedValueOnce(makeProof({ run_id: 'run-fresh-77', newer_commit_available: false }))

    render(<PdlcChangeProofView runId="run-42" />)

    const riskSection = await screen.findByTestId('pdlc-risk-section')
    const checkSection = screen.getByTestId('pdlc-check-section')

    // PRD-321 §10: Risk MUST precede check outcome in DOM order!
    const order = riskSection.compareDocumentPosition(checkSection)
    expect(order & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()

    expect(riskSection.textContent).toContain('Sensitive risk')
    expect(riskSection.textContent).toContain('tests/test_billing.py')

    // Separates new failures from pre-existing main failures
    expect(checkSection.textContent).toContain('New failures on this change')
    expect(checkSection.textContent).toContain('test_discount_calc')
    expect(checkSection.textContent).toContain('Pre-existing failures also failing on main')
    expect(checkSection.textContent).toContain('test_flaky_main')

    // Shows self-approved posture, unlinked author warning, and audit trail
    expect(screen.getByText(/Self-approved \(flexible\)/)).toBeTruthy()
    expect(screen.getByText(/external-dev/)).toBeTruthy()
    expect(screen.getByText('pdlc_change:prove_started')).toBeTruthy()

    // Newer commit banner offers starting a fresh proof run
    fireEvent.click(screen.getByRole('button', { name: 'Start fresh proof run' }))
    await waitFor(() => {
      expect(api.post).toHaveBeenCalledWith('/api/v1/pdlc/changes/prove', {
        pr_url: 'https://github.com/acme/checkout/pull/42',
        app_id: 'app-1',
      })
      expect(nav.push).toHaveBeenCalledWith('/pdlc/changes/run-fresh-77')
    })
  })

  it('explicitly distinguishes passed (uncounted) from a counted pass', async () => {
    api.get.mockResolvedValueOnce(
      makeProof({
        newer_commit_available: false,
        check: {
          state: 'done',
          outcome: 'passed (uncounted)',
          passed: false,
          counted: false,
          commit: COMMIT_A,
          tests_run: 0,
          failed_count: 0,
          failed_tests: [],
          main_failed_tests: [],
          new_failed_tests: [],
          log: 'exit 0',
          why: null,
          error: null,
        },
      }),
    )

    render(<PdlcChangeProofView runId="run-42" />)

    const checkSection = await screen.findByTestId('pdlc-check-section')
    expect(checkSection.textContent).toContain('Passed (uncounted)')
    expect(checkSection.textContent).toContain('Uncounted — exit code only')
  })

  it('gates pending approval on unlinked-author confirmation and submits answerPdlcCard', async () => {
    api.get.mockResolvedValue(
      makeProof({
        newer_commit_available: false,
        approvals: {
          completed: [],
          pending: [
            {
              card_id: 77,
              step: 'approve-sensitive-separate',
              from: 'an editor',
              yours: true,
              why_not: null,
              still_needed: 1,
              asker_may: false,
              unlinked_authors: ['ghost-committer'],
              policy_at_time: 'separate',
              opened: '2026-12-25T18:01:00Z',
            },
          ],
          unlinked_authors: ['ghost-committer'],
        },
      }),
    )
    api.post.mockResolvedValueOnce({})

    render(<PdlcChangeProofView runId="run-42" />)

    const approveBtn = (await screen.findByRole('button', { name: 'Approve' })) as HTMLButtonElement
    expect(approveBtn.disabled).toBe(true)

    const confirmBox = screen.getByRole('checkbox', { name: /ghost-committer/i })
    fireEvent.click(confirmBox)
    expect(approveBtn.disabled).toBe(false)

    fireEvent.click(approveBtn)
    await waitFor(() => {
      expect(api.post).toHaveBeenCalledWith('/api/workflow-runs/run-42/cards/77/answer', {
        answer: 'yes',
        reason: undefined,
        not_an_author: true,
      })
    })
  })

  it('displays an error banner when starting a fresh proof run fails on a loaded page', async () => {
    api.get.mockResolvedValueOnce(makeProof())
    api.post.mockRejectedValueOnce(new Error('Second person confirmation required'))

    render(<PdlcChangeProofView runId="run-42" />)

    fireEvent.click(await screen.findByRole('button', { name: 'Start fresh proof run' }))
    expect(await screen.findByText('Second person confirmation required')).toBeTruthy()
  })
})

describe('PdlcProvePrBar error extraction', () => {
  it('shows human-readable message from HTTP 409 body.detail.message', async () => {
    api.get.mockImplementation(async (path: string) => {
      if (path === '/api/v1/pdlc/apps') return { items: [APP_CHECKABLE], total: 1 }
      if (path === '/api/v1/pdlc/apps/app-1/protection') return PROTECTION_MISSING
      if (path.startsWith('/api/v1/pdlc/changes')) return { items: [], total: 0 }
      if (path === '/api/v1/pdlc/approval-policy') return POLICY_SEPARATE
      if (path === '/api/v1/pdlc/github-link') return GITHUB_UNLINKED
      throw new Error(`Unexpected GET ${path}`)
    })
    api.post.mockRejectedValueOnce({
      message: 'Conflict',
      body: { detail: { message: 'Version 1 needs a second person to confirm before runs can start.' } },
    })

    render(<PdlcAppsView />)

    fireEvent.change(await screen.findByLabelText('Pull request URL'), {
      target: { value: 'https://github.com/acme/checkout/pull/42' },
    })
    fireEvent.click(screen.getByRole('button', { name: 'Prove PR' }))
    expect(
      await screen.findByText('Version 1 needs a second person to confirm before runs can start.'),
    ).toBeTruthy()
  })
})

describe('CodeRabbit review regressions', () => {
  it('resumes baseline run_id until completed and displays unknown failed_count & github check error', async () => {
    api.get.mockImplementation(async (path: string) => {
      if (path === '/api/v1/pdlc/apps') return { items: [APP_CHECKABLE], total: 1 }
      if (path === '/api/v1/pdlc/apps/app-1/protection') return PROTECTION_MISSING
      if (path.startsWith('/api/v1/pdlc/changes')) return { items: [], total: 0 }
      if (path === '/api/v1/pdlc/approval-policy') return POLICY_SEPARATE
      if (path === '/api/v1/pdlc/github-link') return GITHUB_UNLINKED
      throw new Error(`Unexpected GET ${path}`)
    })
    api.post
      .mockResolvedValueOnce({ status: 'running', run_id: 'base-run-1', app_id: 'app-1', commit: COMMIT_A })
      .mockResolvedValueOnce({
        status: 'completed',
        run_id: 'base-run-1',
        baseline: { commit: COMMIT_A, outcome: 'passed', passed: true, counted: true, tests_run: 42, failing_tests: [], checked_at: '2026-12-25T18:10:00Z' },
      })

    render(<PdlcAppsView baselinePollMs={0} />)
    fireEvent.click(await screen.findByRole('button', { name: 'Run main baseline' }))
    await waitFor(() => {
      expect(api.post).toHaveBeenNthCalledWith(1, '/api/v1/pdlc/apps/app-1/baseline', { commit: COMMIT_A })
      expect(api.post).toHaveBeenNthCalledWith(2, '/api/v1/pdlc/apps/app-1/baseline', { commit: COMMIT_A, run_id: 'base-run-1' })
    })
    expect(await screen.findByText('Baseline passed.')).toBeTruthy()

    cleanup()
    api.get.mockResolvedValueOnce(
      makeProof({
        check: { ...makeProof().check, failed_count: null },
        github_check: { ...makeProof().github_check, posted: false, state: 'failed', error: 'GitHub 403 checks:write missing' },
      }),
    )
    render(<PdlcChangeProofView runId="run-42" />)
    expect(await screen.findByText(/GitHub 403 checks:write missing/)).toBeTruthy()
    expect(screen.getByTestId('pdlc-check-section').textContent).toContain('—')
  })

  it('omits privileged fields for workspace editors and applies detected folder/timeout/sensitive_paths for admins', async () => {
    workspaceState.role = 'editor'
    api.get.mockImplementation(async (path: string) => {
      if (path === '/api/v1/pdlc/apps') return { items: [APP_CHECKABLE], total: 1 }
      if (path === '/api/v1/pdlc/apps/app-1/protection') return PROTECTION_MISSING
      if (path.startsWith('/api/v1/pdlc/changes')) return { items: [], total: 0 }
      if (path === '/api/v1/pdlc/approval-policy') return POLICY_SEPARATE
      if (path === '/api/v1/pdlc/github-link') return GITHUB_UNLINKED
      throw new Error(`Unexpected GET ${path}`)
    })
    api.patch.mockResolvedValueOnce({ ...APP_CHECKABLE, name: 'Renamed API' })

    render(<PdlcAppsView />)
    fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
    fireEvent.change(screen.getByLabelText('App name'), { target: { value: 'Renamed API' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save app' }))
    await waitFor(() => {
      expect(api.patch).toHaveBeenCalledWith('/api/v1/pdlc/apps/app-1', { name: 'Renamed API' })
    })
  })

  it('refetches PDLC status and remounts children when workspace switches', async () => {
    const enabledStatus: PdlcModuleStatus = {
      enabled: true,
      module_id: 'automatos.pdlc',
      source: 'module',
      reason: null,
      sandboxes_enabled: true,
      webhook_triggers_allowed: false,
      workflow: { installed: true, definition_id: 'd1', version: 1, runs_version: 1, waits_for_confirmation: false },
    }
    const disabledStatus: PdlcModuleStatus = { ...enabledStatus, enabled: false, reason: 'Off in WS-2' }
    api.get.mockResolvedValueOnce(enabledStatus).mockResolvedValueOnce(disabledStatus)

    const { rerender } = render(
      <PdlcGate>
        <div>WS-1 Content</div>
      </PdlcGate>,
    )
    expect(await screen.findByText('WS-1 Content')).toBeTruthy()

    workspaceState.id = 'ws-2'
    rerender(
      <PdlcGate>
        <div>WS-2 Content</div>
      </PdlcGate>,
    )
    expect(await screen.findByText('Off in WS-2')).toBeTruthy()
    expect(screen.queryByText('WS-2 Content')).toBeNull()
  })
})

describe('PRD-321 Wave 2C PDLC UI', () => {
  it('submits Ticket ID via PdlcTicketBar and navigates to change proof page, showing inline 409 error on failure', async () => {
    const appWithFlags: PdlcApp = {
      ...APP_CHECKABLE,
      container_build_enabled: true,
      merge_enabled: true,
      dockerfile_path: 'Dockerfile',
      container_build_context: '.',
      container_build_command: null,
    }
    api.get.mockImplementation(async (path: string) => {
      if (path === '/api/v1/pdlc/apps') return { items: [appWithFlags], total: 1 }
      if (path === '/api/v1/pdlc/apps/app-1/protection') return PROTECTION_MISSING
      if (path.startsWith('/api/v1/pdlc/changes')) return { items: [], total: 0 }
      if (path === '/api/v1/pdlc/approval-policy') return POLICY_SEPARATE
      if (path === '/api/v1/pdlc/github-link') return GITHUB_UNLINKED
      throw new Error(`Unexpected GET ${path}`)
    })
    api.post
      .mockResolvedValueOnce(makeProof({ run_id: 'run-ticket-55', workflow_kind: 'ticket_to_merge' }))
      .mockRejectedValueOnce({
        message: 'Conflict',
        body: { detail: { message: 'Second person confirmation required for take-ticket-to-merge.' } },
      })

    render(<PdlcAppsView />)

    expect(await screen.findByText('Container build')).toBeTruthy()
    expect(screen.getByText('Merge enabled')).toBeTruthy()

    fireEvent.change(screen.getByLabelText('Ticket ID'), { target: { value: '#42' } })
    fireEvent.click(screen.getByRole('button', { name: 'Start from ticket' }))
    await waitFor(() => {
      expect(api.post).toHaveBeenCalledWith('/api/v1/pdlc/changes/from-ticket', {
        app_id: 'app-1',
        ticket_id: 42,
      })
      expect(nav.push).toHaveBeenCalledWith('/pdlc/changes/run-ticket-55')
    })

    fireEvent.change(screen.getByLabelText('Ticket ID'), { target: { value: '99' } })
    fireEvent.click(screen.getByRole('button', { name: 'Start from ticket' }))
    expect(await screen.findByText('Second person confirmation required for take-ticket-to-merge.')).toBeTruthy()
  })

  it('edits D5 rootless container build and D6 merge settings for admins and carries detected dockerfile_path', async () => {
    api.get.mockImplementation(async (path: string) => {
      if (path === '/api/v1/pdlc/apps') return { items: [APP_CHECKABLE], total: 1 }
      if (path === '/api/v1/pdlc/apps/app-1/protection') return PROTECTION_MISSING
      if (path.startsWith('/api/v1/pdlc/changes')) return { items: [], total: 0 }
      if (path === '/api/v1/pdlc/approval-policy') return POLICY_SEPARATE
      if (path === '/api/v1/pdlc/github-link') return GITHUB_UNLINKED
      throw new Error(`Unexpected GET ${path}`)
    })
    api.post.mockResolvedValueOnce({
      repository: 'acme/checkout',
      branch: 'main',
      folder: 'services/api',
      setup_command: 'pip install -r requirements.txt',
      check_command: 'pytest --junitxml=junit.xml',
      junit_report_path: 'junit.xml',
      sandbox_image: 'python:3.12-slim',
      dockerfile_path: 'docker/api.Dockerfile',
    })
    api.patch.mockResolvedValueOnce({
      ...APP_CHECKABLE,
      container_build_enabled: true,
      merge_enabled: true,
      dockerfile_path: 'docker/api.Dockerfile',
    })

    render(<PdlcAppsView />)
    fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
    fireEvent.click(screen.getByRole('button', { name: 'Detect from protected branch' }))
    await waitFor(() => {
      expect((screen.getByLabelText('Dockerfile path') as HTMLInputElement).value).toBe('docker/api.Dockerfile')
    })

    fireEvent.click(screen.getByLabelText(/Enable rootless container image build/i))
    fireEvent.click(screen.getByLabelText(/Allow workflow PR merge after approval/i))
    fireEvent.click(screen.getByRole('button', { name: 'Save app' }))
    await waitFor(() => {
      expect(api.patch).toHaveBeenCalledWith('/api/v1/pdlc/apps/app-1', {
        container_build_enabled: true,
        merge_enabled: true,
        dockerfile_path: 'docker/api.Dockerfile',
      })
    })
  })

  it('degrades gracefully when /api/v1/pdlc/github-link returns 403 on unpaired local installs', async () => {
    api.get.mockImplementation(async (path: string) => {
      if (path === '/api/v1/pdlc/apps') return { items: [APP_CHECKABLE], total: 1 }
      if (path.startsWith('/api/v1/pdlc/changes')) return { items: [], total: 0 }
      if (path === '/api/v1/pdlc/approval-policy') return POLICY_SEPARATE
      if (path === '/api/v1/pdlc/apps/app-1/protection') return PROTECTION_MISSING
      if (path === '/api/v1/pdlc/github-link') throw Object.assign(new Error('Forbidden'), { status: 403 })
      throw new Error(`Unexpected GET ${path}`)
    })

    render(<PdlcAppsView />)
    expect(await screen.findByText(APP_CHECKABLE.name)).toBeTruthy()
    expect(screen.getByText('Unavailable')).toBeTruthy()
    expect(screen.getByTestId('pdlc-github-link-unavailable').textContent).toContain(
      'Pair this browser to link your GitHub account. You may not have permission.',
    )
    expect(screen.queryByRole('button', { name: 'Link GitHub' })).toBeNull()
  })

  it('renders agreement, rounds, container build digest, and merge status on ticket-to-merge proof while leading with risk', async () => {
    const digest = `sha256:${'f'.repeat(64)}`
    api.get.mockResolvedValueOnce(
      makeProof({
        workflow_kind: 'ticket_to_merge',
        newer_commit_available: false,
        ticket: { id: 42, number: '#0042', title: 'Fix billing rounding', status: 'in_progress' },
        agreement: {
          state: 'done',
          clear: true,
          cannot_do: false,
          question: '',
          acceptance_criteria: 'Round totals to 2 decimals with half-up rounding.',
          plan: 'Update money.py and add unit tests.',
          approved: true,
          approval_state: 'done',
        },
        rounds: {
          check_rounds: [{ round: 1, state: 'done', commit: COMMIT_A, outcome: 'passed', passed: true, cannot_do: false, summary: 'Done' }],
          review_rounds: [{ round: 1, state: 'done', passed: true, tests_added: true, findings: '', check_outcome: 'passed', check_passed: true }],
          escalated: false,
          reason: null,
        },
        container_build: {
          state: 'done',
          outcome: 'built',
          passed: true,
          skipped: false,
          digest,
          oci_tar_sha256: `sha256:${'e'.repeat(64)}`,
          dockerfile: 'Dockerfile',
          context: '.',
          log: 'built ok',
          error: null,
        },
        merge: {
          allowed: true,
          reason: "Workflow PR merge is allowed for 'acme/checkout'.",
          ready: true,
          ready_state: 'done',
          merged: true,
          merge_state: 'done',
          sha: COMMIT_B,
          error: null,
        },
      }),
    )

    render(<PdlcChangeProofView runId="run-ticket-55" />)

    const riskSection = await screen.findByTestId('pdlc-risk-section')
    const agreementSection = screen.getByTestId('pdlc-agreement-section')
    const roundsSection = screen.getByTestId('pdlc-rounds-section')
    const buildSection = screen.getByTestId('pdlc-build-section')
    const mergeSection = screen.getByTestId('pdlc-merge-section')

    // Risk MUST still come before agreement/rounds/build/merge in DOM order (PRD-321 §10)
    expect(riskSection.compareDocumentPosition(agreementSection) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(agreementSection.textContent).toContain('#0042')
    expect(agreementSection.textContent).toContain('Round totals to 2 decimals')
    expect(roundsSection.textContent).toContain('Verify round 1')
    expect(buildSection.textContent).toContain(digest)
    expect(mergeSection.textContent).toContain('Merged')
    expect(mergeSection.textContent).toContain(COMMIT_B)
  })

  it('answers agree-approval and escalation people cards and never shows Passed when verifier or fix checks fail', async () => {
    api.get.mockResolvedValue(
      makeProof({
        run_id: 'run-ticket-55',
        workflow_kind: 'ticket_to_merge',
        newer_commit_available: false,
        ticket: { id: 42, number: '#0042', title: 'Fix rounding', status: 'in_progress' },
        agreement: {
          state: 'done',
          clear: true,
          cannot_do: false,
          question: '',
          acceptance_criteria: 'Half-up rounding.',
          plan: 'Edit money.py.',
          approved: false,
          approval_state: 'waiting',
          pending_card: {
            card_id: 501,
            step: 'agree-approval',
            from: 'an editor',
            yours: true,
            why_not: null,
            does: 'Confirm acceptance criteria',
            opened: '2026-12-25T18:00:00Z',
          },
        },
        rounds: {
          check_rounds: [],
          review_rounds: [
            { round: 1, state: 'done', passed: true, tests_added: true, findings: '', check_outcome: 'failed', check_passed: false },
            { round: 2, state: 'done', passed: null, tests_added: null, findings: '', check_outcome: null, check_passed: null, fix_check_outcome: 'failed', fix_check_passed: false },
          ],
          escalated: true,
          reason: 'Escalated during blind verification/review rounds (Rule 8).',
          escalation_card: {
            card_id: 502,
            step: 'ask-escalate-review',
            from: 'an editor',
            yours: true,
            why_not: null,
            does: 'Review escalation',
            opened: '2026-12-25T18:05:00Z',
          },
        },
      }),
    )
    api.post.mockResolvedValue({})

    render(<PdlcChangeProofView runId="run-ticket-55" />)

    const roundsSection = await screen.findByTestId('pdlc-rounds-section')
    expect(roundsSection.textContent).toContain('Verifier tests failed')
    expect(roundsSection.textContent).toContain('Fix check failed')
    expect(roundsSection.textContent).not.toContain('Passed')

    fireEvent.click(screen.getByRole('button', { name: 'Confirm & start coding' }))
    await waitFor(() => {
      expect(api.post).toHaveBeenCalledWith('/api/workflow-runs/run-ticket-55/cards/501/answer', {
        answer: 'done',
        reason: undefined,
      })
    })

    fireEvent.click(screen.getByRole('button', { name: 'Acknowledge escalation' }))
    await waitFor(() => {
      expect(api.post).toHaveBeenCalledWith('/api/workflow-runs/run-ticket-55/cards/502/answer', {
        answer: 'done',
        reason: undefined,
      })
    })
  })

  it('opens Connect app editor at the top of the Apps tab and scrolls it into view', async () => {
    api.get.mockImplementation(async (path: string) => {
      if (path === '/api/v1/pdlc/apps') return { items: [APP_CHECKABLE], total: 1 }
      if (path.startsWith('/api/v1/pdlc/changes')) return { items: [], total: 0 }
      if (path === '/api/v1/pdlc/approval-policy') return POLICY_SEPARATE
      if (path === '/api/v1/pdlc/apps/app-1/protection') return PROTECTION_MISSING
      if (path === '/api/v1/pdlc/github-link') return { linked: false, github_login: null }
      if (path === '/api/v1/pdlc/clusters') return { clusters: [], total: 0 }
      if (path.startsWith('/api/v1/pdlc/deploy-targets')) return { targets: [], providers: [] }
      if (path.includes('/environments')) return { environments: [] }
      if (path.includes('/blueprints')) return { blueprints: [] }
      throw new Error(`Unexpected GET ${path}`)
    })
    const scrollSpy = vi.fn()
    Element.prototype.scrollIntoView = scrollSpy

    window.history.replaceState({}, '', '/pdlc/clusters')
    render(<PdlcAppsView initialTab="clusters" />)
    await screen.findByTestId('pdlc-clusters-panel')
    fireEvent.click(screen.getByRole('button', { name: 'Connect app' }))
    const anchor = await screen.findByTestId('pdlc-app-editor-anchor')
    const proveHeading = screen.getByText('Prove a pull request')
    expect(Boolean(anchor.compareDocumentPosition(proveHeading) & Node.DOCUMENT_POSITION_FOLLOWING)).toBe(true)
    expect(scrollSpy).toHaveBeenCalled()
  })


  it('opens the editor in place from /pdlc/targets, and on /pdlc?open=connect (#2256)', async () => {
    api.get.mockImplementation(async (path: string) => {
      if (path === '/api/v1/pdlc/apps') return { items: [APP_CHECKABLE], total: 1 }
      if (path.startsWith('/api/v1/pdlc/changes')) return { items: [], total: 0 }
      if (path === '/api/v1/pdlc/approval-policy') return POLICY_SEPARATE
      if (path === '/api/v1/pdlc/apps/app-1/protection') return PROTECTION_MISSING
      if (path === '/api/v1/pdlc/github-link') return { linked: false, github_login: null }
      if (path === '/api/v1/pdlc/clusters') return { clusters: [], total: 0 }
      if (path.startsWith('/api/v1/pdlc/deploy-targets')) return { targets: [], providers: [] }
      if (path.includes('/environments')) return { environments: [] }
      if (path.includes('/blueprints')) return { blueprints: [] }
      throw new Error(`Unexpected GET ${path}`)
    })
    nav.replace.mockReset()
    window.history.replaceState({}, '', '/pdlc/targets')
    render(<PdlcAppsView initialTab="targets" />)
    await screen.findByTestId('pdlc-clusters-panel')
    fireEvent.click(screen.getByRole('button', { name: 'Connect app' }))
    expect(await screen.findByTestId('pdlc-app-editor-anchor')).toBeTruthy()
    expect(window.location.pathname).toBe('/pdlc')
    expect(nav.replace).not.toHaveBeenCalled()
    cleanup()

    // Mounting /pdlc?open=connect opens the editor, scrolls/focuses once loaded, and strips ?open=connect
    const scrollSpy = vi.fn()
    Element.prototype.scrollIntoView = scrollSpy
    nav.replace.mockReset()
    window.history.replaceState({}, '', '/pdlc?open=connect')
    render(<PdlcAppsView />)
    expect(await screen.findByTestId('pdlc-app-editor-anchor')).toBeInTheDocument()
    await waitFor(() => expect(scrollSpy).toHaveBeenCalled())
    expect(document.activeElement?.id).toBe('pdlc-app-name')
    expect(nav.replace).toHaveBeenCalledWith('/pdlc')
    window.history.replaceState({}, '', '/')
  })
})
