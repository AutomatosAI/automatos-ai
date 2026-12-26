/** PRD-321 Wave 3C: Alert rules, signed provenance, releases/rollback, linked incidents, What changed? banner, and Wave 3 app verification. */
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
  PdlcChangeProof,
  PdlcIncidentLinkRecord,
  PdlcReleaseRecord,
} from '@/lib/api/pdlc'
import {
  AlertRulesProofCard,
  LinkedIncidentsCard,
  ReleaseAndRollbackCard,
  SignedBuildProvenanceCard,
} from '../pdlc-release-proof-cards'

const COMMIT_A = 'a'.repeat(40)
const DIGEST_A = `sha256:${'1'.repeat(64)}`
const DIGEST_B = `sha256:${'2'.repeat(64)}`
const ROOM_UUID = '11111111-2222-3333-4444-555555555555'

function makeProof(overrides: Partial<PdlcChangeProof> = {}): PdlcChangeProof {
  return {
    run_id: 'run-w3-1',
    definition_id: 'def-1',
    version: 1,
    workflow_kind: 'ticket_to_merge',
    title: 'Take a ticket to a merge',
    about: 'Ticket #12 -> acme/checkout',
    state: 'finished',
    outcome: 'done',
    started_at: '2026-12-26T00:00:00Z',
    ended_at: '2026-12-26T00:10:00Z',
    started_by: 'Alice',
    pr_url: 'https://github.com/acme/checkout/pull/88',
    repo: 'acme/checkout',
    pull: 88,
    commit: COMMIT_A,
    branch: 'main',
    is_fork: false,
    newer_commit_available: false,
    latest_pr_commit: null,
    app: {
      id: 'app-1',
      name: 'Checkout API',
      repository: 'acme/checkout',
      folder: '.',
      default_branch: 'main',
      level: 'releasable',
    },
    risk: { state: 'done', tier: 'standard', is_sensitive: false, reasons: [], changed_tests: [], error: null },
    check: {
      state: 'done',
      outcome: 'passed',
      passed: true,
      counted: true,
      commit: COMMIT_A,
      tests_run: 4,
      failed_count: 0,
      failed_tests: [],
      main_failed_tests: [],
      new_failed_tests: [],
      log: '',
      why: null,
      error: null,
    },
    policy: {
      policy: 'separate',
      asker_may_approve_standard: false,
      asker_may_approve_sensitive: false,
      sensitive_approvals_needed: 2,
    },
    approvals: { completed: [], pending: [], unlinked_authors: [] },
    github_check: {
      posted: true,
      state: 'done',
      name: 'automatos/approved (main)',
      check_run_id: 99,
      commit: COMMIT_A,
      branch: 'main',
      conclusion: 'success',
      html_url: 'https://github.com/acme/checkout/runs/99',
      why: null,
      error: null,
    },
    audit_trail: [],
    ...overrides,
  }
}

function makeRelease(overrides: Partial<PdlcReleaseRecord> = {}): PdlcReleaseRecord {
  return {
    id: 'rel-1',
    workspace_id: 'ws-1',
    app_id: 'app-1',
    app_name: 'Checkout API',
    repository: 'acme/checkout',
    source_run_id: 'run-w3-1',
    release_run_id: 'run-rel-1',
    change_proposal_id: 'prop-1',
    rollback_proposal_id: null,
    commit_sha: COMMIT_A,
    image_digest: DIGEST_A,
    image_ref: `ghcr.io/acme/checkout@${DIGEST_A}`,
    provenance_verified: true,
    provenance_summary: {},
    status: 'released',
    signed_by: ['Bob', 'Cara'],
    released_by: 1,
    released_by_name: 'Alice',
    released_at: '2026-12-26T00:15:00Z',
    rolled_back_at: null,
    created_at: '2026-12-26T00:12:00Z',
    updated_at: '2026-12-26T00:15:00Z',
    proposal: {
      id: 'prop-1',
      state: 'verified',
      executor_id: 'prod-k8s',
      risk: 'high',
      signed_by: ['Bob', 'Cara'],
      outcome_code: null,
      outcome_detail: null,
      updated_at: '2026-12-26T00:15:00Z',
    },
    rollback: null,
    incidents: [],
    ...overrides,
  }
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

describe('AlertRulesProofCard (US-304)', () => {
  it('renders passed, failed with collapsible log, and skipped alert-rules states', () => {
    const { rerender } = render(
      <AlertRulesProofCard
        proof={makeProof({
          alert_rules: {
            state: 'done',
            outcome: 'passed',
            passed: true,
            skipped: false,
            rules_checked: 6,
            tests_run: 3,
            runbook_found: true,
            log: '',
            why: 'All alert rules and promtool tests passed.',
            error: null,
          },
        })}
      />,
    )

    const section = screen.getByTestId('pdlc-alert-rules-section')
    expect(section.textContent).toContain('Passed')
    expect(section.textContent).toContain('6')
    expect(section.textContent).toContain('3')
    expect(section.textContent).toContain('Found')

    rerender(
      <AlertRulesProofCard
        proof={makeProof({
          alert_rules: {
            state: 'failed',
            outcome: 'failed',
            passed: false,
            skipped: false,
            rules_checked: 4,
            tests_run: 2,
            runbook_found: true,
            log: 'FAILED: HighErrorRate alert did not fire at 5m',
            why: 'promtool test rules returned exit code 1',
            error: 'Alert test assertion failed',
          },
        })}
      />,
    )
    expect(screen.getByTestId('pdlc-alert-rules-section').textContent).toContain('Failed')
    expect(screen.getByText('Bounded alert check log')).toBeTruthy()
    expect(screen.getByText(/HighErrorRate alert did not fire/)).toBeTruthy()
    expect(screen.getByRole('alert').textContent).toContain('Alert test assertion failed')

    rerender(
      <AlertRulesProofCard
        proof={makeProof({
          alert_rules: {
            state: 'done',
            outcome: 'skipped',
            passed: true,
            skipped: true,
            rules_checked: 0,
            tests_run: 0,
            runbook_found: null,
            log: '',
            why: 'No alert_rules_path configured on this app.',
            error: null,
          },
        })}
      />,
    )
    expect(screen.getByTestId('pdlc-alert-rules-section').textContent).toContain('Skipped')
    expect(screen.getByTestId('pdlc-alert-rules-section').textContent).toContain('No alert_rules_path configured')
  })
})

describe('SignedBuildProvenanceCard (US-301)', () => {
  it('renders verified provenance metadata and fail-closed refused provenance reason', () => {
    const { rerender } = render(
      <SignedBuildProvenanceCard
        proof={makeProof({
          provenance: {
            state: 'done',
            verified: true,
            mode: 'github_attestations',
            digest: DIGEST_A,
            image_ref: `ghcr.io/acme/checkout@${DIGEST_A}`,
            predicate_type: 'https://slsa.dev/provenance/v1',
            builder_id: 'https://github.com/actions/runner',
            workflow_ref: '.github/workflows/release.yml@refs/heads/main',
            issuer: 'https://token.actions.githubusercontent.com',
            why: '',
            error: null,
          },
        })}
      />,
    )

    const section = screen.getByTestId('pdlc-provenance-section')
    expect(section.textContent).toContain('Verified')
    expect(section.textContent).toContain(DIGEST_A)
    expect(section.textContent).toContain('github_attestations')
    expect(section.textContent).toContain('https://slsa.dev/provenance/v1')
    expect(section.textContent).toContain('https://github.com/actions/runner')
    expect(section.textContent).toContain('.github/workflows/release.yml@refs/heads/main')

    rerender(
      <SignedBuildProvenanceCard
        proof={makeProof({
          provenance: {
            state: 'failed',
            verified: false,
            mode: 'cosign_key',
            digest: DIGEST_B,
            reason: 'Attestation commit SHA does not match approved commit.',
          },
        })}
      />,
    )
    expect(screen.getByTestId('pdlc-provenance-section').textContent).toContain('Refused')
    expect(screen.getByRole('alert').textContent).toContain('Attestation commit SHA does not match approved commit.')
  })
})

describe('ReleaseAndRollbackCard (US-302 / US-303)', () => {
  it('renders verified and rolled-back releases and starts a signed release from a completed proof', async () => {
    const onReleaseStarted = vi.fn()
    const nextRun = makeProof({ run_id: 'run-rel-new', workflow_kind: 'release_build' })
    api.post.mockResolvedValueOnce(nextRun)

    render(
      <ReleaseAndRollbackCard
        proof={makeProof({
          container_build: {
            state: 'done',
            outcome: 'built',
            passed: true,
            skipped: false,
            digest: DIGEST_A,
            oci_tar_sha256: '',
            dockerfile: 'Dockerfile',
            context: '.',
            log: '',
            error: null,
          },
          releases: [
            makeRelease(),
            makeRelease({
              id: 'rel-2',
              release_run_id: 'run-rel-2',
              image_digest: DIGEST_B,
              status: 'rolled_back',
              rolled_back_at: '2026-12-26T00:25:00Z',
              rollback_proposal_id: 'rb-1',
              rollback: {
                id: 'rb-1',
                state: 'verified',
                executor_id: 'prod-k8s',
                risk: 'high',
                signed_by: ['Dana'],
                outcome_code: null,
                outcome_detail: 'Reverted to previous digest.',
                updated_at: '2026-12-26T00:25:00Z',
              },
            }),
          ],
        })}
        onReleaseStarted={onReleaseStarted}
      />,
    )

    const section = screen.getByTestId('pdlc-releases-section')
    expect(section.textContent).toContain('Verified')
    expect(section.textContent).toContain('Bob, Cara')
    expect(section.textContent).toContain('Rolled back')
    expect(section.textContent).toContain('Reverted to previous digest.')

    const digestInput = screen.getByLabelText('CI artifact digest (sha256)') as HTMLInputElement
    expect(digestInput.value).toBe(DIGEST_A)
    fireEvent.click(screen.getByRole('button', { name: 'Start signed release' }))

    await waitFor(() => {
      expect(api.post).toHaveBeenCalledWith('/api/v1/pdlc/changes/run-w3-1/release', {
        digest: DIGEST_A,
        app_id: 'app-1',
        commit: COMMIT_A,
      })
      expect(onReleaseStarted).toHaveBeenCalledWith(nextRun)
    })
  })

  it('surfaces US-307 409 confirmation-required message when starting a release', async () => {
    api.post.mockRejectedValueOnce({
      message: 'Conflict',
      body: {
        detail: {
          message: "The 'Release a build' workflow requires a second person to confirm version 1 before runs can start.",
          needs_confirmation: true,
        },
      },
    })

    render(<ReleaseAndRollbackCard proof={makeProof()} />)
    fireEvent.change(screen.getByLabelText('CI artifact digest (sha256)'), { target: { value: DIGEST_A } })
    fireEvent.click(screen.getByRole('button', { name: 'Start signed release' }))

    expect(
      await screen.findByText(/requires a second person to confirm version 1/i),
    ).toBeTruthy()
  })
})

describe('LinkedIncidentsCard (US-303)', () => {
  it('renders auto/manual badges and supports linking ticket or room incidents and unlinking', async () => {
    const onRefresh = vi.fn()
    api.post.mockResolvedValue({ created: true, link: null })
    api.delete.mockResolvedValue({ deleted: true, release_id: 'rel-1', link_id: 'link-auto-1' })

    const incidents: PdlcIncidentLinkRecord[] = [
      {
        link_id: 'link-auto-1',
        release_id: 'rel-1',
        link_kind: 'auto',
        match_reason: 'service_label:checkout-api',
        linked_by: null,
        created_at: '2026-12-26T00:20:00Z',
        incident_room_id: ROOM_UUID,
        room_title: 'SEV-1 Checkout 500s',
        room_kind: 'automatos.sre/incident',
        incident_task_id: null,
        task_title: null,
        task_status: null,
      },
      {
        link_id: 'link-man-2',
        release_id: 'rel-1',
        link_kind: 'manual',
        match_reason: 'Latency spike',
        linked_by: 1,
        created_at: '2026-12-26T00:22:00Z',
        incident_room_id: null,
        room_title: null,
        room_kind: null,
        incident_task_id: 77,
        task_title: 'Elevated p99 checkout latency',
        task_status: 'in_progress',
      },
    ]

    render(
      <LinkedIncidentsCard
        proof={makeProof({ releases: [makeRelease()], incidents })}
        onRefresh={onRefresh}
      />,
    )

    const section = screen.getByTestId('pdlc-incidents-section')
    expect(section.textContent).toContain('SEV-1 Checkout 500s')
    expect(section.textContent).toContain('Auto')
    expect(section.textContent).toContain('service_label:checkout-api')
    expect(section.textContent).toContain('#77 Elevated p99 checkout latency')
    expect(section.textContent).toContain('Manual')

    fireEvent.click(screen.getByRole('button', { name: 'Unlink incident SEV-1 Checkout 500s' }))
    await waitFor(() => {
      expect(api.delete).toHaveBeenCalledWith('/api/v1/pdlc/releases/rel-1/incidents/link-auto-1')
    })

    fireEvent.change(screen.getByLabelText('Ticket ID'), { target: { value: '#105' } })
    fireEvent.change(screen.getByLabelText('Reason (optional)'), { target: { value: 'Customer alert' } })
    fireEvent.click(screen.getByRole('button', { name: 'Link incident' }))
    await waitFor(() => {
      expect(api.post).toHaveBeenCalledWith('/api/v1/pdlc/releases/rel-1/incidents', {
        incident_task_id: 105,
        match_reason: 'Customer alert',
      })
    })

    fireEvent.change(screen.getByLabelText('Target'), { target: { value: 'room' } })
    fireEvent.change(screen.getByLabelText('Room UUID'), { target: { value: ROOM_UUID } })
    fireEvent.click(screen.getByRole('button', { name: 'Link incident' }))
    await waitFor(() => {
      expect(api.post).toHaveBeenLastCalledWith('/api/v1/pdlc/releases/rel-1/incidents', {
        incident_room_id: ROOM_UUID,
      })
    })
    expect(onRefresh).toHaveBeenCalledTimes(3)
  })
})

describe('Neon Adversarial Review Wave 3C proof-card regressions', () => {
  it('Finding #1: enforces failure/could-not-check precedence over Passed/Verified badges', () => {
    const { rerender } = render(
      <>
        <AlertRulesProofCard
          proof={makeProof({
            alert_rules: {
              state: 'done',
              outcome: 'could not check',
              passed: false,
              skipped: false,
              rules_checked: 0,
              tests_run: 0,
              runbook_found: null,
              log: 'sandbox image missing promtool',
              why: 'Could not run alert checks',
              error: null,
            },
          })}
        />
        <SignedBuildProvenanceCard
          proof={makeProof({
            provenance: {
              state: 'failed',
              verified: true,
              mode: 'github_attestations',
              digest: DIGEST_A,
              error: 'Certificate chain expired',
            },
          })}
        />
      </>,
    )

    const alertSection = screen.getByTestId('pdlc-alert-rules-section')
    expect(alertSection.textContent).toContain('Could not check')
    expect(alertSection.textContent).not.toContain('Passed')
    expect(alertSection.textContent).toContain('sandbox image missing promtool')

    const provSection = screen.getByTestId('pdlc-provenance-section')
    expect(provSection.textContent).toContain('Refused')
    expect(provSection.textContent).not.toContain('Verified')
    expect(provSection.textContent).toContain('Certificate chain expired')

    rerender(
      <AlertRulesProofCard
        proof={makeProof({
          alert_rules: {
            state: 'failed',
            outcome: 'passed',
            passed: false,
            skipped: false,
            rules_checked: 2,
            tests_run: 1,
            runbook_found: true,
            log: '',
            why: '',
            error: 'Post-step error',
          },
        })}
      />,
    )
    expect(screen.getByTestId('pdlc-alert-rules-section').textContent).toContain('Failed')
    expect(screen.getByTestId('pdlc-alert-rules-section').textContent).not.toContain('Passed')
  })

  it('Polish #5/#7/#8/#9: supports verifying release badge, avoids redundant refresh on release nav, surfaces unlink errors without releases, and rejects unsafe integer ticket IDs', async () => {
    const onReleaseStarted = vi.fn()
    const onRefresh = vi.fn()
    api.post.mockResolvedValueOnce(makeProof({ run_id: 'run-rel-only-nav', workflow_kind: 'release_build' }))

    render(
      <ReleaseAndRollbackCard
        proof={makeProof({
          releases: [makeRelease({ status: 'verifying', proposal: null })],
        })}
        onReleaseStarted={onReleaseStarted}
        onRefresh={onRefresh}
      />,
    )
    expect(screen.getByTestId('pdlc-releases-section').textContent).toContain('Verifying')

    fireEvent.change(screen.getByLabelText('CI artifact digest (sha256)'), { target: { value: DIGEST_A } })
    fireEvent.click(screen.getByRole('button', { name: 'Start signed release' }))
    await waitFor(() => expect(onReleaseStarted).toHaveBeenCalledTimes(1))
    expect(onRefresh).not.toHaveBeenCalled()

    cleanup()
    api.delete.mockRejectedValueOnce(new Error('Permission denied to unlink'))
    render(
      <LinkedIncidentsCard
        proof={makeProof({
          releases: [],
          incidents: [
            {
              link_id: 'link-orphan',
              release_id: 'rel-1',
              link_kind: 'manual',
              match_reason: 'Manual',
              linked_by: 1,
              created_at: null,
              incident_room_id: null,
              room_title: null,
              room_kind: null,
              incident_task_id: 99,
              task_title: 'Outage',
              task_status: 'in_progress',
            },
          ],
        })}
      />,
    )
    fireEvent.click(screen.getByRole('button', { name: 'Unlink incident Outage' }))
    expect(await screen.findByText('Permission denied to unlink')).toBeTruthy()

    cleanup()
    render(<LinkedIncidentsCard proof={makeProof({ releases: [makeRelease()], incidents: [] })} />)
    fireEvent.change(screen.getByLabelText('Ticket ID'), { target: { value: '999999999999999999999' } })
    fireEvent.click(screen.getByRole('button', { name: 'Link incident' }))
    expect(await screen.findByRole('alert')).toHaveTextContent(/valid positive ticket ID/i)
    expect(api.post).toHaveBeenCalledTimes(1)
  })
})
