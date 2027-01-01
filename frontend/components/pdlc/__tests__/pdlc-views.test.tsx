/** PRD-321: an app's page, a change's details (they lead with risk), the settings and the module's gate. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { useEffect } from 'react'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'

const workspaceState = vi.hoisted(() => ({ id: 'ws-1' as string | null, isLoading: false, role: 'admin' as 'owner' | 'admin' | 'editor' | 'viewer' }))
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
  useWorkspaceOptional: () => ({ workspace: workspaceState.id ? { id: workspaceState.id, role: workspaceState.role } : null, isLoading: workspaceState.isLoading }),
}))
vi.mock('@/hooks/use-studio-theme', () => ({ useIsStudio: () => false }))
vi.mock('@/components/theme-host/placement-slot', async (importOriginal) => {
  const actual = await importOriginal<Record<string, unknown>>()
  return { ...actual, PlacementSlot: () => null, usePlacementBase: () => 'classic' }
})

import type { PdlcApp, PdlcModuleStatus } from '@/lib/api/pdlc'
import { PdlcAppPage } from '../front/app-page'
import { PdlcChangePage } from '../front/change-page'
import { PdlcSettingsPage } from '../front/settings-page'
import { PdlcGate } from '../pdlc-gate'
import {
  answers,
  APP_CHECKABLE,
  appPageRoutes,
  COMMIT_A,
  COMMIT_B,
  GITHUB_UNLINKED,
  inWords,
  makeProof,
  POLICY_SEPARATE,
  refused,
  STATUS_ON,
} from './support/pdlc-fixtures'

function workCard(cardId: number) {
  return { card_id: cardId, step: 'work', from: 'an editor', yours: true, why_not: null, does: '', opened: '2026-12-25T18:00:00Z' }
}

beforeEach(() => {
  Object.assign(workspaceState, { id: 'ws-1', isLoading: false, role: 'admin' })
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

  it('draws the page once, when the workspace is known: what is in its address is followed once', async () => {
    const mounted = vi.fn()
    const Page = () => {
      useEffect(() => { mounted() }, [])
      return <p>The page</p>
    }
    api.get.mockResolvedValue(STATUS_ON)
    workspaceState.id = null
    workspaceState.isLoading = true
    const { rerender } = render(<PdlcGate><Page /></PdlcGate>)
    await act(async () => {})
    expect([api.get.mock.calls.length, mounted.mock.calls.length]).toEqual([0, 0])

    workspaceState.id = 'ws-1'
    workspaceState.isLoading = false
    rerender(<PdlcGate><Page /></PdlcGate>)
    expect(await screen.findByText('The page')).toBeTruthy()
    expect([api.get.mock.calls.length, mounted.mock.calls.length]).toEqual([1, 1])
  })

  it('goes on without a workspace when that could not be read', async () => {
    api.get.mockResolvedValue(STATUS_ON)
    workspaceState.id = null
    render(<PdlcGate><p>The page</p></PdlcGate>)
    expect(await screen.findByText('The page')).toBeTruthy()
  })
})

describe('PdlcAppPage and the settings', () => {
  it("shows the app's level and what its branch protection misses", async () => {
    api.get.mockImplementation(answers(appPageRoutes()))
    render(<PdlcAppPage appId="app-1" status={STATUS_ON} />)

    expect(await screen.findByRole('heading', { level: 1, name: 'Checkout API' })).toBeTruthy()
    expect(screen.getByText('Checkable')).toBeTruthy()
    expect(await screen.findByText('Not protected')).toBeTruthy()
    expect(screen.getByText(/not locked to the Automatos GitHub App/i)).toBeTruthy()
  })

  it('saves who has to approve, and offers a place for your GitHub name', async () => {
    api.get.mockImplementation(answers({ '/api/v1/pdlc/approval-policy': POLICY_SEPARATE, '/api/v1/pdlc/github-link': GITHUB_UNLINKED }))
    api.put.mockResolvedValueOnce({ ...POLICY_SEPARATE, policy: 'flexible', is_default: false })
    render(<PdlcSettingsPage />)

    fireEvent.click(await screen.findByRole('radio', { name: /^Anyone/ }))
    await waitFor(() => {
      expect(api.put).toHaveBeenCalledWith('/api/v1/pdlc/approval-policy', { policy: 'flexible' })
    })
    expect(screen.getByLabelText('Your name on GitHub')).toBeTruthy()
  })
})

it('shows an editor who has to approve, and leaves changing it to an admin', async () => {
  workspaceState.role = 'editor'
  api.get.mockImplementation(answers({ '/api/v1/pdlc/approval-policy': POLICY_SEPARATE, '/api/v1/pdlc/github-link': GITHUB_UNLINKED }))
  render(<PdlcSettingsPage />)
  const kept = await screen.findByRole<HTMLInputElement>('radio', { name: /^Always someone else/ })
  expect(kept.checked).toBe(true)
  expect(screen.getByRole<HTMLInputElement>('radio', { name: /^Anyone/ }).disabled).toBe(true)
  expect(screen.getByText('Only an owner or admin can change this.')).toBeTruthy()
})

describe('PdlcChangePage', () => {
  it('leads with risk tier, reasons, and changed tests before check outcome, and separates main vs new failures', async () => {
    api.get.mockResolvedValueOnce(makeProof())

    render(<PdlcChangePage runId="run-42" />)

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

    // A newer version is said here; checking it is the page's own button
    expect(screen.getByText(/newer/i)).toBeTruthy()
  })

  it('checks the newest version of the same change, and opens that check', async () => {
    api.get.mockResolvedValue(makeProof({ in_words: inWords({ check_again: { may: true, why_not: null } }) }))
    api.post.mockResolvedValueOnce(makeProof({ run_id: 'run-fresh-77', newer_commit_available: false }))
    render(<PdlcChangePage runId="run-42" />)

    fireEvent.click(await screen.findByRole('button', { name: 'Check again' }))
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

    render(<PdlcChangePage runId="run-42" />)

    const checkSection = await screen.findByTestId('pdlc-check-section')
    expect(checkSection.textContent).toContain('Passed (uncounted)')
    expect(checkSection.textContent).toContain('Uncounted — exit code only')
  })

  it("saves no approval until someone says they didn't write a change whose author nobody has claimed", async () => {
    const waiting = {
      card_id: 77,
      step: 'approve-sensitive-separate',
      from: 'an editor',
      yours: true,
      why_not: null,
      still_needed: 1,
      asker_may: false,
      unlinked_authors: ['ghost-committer'],
      policy_at_time: 'separate' as const,
      opened: '2026-12-25T18:01:00Z',
    }
    api.get.mockResolvedValue(
      makeProof({
        newer_commit_available: false,
        approvals: { completed: [], pending: [waiting], unlinked_authors: ['ghost-committer'] },
        in_words: inWords({
          verdict: 'safe',
          approve: { may: true, card_id: 77, why_not: null, still_needed: 1, does: 'Approving lets it be merged.', answer: 'yes', confirm_not_author: true },
        }),
      }),
    )
    api.post.mockResolvedValue({})
    render(<PdlcChangePage runId="run-42" />)

    // The card among the details keeps its own gate
    const details = await screen.findByText('Details for engineers')
    const card = within(details.closest('details') as HTMLElement)
    const inDetails = card.getByRole<HTMLButtonElement>('button', { name: 'Approve' })
    expect(inDetails.disabled).toBe(true)
    fireEvent.click(card.getByRole('checkbox', { name: /ghost-committer/i }))
    expect(inDetails.disabled).toBe(false)

    const approve = within(await screen.findByTestId('change-buttons')).getByRole('button', { name: 'Approve' })
    fireEvent.click(approve)
    expect(screen.getByText(/^Tick this first/)).toHaveAttribute('role', 'alert')
    expect(api.post).not.toHaveBeenCalled()

    const box = screen.getByRole('checkbox', { name: /I didn't write this change.*ghost-committer/i })
    expect(document.activeElement).toBe(box)
    fireEvent.click(box)
    fireEvent.click(approve)
    await waitFor(() => {
      expect(api.post).toHaveBeenCalledWith('/api/workflow-runs/run-42/cards/77/answer', { answer: 'yes', reason: undefined, not_an_author: true })
    })
  })

  it('says why a new check did not start, in the words of the server', async () => {
    api.get.mockResolvedValue(makeProof({ in_words: inWords({ check_again: { may: true, why_not: null } }) }))
    api.post.mockRejectedValueOnce({
      message: 'Conflict',
      body: { detail: { message: 'Version 1 needs a second person to confirm before runs can start.' } },
    })
    render(<PdlcChangePage runId="run-42" />)

    fireEvent.click(await screen.findByRole('button', { name: 'Check again' }))
    expect(await screen.findByText(/Version 1 needs a second person to confirm before runs can start\./)).toBeTruthy()
    expect(nav.push).not.toHaveBeenCalled()
  })
})

describe('CodeRabbit review regressions', () => {
  it('resumes baseline run_id until completed and displays unknown failed_count & github check error', async () => {
    api.get.mockImplementation(answers(appPageRoutes()))
    api.post
      .mockResolvedValueOnce({ status: 'running', run_id: 'base-run-1', app_id: 'app-1', commit: COMMIT_A })
      .mockResolvedValueOnce({
        status: 'completed',
        run_id: 'base-run-1',
        baseline: { commit: COMMIT_A, outcome: 'passed', passed: true, counted: true, tests_run: 42, failing_tests: [], checked_at: '2026-12-25T18:10:00Z' },
      })

    render(<PdlcAppPage appId="app-1" status={STATUS_ON} pollMs={0} />)
    fireEvent.change(await screen.findByLabelText('Baseline commit SHA for Checkout API'), { target: { value: COMMIT_A } })
    fireEvent.click(screen.getByRole('button', { name: 'Run main baseline' }))
    await waitFor(() => {
      expect(api.post).toHaveBeenNthCalledWith(1, '/api/v1/pdlc/apps/app-1/baseline', { commit: COMMIT_A })
      expect(api.post).toHaveBeenNthCalledWith(2, '/api/v1/pdlc/apps/app-1/baseline', { commit: COMMIT_A, run_id: 'base-run-1' })
    })
    expect(await screen.findByText('The check of Checkout API is finished.')).toBeTruthy()

    cleanup()
    api.get.mockResolvedValueOnce(
      makeProof({
        check: { ...makeProof().check, failed_count: null },
        github_check: { ...makeProof().github_check, posted: false, state: 'failed', error: 'GitHub 403 checks:write missing' },
      }),
    )
    render(<PdlcChangePage runId="run-42" />)
    expect(await screen.findByText(/GitHub 403 checks:write missing/)).toBeTruthy()
    expect(screen.getByTestId('pdlc-check-section').textContent).toContain('—')
  })

  it('sends only what a workspace editor changed, and nothing kept for admins', async () => {
    workspaceState.role = 'editor'
    api.get.mockImplementation(answers(appPageRoutes()))
    api.patch.mockResolvedValueOnce({ ...APP_CHECKABLE, name: 'Renamed API' })

    render(<PdlcAppPage appId="app-1" status={STATUS_ON} />)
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
  it('says that an app builds an image and merges by itself, among its details', async () => {
    const app: PdlcApp = { ...APP_CHECKABLE, container_build_enabled: true, merge_enabled: true, dockerfile_path: 'Dockerfile' }
    api.get.mockImplementation(answers(appPageRoutes({ '/api/v1/pdlc/apps/app-1': app })))
    render(<PdlcAppPage appId="app-1" status={STATUS_ON} />)

    expect(await screen.findByText('Container build')).toBeTruthy()
    expect(screen.getByText('Merge enabled')).toBeTruthy()
  })

  it('edits D5 rootless container build and D6 merge settings for admins and carries detected dockerfile_path', async () => {
    api.get.mockImplementation(answers(appPageRoutes()))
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

    render(<PdlcAppPage appId="app-1" status={STATUS_ON} />)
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

  it('still shows who approves when this browser may not read your GitHub name (403)', async () => {
    api.get.mockImplementation(answers({
      '/api/v1/pdlc/approval-policy': POLICY_SEPARATE,
      '/api/v1/pdlc/github-link': () => { throw refused(403, '') },
    }))
    render(<PdlcSettingsPage />)

    expect(await screen.findByRole('radio', { name: /^Always someone else/ })).toBeTruthy()
    expect(screen.getByText('Unavailable')).toBeTruthy()
    expect(screen.getByTestId('pdlc-github-link-unavailable').textContent).toContain(
      'Pair this browser to link your GitHub account. You may not have permission.',
    )
    expect(screen.queryByLabelText('Your name on GitHub')).toBeNull()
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

    render(<PdlcChangePage runId="run-ticket-55" />)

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

  it('never shows Passed when verifier or fix checks fail', async () => {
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
    render(<PdlcChangePage runId="run-ticket-55" />)

    const roundsSection = await screen.findByTestId('pdlc-rounds-section')
    expect(roundsSection.textContent).toContain('Verifier tests failed')
    expect(roundsSection.textContent).toContain('Fix check failed')
    expect(roundsSection.textContent).not.toContain('Passed')

    // The cards among the details still take an answer of their own
    fireEvent.click(screen.getByRole('button', { name: 'Confirm & start coding' }))
    await waitFor(() => {
      expect(api.post).toHaveBeenCalledWith('/api/workflow-runs/run-ticket-55/cards/501/answer', { answer: 'done', reason: undefined })
    })
    fireEvent.click(screen.getByRole('button', { name: 'Acknowledge escalation' }))
    await waitFor(() => {
      expect(api.post).toHaveBeenCalledWith('/api/workflow-runs/run-ticket-55/cards/502/answer', { answer: 'done', reason: undefined })
    })
  })

  it.each([
    ['the plan to agree', 'Agree to the plan', 501, 'done', { agreement: { state: 'done', clear: true, cannot_do: false, question: '', acceptance_criteria: '', plan: '', approved: false, approval_state: 'waiting', pending_card: workCard(501) } }],
    ['a job handed to a person', 'Take over from here', 502, 'done', { rounds: { check_rounds: [], review_rounds: [], escalated: true, reason: 'x', escalation_card: workCard(502) } }],
    ['an approval', 'Approve', 503, 'yes', {}],
  ])('answers %s the way its card asks to be answered', async (_what, button, cardId, answer, parts) => {
    api.get.mockResolvedValue(makeProof({
      ...(parts as object),
      in_words: inWords({ verdict: 'checking', approve: { may: true, card_id: cardId, why_not: null, still_needed: 1, does: 'The work starts.', answer: answer as 'yes' | 'done', confirm_not_author: false } }),
    }))
    api.post.mockResolvedValue({})
    render(<PdlcChangePage runId="run-42" />)
    fireEvent.click(within(await screen.findByTestId('change-buttons')).getByRole('button', { name: button }))
    await waitFor(() => {
      expect(api.post).toHaveBeenCalledWith(`/api/workflow-runs/run-42/cards/${cardId}/answer`, expect.objectContaining({ answer }))
    })
  })
})

it('says that a GitHub name is not set as a fact, not as a warning', async () => {
  api.get.mockImplementation(answers({ '/api/v1/pdlc/approval-policy': POLICY_SEPARATE, '/api/v1/pdlc/github-link': GITHUB_UNLINKED }))
  render(<PdlcSettingsPage />)
  expect((await screen.findByText('Not set')).closest('[class*="warning"]')).toBeNull()
})
