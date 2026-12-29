/** PRD-325 Wave 3: Compound Learning queue panel and API helpers. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'

const api = vi.hoisted(() => ({
  get: vi.fn(),
  post: vi.fn(),
  put: vi.fn(),
  patch: vi.fn(),
  delete: vi.fn(),
}))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))

import {
  approvePdlcCompoundSupersede,
  extractPdlcCompoundLearnings,
  getPdlcCompoundDrill,
  getPdlcCompoundLearning,
  listPdlcCompoundLearnings,
  proposePdlcCompoundPr,
  rejectPdlcCompoundLearning,
  type PdlcCompoundLearning,
} from '@/lib/api/pdlc-compound'
import { PdlcCompoundQueuePanel } from '../pdlc-compound-queue-panel'

const PATCH_SHA = 'b'.repeat(64)

function makeLearning(overrides: Partial<PdlcCompoundLearning> = {}): PdlcCompoundLearning {
  return {
    id: 'learn-1',
    workspace_id: 'ws-1',
    app_id: 'app-1',
    source_run_id: 'run-1',
    fingerprint: 'fp-1',
    kind: 'invariant',
    title: 'Require explicit HTTP timeouts',
    statement: 'Pass timeout=10.0 to every outbound httpx request.',
    target_artifact: 'AGENTS.md',
    provenance: { source: 'review_finding' },
    evidence_summary: 'PR #42 missed timeout',
    test_evidence_path: 'tests/test_http.py',
    confidence: 0.94,
    severity: 'medium',
    stage_b1_decision: 'CLEAR',
    stage_b2_nli: { label: 'ENTAILMENT', score: 0.91 },
    decision: 'ACCEPT',
    reason_code: 'NEW_PATTERN',
    explanation: 'No conflict with existing rules.',
    conflicting_rule_ids: [],
    duplicate_of_rule_id: null,
    stale_paths: [],
    supersede_approval_grant_id: null,
    status: 'pending',
    proposed_pr_url: null,
    patch_diff_sha256: null,
    has_academy_drill: false,
    academy_drill: null,
    created_by_user_id: 7,
    created_at: '2026-12-29T20:00:00Z',
    updated_at: '2026-12-29T20:05:00Z',
    ...overrides,
  }
}

beforeEach(() => {
  api.get.mockReset()
  api.post.mockReset()
  api.put.mockReset()
  api.patch.mockReset()
  api.delete.mockReset()
})

afterEach(cleanup)

describe('PdlcCompoundQueuePanel', () => {
  it('renders empty queue state when no learnings exist', () => {
    render(<PdlcCompoundQueuePanel items={[]} />)
    expect(screen.getByTestId('pdlc-compound-queue-empty').textContent).toContain('No compound learnings')
  })

  it('enables Propose PR for ACCEPT and displays patch_diff_sha256 and PR link once proposed', async () => {
    const onProposePr = vi.fn().mockResolvedValue(undefined)
    const item = makeLearning({
      status: 'patch_proposed',
      patch_diff_sha256: PATCH_SHA,
      proposed_pr_url: 'https://github.com/acme/api/pull/99',
    })
    render(<PdlcCompoundQueuePanel items={[item]} onProposePr={onProposePr} />)

    const card = screen.getByTestId('compound-card-learn-1')
    expect(within(card).getByText('ACCEPT')).toBeTruthy()
    expect(within(card).getByText('B1:CLEAR · B2:ENTAILMENT')).toBeTruthy()
    expect(within(card).getByTestId('compound-sha-learn-1').textContent).toContain(PATCH_SHA.slice(0, 12))
    const link = within(card).getByRole('link', { name: 'View proposed PR' })
    expect(link.getAttribute('href')).toBe('https://github.com/acme/api/pull/99')

    const proposeBtn = within(card).getByRole('button', { name: 'Propose PR' }) as HTMLButtonElement
    expect(proposeBtn.disabled).toBe(false)
    fireEvent.click(proposeBtn)
    await waitFor(() => expect(onProposePr).toHaveBeenCalledWith('learn-1'))
  })

  it('gates Propose PR on SUPERSEDE_REQUIRED until supersede_approval_grant_id is granted', async () => {
    const onApproveSupersede = vi.fn().mockResolvedValue(undefined)
    const onProposePr = vi.fn().mockResolvedValue(undefined)
    const pendingSupersede = makeLearning({
      id: 'learn-sup',
      decision: 'SUPERSEDE_REQUIRED',
      stage_b1_decision: 'CONFLICT',
      stage_b2_nli: { label: 'CONTRADICTION' },
      conflicting_rule_ids: ['rule-old-1'],
      supersede_approval_grant_id: null,
    })

    const { rerender } = render(
      <PdlcCompoundQueuePanel
        items={[pendingSupersede]}
        onApproveSupersede={onApproveSupersede}
        onProposePr={onProposePr}
      />,
    )

    const card = screen.getByTestId('compound-card-learn-sup')
    expect(within(card).getByTestId('compound-warning-learn-sup').textContent).toContain('rule-old-1')
    const proposeBefore = within(card).getByRole('button', { name: 'Propose PR' }) as HTMLButtonElement
    expect(proposeBefore.disabled).toBe(true)

    const approveBtn = within(card).getByRole('button', { name: 'Approve Supersede' })
    fireEvent.click(approveBtn)
    expect(within(card).getByTestId('compound-validation-learn-sup').textContent).toContain(
      'Provide a reason before approving supersede.',
    )
    expect(onApproveSupersede).not.toHaveBeenCalled()

    fireEvent.change(within(card).getByTestId('compound-reason-learn-sup'), {
      target: { value: 'Replaces legacy rule' },
    })
    fireEvent.click(approveBtn)
    await waitFor(() => expect(onApproveSupersede).toHaveBeenCalledWith('learn-sup', 'Replaces legacy rule'))

    rerender(
      <PdlcCompoundQueuePanel
        items={[{ ...pendingSupersede, supersede_approval_grant_id: 42 }]}
        onApproveSupersede={onApproveSupersede}
        onProposePr={onProposePr}
      />,
    )

    const proposeAfter = within(screen.getByTestId('compound-card-learn-sup')).getByRole('button', {
      name: 'Propose PR',
    }) as HTMLButtonElement
    expect(proposeAfter.disabled).toBe(false)
    expect(within(screen.getByTestId('compound-card-learn-sup')).queryByRole('button', { name: 'Approve Supersede' })).toBeNull()
  })

  it('displays REJECT state, stale_paths warning, and dispatches reject with reason', async () => {
    const onReject = vi.fn().mockResolvedValue(undefined)
    const item = makeLearning({
      id: 'learn-rej',
      decision: 'REJECT',
      status: 'pending',
      stale_paths: ['docs/old-http.md', 'src/legacy.py'],
    })
    render(<PdlcCompoundQueuePanel items={[item]} onReject={onReject} />)

    const card = screen.getByTestId('compound-card-learn-rej')
    const warn = within(card).getByTestId('compound-warning-learn-rej')
    expect(warn.textContent).toContain('docs/old-http.md')
    expect(warn.textContent).toContain('src/legacy.py')
    expect((within(card).getByRole('button', { name: 'Propose PR' }) as HTMLButtonElement).disabled).toBe(true)

    fireEvent.change(within(card).getByTestId('compound-reason-learn-rej'), {
      target: { value: 'Outdated guidance' },
    })
    fireEvent.click(within(card).getByRole('button', { name: 'Reject' }))
    await waitFor(() => expect(onReject).toHaveBeenCalledWith('learn-rej', 'Outdated guidance'))
  })

  it('toggles opt-in academy_drill@1 preview and lazily loads via onLoadDrill', async () => {
    const onLoadDrill = vi.fn().mockResolvedValue({
      schema_version: 'academy_drill@1',
      drill_id: 'drill-abcd1234',
      learning_id: 'learn-drill',
      commit_sha: 'c'.repeat(40),
      regression_test_path: 'tests/test_http.py',
      difficulty: 'intermediate',
      prompt_scenario: 'A proposed update challenges explicit HTTP timeouts.',
      expected_decision: 'Pass timeout=10.0 to every outbound httpx request.',
      misconception_tested: 'Skipping explicit timeouts on outbound HTTP calls.',
    })
    const item = makeLearning({
      id: 'learn-drill',
      has_academy_drill: true,
      academy_drill: null,
    })
    render(<PdlcCompoundQueuePanel items={[item]} onLoadDrill={onLoadDrill} />)

    expect(screen.queryByTestId('compound-drill-preview-learn-drill')).toBeNull()
    fireEvent.click(screen.getByTestId('compound-drill-toggle-learn-drill'))

    await waitFor(() => expect(onLoadDrill).toHaveBeenCalledWith('learn-drill'))
    const preview = await screen.findByTestId('compound-drill-preview-learn-drill')
    expect(preview.textContent).toContain('academy_drill@1')
    expect(preview.textContent).toContain('drill-abcd1234')
    expect(preview.textContent).toContain('intermediate')
    expect(preview.textContent).toContain('A proposed update challenges explicit HTTP timeouts.')
    expect(preview.textContent).toContain('Pass timeout=10.0 to every outbound httpx request.')
    expect(preview.textContent).toContain('Skipping explicit timeouts on outbound HTTP calls.')
    expect(preview.textContent).toContain('tests/test_http.py')

    fireEvent.click(screen.getByTestId('compound-drill-toggle-learn-drill'))
    expect(screen.queryByTestId('compound-drill-preview-learn-drill')).toBeNull()
  })
})

describe('pdlc-compound API helpers', () => {
  it('routes all 7 helpers through apiClient with encoded IDs and query/body payloads', async () => {
    api.get.mockResolvedValue({})
    api.post.mockResolvedValue({})

    await listPdlcCompoundLearnings({
      status: 'pending',
      decision: 'ACCEPT',
      kind: 'invariant',
      app_id: 'app-1',
      limit: 25,
      offset: 5,
    })
    expect(api.get).toHaveBeenLastCalledWith(
      '/api/v1/pdlc/compound?status=pending&decision=ACCEPT&kind=invariant&app_id=app-1&limit=25&offset=5',
    )

    await getPdlcCompoundLearning('id/1')
    expect(api.get).toHaveBeenLastCalledWith('/api/v1/pdlc/compound/id%2F1')

    await getPdlcCompoundDrill('id/1')
    expect(api.get).toHaveBeenLastCalledWith('/api/v1/pdlc/compound/id%2F1/drill')

    await extractPdlcCompoundLearnings({ app_id: 'app-1', emit_academy_drills: true, require_nli: true })
    expect(api.post).toHaveBeenLastCalledWith('/api/v1/pdlc/compound/extract', {
      app_id: 'app-1',
      emit_academy_drills: true,
      require_nli: true,
    })

    await approvePdlcCompoundSupersede('id/1', 'Replace old rule')
    expect(api.post).toHaveBeenLastCalledWith('/api/v1/pdlc/compound/id%2F1/approve-supersede', {
      reason: 'Replace old rule',
    })

    await proposePdlcCompoundPr('id/1', { target_artifact: 'AGENTS.md', open_draft_pr: true })
    expect(api.post).toHaveBeenLastCalledWith('/api/v1/pdlc/compound/id%2F1/propose-pr', {
      target_artifact: 'AGENTS.md',
      open_draft_pr: true,
    })

    await rejectPdlcCompoundLearning('id/1', 'Not applicable')
    expect(api.post).toHaveBeenLastCalledWith('/api/v1/pdlc/compound/id%2F1/reject', {
      reason: 'Not applicable',
    })
  })
})
