/** PRD-325 Wave 3: Compound Learning queue panel, tab, and API helpers. */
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
const workspace = vi.hoisted(() => ({ role: 'admin' }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspaceOptional: () => ({ workspace: { id: 'ws-1', role: workspace.role } }),
}))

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
import { canProposePr } from '../pdlc-compound-queue-parts'
import { PdlcCompoundQueue } from '../pdlc-compound-queue'
import { ENGINEERS_WORDS, textOutsideEngineers } from './support/plain-words'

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
    stage_b2_nli: {
      status: 'evaluated',
      verdicts: [{ rule_id: 'rule-1', relation: 'neutral', confidence: 0.9 }],
    },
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
  workspace.role = 'admin'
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
    expect(screen.getByTestId('pdlc-compound-queue-empty').textContent).toContain('No lessons to show here')
  })

  it('enables Keep for ACCEPT, renders real NLI relation, and shows safe PR link only', async () => {
    const onProposePr = vi.fn().mockResolvedValue({
      ...makeLearning(),
      patch_diff: '--- a/AGENTS.md\n+++ b/AGENTS.md\n+timeout=10.0',
    })
    const item = makeLearning({
      status: 'patch_proposed',
      patch_diff_sha256: PATCH_SHA,
      proposed_pr_url: 'https://github.com/acme/api/pull/99',
    })
    const draftItem = makeLearning({
      id: 'learn-draft',
      status: 'patch_proposed',
      stage_b2_nli: { status: 'skipped', reason: 'disabled' },
      proposed_pr_url: 'draft://compound/learn-draft',
    })
    render(<PdlcCompoundQueuePanel items={[item, draftItem]} onProposePr={onProposePr} />)

    const card = screen.getByTestId('compound-card-learn-1')
    expect(within(card).getByText('Proposed')).toBeTruthy()
    expect(within(card).getByText('ACCEPT · B1:CLEAR · B2:neutral').closest('details')).not.toHaveAttribute('open')
    expect(within(card).getByTestId('compound-sha-learn-1').textContent).toContain(PATCH_SHA.slice(0, 12))
    expect(within(card).getByTestId('compound-sha-learn-1').closest('details')).toBeTruthy()
    expect(within(card).getByRole('link', { name: 'See the proposed change on GitHub' }).getAttribute('href')).toBe(
      'https://github.com/acme/api/pull/99',
    )

    fireEvent.click(within(card).getByRole('button', { name: 'Keep' }))
    await waitFor(() => expect(onProposePr).toHaveBeenCalledWith('learn-1'))
    const diff = await within(card).findByTestId('compound-diff-preview-learn-1')
    expect(diff.closest('details')).not.toHaveAttribute('open')
    expect(within(card).getByRole('button', { name: 'Copy Diff', hidden: true })).toBeTruthy()

    const draftCard = screen.getByTestId('compound-card-learn-draft')
    expect(within(draftCard).getByText('ACCEPT · B1:CLEAR · B2:skipped')).toBeTruthy()
    expect(within(draftCard).queryByRole('link', { name: /See the proposed change/ })).toBeNull()
    expect(within(draftCard).getByTestId('compound-draft-ref-learn-draft').textContent).toContain('draft://compound/learn-draft')
  })

  it('gates Keep on SUPERSEDE_REQUIRED and keeps the renewal after the yes is given', async () => {
    const onApproveSupersede = vi.fn().mockResolvedValue(undefined)
    const pendingSupersede = makeLearning({
      id: 'learn-sup',
      decision: 'SUPERSEDE_REQUIRED',
      stage_b1_decision: 'CONFLICT',
      stage_b2_nli: {
        status: 'evaluated',
        verdicts: [{ rule_id: 'rule-old-1', relation: 'contradicts', confidence: 0.91 }],
      },
      conflicting_rule_ids: ['rule-old-1'],
      supersede_approval_grant_id: null,
    })

    const { rerender } = render(
      <PdlcCompoundQueuePanel items={[pendingSupersede]} onApproveSupersede={onApproveSupersede} />,
    )

    const card = screen.getByTestId('compound-card-learn-sup')
    expect(within(card).getByText('SUPERSEDE_REQUIRED · B1:CONFLICT · B2:contradicts').closest('details')).toBeTruthy()
    expect(card.textContent).toContain('You cannot keep it yet.')
    expect((within(card).getByRole('button', { name: 'Keep' }) as HTMLButtonElement).disabled).toBe(true)

    fireEvent.click(within(card).getByRole('button', { name: 'Allow it to replace the older rule' }))
    expect(within(card).getByTestId('compound-validation-learn-sup').textContent).toContain(
      'Write why before you allow the replacement.',
    )
    expect(onApproveSupersede).not.toHaveBeenCalled()

    fireEvent.change(within(card).getByTestId('compound-reason-learn-sup'), { target: { value: 'Replaces legacy rule' } })
    fireEvent.click(within(card).getByRole('button', { name: 'Allow it to replace the older rule' }))
    await waitFor(() => expect(onApproveSupersede).toHaveBeenCalledWith('learn-sup', 'Replaces legacy rule'))

    rerender(
      <PdlcCompoundQueuePanel
        items={[{ ...pendingSupersede, supersede_approval_grant_id: 42 }]}
        onApproveSupersede={onApproveSupersede}
      />,
    )

    const after = screen.getByTestId('compound-card-learn-sup')
    expect((within(after).getByRole('button', { name: 'Keep' }) as HTMLButtonElement).disabled).toBe(false)
    expect(within(after).getByRole('button', { name: 'Allow the replacement again' })).toBeTruthy()
  })

  it('tracks concurrent in-flight actions independently per card via pendingIds Set', async () => {
    let resolveA!: () => void
    let resolveB!: () => void
    const onProposePr = vi.fn((id: string) => new Promise<void>((res) => {
      if (id === 'learn-a') resolveA = res
      else resolveB = res
    }))
    render(
      <PdlcCompoundQueuePanel
        items={[makeLearning({ id: 'learn-a' }), makeLearning({ id: 'learn-b' })]}
        onProposePr={onProposePr}
      />,
    )
    const btnA = within(screen.getByTestId('compound-card-learn-a')).getByRole('button', { name: 'Keep' }) as HTMLButtonElement
    const btnB = within(screen.getByTestId('compound-card-learn-b')).getByRole('button', { name: 'Keep' }) as HTMLButtonElement

    fireEvent.click(btnA)
    fireEvent.click(btnB)
    expect(btnA.disabled).toBe(true)
    expect(btnB.disabled).toBe(true)

    resolveA()
    await waitFor(() => expect(btnA.disabled).toBe(false))
    expect(btnB.disabled).toBe(true)

    resolveB()
    await waitFor(() => expect(btnB.disabled).toBe(false))
  })

  it('enforces canProposePr gating for HOLD_FOR_HUMAN, merged, superseded, and REJECT', () => {
    expect(canProposePr(makeLearning({ decision: 'ACCEPT', status: 'pending' }))).toBe(true)
    expect(canProposePr(makeLearning({ decision: 'ACCEPT', status: 'patch_proposed' }))).toBe(true)
    expect(canProposePr(makeLearning({ decision: 'SUPERSEDE_REQUIRED', supersede_approval_grant_id: 7, status: 'pending' }))).toBe(true)
    expect(canProposePr(makeLearning({ decision: 'SUPERSEDE_REQUIRED', supersede_approval_grant_id: null }))).toBe(false)
    expect(canProposePr(makeLearning({ decision: 'HOLD_FOR_HUMAN', status: 'pending' }))).toBe(false)
    expect(canProposePr(makeLearning({ decision: 'ACCEPT', status: 'merged' }))).toBe(false)
    expect(canProposePr(makeLearning({ decision: 'ACCEPT', status: 'superseded' }))).toBe(false)
    expect(canProposePr(makeLearning({ decision: 'REJECT', status: 'pending' }))).toBe(false)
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
    const warning = within(card).getByTestId('compound-warning-learn-rej')
    expect(warning.textContent).toContain('docs/old-http.md')
    expect(warning.textContent).toContain('src/legacy.py')
    expect(warning.closest('details')).not.toHaveAttribute('open')
    expect(card.textContent).toContain('You cannot keep this one: the automatic checks turned it down.')
    expect((within(card).getByRole('button', { name: 'Keep' }) as HTMLButtonElement).disabled).toBe(true)

    fireEvent.change(within(card).getByTestId('compound-reason-learn-rej'), { target: { value: 'Outdated guidance' } })
    fireEvent.click(within(card).getByRole('button', { name: 'Drop' }))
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
    render(<PdlcCompoundQueuePanel items={[makeLearning({ id: 'learn-drill', has_academy_drill: true, academy_drill: null })]} onLoadDrill={onLoadDrill} />)

    fireEvent.click(screen.getByTestId('compound-drill-toggle-learn-drill'))
    await waitFor(() => expect(onLoadDrill).toHaveBeenCalledWith('learn-drill'))
    const preview = await screen.findByTestId('compound-drill-preview-learn-drill')
    expect(preview.textContent).toContain('academy_drill@1')
    expect(preview.textContent).toContain('drill-abcd1234')
    expect(preview.textContent).toContain('tests/test_http.py')
  })
})

describe('what a lesson says to someone who does not read code', () => {
  it.each([
    [{ decision: 'HOLD_FOR_HUMAN' as const }, 'Needs a closer look', 'You cannot keep this one here: it could not be checked against the older rules.'],
    [{ decision: 'REJECT' as const, status: 'rejected' }, 'Turned down by the checks', 'the automatic checks turned it down'],
    [{ status: 'rejected' }, 'Dropped', 'It was dropped, so it cannot be kept.'],
    [{ status: 'superseded' }, 'Replaced by a newer one', 'A newer lesson replaced it, so it cannot be kept.'],
    [{ status: 'merged' }, 'Kept: in the rules', 'It is in the rules.'],
    [{ status: 'applied_to_memory', target_artifact: 'workspace_memory/a.md' }, 'Kept', 'It is saved for your workspace.'],
    [{ status: 'patch_proposed' }, 'Written out', 'someone has to add it'],
    [{}, 'Ready to keep', 'It does not send it to GitHub: someone has to add it there.'],
    [{ target_artifact: 'workspace_memory/a.md' }, 'Ready to keep', 'Keep saves it for your workspace'],
  ])('%o', (overrides, badge, line) => {
    render(<PdlcCompoundQueuePanel items={[makeLearning(overrides)]} />)
    const card = screen.getByTestId('compound-card-learn-1')
    expect(within(card).getByText(badge)).toBeTruthy()
    expect(within(card).getByRole('status').textContent).toContain(line)
  })

  it('tells someone who cannot allow a replacement who can', () => {
    workspace.role = 'editor'
    render(<PdlcCompoundQueuePanel items={[makeLearning({ decision: 'SUPERSEDE_REQUIRED', conflicting_rule_ids: ['AGENTS.md#L3'] })]} />)
    const card = screen.getByTestId('compound-card-learn-1')
    expect(card.textContent).toContain('an owner or admin has to allow it to replace the older rule first')
    expect(card.textContent).toContain('The older rule stays written down until someone takes it out.')
    expect(within(card).queryByRole('button', { name: /Allow/ })).toBeNull()
  })

  it('says of an older lesson that was kept here that a file may still hold it', () => {
    render(<PdlcCompoundQueuePanel items={[makeLearning({ decision: 'SUPERSEDE_REQUIRED', conflicting_rule_ids: ['learning:old-1'] })]} />)
    expect(screen.getByTestId('compound-card-learn-1').textContent).toContain('If the older rule is also written in a file, it stays there until someone takes it out.')
  })

  it.each([
    [{ status: 'patch_proposed' }, 'An editor or admin can open its text here.'],
    [{}, 'It waits for an editor or admin to keep it or drop it.'],
  ])('does not send a viewer to a button that they do not have: %o', (overrides, line) => {
    workspace.role = 'viewer'
    render(<PdlcCompoundQueuePanel items={[makeLearning(overrides)]} />)
    const said = within(screen.getByTestId('compound-card-learn-1')).getByRole('status').textContent ?? ''
    expect(said).toContain(line)
    expect(said).not.toContain('Press Keep')
  })

  it('keeps engineers words out of the page until their part is opened', () => {
    const items = (['ACCEPT', 'SUPERSEDE_REQUIRED', 'HOLD_FOR_HUMAN', 'REJECT'] as const).map((decision) =>
      makeLearning({ id: decision, decision, patch_diff_sha256: PATCH_SHA, reason_code: 'stale_path', stale_paths: ['src/a.py'] }))
    render(<PdlcCompoundQueuePanel items={items} />)
    const text = textOutsideEngineers().split(makeLearning().statement).join('')
    for (const word of ENGINEERS_WORDS) expect(text).not.toMatch(word)
  })
})

describe('PdlcCompoundQueue server filtering and pagination', () => {
  it('passes decision filter to list API and appends pages via Load more', async () => {
    api.get
      .mockResolvedValueOnce({ items: [makeLearning({ id: 'p1' })], total: 2 })
      .mockResolvedValueOnce({ items: [makeLearning({ id: 'p2' })], total: 2 })
      .mockResolvedValueOnce({ items: [makeLearning({ id: 'p3', decision: 'REJECT' })], total: 1 })

    render(<PdlcCompoundQueue />)
    await screen.findByTestId('compound-card-p1')
    expect(api.get).toHaveBeenLastCalledWith('/api/v1/pdlc/compound?limit=50&offset=0')

    fireEvent.click(screen.getByTestId('compound-load-more'))
    await screen.findByTestId('compound-card-p2')
    expect(api.get).toHaveBeenLastCalledWith('/api/v1/pdlc/compound?limit=50&offset=1')

    fireEvent.click(screen.getByRole('button', { name: 'Turned down by the checks' }))
    await screen.findByTestId('compound-card-p3')
    expect(api.get).toHaveBeenLastCalledWith('/api/v1/pdlc/compound?decision=REJECT&limit=50&offset=0')
  })
})

describe('pdlc-compound API helpers', () => {
  it('routes all 7 helpers through apiClient with encoded IDs and query/body payloads', async () => {
    api.get.mockResolvedValue({})
    api.post.mockResolvedValue({})

    await listPdlcCompoundLearnings({ status: 'pending', decision: 'ACCEPT', kind: 'invariant', app_id: 'app-1', limit: 25, offset: 5 })
    expect(api.get).toHaveBeenLastCalledWith('/api/v1/pdlc/compound?status=pending&decision=ACCEPT&kind=invariant&app_id=app-1&limit=25&offset=5')
    await getPdlcCompoundLearning('id/1')
    expect(api.get).toHaveBeenLastCalledWith('/api/v1/pdlc/compound/id%2F1')
    await getPdlcCompoundDrill('id/1')
    expect(api.get).toHaveBeenLastCalledWith('/api/v1/pdlc/compound/id%2F1/drill')
    await extractPdlcCompoundLearnings({ app_id: 'app-1', emit_academy_drills: true, require_nli: true })
    expect(api.post).toHaveBeenLastCalledWith('/api/v1/pdlc/compound/extract', { app_id: 'app-1', emit_academy_drills: true, require_nli: true })
    await approvePdlcCompoundSupersede('id/1', 'Replace old rule')
    expect(api.post).toHaveBeenLastCalledWith('/api/v1/pdlc/compound/id%2F1/approve-supersede', { reason: 'Replace old rule' })
    await proposePdlcCompoundPr('id/1', { target_artifact: 'AGENTS.md', open_draft_pr: true })
    expect(api.post).toHaveBeenLastCalledWith('/api/v1/pdlc/compound/id%2F1/propose-pr', { target_artifact: 'AGENTS.md', open_draft_pr: true })
    await rejectPdlcCompoundLearning('id/1', 'Not applicable')
    expect(api.post).toHaveBeenLastCalledWith('/api/v1/pdlc/compound/id%2F1/reject', { reason: 'Not applicable' })
  })
})
