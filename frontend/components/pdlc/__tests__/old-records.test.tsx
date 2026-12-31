/** Records kept by an older server lack fields that newer ones have. Neither page may go down over one. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'

const nav = vi.hoisted(() => ({ push: vi.fn(), replace: vi.fn() }))
const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), put: vi.fn(), patch: vi.fn(), delete: vi.fn(), request: vi.fn(), listGithubRepos: vi.fn() }))

vi.mock('next/navigation', () => ({ useRouter: () => nav, usePathname: () => window.location.pathname }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => {
  const useWorkspace = () => ({ workspace: { id: 'ws-1', role: 'admin' } })
  return { useWorkspace, useWorkspaceOptional: useWorkspace }
})
vi.mock('@/hooks/use-studio-theme', () => ({ useIsStudio: () => false }))
vi.mock('@/components/theme-host/placement-slot', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  PlacementSlot: () => null,
  usePlacementBase: () => 'classic',
}))

import { PdlcAppPage } from '../front/app-page'
import { PdlcChangePage } from '../front/change-page'
import { EngineersPart } from '../front/front-parts'
import { answers, APP_CHECKABLE, appPageRoutes, COMMIT_A, inWords, makeProof, PROTECTION_MISSING, STATUS_ON } from './support/pdlc-fixtures'

beforeEach(() => Object.values(api).forEach((call) => call.mockReset()))
afterEach(cleanup)

const details = () => within(screen.getByText('Details for engineers').closest('details') as HTMLElement)
/** The part itself is drawn, not the line that stands in for one that couldn't be. */
const drawn = () => expect(screen.queryByText(/^This part could not be shown/)).toBeNull()

/** Everything a full scorecard, release and round holds: the test takes one piece away at a time. */
const FULL = makeProof({
  in_words: inWords(),
  workflow_kind: 'ticket_to_merge',
  approvals: {
    completed: [],
    pending: [{ card_id: 77, step: 'approve', from: 'an admin', yours: true, why_not: null, still_needed: 1, asker_may: true, unlinked_authors: ['octo'], policy_at_time: 'separate', opened: null }],
    unlinked_authors: ['octo'],
  },
  rounds: { check_rounds: [{ round: 1, state: 'done', commit: COMMIT_A, outcome: 'passed', passed: true, cannot_do: null, summary: '' }], review_rounds: [], escalated: false, reason: null },
  releases: [{
    id: 'rel-1', workspace_id: 'ws-1', app_id: 'app-1', app_name: 'Checkout API', repository: 'acme/checkout', source_run_id: 'run-42', release_run_id: null,
    change_proposal_id: null, rollback_proposal_id: null, commit_sha: COMMIT_A, image_digest: `sha256:${COMMIT_A}`, image_ref: null, provenance_verified: true, provenance_summary: {},
    status: 'released', signed_by: ['Priya'], released_by: 1, released_by_name: 'Priya', released_at: null, rolled_back_at: null, created_at: null, updated_at: null, proposal: null, rollback: null, incidents: [],
  }],
  scorecard: {
    run_id: 'run-42', repo: null, pull: null, base_sha: null, head_sha: null, check_outcome: null,
    ac_coverage: { expected: ['AC-1'], verified: [], failed: ['AC-1'], missing: ['AC-1'], coverage_ratio: 0, complete: false, warnings: [] },
    test_integrity: { verdict: 'ALLOW', passed: true, escalates_to_sensitive: false, base_check_cmd: null, base_config_sha256: null, pr_attempted_harness_override: false, finding_codes: [], findings: [], elapsed_ms: null },
    review_attestation: { present: false, event_id: null, attestation_sha256: null, verdict_kind: null, blocking: false, digest_valid: null, signature_status: null, verified: false, commit_matches: null, telemetry_present: false },
    speed_to_verified_good_seconds: null, cost_per_verified_task_usd: null,
    speed: { complete: false, intake_to_check_seconds: null, intake_to_review_attestation_seconds: null, total_run_wall_seconds: null, gaps: [] },
    cost: { complete: false, partial_cost_usd: null, run_llm_cost_usd: null, review_llm_cost_usd: null, sandbox_seconds: null, sandbox_cost_usd: null, sandbox_rate_usd_per_hour: null, gaps: [] },
    base_risk_tier: null, final_risk_tier: null, escalation_reasons: [], is_verified_good: false, merge_blocked: true, block_reasons: [], routing_decision: 'single_approver', standing_rule_opted_in: false, standing_rule_name: null, telemetry_gaps: [],
  },
})

/** Every key of `value`, however deep, as a path: ['scorecard', 'speed', 'gaps']. */
function pathsOf(value: unknown, at: readonly string[] = []): string[][] {
  if (value === null || typeof value !== 'object') return []
  return Object.entries(value).flatMap(([key, inner]) => [[...at, key], ...pathsOf(inner, [...at, key])])
}
function without(value: unknown, path: readonly string[]): unknown {
  const copy = structuredClone(value) as Record<string, never>
  const last = path[path.length - 1]
  const holder = path.slice(0, -1).reduce<Record<string, never>>((one, key) => one[key], copy)
  delete holder[last]
  return copy
}
/** Not records but what says there is one at all. */
const NAMED = new Set(['run_id', 'in_words'])
const RECORDED = pathsOf(FULL).filter(([first]) => !NAMED.has(first))

describe('a change', () => {
  it.each(RECORDED.map((path) => [path.join('.'), path] as const))('is drawn whole without %s', async (_name, path) => {
    api.get.mockImplementation(async (asked: string) => (asked.includes('/timeline') ? null : without(FULL, path)))
    render(<PdlcChangePage runId="run-42" />)
    expect(await screen.findByRole('heading', { level: 2, name: "Don't release this yet" })).toBeTruthy()
    drawn()
    expect(details().getByTestId('pdlc-verdict-strip')).toBeTruthy()
  })
})

describe('an app', () => {
  async function openWith(app: unknown, protection: unknown = PROTECTION_MISSING) {
    api.get.mockImplementation(answers(appPageRoutes({ '/api/v1/pdlc/apps/app-1': app, '/api/v1/pdlc/apps/app-1/protection': protection })))
    render(<PdlcAppPage appId="app-1" status={STATUS_ON} />)
    await screen.findByRole('heading', { level: 1, name: 'Checkout API' })
    await screen.findByText('Not protected')
    drawn()
  }

  it.each(pathsOf(APP_CHECKABLE.main_baseline).map(([key]) => key))('is drawn whole when its last check was kept without %s', async (key) => {
    await openWith({ ...APP_CHECKABLE, main_baseline: without(APP_CHECKABLE.main_baseline, [key]) })
    expect(details().getByText(/Main baseline:/).textContent).not.toMatch(/undefined|null|NaN/)
  })

  it.each(pathsOf(APP_CHECKABLE).filter((path) => path.length === 1 && !['id', 'name'].includes(path[0])).map(([key]) => key))('is drawn whole without %s', async (key) => {
    await openWith(without(APP_CHECKABLE, [key]))
  })

  it.each(pathsOf(PROTECTION_MISSING).map(([key]) => key))("is drawn whole when its branch's protection comes without %s", async (key) => {
    await openWith(APP_CHECKABLE, without(PROTECTION_MISSING, [key]))
  })
})

it('a part that fails for a reason nobody foresaw is replaced by a line, and can be tried again', () => {
  const quiet = vi.spyOn(console, 'error').mockImplementation(() => undefined)
  let broken = true
  function Part() {
    if (broken) throw new Error('unforeseen')
    return <p>The details</p>
  }
  render(<><p>The plain part</p><EngineersPart><Part /></EngineersPart></>)
  expect(screen.getByText('The plain part')).toBeTruthy()
  expect(screen.getByText(/^This part could not be shown/)).toBeTruthy()
  broken = false
  fireEvent.click(screen.getByText('Try again'))
  expect(screen.getByText('The details')).toBeTruthy()
  quiet.mockRestore()
})
