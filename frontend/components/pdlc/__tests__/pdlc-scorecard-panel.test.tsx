/** PRD-325 Wave 2: Verification Scorecard panel and API helper. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen, within } from '@testing-library/react'

const api = vi.hoisted(() => ({
  get: vi.fn(),
  post: vi.fn(),
  put: vi.fn(),
  patch: vi.fn(),
  delete: vi.fn(),
}))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))

import type { PdlcChangeProof, PdlcVerificationScorecard } from '@/lib/api/pdlc'
import { getVerificationScorecard } from '@/lib/api/pdlc-scorecard'
import { PdlcScorecardPanel } from '../pdlc-scorecard-panel'

const BASE_PROOF: PdlcChangeProof = {
  run_id: 'run-325-w2',
  definition_id: 'def-1',
  version: 1,
  title: 'Take a ticket to a merge',
  about: 'acme/api#42',
  state: 'finished',
  outcome: 'passed',
  started_at: '2026-12-29T18:00:00Z',
  ended_at: '2026-12-29T18:05:00Z',
  started_by: 'Alice',
  pr_url: 'https://github.com/acme/api/pull/42',
  repo: 'acme/api',
  pull: 42,
  commit: 'a'.repeat(40),
  branch: 'main',
  is_fork: false,
  newer_commit_available: false,
  latest_pr_commit: null,
  app: null,
  risk: { state: 'done', tier: 'routine', is_sensitive: false, reasons: [], changed_tests: [], error: null },
  check: {
    state: 'done',
    outcome: 'passed',
    passed: true,
    counted: true,
    commit: 'a'.repeat(40),
    tests_run: 10,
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
    posted: false,
    state: 'off',
    name: null,
    check_run_id: null,
    commit: null,
    branch: null,
    conclusion: null,
    html_url: '',
    why: null,
    error: null,
  },
  audit_trail: [],
}

function makeScorecard(overrides: Partial<PdlcVerificationScorecard> = {}): PdlcVerificationScorecard {
  return {
    run_id: 'run-325-w2',
    repo: 'acme/api',
    pull: 42,
    base_sha: 'a'.repeat(40),
    head_sha: 'b'.repeat(40),
    check_outcome: 'passed',
    ac_coverage: {
      expected: ['AC-01'],
      verified: ['AC-01'],
      failed: [],
      missing: [],
      coverage_ratio: 1.0,
      complete: true,
      warnings: [],
    },
    test_integrity: {
      verdict: 'ALLOW',
      passed: true,
      escalates_to_sensitive: false,
      base_check_cmd: 'pytest -q',
      base_config_sha256: 'd'.repeat(64),
      pr_attempted_harness_override: false,
      finding_codes: [],
      findings: [],
      elapsed_ms: 12.4,
    },
    review_attestation: {
      present: true,
      event_id: 'evt_1',
      attestation_sha256: 'c'.repeat(64),
      verdict_kind: 'advisory',
      blocking: false,
      digest_valid: true,
      signature_status: 'intact',
      verified: true,
      commit_matches: true,
      telemetry_present: true,
    },
    speed_to_verified_good_seconds: 318.4,
    cost_per_verified_task_usd: 0.4215,
    speed: {
      complete: true,
      intake_to_check_seconds: 210.1,
      intake_to_review_attestation_seconds: 318.4,
      total_run_wall_seconds: 325.0,
      gaps: [],
    },
    cost: {
      complete: true,
      partial_cost_usd: 0.4215,
      run_llm_cost_usd: 0.312,
      review_llm_cost_usd: 0.098,
      sandbox_seconds: 517.5,
      sandbox_cost_usd: 0.0115,
      sandbox_rate_usd_per_hour: 0.08,
      gaps: [],
    },
    base_risk_tier: 'routine',
    final_risk_tier: 'routine',
    escalation_reasons: [],
    is_verified_good: true,
    merge_blocked: false,
    block_reasons: [],
    routing_decision: 'auto_eligible',
    standing_rule_opted_in: true,
    standing_rule_name: 'routine-docs-auto-merge',
    telemetry_gaps: [],
    ...overrides,
  }
}

beforeEach(() => {
  api.get.mockReset()
})

afterEach(cleanup)

describe('PdlcScorecardPanel', () => {
  it('renders graceful legacy empty state when proof.scorecard is absent', () => {
    render(<PdlcScorecardPanel proof={BASE_PROOF} />)

    const panel = screen.getByTestId('pdlc-scorecard-panel')
    expect(within(panel).getByTestId('pdlc-scorecard-empty').textContent).toContain('pre-PRD-325')
    expect(screen.queryByTestId('pdlc-scorecard-ac')).toBeNull()
  })

  it('renders auto_eligible happy path with standing rule, 4 KPI cards, and speed/cost', () => {
    render(<PdlcScorecardPanel proof={{ ...BASE_PROOF, scorecard: makeScorecard() }} />)

    const panel = screen.getByTestId('pdlc-scorecard-panel')
    expect(panel.textContent).toContain('auto_eligible')
    expect(screen.getByTestId('pdlc-scorecard-standing-rule').textContent).toContain('routine-docs-auto-merge')
    expect(screen.getByTestId('pdlc-scorecard-ac').textContent).toContain('1/1')
    expect(screen.getByTestId('pdlc-scorecard-ac').textContent).toContain('100%')
    expect(screen.getByTestId('pdlc-scorecard-sec08').textContent).toContain('ALLOW')
    expect(screen.getByTestId('pdlc-scorecard-attestation').textContent).toContain('verified')
    expect(screen.getByTestId('pdlc-scorecard-attestation').textContent).toContain('sha256:cccccccccccc')
    expect(screen.getByTestId('pdlc-scorecard-speed-cost').textContent).toContain('318.4s')
    expect(screen.getByTestId('pdlc-scorecard-speed-cost').textContent).toContain('$0.4215')
    expect(screen.queryByTestId('pdlc-scorecard-alert')).toBeNull()
  })

  it('renders SEC-08 ESCALATE routing to segregated_four_eyes with block and escalation alerts', () => {
    const scorecard = makeScorecard({
      base_risk_tier: 'routine',
      final_risk_tier: 'sensitive',
      routing_decision: 'segregated_four_eyes',
      standing_rule_opted_in: false,
      standing_rule_name: null,
      is_verified_good: false,
      merge_blocked: true,
      block_reasons: ['Harness override blocked merge'],
      escalation_reasons: ['SEC-08 detected deleted test'],
      ac_coverage: {
        expected: ['AC-01', 'AC-02'],
        verified: ['AC-01'],
        failed: ['AC-02'],
        missing: [],
        coverage_ratio: 0.5,
        complete: false,
        warnings: [],
      },
      test_integrity: {
        verdict: 'ESCALATE',
        passed: false,
        escalates_to_sensitive: true,
        base_check_cmd: 'pytest -q',
        base_config_sha256: 'd'.repeat(64),
        pr_attempted_harness_override: true,
        finding_codes: ['TEST_DELETED', 'HARNESS_OVERRIDE'],
        findings: [],
        elapsed_ms: 19.1,
      },
      review_attestation: {
        present: true,
        event_id: 'evt_2',
        attestation_sha256: 'e'.repeat(64),
        verdict_kind: 'blocking',
        blocking: true,
        digest_valid: false,
        signature_status: 'invalid',
        verified: false,
        commit_matches: false,
        telemetry_present: true,
      },
    })

    render(<PdlcScorecardPanel proof={{ ...BASE_PROOF, scorecard }} />)

    const panel = screen.getByTestId('pdlc-scorecard-panel')
    expect(panel.textContent).toContain('segregated_four_eyes')
    expect(panel.textContent).toContain('routine → sensitive')
    expect(screen.queryByTestId('pdlc-scorecard-standing-rule')).toBeNull()

    const alert = screen.getByTestId('pdlc-scorecard-alert')
    expect(alert.textContent).toContain('Merge blocked')
    expect(alert.textContent).toContain('Harness override blocked merge')
    expect(alert.textContent).toContain('SEC-08 detected deleted test')

    const sec08 = screen.getByTestId('pdlc-scorecard-sec08')
    expect(sec08.textContent).toContain('ESCALATE')
    expect(sec08.textContent).toContain('Harness override attempted')
    expect(sec08.textContent).toContain('TEST_DELETED, HARNESS_OVERRIDE')

    expect(screen.getByTestId('pdlc-scorecard-ac').textContent).toContain('Failed: AC-02')
    expect(screen.getByTestId('pdlc-scorecard-attestation').textContent).toContain('tampered')
  })

  it('renders Unavailable and telemetry gaps when speed/cost are null — never $0.00 or 0.0s', () => {
    const scorecard = makeScorecard({
      speed_to_verified_good_seconds: null,
      cost_per_verified_task_usd: null,
      telemetry_gaps: ['missing_review_attestation_ts', 'missing_sandbox_cost'],
      review_attestation: {
        present: false,
        event_id: null,
        attestation_sha256: null,
        verdict_kind: null,
        blocking: false,
        digest_valid: null,
        signature_status: null,
        verified: false,
        commit_matches: null,
        telemetry_present: false,
      },
    })

    render(<PdlcScorecardPanel proof={{ ...BASE_PROOF, scorecard }} />)

    const speedCost = screen.getByTestId('pdlc-scorecard-speed-cost')
    expect(speedCost.textContent).not.toContain('$0.00')
    expect(speedCost.textContent).not.toContain('0.0s')
    expect(within(speedCost).getAllByText('Unavailable')).toHaveLength(2)

    const gaps = screen.getByTestId('pdlc-scorecard-telemetry-gaps')
    expect(gaps.textContent).toContain('missing_review_attestation_ts')
    expect(gaps.textContent).toContain('missing_sandbox_cost')
    expect(speedCost.textContent).toContain('Telemetry incomplete (2 fields missing)')

    expect(screen.getByTestId('pdlc-scorecard-attestation').textContent).toContain('missing')
  })

  it('renders n/a when no expected ACs exist and shows SEC-08 recovery hint on ERROR', () => {
    const scorecard = makeScorecard({
      ac_coverage: {
        expected: [],
        verified: [],
        failed: [],
        missing: [],
        coverage_ratio: 1,
        complete: true,
        warnings: ['no_living_spec'],
      },
      test_integrity: {
        verdict: 'ERROR',
        passed: false,
        escalates_to_sensitive: true,
        pr_attempted_harness_override: false,
        base_check_cmd: null,
        base_config_sha256: null,
        elapsed_ms: 0,
        finding_codes: ['missing_test_integrity'],
        findings: [],
      },
    })
    render(<PdlcScorecardPanel proof={{ ...BASE_PROOF, scorecard }} />)
    expect(screen.getByTestId('pdlc-scorecard-ac').textContent).toContain('0/0')
    expect(screen.getByTestId('pdlc-scorecard-ac').textContent).toContain('n/a')
    expect(screen.getByTestId('pdlc-scorecard-ac').textContent).not.toContain('100%')
    expect(screen.getByTestId('pdlc-scorecard-sec08').textContent).toContain('Run a sandbox check')
  })

  it('renders unverified (not tampered) when signature_status is key_unknown or not_signed', () => {
    for (const signature_status of ['key_unknown', 'not_signed', 'unsigned'] as const) {
      cleanup()
      const scorecard = makeScorecard({
        review_attestation: {
          present: true,
          event_id: 'evt_u',
          attestation_sha256: 'f'.repeat(64),
          verdict_kind: 'advisory',
          blocking: false,
          digest_valid: true,
          signature_status,
          verified: false,
          commit_matches: true,
          telemetry_present: true,
        },
      })
      render(<PdlcScorecardPanel proof={{ ...BASE_PROOF, scorecard }} />)
      const card = screen.getByTestId('pdlc-scorecard-attestation')
      expect(card.textContent).toContain('unverified')
      expect(card.textContent).not.toContain('tampered')
    }
  })
})

describe('getVerificationScorecard', () => {
  it('routes through apiClient with encoded runId', async () => {
    api.get.mockResolvedValueOnce(makeScorecard())
    await getVerificationScorecard('run/42')
    expect(api.get).toHaveBeenCalledWith('/api/v1/pdlc/changes/run%2F42/scorecard')
  })
})
