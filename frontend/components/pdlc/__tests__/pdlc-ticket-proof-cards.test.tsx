/** PRD-321 Wave 2C CodeRabbit regressions for ticket-to-merge proof cards (Findings #1, #2, #3). */
import { afterEach, describe, expect, it } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'

import type { PdlcChangeProof } from '@/lib/api/pdlc'
import { BuildAndMergeCards, RoundsSummaryCard } from '../pdlc-ticket-proof-cards'

const COMMIT_A = 'a'.repeat(40)

function makeTicketProof(overrides: Partial<PdlcChangeProof> = {}): PdlcChangeProof {
  return {
    run_id: 'run-cr-1',
    definition_id: 'def-1',
    version: 1,
    workflow_kind: 'ticket_to_merge',
    title: 'Take a ticket to a merge',
    about: 'Ticket #1 -> acme/billing',
    state: 'running',
    outcome: null,
    started_at: '2026-12-25T18:00:00Z',
    ended_at: null,
    started_by: 'Alice',
    pr_url: 'https://github.com/acme/billing/pull/10',
    repo: 'acme/billing',
    pull: 10,
    commit: COMMIT_A,
    branch: 'main',
    is_fork: false,
    newer_commit_available: false,
    latest_pr_commit: null,
    app: null,
    risk: { state: 'done', tier: 'standard', is_sensitive: false, reasons: [], changed_tests: [], error: null },
    check: {
      state: 'done',
      outcome: 'passed',
      passed: true,
      counted: true,
      commit: COMMIT_A,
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
      state: null,
      name: null,
      check_run_id: null,
      commit: COMMIT_A,
      branch: 'main',
      conclusion: null,
      html_url: '',
      why: null,
      error: null,
    },
    audit_trail: [],
    ...overrides,
  }
}

afterEach(cleanup)

describe('PRD-321 Wave 2C CodeRabbit UI regressions', () => {
  it('Finding #1: requires check_passed===true when tests_added is true before showing Passed, while preserving direct pass', () => {
    render(
      <RoundsSummaryCard
        proof={makeTicketProof({
          rounds: {
            check_rounds: [],
            review_rounds: [
              { round: 1, state: 'working', passed: true, tests_added: true, findings: '', check_outcome: null, check_passed: null },
              { round: 2, state: 'done', passed: true, tests_added: true, findings: '', check_outcome: 'passed', check_passed: true },
              { round: 3, state: 'done', passed: true, tests_added: false, findings: '', check_outcome: null, check_passed: null },
            ],
            escalated: false,
            reason: null,
          },
        })}
      />,
    )

    const items = screen.getAllByRole('listitem')
    expect(items[0].textContent).toContain('working')
    expect(items[0].textContent).not.toContain('Passed')
    expect(items[1].textContent).toContain('Passed')
    expect(items[2].textContent).toContain('Passed')
  })

  it('Finding #2 & #3: shows Merge failed instead of Ready for merge on terminal merge failure and renders bounded build log when build fails without error', () => {
    render(
      <BuildAndMergeCards
        proof={makeTicketProof({
          container_build: {
            state: 'done',
            outcome: 'failed',
            passed: false,
            skipped: false,
            digest: '',
            oci_tar_sha256: '',
            dockerfile: 'Dockerfile',
            context: '.',
            log: 'ERROR: failed to solve: RUN pytest returned exit code 1',
            error: null,
          },
          merge: {
            allowed: true,
            reason: 'Allowed',
            ready: true,
            ready_state: 'done',
            merged: false,
            merge_state: 'failed',
            sha: null,
            error: 'Merge conflict on main',
          },
        })}
      />,
    )

    const buildSection = screen.getByTestId('pdlc-build-section')
    expect(buildSection.textContent).toContain('Bounded build log')
    expect(buildSection.textContent).toContain('RUN pytest returned exit code 1')

    const mergeSection = screen.getByTestId('pdlc-merge-section')
    expect(mergeSection.textContent).toContain('Merge failed')
    expect(mergeSection.textContent).not.toContain('Ready for merge')
    expect(mergeSection.textContent).toContain('Merge conflict on main')
  })
})
