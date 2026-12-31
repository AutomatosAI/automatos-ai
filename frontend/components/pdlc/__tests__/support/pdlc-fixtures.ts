/** Made-up apps, changes and answers the PDLC tests share. */
import type {
  PdlcApp,
  PdlcApprovalPolicy,
  PdlcBranchProtection,
  PdlcChangeProof,
  PdlcGithubLinkResponse,
  PdlcModuleStatus,
} from '@/lib/api/pdlc'
import type { PdlcAppWords, PdlcChangeInWords, PdlcChangeWords, PdlcHome } from '@/lib/api/pdlc-words'

export const COMMIT_A = 'a'.repeat(40)
export const COMMIT_B = 'b'.repeat(40)

export const APP_CHECKABLE: PdlcApp = {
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

export const PROTECTION_MISSING: PdlcBranchProtection = {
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

export const POLICY_SEPARATE: PdlcApprovalPolicy = {
  policy: 'separate',
  is_default: true,
  updated_by: null,
  updated_at: null,
  asker_may_approve_standard: false,
  asker_may_approve_sensitive: false,
  sensitive_approvals_needed: 2,
}

export const GITHUB_UNLINKED: PdlcGithubLinkResponse = { linked: false, link: null }

export function makeProof(overrides: Partial<PdlcChangeProof> = {}): PdlcChangeProof {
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

export const STATUS_ON: PdlcModuleStatus = {
  enabled: true,
  module_id: 'automatos.pdlc',
  source: 'module',
  reason: null,
  sandboxes_enabled: true,
  webhook_triggers_allowed: false,
  workflow: { installed: true, definition_id: 'd1', version: 1, runs_version: 1, waits_for_confirmation: false },
}

export function changeWords(overrides: Partial<PdlcChangeWords> = {}): PdlcChangeWords {
  return {
    run_id: 'run-42',
    href: '/pdlc/changes/run-42',
    app: { id: 'app-1', name: 'Customer Portal' },
    what: 'Add card payments',
    made_by: 'Sam',
    at: '2026-12-25T18:00:00Z',
    verdict: 'not_yet',
    headline: "Don't release this yet",
    why: '2 tests failed.',
    action: 'See what to do',
    ...overrides,
  }
}

/** `in_words` of a change this person may do nothing about: each test turns on what it is about. */
export function inWords(overrides: Partial<PdlcChangeInWords> = {}): PdlcChangeInWords {
  return {
    ...changeWords(),
    checked: [{ key: 'tests', state: 'bad', text: '46 tests passed, 2 failed', items: ['Signing in with a saved password'] }],
    next: ['Sam fixes it', 'We check it again'],
    approve: { may: false, card_id: null, why_not: null, still_needed: 0, does: '', answer: null, confirm_not_author: false },
    send_back: { may: false, to: 'Sam', why_not: null, preview: '', sent_at: null },
    check_again: { may: false, why_not: null },
    ...overrides,
  }
}

export function appWords(overrides: Partial<PdlcAppWords> = {}): PdlcAppWords {
  return { id: 'app-1', name: 'Customer Portal', href: '/pdlc/apps/app-1', state: 'working', text: 'Working.', at: '2020-12-19T10:00:00Z', at_text: 'Last released', ...overrides }
}

export function home(overrides: Partial<PdlcHome> = {}): PdlcHome {
  return { waiting: [], waiting_total: 0, checking: [], apps: [], finished: [], ...overrides }
}

/** A refusal as the api client throws it. */
export function refused(status: number, detail: string): Error {
  return Object.assign(new Error(detail), { status, body: { detail } })
}

type Answer = unknown | (() => unknown)

/** Answers GETs by address (the longest one that fits); one nobody planned for fails the test. */
export function answers(routes: Readonly<Record<string, Answer>>): (path: string) => Promise<unknown> {
  const known = Object.keys(routes).sort((a, b) => b.length - a.length)
  return async (path) => {
    const route = known.find((one) => path === one || path.startsWith(`${one}?`) || (one.endsWith('/') && path.startsWith(one)))
    if (!route) throw new Error(`Unexpected GET ${path}`)
    const answer = routes[route]
    return typeof answer === 'function' ? (answer as () => unknown)() : answer
  }
}

/** Everything an app's page asks for, answered with nothing in it. */
export function appPageRoutes(overrides: Readonly<Record<string, Answer>> = {}): Record<string, Answer> {
  return {
    '/api/v1/pdlc/apps/app-1': APP_CHECKABLE,
    '/api/v1/pdlc/home': home({ apps: [appWords()] }),
    '/api/v1/pdlc/apps/app-1/protection': PROTECTION_MISSING,
    '/api/v1/pdlc/apps/app-1/open-changes': { items: [] },
    '/api/v1/pdlc/apps/app-1/environments': { environments: [] },
    '/api/v1/pdlc/apps/app-1/blueprints': { items: [], blueprints: [] },
    '/api/v1/pdlc/blueprints': { items: [], blueprints: [] },
    '/api/v1/pdlc/changes': { items: [], total: 0 },
    ...overrides,
  }
}
