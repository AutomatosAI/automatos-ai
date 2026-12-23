/**
 * PRD-294 §4.8 — the answers the Prompts section's tests serve, shaped as `@/lib/api/system-prompts` types them.
 */
import type {
  PromptChange, PromptComparison, PromptTestCase, PromptTestEstimate, PromptTestRun, PromptTestRunSummary, PromptVersion,
  StoredPrompt,
} from '@/lib/api/system-prompts'

export const DRAFT_TEXT = 'You are {agent_name} of {workspace_name}. Be short.'

export const IDENTITY: StoredPrompt = {
  id: 'p1', slug: 'auto-identity', display_name: 'Auto’s identity', category: 'personality',
  description: 'Tells Auto who it is and how it speaks', placeholders: ['agent_name', 'workspace_name'], max_chars: 40_000,
  is_active: true, active_version_number: 12, active_content: 'You are {agent_name} of {workspace_name}.',
  draft_version_number: 13, version_count: 3, created_at: '2026-10-01T00:00:00Z', updated_at: '2026-12-04T09:00:00Z',
}

export const ROUTER: StoredPrompt = {
  ...IDENTITY, id: 'p2', slug: 'routing-classifier', display_name: 'Routing classifier', category: 'orchestrator',
  description: 'Decides which agent answers a message', placeholders: [], active_version_number: 7,
  active_content: 'Pick one agent.', draft_version_number: null, version_count: 7,
}

/** A made-up operator: the name the server sends beside a person's id. */
export const OPERATOR_NAME = 'Test Operator'

export const RUN_DONE: PromptTestRunSummary = {
  id: 'r1', state: 'done', draft_version_id: 'v13', draft_version_number: 13, live_version_id: 'v12',
  live_version_number: 12, route: { service: 'chatbot', provider: 'openai', model: 'model-a' }, started_by: 7,
  started_by_name: OPERATOR_NAME,
  started_at: '2026-12-04T10:00:00Z', finished_at: '2026-12-04T10:05:00Z', error: null, cases_run: 6,
  answers_changed: 2, draft_passed: 5, draft_failed: 1, live_passed: 4, live_failed: 2, total_cost: 0.042,
}

/**
 * A re-test of the live text (version 12 against itself) that the system started after a model change: no person,
 * the draft and live version the same. Its counts are the tested version's, in the `draft_*` fields.
 */
export const LIVE_RETEST: PromptTestRunSummary = {
  ...RUN_DONE, id: 'r2', draft_version_id: 'v12', draft_version_number: 12, live_version_id: 'v12',
  live_version_number: 12, started_by: null, started_by_name: null, answers_changed: 0, draft_passed: 4,
  draft_failed: 2, live_passed: 4, live_failed: 2,
}

/**
 * Version 13 saved by a named operator; version 12 by a person who is gone (an id, no name: no "by" is shown);
 * version 11 by the system (a seed).
 */
export function versionsWith(latestRun: PromptTestRunSummary | null, liveRun: PromptTestRunSummary | null = null): PromptVersion[] {
  return [
    { id: 'v13', version_number: 13, content: DRAFT_TEXT, change_note: null, status: 'draft', created_by: '7', created_by_name: OPERATOR_NAME, created_at: '2026-12-04T09:00:00Z', latest_run: latestRun },
    { id: 'v12', version_number: 12, content: IDENTITY.active_content ?? '', change_note: null, status: 'active', created_by: '9', created_by_name: null, created_at: '2026-11-18T09:00:00Z', latest_run: liveRun },
    { id: 'v11', version_number: 11, content: 'You are Auto.', change_note: 'older', status: 'archived', created_by: 'system', created_by_name: null, created_at: '2026-11-02T09:00:00Z', latest_run: null },
  ]
}

export const CHANGES: PromptChange[] = [
  { id: 'c12', action: 'make_live', from_version: 11, to_version: 12, reason: 'Shorter answers on Telegram', made_by: 7, made_by_name: OPERATOR_NAME, made_at: '2026-11-18T10:00:00Z', without_test: true },
]

export const CASE: PromptTestCase = {
  id: 'case-1', name: 'Refund question', input: { message: 'Can I get my money back?' }, must_contain: ['approval'],
  must_not_contain: [], expectation: null, seeded: true, created_by: null, created_at: '2026-12-01T00:00:00Z',
  updated_at: '2026-12-01T00:00:00Z',
}

export const ESTIMATE: PromptTestEstimate = {
  cases: 6, answer_calls: 12, judge_calls: 4, model_calls: 16, route: RUN_DONE.route,
  judge_route: { service: 'judge', provider: 'openai', model: 'model-b' }, estimated_cost: 0.042, runs_used: 1,
  basis: 'From the last run of this prompt.',
}

/** The live re-test with its one case: the answer of the version under test is in `draft`; `live` keeps the shape. */
export function liveRetestRun(): PromptTestRun {
  const answer = { answer: 'A refund needs approval.', tool_calls: [], passed: true, error: null, checks: [] }
  return {
    ...LIVE_RETEST,
    results: [{ case_id: 'case-1', name: 'Refund question', input: { message: 'Can I get my money back?' }, changed: false, live: answer, draft: answer }],
  }
}

export function runWith(extra: Partial<PromptTestRun>): PromptTestRun {
  return {
    ...RUN_DONE,
    results: [{
      case_id: 'case-1', name: 'Refund question', input: { message: 'Can I get my money back?' }, changed: true,
      live: { answer: 'I will refund it now.', tool_calls: [], passed: false, error: null, checks: [{ check: 'must_contain', text: 'approval', passed: false, why: 'Not in the answer.' }] },
      draft: { answer: 'A refund needs approval now.', tool_calls: [], passed: true, error: null, checks: [{ check: 'must_contain', text: 'approval', passed: true, why: null }] },
    }],
    ...extra,
  }
}

export const COMPARISON: PromptComparison = {
  base: versionsWith(null)[1],
  other: versionsWith(null)[0],
  lines: [
    { kind: 'same', text: 'You are the lead agent.' },
    { kind: 'removed', text: 'Promise a refund.' },
    { kind: 'added', text: 'Ask before a refund.' },
  ],
}
