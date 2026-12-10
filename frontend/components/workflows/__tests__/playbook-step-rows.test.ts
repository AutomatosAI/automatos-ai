/**
 * The Playbook run view's rows and progress. PRD-298: a step a review gate sent back ran more
 * than once; its row shows its latest result, and progress never passes 100%. A run with no
 * repeats looks exactly as it did.
 */
import { describe, expect, it } from 'vitest'

import type { PlaybookStepResult } from '../playbook-step-progress'
import { buildStepRows, progressPercent, stepLogKey } from '../playbook-step-rows'
import type { StepReview } from '../review-gate/types'

function result(order: number, extra: Partial<PlaybookStepResult> = {}): PlaybookStepResult {
  return { step_id: `s${order}`, order, agent_id: 7, agent_name: 'Writer', status: 'success', ...extra }
}

const steps = [1, 2, 3].map((order) => ({ step_id: `s${order}`, order, prompt_template: `Do part ${order}.`, agent_id: 7 }))

const changes: StepReview = {
  verdict: 'request_changes', feedback: 'Fix the totals.', round: 1, max_loops: 2, sent_back_to: 1, outcome: 'sent_back',
}
const approve: StepReview = { verdict: 'approve', round: 2, max_loops: 2, sent_back_to: 1, outcome: 'continued' }

describe('a run with no repeats', () => {
  const results = [result(1), result(2)]

  it('has one row per step, each with its result, and the next step running', () => {
    const rows = buildStepRows({ totalSteps: 3, steps, stepResults: results, currentStep: 3, status: 'running' })
    expect(rows.map((r) => r.status)).toEqual(['success', 'success', 'running'])
    expect(rows[0]).toMatchObject({ order: 1, stepId: 's1', prompt: 'Do part 1.', agentName: 'Writer', runs: 1, rounds: [] })
    expect(rows[0].result).toBe(results[0])
    expect(rows[2]).toMatchObject({ order: 3, runs: 0, rounds: [], agentName: 'Agent 7' })
    expect(rows[2].result).toBeUndefined()
  })
  it('shows the same progress as before', () => {
    expect(progressPercent(results, 3, 'running')).toBe(67)
    expect(progressPercent([result(1), result(2, { status: 'failed' })], 3, 'failed')).toBe(33)
    expect(progressPercent(results, 3, 'completed')).toBe(100)
    expect(progressPercent([], 0, 'pending')).toBe(0)
  })
})

describe('a run whose review sent the work back', () => {
  const results = [
    result(1, { output_preview: 'first draft' }),
    result(2, { review: changes }),
    result(1, { output_preview: 'second draft', review_round: 1 }),
    result(2, { review: approve }),
  ]

  it("shows each step's latest result, how many times it ran and the rounds", () => {
    const rows = buildStepRows({ totalSteps: 3, steps, stepResults: results, currentStep: 3, status: 'running' })
    expect(rows[0].result?.output_preview).toBe('second draft')
    expect(rows[0]).toMatchObject({ runs: 2, rounds: [] })
    expect(rows[1]).toMatchObject({ runs: 2, rounds: [changes, approve] })
    expect(rows).toHaveLength(3)
  })
  it('never passes 100%', () => {
    expect(progressPercent(results, 2, 'running')).toBe(100)
    expect(progressPercent([...results, result(1)], 3, 'running')).toBe(67)
  })
  it('a step re-run with review_round and no review shows its run count and no verdict rounds', () => {
    const redone = [result(1), result(2, { review: changes }), result(1, { review_round: 1, output_preview: 'redone' })]
    const rows = buildStepRows({ totalSteps: 2, steps, stepResults: redone, currentStep: 2, status: 'running' })
    expect(rows[0]).toMatchObject({ runs: 2, rounds: [] })
    expect(rows[0].result?.output_preview).toBe('redone')
  })
  it('counts every result with no numeric order, as before', () => {
    const old = [{ ...result(1), order: undefined }, { ...result(2), order: undefined }] as unknown as PlaybookStepResult[]
    expect(progressPercent(old, 3, 'running')).toBe(67)
  })
  it('a gate step reviewing again carries review and review_round: both runs count, both rounds show', () => {
    const again: StepReview = { ...approve, sent_back_to: null }
    const reviewedTwice = [
      result(1), result(2, { review: changes }), result(1, { review_round: 1 }), result(2, { review: again, review_round: 1 }),
    ]
    const rows = buildStepRows({ totalSteps: 2, steps, stepResults: reviewedTwice, currentStep: 2, status: 'completed' })
    expect(rows[1]).toMatchObject({ runs: 2, rounds: [changes, again] })
    expect(rows[1].result?.review).toEqual(again)
  })
  it("moves a row's log key when its step runs again, so logs loaded for the earlier run are not shown", () => {
    expect(stepLogKey(1, 1)).toBe('1:1')
    expect(stepLogKey(1, 2)).not.toBe(stepLogKey(1, 1))
    expect(stepLogKey(12, 1)).not.toBe(stepLogKey(1, 21))
    const once = buildStepRows({ totalSteps: 2, steps, stepResults: [result(1)], currentStep: 2, status: 'running' })
    const twice = buildStepRows({
      totalSteps: 2, steps, stepResults: [result(1), result(2, { review: changes }), result(1, { review_round: 1 })],
      currentStep: 2, status: 'running',
    })
    expect(once[0].logKey).toBe(stepLogKey(1, 1))
    expect(twice[0].logKey).toBe(stepLogKey(1, 2))
    expect(once[1].logKey).toBe(stepLogKey(2, 0))
  })
  it('counts a step by its latest result', () => {
    const redoFailed = [result(1), result(2, { review: changes }), result(1, { status: 'failed', review_round: 1 })]
    expect(progressPercent(redoFailed, 2, 'failed')).toBe(50)
  })
})
