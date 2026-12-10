/**
 * PRD-298 §4.7: a step a review gate sent back appears in `step_results` more than once with the
 * same order. The run view keeps each step's latest result, how many times it ran, and its rounds.
 */
import { describe, expect, it } from 'vitest'

import { latestStepResults, ordersAreNumeric, stepRunsInOrder, summariseStepRuns } from '../step-runs'
import type { ReviewedStepResult, StepReview } from '../types'

interface Result extends ReviewedStepResult {
  order: number
  status: string
  output_preview?: string
}

function result(order: number, extra: Partial<Result> = {}): Result {
  return { order, status: 'success', ...extra }
}

function review(round: number, verdict: StepReview['verdict'], outcome: StepReview['outcome'], feedback?: string): StepReview {
  return { verdict, round, max_loops: 2, sent_back_to: 1, outcome, ...(feedback ? { feedback } : {}) }
}

describe('a run with no repeats', () => {
  const results = [result(1, { output_preview: 'draft' }), result(2, { output_preview: 'checked' })]

  it('gives each step its one result, one run and no rounds', () => {
    const steps = summariseStepRuns(results)
    expect(steps.size).toBe(2)
    expect(steps.get(1)).toEqual({ order: 1, latest: results[0], runs: 1, rounds: [] })
    expect(steps.get(2)).toEqual({ order: 2, latest: results[1], runs: 1, rounds: [] })
  })
  it('lists the results as they were', () => {
    expect(latestStepResults(results)).toEqual(results)
  })
})

describe('a run whose review sent the work back once', () => {
  const changes = review(1, 'request_changes', 'sent_back', 'The totals do not add up.')
  const approve = review(2, 'approve', 'continued')
  const results = [
    result(1, { output_preview: 'first draft' }),
    result(2, { review: changes }),
    result(1, { output_preview: 'second draft', review_round: 1 }),
    result(2, { review: approve }),
  ]
  const unchanged = JSON.parse(JSON.stringify(results))

  it('keeps the latest result of each step and how many times it ran', () => {
    const steps = summariseStepRuns(results)
    expect(steps.get(1)?.latest.output_preview).toBe('second draft')
    expect(steps.get(1)?.runs).toBe(2)
    expect(steps.get(2)?.latest.review).toEqual(approve)
    expect(steps.get(2)?.runs).toBe(2)
  })
  it("keeps every round's review in run order, on the gate step only", () => {
    const steps = summariseStepRuns(results)
    expect(steps.get(2)?.rounds).toEqual([changes, approve])
    expect(steps.get(1)?.rounds).toEqual([])
  })
  it('lists one result per step, by order, the latest', () => {
    expect(latestStepResults(results)).toEqual([results[2], results[3]])
  })
  it('leaves the results unchanged', () => {
    summariseStepRuns(results)
    latestStepResults(results)
    expect(results).toEqual(unchanged)
  })
})

describe('merging by order only when every result has one', () => {
  it('all numeric orders with a repeat: the latest per order', () => {
    const results = [result(1, { output_preview: 'first' }), result(2), result(1, { output_preview: 'second', review_round: 1 })]
    expect(ordersAreNumeric(results)).toBe(true)
    expect(latestStepResults(results)).toEqual([results[2], results[1]])
    expect(stepRunsInOrder(results).map((step) => step.runs)).toEqual([2, 1])
  })
  it('any result without a numeric order: the list back unchanged, one entry per result', () => {
    const noOrder = { status: 'success', output_preview: 'old run' } as unknown as Result
    const textOrder = { order: '2', status: 'failed' } as unknown as Result
    const results = [noOrder, result(1), noOrder, textOrder]
    expect(ordersAreNumeric(results)).toBe(false)
    expect(latestStepResults(results)).toEqual(results)
    expect(stepRunsInOrder(results).map((step) => step.runs)).toEqual([1, 1, 1, 1])
  })
})
