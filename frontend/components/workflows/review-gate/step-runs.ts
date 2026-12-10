/**
 * PRD-298 §4.7: a run's `step_results` lists every run of every step, in the order they ran,
 * so a step a review gate sent back appears more than once with the same `order`. A run view
 * shows one row per step: its latest result, how many times it ran, and each review round.
 * Pure: the results are read, never changed.
 */
import type { ReviewedStepResult, StepReview } from './types'

/** One step's runs within a run. */
export interface StepRuns<R> {
  order: number
  /** The step's most recent result: the last one with its order. */
  latest: R
  /** How many times the step ran. */
  runs: number
  /** The review of each of its runs that carried one, in run order (a gate step only). */
  rounds: StepReview[]
}

type RunResult = { order: number } & ReviewedStepResult

/** Each step's runs, keyed by step order. A run with no repeats gives one run per step and no rounds. */
export function summariseStepRuns<R extends RunResult>(results: readonly R[]): Map<number, StepRuns<R>> {
  const byOrder = new Map<number, StepRuns<R>>()
  for (const result of results) {
    const seen = byOrder.get(result.order)
    const earlier = seen?.rounds ?? []
    byOrder.set(result.order, {
      order: result.order,
      latest: result,
      runs: (seen?.runs ?? 0) + 1,
      rounds: result.review ? [...earlier, result.review] : earlier,
    })
  }
  return byOrder
}

/** Each step's latest result, one per step, by order. */
export function latestStepResults<R extends RunResult>(results: readonly R[]): R[] {
  return Array.from(summariseStepRuns(results).values())
    .sort((a, b) => a.order - b.order)
    .map((step) => step.latest)
}
