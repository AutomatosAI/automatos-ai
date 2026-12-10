/**
 * The rows of a Playbook run view (PlaybookStepProgress): one per step, each showing the
 * step's latest result. PRD-298: a step a review gate sent back ran more than once, so a
 * row also carries how many times it ran and each review round. Pure.
 */
import type { PlaybookStepResult } from './playbook-step-progress'
import { stepRunsInOrder, summariseStepRuns } from './review-gate/step-runs'
import type { StepReview } from './review-gate/types'

export type PlaybookRunStatus = 'pending' | 'running' | 'completed' | 'failed'

type StepStatus = PlaybookStepResult['status']

/** The Playbook's own step, as the run view is given it. */
export interface PlaybookRunStepDef {
  step_id: string
  order: number
  prompt_template: string
  agent_id: number
}

export interface PlaybookStepRow {
  order: number
  stepId: string
  prompt: string
  agentName: string
  agentId: number
  status: StepStatus
  /** The step's latest result. */
  result?: PlaybookStepResult
  /** How many times the step ran (0 before it first runs). */
  runs: number
  /** Each review round, in run order: a gate step only. */
  rounds: StepReview[]
  /** The key of the attempt this row shows, for anything cached per run of the step (its full logs). */
  logKey: string
}

export interface PlaybookStepRowInputs {
  totalSteps: number
  steps?: ReadonlyArray<PlaybookRunStepDef>
  stepResults: readonly PlaybookStepResult[]
  currentStep: number
  status: PlaybookRunStatus
}

/**
 * The key of one attempt of a step: its order and how many times it has run. When a review sends
 * the work back, the step's row moves to a new key, so logs loaded for the earlier run are not shown.
 */
export function stepLogKey(order: number, runs: number): string {
  return `${order}:${runs}`
}

/** A step with no result yet: done if the run is past it, running if it is the current one. */
function statusWithoutResult(order: number, currentStep: number, status: PlaybookRunStatus): StepStatus {
  if (order < currentStep) return 'success'
  return order === currentStep && status === 'running' ? 'running' : 'pending'
}

/** One row per step, merging the Playbook's steps with each step's latest result. */
export function buildStepRows({ totalSteps, steps, stepResults, currentStep, status }: PlaybookStepRowInputs): PlaybookStepRow[] {
  const byOrder = summariseStepRuns(stepResults)
  return Array.from({ length: totalSteps }, (_, i) => {
    const order = i + 1
    const stepDef = steps?.[i]
    const stepRuns = byOrder.get(order)
    const result = stepRuns?.latest
    return {
      order,
      stepId: stepDef?.step_id || result?.step_id || `step-${order}`,
      prompt: stepDef?.prompt_template || result?.prompt_template || '',
      agentName: result?.agent_name || `Agent ${stepDef?.agent_id || '?'}`,
      agentId: stepDef?.agent_id || result?.agent_id || 0,
      status: result?.status || statusWithoutResult(order, currentStep, status),
      result,
      runs: stepRuns?.runs ?? 0,
      rounds: stepRuns?.rounds ?? [],
      logKey: stepLogKey(order, stepRuns?.runs ?? 0),
    }
  })
}

/**
 * The run's progress, 0 to 100: the share of steps whose latest result succeeded. A step that
 * ran three times counts once, so a run that loops never passes 100%; a run with no repeats
 * gives what it always gave, and so do results with no numeric order (each counts, as before).
 */
export function progressPercent(stepResults: readonly PlaybookStepResult[], totalSteps: number, status: PlaybookRunStatus): number {
  if (status === 'completed') return 100
  if (!(totalSteps > 0)) return 0
  const succeeded = stepRunsInOrder(stepResults).filter((step) => step.latest.status === 'success').length
  return Math.min(100, Math.round((succeeded / totalSteps) * 100))
}
