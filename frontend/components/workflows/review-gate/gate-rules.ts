/**
 * PRD-298 §4.1–4.2: the rules a review gate keeps, as the Playbook form applies them.
 * Pure: every function returns new objects and leaves its arguments alone.
 */
import type { PlaybookFormStep } from '../create-playbook-modal'
import {
  DOCUMENT_STEP_TYPE,
  REVIEW_GATE_DEFAULT_LOOPS,
  REVIEW_GATE_MAX_LOOPS,
  REVIEW_GATE_MIN_LOOPS,
  SKIP_ERROR_HANDLING,
  type ReviewGate,
} from './types'

/** The keys of a step these rules read. Studio's form steps and the API's steps both fit. */
export interface GateRuleStep {
  order: number
  type?: string
  error_handling?: string
  review_gate?: ReviewGate
}

/** True unless the step is a document step, which runs no agent. */
export function isAgentStep(step: { order: number; type?: string }): boolean {
  return step.type !== DOCUMENT_STEP_TYPE
}

/** How many times a gate may send the work back: the backend's default when it says none. */
export function loopsOf(gate: ReviewGate): number {
  return gate.max_loops ?? REVIEW_GATE_DEFAULT_LOOPS
}

/** The earlier agent steps a gate on `step` may send the work back to, by order. None for step 1. */
export function gateTargets<S extends { order: number; type?: string }>(
  steps: readonly S[],
  step: { order: number; type?: string },
): S[] {
  if (!isAgentStep(step)) return []
  return steps.filter((s) => s.order < step.order && isAgentStep(s)).sort((a, b) => a.order - b.order)
}

/** The one line a Playbook view shows for a gate. */
export function gateSummary(gate: ReviewGate): string {
  const loops = loopsOf(gate)
  return `Sends back to step ${gate.send_back_to}, up to ${loops} time${loops === 1 ? '' : 's'}.`
}

/** The gate in the API's shape: only its two keys, and `max_loops` only when it is set. */
export function toApiGate(gate: ReviewGate): ReviewGate {
  return {
    send_back_to: gate.send_back_to,
    ...(gate.max_loops != null ? { max_loops: gate.max_loops } : {}),
  }
}

/** Why the backend would refuse this step's gate (PRD-298 §4.2), or null when it would not. */
export function gateProblem<S extends GateRuleStep>(steps: readonly S[], step: S): string | null {
  const gate = step.review_gate
  if (!gate) return null
  if (!isAgentStep(step)) return `Step ${step.order}: a document step cannot have a review gate`
  const targets = gateTargets(steps, step)
  if (!targets.some((s) => s.order === gate.send_back_to)) {
    return `Step ${step.order}: the review gate must send the work back to an earlier agent step`
  }
  if (step.error_handling === SKIP_ERROR_HANDLING) {
    return `Step ${step.order}: a step with a review gate cannot use "Skip Step" error handling`
  }
  const loops = loopsOf(gate)
  if (!Number.isInteger(loops) || loops < REVIEW_GATE_MIN_LOOPS || loops > REVIEW_GATE_MAX_LOOPS) {
    return `Step ${step.order}: a review gate sends the work back ${REVIEW_GATE_MIN_LOOPS} to ${REVIEW_GATE_MAX_LOOPS} times`
  }
  return null
}

/** The first gate problem in a Playbook's steps, or null. */
export function firstGateProblem<S extends GateRuleStep>(steps: readonly S[]): string | null {
  for (const step of steps) {
    const problem = gateProblem(steps, step)
    if (problem) return problem
  }
  return null
}

/** A copy of the step with no `review_gate` key at all. */
function withoutGate(step: PlaybookFormStep): PlaybookFormStep {
  const { review_gate: _cleared, ...rest } = step
  return rest
}

/** The steps with the gate on the step at `index` set, or removed when `gate` is undefined. */
export function withGate(
  steps: readonly PlaybookFormStep[],
  index: number,
  gate: ReviewGate | undefined,
): PlaybookFormStep[] {
  return steps.map((step, i) => {
    if (i !== index) return step
    return gate ? { ...step, review_gate: { ...gate } } : withoutGate(step)
  })
}

/** A new gate for the step at `index`: back to the nearest earlier agent step, the default number of times. */
export function defaultGate(steps: readonly PlaybookFormStep[], index: number): ReviewGate | undefined {
  const step = steps[index]
  if (!step) return undefined
  const targets = gateTargets(steps, step)
  const nearest = targets[targets.length - 1]
  return nearest ? { send_back_to: nearest.order, max_loops: REVIEW_GATE_DEFAULT_LOOPS } : undefined
}

/**
 * After steps were moved or removed, each gate follows the step it sent work back to, under that
 * step's new order. A gate whose step is gone, or is no longer an earlier agent step, is cleared.
 * `before` is the list as it was (the gates' orders refer to it); `after` is the renumbered list.
 * Returns the new steps and the orders of the steps whose gate was cleared.
 */
export function regateAfterEdit(
  before: readonly PlaybookFormStep[],
  after: readonly PlaybookFormStep[],
): { steps: PlaybookFormStep[]; cleared: number[] } {
  const idByOrder = new Map(before.map((s) => [s.order, s.step_id] as const))
  const steps = after.map((step) => {
    const gate = step.review_gate
    if (!gate) return step
    const targetId = idByOrder.get(gate.send_back_to)
    const target = gateTargets(after, step).find((s) => s.step_id === targetId)
    return target ? { ...step, review_gate: { ...gate, send_back_to: target.order } } : withoutGate(step)
  })
  const cleared = steps.filter((s, i) => after[i].review_gate && !s.review_gate).map((s) => s.order)
  return { steps, cleared }
}
