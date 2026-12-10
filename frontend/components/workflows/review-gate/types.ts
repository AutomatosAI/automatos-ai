/**
 * PRD-298: a review gate on a Playbook step, and what a run records about it.
 *
 * A step may carry `review_gate`: when the step asks for changes, the run goes back to
 * the step whose order is `send_back_to`, at most `max_loops` times, then stops and asks
 * the owner. The backend checks every rule on save; the form keeps a person from building
 * a gate it would refuse.
 */

/** The gate on a step, in the API's shape. A step with no gate has no `review_gate` key. */
export interface ReviewGate {
  /** The order (1-based) of an earlier agent step that redoes the work. */
  send_back_to: number
  /** How many times this gate may send the work back in one run: 1 to 5, 2 when absent. */
  max_loops?: number
}

export type ReviewVerdict = 'approve' | 'request_changes' | 'escalate' | 'unreadable'

export type ReviewOutcome = 'continued' | 'sent_back' | 'asked_owner'

/** What a gate step's result records about its review (one per run of the step). */
export interface StepReview {
  verdict: ReviewVerdict
  feedback?: string
  round: number
  max_loops: number
  /** The step the work went back to; null unless `outcome` is `sent_back`. */
  sent_back_to: number | null
  outcome: ReviewOutcome
}

/** The two keys a run's step result may carry because of a gate. */
export interface ReviewedStepResult {
  /** On a gate step's result. */
  review?: StepReview
  /** On a step that ran again because a gate sent the work back (a gate step reviewing again carries both). */
  review_round?: number
}

/** The backend's default for `max_loops` when a gate leaves it out. */
export const REVIEW_GATE_DEFAULT_LOOPS = 2
export const REVIEW_GATE_MIN_LOOPS = 1
export const REVIEW_GATE_MAX_LOOPS = 5

/** A step type that runs no agent, so it can neither carry a gate nor be sent back to. */
export const DOCUMENT_STEP_TYPE = 'generate_document'

/** The error handling a gate step may not have: a gate that did not run must stop the run. */
export const SKIP_ERROR_HANDLING = 'skip'
