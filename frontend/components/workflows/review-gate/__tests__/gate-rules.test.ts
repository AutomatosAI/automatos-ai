/**
 * PRD-298 §4.1–4.2: the review gate rules the Playbook form applies, so it never builds a gate
 * the backend refuses, and so moving or removing steps never leaves a broken gate behind.
 */
import { describe, expect, it } from 'vitest'

import type { PlaybookFormStep } from '../../create-playbook-modal'
import {
  defaultGate,
  firstGateProblem,
  type GateRuleStep,
  gateProblem,
  gateSummary,
  gateTargets,
  regateAfterEdit,
  toApiGate,
  withGate,
} from '../gate-rules'
import type { ReviewGate } from '../types'

function step(order: number, extra: Partial<PlaybookFormStep> = {}): PlaybookFormStep {
  return {
    step_id: `s${order}`, order, agent_id: '7', prompt_template: `Do part ${order}.`, error_handling: 'stop', pre_exec: '',
    ...extra,
  }
}

const renumber = (steps: PlaybookFormStep[]) => steps.map((s, i) => ({ ...s, order: i + 1 }))

describe('which steps a gate may send the work back to', () => {
  const docStep = { ...step(2), type: 'generate_document' }
  const steps = [step(1), docStep, step(3), step(4)]

  it('none from step 1', () => {
    expect(gateTargets(steps, steps[0])).toEqual([])
  })
  it('every earlier agent step, never a document step or a later step', () => {
    expect(gateTargets(steps, steps[2]).map((s) => s.order)).toEqual([1])
    expect(gateTargets(steps, steps[3]).map((s) => s.order)).toEqual([1, 3])
  })
  it('none from a document step', () => {
    expect(gateTargets(steps, docStep)).toEqual([])
  })
})

describe('the one line a Playbook view shows', () => {
  it('names the step and the times', () => {
    expect(gateSummary({ send_back_to: 1, max_loops: 3 })).toBe('Sends back to step 1, up to 3 times.')
    expect(gateSummary({ send_back_to: 2, max_loops: 1 })).toBe('Sends back to step 2, up to 1 time.')
  })
  it('says 2 times when the gate leaves the number out, as the backend does', () => {
    expect(gateSummary({ send_back_to: 2 })).toBe('Sends back to step 2, up to 2 times.')
  })
})

describe('the gate in the API shape', () => {
  it('keeps only its two keys, and max_loops only when set', () => {
    const loose = { send_back_to: 1, colour: 'red' } as unknown as ReviewGate
    expect(toApiGate(loose)).toEqual({ send_back_to: 1 })
    expect(toApiGate(loose)).not.toHaveProperty('max_loops')
    expect(toApiGate({ send_back_to: 1, max_loops: 4 })).toEqual({ send_back_to: 1, max_loops: 4 })
  })
})

describe('a gate the backend would refuse is caught before it is sent', () => {
  const gated = (gate: ReviewGate, extra: Partial<PlaybookFormStep> = {}) => [step(1), step(2), step(3, { review_gate: gate, ...extra })]

  it('passes a gate back to an earlier agent step', () => {
    expect(firstGateProblem(gated({ send_back_to: 1, max_loops: 5 }))).toBeNull()
    expect(firstGateProblem([step(1), step(2)])).toBeNull()
  })
  // Step 3 itself, a later step, a step that does not exist.
  it.each([3, 4, 9])('refuses a gate that sends back to step %s', (target) => {
    expect(firstGateProblem(gated({ send_back_to: target }))).toMatch(/^Step 3: .*earlier agent step/)
  })
  it('refuses a gate that names a document step, and a gate on a document step', () => {
    const steps = [step(1), { ...step(2), type: 'generate_document' }, step(3, { review_gate: { send_back_to: 2 } })]
    expect(firstGateProblem(steps)).toMatch(/^Step 3: /)
    const onDocument = { ...step(2), type: 'generate_document', review_gate: { send_back_to: 1 } }
    expect(gateProblem<GateRuleStep>([step(1), onDocument], onDocument)).toMatch(/document step/)
  })
  it('refuses a gate on a step that skips on error', () => {
    expect(firstGateProblem(gated({ send_back_to: 1 }, { error_handling: 'skip' }))).toMatch(/Skip Step/)
  })
  it.each([0, 6, 2.5])('refuses %s times', (loops) => {
    expect(firstGateProblem(gated({ send_back_to: 1, max_loops: loops }))).toMatch(/1 to 5 times/)
  })
})

describe('setting and removing a gate', () => {
  it('a new gate goes back to the nearest earlier step, 2 times; none on step 1', () => {
    const steps = [step(1), step(2), step(3)]
    expect(defaultGate(steps, 2)).toEqual({ send_back_to: 2, max_loops: 2 })
    expect(defaultGate(steps, 0)).toBeUndefined()
  })
  it('sets a copy, and removing it leaves no review_gate key; the steps given are not changed', () => {
    const steps = [step(1), step(2)]
    const on = withGate(steps, 1, { send_back_to: 1, max_loops: 3 })
    expect(on[1].review_gate).toEqual({ send_back_to: 1, max_loops: 3 })
    expect(steps[1]).not.toHaveProperty('review_gate')
    const off = withGate(on, 1, undefined)
    expect(off[1]).not.toHaveProperty('review_gate')
    expect(on[1].review_gate).toEqual({ send_back_to: 1, max_loops: 3 })
  })
})

describe('moving or removing steps never leaves a broken gate', () => {
  it('a gate follows the step it sends back to when that step moves', () => {
    const before = [step(1), step(2), step(3, { review_gate: { send_back_to: 1, max_loops: 3 } })]
    const after = renumber([before[1], before[0], before[2]])
    const { steps, cleared } = regateAfterEdit(before, after)
    expect(steps[2].review_gate).toEqual({ send_back_to: 2, max_loops: 3 })
    expect(cleared).toEqual([])
    expect(before[2].review_gate).toEqual({ send_back_to: 1, max_loops: 3 })
  })
  it('a gate moved above the step it sends back to is cleared, and says which', () => {
    const before = [step(1), step(2, { review_gate: { send_back_to: 1 } })]
    const { steps, cleared } = regateAfterEdit(before, renumber([before[1], before[0]]))
    expect(steps[0]).not.toHaveProperty('review_gate')
    expect(cleared).toEqual([1])
  })
  it('a gate whose step is removed is cleared', () => {
    const before = [step(1), step(2), step(3, { review_gate: { send_back_to: 2 } })]
    const { steps, cleared } = regateAfterEdit(before, renumber([before[0], before[2]]))
    expect(steps[1]).not.toHaveProperty('review_gate')
    expect(cleared).toEqual([2])
  })
  it('removing another step keeps the gate on its step under the new number', () => {
    const before = [step(1), step(2), step(3, { review_gate: { send_back_to: 2 } })]
    const { steps, cleared } = regateAfterEdit(before, renumber([before[1], before[2]]))
    expect(steps[1].review_gate).toEqual({ send_back_to: 1 })
    expect(cleared).toEqual([])
  })
})
