/**
 * PRD-298 US-203: on a run view's row, a step that ran more than once says how many times, and a
 * gate step shows each round's verdict; expanded, each round's feedback. A step with no repeats and
 * no review shows nothing new.
 */
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { ReviewRoundFeedback, StepRunsLine } from '../review-rounds'
import type { StepReview } from '../types'

const changes: StepReview = {
  verdict: 'request_changes', feedback: 'The totals do not add up.', round: 1, max_loops: 2, sent_back_to: 1, outcome: 'sent_back',
}
const approve: StepReview = { verdict: 'approve', round: 2, max_loops: 2, sent_back_to: 1, outcome: 'continued' }
const escalate: StepReview = { verdict: 'escalate', round: 1, max_loops: 2, sent_back_to: 1, outcome: 'asked_owner' }
const unreadable: StepReview = { verdict: 'unreadable', round: 1, max_loops: 2, sent_back_to: 1, outcome: 'asked_owner' }

afterEach(() => {
  cleanup()
})

describe("a step's row", () => {
  it('shows nothing new for a step that ran once with no review', () => {
    const { container } = render(<StepRunsLine runs={1} rounds={[]} />)
    expect(container).toBeEmptyDOMElement()
  })
  it('says how many times a step ran', () => {
    render(<StepRunsLine runs={3} rounds={[]} />)
    expect(screen.getByText('ran 3 times')).toBeInTheDocument()
  })
  it("shows each round's verdict in run order", () => {
    render(<StepRunsLine runs={2} rounds={[changes, approve]} />)
    expect(screen.getByText('ran 2 times')).toBeInTheDocument()
    const verdicts = screen.getAllByText(/^(Asked for changes|Approved)$/).map((el) => el.textContent)
    expect(verdicts).toEqual(['Asked for changes', 'Approved'])
  })
})

describe("a gate step's expanded row", () => {
  it("shows each round's verdict, what it did and its feedback", () => {
    render(<ReviewRoundFeedback rounds={[changes, approve]} />)
    expect(screen.getByText('Round 1')).toBeInTheDocument()
    expect(screen.getByText('Round 2')).toBeInTheDocument()
    expect(screen.getByText('The totals do not add up.')).toBeInTheDocument()
    expect(screen.getByText('sent back to step 1')).toBeInTheDocument()
    expect(screen.getByText('the run carried on')).toBeInTheDocument()
  })
  it('names a request for a person and a verdict that could not be read', () => {
    render(<ReviewRoundFeedback rounds={[escalate, unreadable]} />)
    expect(screen.getByText('Asked for a person')).toBeInTheDocument()
    expect(screen.getByText('No readable verdict')).toBeInTheDocument()
    expect(screen.getAllByText('the run stopped and asked you')).toHaveLength(2)
  })
  it('names no step on a round that did not send the work back (the record has sent_back_to: null)', () => {
    const carriedOn: StepReview = { ...approve, sent_back_to: null }
    const askedOwner: StepReview = { ...escalate, sent_back_to: null }
    render(<ReviewRoundFeedback rounds={[carriedOn, askedOwner]} />)
    expect(screen.getByText('the run carried on')).toBeInTheDocument()
    expect(screen.getByText('the run stopped and asked you')).toBeInTheDocument()
    expect(screen.queryByText(/step null|sent back/)).toBeNull()
  })
  it('shows nothing when the step has no review', () => {
    const { container } = render(<ReviewRoundFeedback rounds={[]} />)
    expect(container).toBeEmptyDOMElement()
  })
})
