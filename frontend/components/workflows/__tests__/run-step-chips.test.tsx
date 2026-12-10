/**
 * PRD-298: a run card's step chips. A step a review sent back shows once, with its latest status
 * and how many times it ran; results of old runs with no numeric order show one chip each.
 */
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { RunStepChips, type RunStepChipResult } from '../run-step-chips'

function result(order: number, agent_name: string, status: string): RunStepChipResult {
  return { order, agent_name, status, duration_ms: 0 }
}

const chipOf = (name: string) => screen.getByText(name).parentElement as HTMLElement

afterEach(() => {
  cleanup()
})

describe("a run card's step chips", () => {
  it('one chip per step, with its latest status and how many times it ran', () => {
    render(<RunStepChips results={[
      result(1, 'Builder', 'success'), result(2, 'Reviewer', 'success'), result(1, 'Builder', 'failed'),
    ]} />)
    expect(screen.getAllByText('Builder')).toHaveLength(1)
    expect(screen.getAllByText('Reviewer')).toHaveLength(1)
    expect(chipOf('Builder').className).toContain('text-destructive')
    expect(chipOf('Builder')).toHaveTextContent('ran 2 times')
    expect(chipOf('Reviewer').className).toContain('text-success')
    expect(chipOf('Reviewer')).not.toHaveTextContent('ran')
  })
  it('one chip per result, in list order, when results have no numeric order', () => {
    const old = [
      { agent_name: 'Builder', status: 'success', duration_ms: 0 },
      { agent_name: 'Builder', status: 'failed', duration_ms: 0 },
      { agent_name: 'Reviewer', status: 'success', duration_ms: 0 },
    ] as unknown as RunStepChipResult[]
    render(<RunStepChips results={old} />)
    expect(screen.getAllByText(/^(Builder|Reviewer)$/).map((el) => el.textContent)).toEqual(['Builder', 'Builder', 'Reviewer'])
    expect(screen.queryByText(/ran \d+ times/)).toBeNull()
  })
})
