/**
 * PRD-292 §4.7 (US-205) — Classic's second row of number cards: a read that failed with nothing to show is a muted
 * dash, never a 0 in the success colour; a read that answered draws as before.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { renderHook } from '@testing-library/react'

const reads = vi.hoisted(() => ({
  failed: false,
  activation: { completed_missions: 2, activated: true },
  widget: { sessions: 5, by_event_type: [{ event_type: 'open', count: 9 }] },
  mission: { total_executions: 5, finished_executions: 4, successful_executions: 3, value: 75 },
  errors: { total: 6, by_subsystem: [{ subsystem: 'llm', count: 6 }], failures: { total: 0, by_type: {} } },
}))
const AS_ANSWERED = { ...reads }
const read = <T,>(data: T) => (reads.failed ? { data: undefined, isError: true } : { data, isError: false })

vi.mock('@/hooks/use-analytics-api', () => ({
  useWorkspaceActivation: () => read(reads.activation),
  useMissionSuccessRate: () => read(reads.mission),
  useErrorsBySubsystem: () => read(reads.errors),
  useWidgetEngagement: () => read(reads.widget),
}))

import { useClassicVitals } from '../use-classic-vitals'

afterEach(() => {
  Object.assign(reads, AS_ANSWERED)
})

describe("Classic's vitals after a failed read", () => {
  it('show a muted dash on every measured card, and never the success colour', () => {
    reads.failed = true
    const { result } = renderHook(() => useClassicVitals())
    const measured = result.current
    expect(measured.map((item) => item.value)).toEqual(['—', '—', '—', '—'])
    expect(measured.every((item) => item.iconColor === 'text-muted-foreground')).toBe(true)
    expect(measured.every((item) => item.change === 'Not available')).toBe(true)
  })

  it('draw as before when the reads answered', () => {
    const { result } = renderHook(() => useClassicVitals())
    const [activation, mission, errors, widget] = result.current
    expect(activation.value).toBe(2)
    expect(mission.value).toBe('75%')
    expect(errors.value).toBe(0)
    expect(errors.iconColor).toBe('text-[hsl(var(--success))]')
    expect(widget.value).toBe(5)
  })

  it('leave out a card with no data, but never Errors, whose 0 is an answer (PRD-315 4.9)', () => {
    reads.activation = { completed_missions: 0, activated: false }
    reads.mission = { total_executions: 0, finished_executions: 0, successful_executions: 0, value: 0 }
    reads.widget = { sessions: 0, by_event_type: [] }
    const { result } = renderHook(() => useClassicVitals())
    expect(result.current.map((item) => [item.label, item.value])).toEqual([['Errors', 0]])
  })

  it('count the errors Activity lists, not the error log (PRD-315 3.1)', () => {
    reads.errors = { ...reads.errors, failures: { total: 3, by_type: { recipe: 2, task: 1 } } }
    const errors = renderHook(() => useClassicVitals()).result.current[2]
    expect(errors).toMatchObject({ label: 'Errors', value: 3, change: 'Failed runs and tickets · 24h', iconColor: 'text-destructive' })
  })

  it('give the rate beside the finished Missions it is of, and none while none has finished (PRD-315 3.2)', () => {
    expect(renderHook(() => useClassicVitals()).result.current[1].change).toBe('3 of 4 finished')
    reads.mission = { total_executions: 2, finished_executions: 0, successful_executions: 0, value: 0 }
    expect(renderHook(() => useClassicVitals()).result.current[1]).toMatchObject({ value: '—', change: 'None finished yet' })
  })
})
