/**
 * PRD-292 §4.7 (US-205) — Classic's second row of number cards: a read that failed with nothing to show is a muted
 * dash, never a 0 in the success colour; a read that answered draws as before.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { renderHook } from '@testing-library/react'

const reads = vi.hoisted(() => ({ failed: false }))
const read = <T,>(data: T) => (reads.failed ? { data: undefined, isError: true } : { data, isError: false })

vi.mock('@/hooks/use-analytics-api', () => ({
  useWorkspaceActivation: () => read({ completed_missions: 2, activated: true }),
  useMissionSuccessRate: () => read({ total_executions: 4, successful_executions: 3, value: 75 }),
  useErrorsBySubsystem: () => read({ total: 0, by_subsystem: [] }),
  useWidgetEngagement: () => read({ sessions: 0, by_event_type: [] }),
}))

import { useClassicVitals } from '../use-classic-vitals'

afterEach(() => {
  reads.failed = false
})

describe("Classic's vitals after a failed read", () => {
  it('show a muted dash on every measured card, and never the success colour', () => {
    reads.failed = true
    const { result } = renderHook(() => useClassicVitals())
    const measured = result.current.slice(0, 4)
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
    expect(widget.value).toBe(0)
  })
})
