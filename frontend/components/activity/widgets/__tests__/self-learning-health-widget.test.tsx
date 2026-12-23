/**
 * PRD-263 US-022 — the Self-Learning tile shows the fields the backend sends,
 * and "—" where there is no value. It read `harness.iteration` (the backend sends
 * `iteration_count`), counted `data.prescriptions` (gone with PRD-187) and showed
 * the recorder's process-global signal counter, so it showed fake zeros.
 *
 * PRD-263 US-058 — it also shows how many of HARNESS's Approvals cards are pending,
 * applied, declined and expired, from the ledger counts the backend sends. An
 * "Applied" label is back, as one of those counts: with no count sent it reads "—",
 * so it still shows no figure the backend did not send.
 */
import { describe, it, expect, vi, afterEach } from 'vitest'
import { render, screen, cleanup } from '@testing-library/react'
import type { SelfLearningHealthData } from '@/hooks/use-learning-api'

const health = vi.hoisted(() => ({
  data: undefined as SelfLearningHealthData | undefined,
  isLoading: false,
  isError: false,
}))
vi.mock('@/hooks/use-learning-api', () => ({ useSelfLearningHealth: () => health }))

import { SelfLearningHealthWidget } from '@/components/activity/widgets/self-learning-health-widget'

function payload(overrides: Partial<SelfLearningHealthData> = {}): SelfLearningHealthData {
  return {
    workspace_id: 'ws-1',
    status: 'completed',
    iteration_count: 3,
    coverage: 0.5,
    insufficient_data: 2,
    watch: 1,
    regression: 0,
    mode: 'report_only',
    signals_7d: 12,
    pending: null,
    applied: null,
    denied: null,
    expired: null,
    unavailable: [],
    ...overrides,
  }
}

/** The figure shown above a KPI's label, e.g. the "Applied" card count. */
function cardCount(label: string): string | null | undefined {
  return screen.getByText(label).parentElement?.querySelector('span')?.textContent
}

afterEach(() => {
  cleanup()
  health.data = undefined
})

describe('SelfLearningHealthWidget', () => {
  it('renders an absent iteration as "—", never 0', () => {
    health.data = payload({ status: 'scheduled_not_run_yet', iteration_count: null, coverage: null })
    render(<SelfLearningHealthWidget />)
    // PRD-292 §4.7: "Checks run", not the engine's "Iteration".
    expect(screen.getByText('Checks run: —')).toBeInTheDocument()
    expect(screen.queryByText('Checks run: 0')).not.toBeInTheDocument()
  })

  it('renders scheduled_not_run_yet as words, without underscores', () => {
    health.data = payload({ status: 'scheduled_not_run_yet', iteration_count: 0 })
    render(<SelfLearningHealthWidget />)
    expect(screen.getByText('Not run yet')).toBeInTheDocument()
    expect(screen.queryByText(/scheduled_not_run_yet/)).not.toBeInTheDocument()
  })

  it('renders coverage as a percentage', () => {
    health.data = payload({ coverage: 0.6667 })
    render(<SelfLearningHealthWidget />)
    expect(screen.getByText('67%')).toBeInTheDocument()
    expect(screen.getByText('Agents checked')).toBeInTheDocument()
  })

  it('shows the verdict counts, the 7-day signals and the mode the backend sends', () => {
    health.data = payload()
    render(<SelfLearningHealthWidget />)
    expect(screen.getByText('12')).toBeInTheDocument()
    expect(screen.getByText('Tool calls (7 days)')).toBeInTheDocument()
    // PRD-292 §4.7: the verdicts in plain words, not WATCH and REGRESSION.
    expect(screen.getByText('Worth a look')).toBeInTheDocument()
    expect(screen.getByText('Getting worse')).toBeInTheDocument()
    expect(screen.getByText('Agents with not enough data: 2')).toBeInTheDocument()
    expect(screen.getByText('· Mode Report only')).toBeInTheDocument()
    // No applied figure the backend did not send: the card count reads "—" (US-058).
    expect(cardCount('Applied')).toBe('—')
    expect(screen.queryByText('Queued')).not.toBeInTheDocument()
  })

  it('shows the pending, applied, declined and expired card counts, "—" for an absent one (US-058)', () => {
    health.data = payload({ pending: 3, applied: 1, denied: 0, expired: null })
    render(<SelfLearningHealthWidget />)
    expect(screen.getByText('Suggested changes')).toBeInTheDocument()
    expect(cardCount('Pending')).toBe('3')
    expect(cardCount('Applied')).toBe('1')
    expect(cardCount('Declined')).toBe('0')
    expect(cardCount('Expired')).toBe('—')
  })

  it('shows the mode as the owner reads it, Propose included', () => {
    health.data = payload({ mode: 'propose' })
    render(<SelfLearningHealthWidget />)
    expect(screen.getByText('· Mode Propose')).toBeInTheDocument()
  })

  it('a failed run reads in the destructive tone', () => {
    health.data = payload({ status: 'failed' })
    render(<SelfLearningHealthWidget />)
    expect(screen.getByText('Failed')).toHaveClass('text-destructive')
  })

  it('a section the backend could not read shows "—" and says it is unavailable', () => {
    health.data = payload({
      status: null, iteration_count: null, coverage: null, insufficient_data: null,
      watch: null, regression: null, mode: null, signals_7d: null, unavailable: ['harness', 'signals', 'ledger'],
    })
    render(<SelfLearningHealthWidget />)
    expect(screen.getByText('Partly unavailable')).toBeInTheDocument()
    expect(screen.getByText('The weekly check could not be read')).toBeInTheDocument()
    expect(screen.queryByText(/HARNESS/)).not.toBeInTheDocument()
    // Coverage, Watch, Regression and Signals, then the four card counts (US-058).
    expect(screen.getAllByText('—')).toHaveLength(8)
  })
})
