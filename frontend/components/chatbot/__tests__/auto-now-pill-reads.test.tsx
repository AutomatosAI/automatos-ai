/** The Auto now pill is on every chat page: it reads the Needs-you number it shows, and none of the rail's lists. */
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const reads = vi.hoisted(() => ({
  stats: vi.fn(() => ({ data: undefined, isLoading: false })),
  fleet: vi.fn(() => ({ data: undefined, isLoading: false })),
  questions: vi.fn(() => ({ data: undefined, isLoading: false })),
  watches: vi.fn(() => ({ data: undefined, isLoading: false })),
  needsYou: vi.fn(() => ({
    data: { total: 3, counts: { review: 3, question: 0, approval: 0, stuck: 0, failed: 0 } },
    isLoading: false,
  })),
}))
vi.mock('@/hooks/use-activity-api', () => ({ useActivityStats: reads.stats }))
vi.mock('@/hooks/use-agent-api', () => ({ useFleetState: reads.fleet }))
vi.mock('@/hooks/use-approval-grants', () => ({ useQuestions: reads.questions }))
vi.mock('@/hooks/use-watches-api', () => ({ useWatches: reads.watches }))
vi.mock('@/hooks/use-needs-you', () => ({ useNeedsYou: reads.needsYou }))

import { AutoNowPill } from '../auto-now-pill'

afterEach(cleanup)

describe('AutoNowPill', () => {
  it('shows its number from the one read behind it', () => {
    render(<AutoNowPill open={false} onToggle={vi.fn()} />)
    expect(screen.getByText('3')).toBeInTheDocument()
    expect(reads.needsYou).toHaveBeenCalled()
    for (const read of [reads.stats, reads.fleet, reads.questions, reads.watches]) expect(read).not.toHaveBeenCalled()
  })
})
