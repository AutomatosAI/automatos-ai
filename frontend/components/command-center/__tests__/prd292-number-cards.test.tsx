/**
 * PRD-292 §4.7–§4.9 (US-205's strips, US-206, US-207) — the two number strips:
 * - each card with a list opens it; Cache-hit and $/req open Analytics for workspace admins only; a card with no list
 *   is not a link;
 * - the reads that can follow the page's period do, and each card names its window when it is not the period on
 *   screen;
 * - a failed read is a muted dash, never a 0 and never a healthy colour;
 * - a card whose read answered that there is nothing to show yet is left out (PRD-315 4.9).
 */
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, within } from '@testing-library/react'

type Read = { data?: unknown; isError?: boolean }
const r = vi.hoisted(() => ({
  role: { workspace: { id: 'w1', role: 'member' } } as { workspace: { id: string; role: string } } | null,
  stats: {} as Read,
  needsYou: {} as Read,
  heartbeats: {} as Read,
  cost: {} as Read,
  errors: {} as Read,
  mission: {} as Read,
  health: {} as Record<'activation' | 'widget' | 'primitives' | 'slos' | 'substrate' | 'fresh', Read>,
  calls: {} as Record<string, unknown[]>,
  /** Notes the argument a read was asked with, and hands back its answer. */
  answer(name: string, arg: unknown, read: Read): Read {
    r.calls[name] = [...(r.calls[name] ?? []), arg]
    return read
  },
}))

vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => r.role }))
vi.mock('@/hooks/use-activity-api', () => ({
  useActivityStats: (period: unknown) => r.answer('stats', period, r.stats),
}))
vi.mock('@/hooks/use-needs-you', () => ({ useNeedsYou: () => r.needsYou }))
vi.mock('@/hooks/use-heartbeats-api', () => ({ useHeartbeats: () => r.heartbeats }))
vi.mock('@/hooks/unified-analytics/cost-headline', () => ({
  useCostHeadline: (days: unknown) => r.answer('cost', days, r.cost),
}))
vi.mock('@/hooks/use-analytics-api', () => ({
  useWorkspaceActivation: () => r.health.activation,
  useMissionSuccessRate: () => r.mission,
  useErrorsBySubsystem: (span: unknown) => r.answer('errors', span, r.errors),
  useWidgetEngagement: (span: unknown) => r.answer('widget', span, r.health.widget),
  usePrimitiveHealth: () => r.health.primitives,
  useSLOs: (span: unknown) => r.answer('slos', span, r.health.slos),
  useSubstrateHealth: (span: unknown) => r.answer('substrate', span, r.health.substrate),
  useDeliverableFreshness: () => r.health.fresh,
  useCommerceIntegrity: () => ({ data: undefined }),
}))
vi.mock('@/hooks/use-governance', () => ({
  useGovernanceStatus: () => ({ data: { policy_plane: { enforcing: true } } }),
}))

import { StatsStrip } from '../stats-strip'
import { IsItWorkingStrip } from '../is-it-working-strip'

/** The card a label heads: the link or the plain cell. */
function card(label: string): HTMLElement {
  return screen.getByText(label).closest('.cell') as HTMLElement
}
function hrefOf(label: string): string | null {
  const el = card(label)
  return el.tagName === 'A' ? el.getAttribute('href') : null
}
function valueOf(label: string): HTMLElement {
  return card(label).querySelector('.v') as HTMLElement
}
function windowOf(label: string): string | null {
  return within(card(label)).queryByTestId('card-window')?.textContent ?? null
}

const SUMMARY_7D = { period: '7d', periodVisible: true } as const
const SUMMARY_1D = { period: '1d', periodVisible: true } as const

beforeEach(() => {
  r.role = { workspace: { id: 'w1', role: 'member' } }
  r.stats = { data: { working_now: 2, agents_active: 1, tasks_in_queue: 3 } }
  r.needsYou = { data: { total: 4 } }
  r.heartbeats = { data: { heartbeats: [{ enabled: true }, { enabled: false }] } }
  r.cost = { data: { summary: { totalCost: 2, totalRequests: 400, cacheShare: 0.25, cacheReadTokens: 12_000 } } }
  r.errors = {
    data: {
      total: 6,
      by_subsystem: [{ subsystem: 'tools', count: 6, rate: 1 }],
      failures: { total: 3, by_type: { recipe: 2, routine: 0, task: 1 } },
    },
  }
  r.mission = { data: { value: 90, total_executions: 14, finished_executions: 10, successful_executions: 9 } }
  r.health = {
    activation: { data: { activated: true, completed_missions: 4 } },
    widget: { data: { sessions: 2, by_event_type: [] } },
    // Not answered yet: their cards are drawn while they are read.
    primitives: { data: undefined },
    slos: { data: undefined },
    substrate: { data: undefined },
    fresh: { data: { total: 3, age_seconds: 7200 } },
  }
  r.calls = {}
})

describe('the workforce strip’s cards open their lists', () => {
  it('Working and Queue open Board, Agents Agent Management, Attention the Needs you list on Summary', () => {
    render(<StatsStrip frame={SUMMARY_1D} />)
    expect(hrefOf('WORKING')).toBe('/command-center/board')
    expect(hrefOf('QUEUE')).toBe('/command-center/board')
    expect(hrefOf('AGENTS')).toBe('/agents')
    expect(hrefOf('ATTENTION')).toBe('/command-center')
  })

  it('Cache-hit and $/req are not links for someone who does not administer the workspace', () => {
    render(<StatsStrip frame={SUMMARY_1D} />)
    expect(hrefOf('CACHE-HIT')).toBeNull()
    expect(hrefOf('$ / REQ')).toBeNull()
  })

  it.each(['owner', 'admin'])('Cache-hit opens Analytics for an %s, and $/req opens its costs (PRD-315 D7)', (role) => {
    r.role = { workspace: { id: 'w1', role } }
    render(<StatsStrip frame={SUMMARY_1D} />)
    expect(hrefOf('CACHE-HIT')).toBe('/analytics')
    expect(hrefOf('$ / REQ')).toBe('/analytics?tab=costs')
  })
})

describe('money on the number cards (PRD-315 D7)', () => {
  it('is one figure: the cost of a request', () => {
    const { container } = render(<><StatsStrip frame={SUMMARY_1D} /><IsItWorkingStrip frame={SUMMARY_1D} /></>)
    expect(container.textContent?.match(/\$\d/g)).toHaveLength(1)
    expect(valueOf('$ / REQ').textContent).toBe('$0.0050')
  })
})

describe('the "is it working?" strip’s cards', () => {
  it('Missions, Errors, Deliverables and the policy plane open their pages; the rest are not links', () => {
    render(<IsItWorkingStrip frame={SUMMARY_7D} />)
    expect(hrefOf('MISSIONS')).toBe('/assignments?tab=missions')
    expect(hrefOf('ERRORS')).toBe('/command-center/activity?status=failed&period=7d')
    expect(hrefOf('DELIVERABLES')).toBe('/deliverables')
    expect(hrefOf('POLICY PLANE')).toBe('/command-center/governance')
    ;['ACTIVATION', 'SLOs', 'WIDGET', 'PRIMITIVES', 'RETRIEVAL'].forEach((label) => {
      expect(card(label).tagName).toBe('DIV')
    })
  })

  it('Errors on the default period opens Activity’s failed items with no period in the address', () => {
    render(<IsItWorkingStrip frame={SUMMARY_1D} />)
    expect(hrefOf('ERRORS')).toBe('/command-center/activity?status=failed')
  })
})

describe('what Errors and Missions count (PRD-315 3.1, 3.2)', () => {
  const said = (label: string) => card(label).textContent

  it('Errors is the failures Activity lists, by kind, not the log of every subsystem', () => {
    render(<IsItWorkingStrip frame={SUMMARY_7D} />)
    expect(valueOf('ERRORS').textContent).toBe('3')
    expect(said('ERRORS')).toContain('2 Playbook runs · 1 ticket')
  })

  it('no failures is a healthy 0, whatever a subsystem logged', () => {
    r.errors = { data: { total: 6, by_subsystem: [], failures: { total: 0, by_type: { recipe: 0, routine: 0, task: 0 } } } }
    render(<IsItWorkingStrip frame={SUMMARY_7D} />)
    expect(valueOf('ERRORS').textContent).toBe('0')
    expect(valueOf('ERRORS').className).toContain('ok')
    expect(said('ERRORS')).toContain('none')
  })

  it('an answer without the failures is a dash, never a 0', () => {
    r.errors = { data: { total: 6, by_subsystem: [] } }
    render(<IsItWorkingStrip frame={SUMMARY_7D} />)
    expect(valueOf('ERRORS').textContent).toBe('—')
  })

  it('Missions is the completed share of the finished ones, and says how many there are', () => {
    render(<IsItWorkingStrip frame={SUMMARY_7D} />)
    expect(valueOf('MISSIONS').textContent).toBe('90%')
    expect(said('MISSIONS')).toContain('9 of 10 completed · 14 missions')
  })

  it('Missions with none finished is a dash, not 0%', () => {
    r.mission = { data: { value: 0, total_executions: 2, finished_executions: 0, successful_executions: 0 } }
    render(<IsItWorkingStrip frame={SUMMARY_7D} />)
    expect(valueOf('MISSIONS').textContent).toBe('—')
    expect(said('MISSIONS')).toContain('2 missions · none finished yet')
  })
})

describe('the period and each card’s window', () => {
  it('the reads that can follow the period do', () => {
    render(
      <>
        <StatsStrip frame={SUMMARY_7D} />
        <IsItWorkingStrip frame={SUMMARY_7D} />
      </>,
    )
    expect(r.calls.stats).toContain('7d')
    expect(r.calls.cost).toContain(7)
    expect(r.calls.errors).toContain('7d')
    expect(r.calls.widget).toContain('7d')
    // Health checks keep their fixed day.
    expect(r.calls.slos).toContain('24h')
    expect(r.calls.substrate).toContain('24h')
  })

  it('a card that follows the period says no window; one with its own window says it', () => {
    render(
      <>
        <StatsStrip frame={SUMMARY_7D} />
        <IsItWorkingStrip frame={SUMMARY_7D} />
      </>,
    )
    expect(windowOf('ERRORS')).toBeNull()
    expect(windowOf('CACHE-HIT')).toBeNull()
    expect(windowOf('$ / REQ')).toBeNull()
    expect(windowOf('WIDGET')).toBeNull()
    expect(windowOf('WORKING')).toBe(' · now')
    expect(windowOf('ATTENTION')).toBe(' · now')
    expect(windowOf('SLOs')).toBe(' · 24h')
    expect(windowOf('RETRIEVAL')).toBe(' · 24h')
    expect(windowOf('MISSIONS')).toBe(' · all time')
  })

  it('a 24h card on the 1 day period says nothing: its window is the period’s', () => {
    render(<IsItWorkingStrip frame={SUMMARY_1D} />)
    expect(windowOf('SLOs')).toBeNull()
    expect(windowOf('MISSIONS')).toBe(' · all time')
  })

  it('where no period is on screen, every card names its window, the followers included', () => {
    render(<IsItWorkingStrip frame={{ period: '1d', periodVisible: false }} />)
    expect(windowOf('ERRORS')).toBe(' · 24h')
    expect(windowOf('SLOs')).toBe(' · 24h')
  })
})

describe('a failed read', () => {
  it('shows a muted dash on the workforce cards, never a 0', () => {
    r.stats = { data: undefined, isError: true }
    render(<StatsStrip frame={SUMMARY_1D} />)
    ;['WORKING', 'AGENTS', 'QUEUE'].forEach((label) => {
      expect(valueOf(label).textContent).toBe('—')
      expect(valueOf(label).className.trim()).toBe('v')
      expect(within(card(label)).getByText('not available')).toBeInTheDocument()
    })
    // The card still opens its list.
    expect(hrefOf('WORKING')).toBe('/command-center/board')
  })

  it('shows a muted dash for Errors instead of a healthy 0', () => {
    r.errors = { data: undefined, isError: true }
    render(<IsItWorkingStrip frame={SUMMARY_1D} />)
    expect(valueOf('ERRORS').textContent).toBe('—')
    expect(valueOf('ERRORS').className).not.toContain('ok')
  })

  it('shows a muted dash for Missions and the spend cards', () => {
    r.mission = { data: undefined, isError: true }
    r.cost = { data: undefined, isError: true }
    render(
      <>
        <StatsStrip frame={SUMMARY_1D} />
        <IsItWorkingStrip frame={SUMMARY_1D} />
      </>,
    )
    expect(valueOf('MISSIONS').textContent).toBe('—')
    expect(valueOf('CACHE-HIT').textContent).toBe('—')
    expect(valueOf('$ / REQ').textContent).toBe('—')
    expect(valueOf('$ / REQ').className).not.toContain('ok')
  })

  it('$/req with no spend recorded is a dash in the muted tone, never the healthy one', () => {
    r.cost = { data: { summary: { totalCost: 0, totalRequests: 5 } } }
    render(<StatsStrip frame={SUMMARY_1D} />)
    expect(valueOf('$ / REQ').textContent).toBe('—')
    expect(valueOf('$ / REQ').className).not.toContain('ok')
  })

  it('while loading (no answer, no failure), the cards keep today’s look and their links', () => {
    r.stats = { data: undefined }
    render(<StatsStrip frame={SUMMARY_1D} />)
    expect(valueOf('WORKING').textContent).toBe('0')
    expect(within(card('WORKING')).getByText('idle')).toBeInTheDocument()
    expect(hrefOf('WORKING')).toBe('/command-center/board')
  })
})

describe('a card with no data (PRD-315 4.9)', () => {
  const NOTHING_MEASURED = { status: 'unknown' }
  const labels = () => Array.from(document.querySelectorAll('.cell .l')).map((label) => label.textContent)

  it('is left out once its read answers that there is nothing to show; Errors at 0 stays', () => {
    r.mission = { data: { value: 0, total_executions: 0, finished_executions: 0, successful_executions: 0 } }
    r.errors = { data: { total: 0, by_subsystem: [], failures: { total: 0, by_type: {} } } }
    r.health = {
      activation: { data: { activated: false, completed_missions: 0 } },
      widget: { data: { sessions: 0, by_event_type: [] } },
      primitives: { data: { primitives: [NOTHING_MEASURED] } },
      slos: { data: { slos: [{ sli: 'dispatch', meets_target: null }] } },
      substrate: { data: { seams: [NOTHING_MEASURED] } },
      fresh: { data: { total: 0, age_seconds: null } },
    }
    render(<IsItWorkingStrip frame={SUMMARY_1D} />)
    expect(labels()).toEqual(['ERRORS', 'POLICY PLANE'])
    expect(valueOf('ERRORS').textContent).toBe('0')
  })

  it('the spend cards are left out for a period with no request, and the workforce cards never are', () => {
    r.stats = { data: { working_now: 0, agents_active: 0, tasks_in_queue: 0 } }
    r.needsYou = { data: { total: 0 } }
    r.cost = { data: { summary: { totalCost: 0, totalRequests: 0, cacheShare: 0, cacheReadTokens: 0 } } }
    render(<StatsStrip frame={SUMMARY_1D} />)
    expect(labels()).toEqual(['WORKING', 'AGENTS', 'QUEUE', 'ATTENTION'])
  })

  it('a card that could not be read stays and says so: that is not "no data"', () => {
    const failed = { data: undefined, isError: true }
    r.health = { activation: failed, widget: failed, primitives: failed, slos: failed, substrate: failed, fresh: failed }
    r.cost = { data: { summary: { totalCost: 0, totalRequests: 0 }, summaryFailed: true } }
    render(
      <>
        <StatsStrip frame={SUMMARY_1D} />
        <IsItWorkingStrip frame={SUMMARY_1D} />
      </>,
    )
    ;['CACHE-HIT', '$ / REQ', 'ACTIVATION', 'WIDGET', 'PRIMITIVES', 'SLOs', 'RETRIEVAL', 'DELIVERABLES'].forEach((label) => {
      expect(valueOf(label).textContent).toBe('—')
      expect(card(label)).toHaveTextContent('not available')
    })
  })
})
