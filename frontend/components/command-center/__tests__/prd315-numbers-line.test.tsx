/**
 * PRD-315 4.9: the folded numbers say the few that ask for something, each a link to its list: what needs you, what
 * is running, what failed in the page's period. A read on its way says nothing, and one that failed says so. The
 * failures are read only for whoever administers the workspace (the server refuses anyone else).
 */
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { render, screen, within } from '@testing-library/react'

type Read = { data?: unknown; isError?: boolean }
const r = vi.hoisted(() => ({
  role: 'admin',
  stats: {} as Read,
  needsYou: {} as Read,
  errors: {} as Read,
  asked: { stats: [] as unknown[], errors: [] as unknown[] },
}))

vi.mock('@/lib/theme-sdk/context', () => ({ useRole: () => ({ workspaceRole: r.role, systemRole: null }) }))
vi.mock('@/hooks/use-activity-api', () => ({
  useActivityStats: (period: unknown) => {
    r.asked.stats.push(period)
    return r.stats
  },
}))
vi.mock('@/hooks/use-needs-you', () => ({ useNeedsYou: () => r.needsYou }))
vi.mock('@/hooks/use-analytics-api', () => ({
  useErrorsBySubsystem: (period: unknown) => {
    r.asked.errors.push(period)
    return r.errors
  },
}))

import { FOLDED_NUMBERS_LABEL, NumbersLine } from '../numbers-line'

const failures = (total: number) => ({ data: { total: 9, by_subsystem: [], failures: { total, by_type: {} } } })
const line = () => screen.getByRole('group', { name: FOLDED_NUMBERS_LABEL })
const said = () => within(line()).queryAllByRole('link').map((link) => [link.textContent, link.getAttribute('href')])
const draw = (period: '1d' | '7d' = '1d') => render(<NumbersLine period={period} button={<button type="button">Show</button>} />)

beforeEach(() => {
  r.role = 'admin'
  r.stats = { data: { working_now: 2, agents_active: 6, tasks_in_queue: 29 } }
  r.needsYou = { data: { total: 3 } }
  r.errors = failures(1)
  r.asked = { stats: [], errors: [] }
})

describe('the folded numbers', () => {
  it('say what needs you, what is running and what failed, each a link to its list', () => {
    draw()
    expect(said()).toEqual([
      ['3 need you', '/command-center'],
      ['2 running', '/command-center/board'],
      ['1 failed in 24h', '/command-center/activity?status=failed'],
    ])
    expect(within(line()).getByRole('button', { name: 'Show' })).toBeInTheDocument()
  })

  it("count the page's period, and say it", () => {
    draw('7d')
    expect(said()[2]).toEqual(['1 failed in 7d', '/command-center/activity?status=failed&period=7d'])
    expect(r.asked).toEqual({ stats: ['7d'], errors: ['7d'] })
  })

  it('say one in the singular, and 0 as the answer it is', () => {
    r.needsYou = { data: { total: 1 } }
    r.errors = failures(0)
    draw()
    expect(said().map(([words]) => words)).toEqual(['1 needs you', '2 running', '0 failed in 24h'])
  })
})

describe('a number that is not there', () => {
  it('says it could not be read when its read failed, never 0', () => {
    r.needsYou = { isError: true }
    r.stats = { isError: true }
    r.errors = { isError: true }
    draw()
    expect(said().map(([words]) => words)).toEqual([
      'What needs you could not be read', 'What is running could not be read', 'What failed could not be read',
    ])
  })

  it('says so too when the answer came without the failures', () => {
    r.errors = { data: { total: 9, by_subsystem: [] } }
    draw()
    expect(said()[2][0]).toBe('What failed could not be read')
  })

  it('says nothing while it is being read', () => {
    r.needsYou = {}
    r.stats = {}
    r.errors = {}
    draw()
    expect(said()).toEqual([])
  })

  it.each(['member', 'editor', 'viewer'])('leaves the failures out for a workspace %s, and does not ask for them', (role) => {
    r.role = role
    draw()
    expect(said().map(([words]) => words)).toEqual(['3 need you', '2 running'])
    expect(r.asked.errors).toEqual([])
  })
})
