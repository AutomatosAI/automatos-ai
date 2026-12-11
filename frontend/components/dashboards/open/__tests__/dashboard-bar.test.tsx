/**
 * PRD-300 US-212 — the bar of a dashboard that reads no connected app: its time line says it is live, read as the
 * page opens, and a manager gets no Refresh, only the other controls. A dashboard made by a person names them and
 * says nothing about Auto, and one described by no sentence has no "Described as".
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen, within } from '@testing-library/react'

import { RECORD } from '@/lib/dashboards/__tests__/fixtures'
import {
  DESCRIBED_AS,
  LIVE_LINE,
  MADE_BY_AUTO,
  MANAGERS_ONLY,
  MORE_FOR_DASHBOARD,
  REFRESH,
  madeByPerson,
} from '@/lib/dashboards/labels'

import { DashboardBar, type DashboardBarProps } from '../dashboard-bar'
import type { RefreshControl } from '../use-refresh-control'

const AT_REST: RefreshControl = { asking: false, locked: false, done: false, waitSeconds: 0, refreshing: false, ask: vi.fn() }

function props(overrides: Partial<DashboardBarProps> = {}): DashboardBarProps {
  return {
    dashboard: { ...RECORD, made_by_auto: false, described_as: null, audience: 'managers' },
    manager: true,
    workspace: 'Acme',
    shown: true,
    stored: false,
    refreshedAt: null,
    control: AT_REST,
    onWhoCanSee: vi.fn(),
    onDelete: vi.fn(),
    ...overrides,
  }
}

afterEach(cleanup)

describe('the bar of a live dashboard', () => {
  it('says it is read as the page opens and offers no Refresh', () => {
    render(<DashboardBar {...props()} />)
    const bar = screen.getByTestId('dashboard-bar')
    expect(within(bar).getByTestId('bar-refreshed')).toHaveTextContent(LIVE_LINE)
    expect(within(bar).queryByRole('button', { name: REFRESH })).toBeNull()
    expect(within(bar).getByRole('button', { name: MORE_FOR_DASHBOARD })).toBeInTheDocument()
    expect(within(bar).getByRole('button', { name: MANAGERS_ONLY })).toBeInTheDocument()
  })

  it('names the person who made it, and says nothing about Auto or a sentence it was not described with', () => {
    render(<DashboardBar {...props()} />)
    expect(screen.getByTestId('bar-made-by')).toHaveTextContent(madeByPerson('Ana'))
    expect(screen.queryByText(MADE_BY_AUTO)).toBeNull()
    expect(screen.queryByText(DESCRIBED_AS)).toBeNull()
  })
})
