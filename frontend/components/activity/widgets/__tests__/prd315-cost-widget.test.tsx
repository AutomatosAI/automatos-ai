/**
 * PRD-315 D7: Analytics holds the money figures. Someone who adds the Cost Tracker widget reads the total and how it
 * moved, and a link opens Analytics on its costs, where each agent's cost is. The widget listed those costs again.
 */
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'

const read = vi.hoisted(() => ({ data: undefined as unknown }))

vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: string; children?: ReactNode }) => <a href={href} {...rest}>{children}</a>,
}))
vi.mock('recharts', () => ({
  ResponsiveContainer: ({ children }: { children: ReactNode }) => <div>{children}</div>,
  AreaChart: () => <div data-testid="trend" />,
  Area: () => null,
  Tooltip: () => null,
  XAxis: () => null,
}))
vi.mock('@/hooks/use-kpi-api', () => ({ useCostTracker: () => ({ data: read.data, isLoading: false, isError: false }) }))

import { CostTrackerWidget } from '../cost-tracker-widget'

afterEach(cleanup)

describe('the Cost Tracker widget', () => {
  it('says one amount, the total, and links to the costs in Analytics', () => {
    read.data = {
      total_cost: 12.5, change_pct: 4, daily_trend: [{ date: '2026-06-01', cost: 5 }, { date: '2026-06-02', cost: 7.5 }],
      top_agents: [{ name: 'Words', cost: 9 }], period: '7d',
    }
    const { container } = render(<CostTrackerWidget period="7d" />)
    expect(container.textContent?.match(/\$\d+\.\d+/g)).toEqual(['$12.50'])
    expect(screen.getByTestId('trend')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'See every cost in Analytics' })).toHaveAttribute('href', '/analytics?tab=costs')
    expect(screen.queryByText('Words')).not.toBeInTheDocument()
  })

  it('still says when nothing was spent', () => {
    read.data = { total_cost: 0, change_pct: 0, daily_trend: [], top_agents: [], period: '7d' }
    render(<CostTrackerWidget period="7d" />)
    expect(screen.getByText('No cost data yet')).toBeInTheDocument()
  })
})
