/**
 * PRD-292 §4.7 (US-204) — every Summary widget's "View all" or header link opens the list it names, built from the
 * section addresses (lib/command-center/sections.ts), in both styles (the widgets carry their own links, so neither
 * page can wire one to the wrong section):
 * - Activity → the Activity section, keeping the period (it shows it);
 * - Board at a glance → Board (it opened Activity);
 * - Schedule → Calendar;
 * - Needs you → each family's own list (In review, Stuck and Failed on Board, Questions, Approvals on Governance);
 * - Agent Reports, with no report file → the agent's own page, Activity tab, pushed so Back returns.
 */
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'

const push = vi.hoisted(() => vi.fn())

vi.mock('next/navigation', () => ({ useRouter: () => ({ push, replace: vi.fn() }) }))
vi.mock('next/link', () => ({
  default: ({ href, children, scroll: _scroll, ...rest }: { href: string; children?: ReactNode; scroll?: boolean }) => (
    <a href={href} {...rest}>{children}</a>
  ),
}))
vi.mock('recharts', () => ({
  ResponsiveContainer: ({ children }: { children: ReactNode }) => <div>{children}</div>,
  PieChart: ({ children }: { children: ReactNode }) => <div>{children}</div>,
  Pie: () => null,
  Cell: () => null,
  Tooltip: () => null,
}))
vi.mock('@/components/shared', () => ({ PremiumIcon: () => null }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => ({ workspace: { id: 'ws-1' } }) }))
vi.mock('@/hooks/use-agent-api', () => ({ useAgents: () => ({ data: [{ id: 3, name: 'Accountant' }], isLoading: false }) }))
vi.mock('@/hooks/use-activity-api', () => ({
  useActivityFeed: () => ({ isLoading: false, data: { items: [] } }),
  useBoardStats: () => ({ isLoading: false, data: { columns: [], total_tasks: 0, priorities: [], types: [], workload: [] } }),
  useActivitySchedule: () => ({ isLoading: false, isError: false, data: { scheduled: [], scheduler_active: true } }),
  useAgentReports: () => ({
    isLoading: false,
    data: {
      reports: [{
        agent_id: 3, agent_name: 'Accountant', agent_icon: null, status: 'completed', summary: 'Sales are up.',
        last_run: null, execution_id: null, latest_file_path: null,
      }],
    },
  }),
}))

const NEEDS = {
  total: 5,
  counts: { review: 1, question: 1, approval: 1, stuck: 1, failed: 1 },
  rows: { review: [], question: [], approval: [], stuck: [], failed: [] },
}
vi.mock('@/hooks/use-needs-you', () => ({ useNeedsYou: () => ({ data: NEEDS, isLoading: false, isError: false }) }))

import { ActivityWidget } from '../activity-widget'
import { BoardGlanceWidget } from '../board-glance-widget'
import { ScheduleWidget } from '../schedule-widget'
import { NeedsYouWidget } from '../needs-you-widget'
import { AgentReportsWidget } from '../agent-reports-widget'

afterEach(() => {
  cleanup()
  push.mockReset()
})

const viewAll = (name: RegExp) => screen.getByRole('link', { name }).getAttribute('href')

describe("each widget's link opens the list it names", () => {
  it('Activity opens the Activity section, keeping a period other than the default', () => {
    render(<ActivityWidget period="30d" />)
    expect(viewAll(/View all/)).toBe('/command-center/activity?period=30d')
  })

  it('Activity at the default period opens the Activity section with no period in the address', () => {
    render(<ActivityWidget period="1d" />)
    expect(viewAll(/View all/)).toBe('/command-center/activity')
  })

  it('Board at a glance opens Board, carrying no period (Board does not show it)', () => {
    render(<BoardGlanceWidget period="30d" />)
    expect(viewAll(/View board/)).toBe('/command-center/board')
  })

  it('Schedule opens Calendar', () => {
    render(<ScheduleWidget />)
    expect(viewAll(/View All/)).toBe('/command-center/calendar')
  })

  it("Needs you's families open their own lists", () => {
    render(<NeedsYouWidget />)
    expect(screen.getAllByRole('link', { name: 'All →' }).map((link) => link.getAttribute('href'))).toEqual([
      '/command-center/board', '/command-center/questions', '/command-center/governance', '/command-center/board', '/command-center/board',
    ])
  })

  it("Agent Reports' View Report, with no report file, opens the agent's page on its Activity tab", () => {
    render(<AgentReportsWidget />)
    fireEvent.click(screen.getByRole('button', { name: /View Report/ }))
    expect(push).toHaveBeenCalledWith('/agents/3/activity')
  })
})
