/**
 * PRD-292 §4.6 (US-202).
 * - D6: every Summary widget has one maximum height (WIDGET_MAX_HEIGHT) on top of its minimum, and the card lays its
 *   widget out so the widget's own body scrolls inside it, under its header.
 * - D10: Summary opens with Needs you, Activity, Schedule and Agent Reports; Board at a glance and Cost Tracker are
 *   behind Customize. A layout a person saved (`automatos:command-centre-v5`) is kept exactly.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, waitFor } from '@testing-library/react'

vi.mock('@/contexts/role-context', () => ({
  useSystemRoleOptional: () => ({ isSuperAdmin: false, isAdmin: false, systemRole: 'user', isLoading: false }),
}))
// A workspace admin sees every widget, the KPI ones included.
vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => ({ workspace: { id: 'ws-1', role: 'admin' } }) }))
vi.mock('../needs-you-widget', () => ({ NeedsYouWidget: () => <div>needs-you</div> }))
vi.mock('../activity-widget', () => ({ ActivityWidget: () => <div>activity</div> }))
vi.mock('../board-glance-widget', () => ({ BoardGlanceWidget: () => <div>board-glance</div> }))
vi.mock('../schedule-widget', () => ({ ScheduleWidget: () => <div>schedule</div> }))
vi.mock('../agent-reports-widget', () => ({ AgentReportsWidget: () => <div>agent-reports</div> }))
vi.mock('../cost-tracker-widget', () => ({ CostTrackerWidget: () => <div>cost-tracker</div> }))
vi.mock('../agent-performance-widget', () => ({ AgentPerformanceWidget: () => <div>agent-performance</div> }))
vi.mock('../playbook-metrics-widget', () => ({ PlaybookMetricsWidget: () => <div>playbook-metrics</div> }))
vi.mock('../self-learning-health-widget', () => ({ SelfLearningHealthWidget: () => <div>self-learning</div> }))

import { CommandCentreDashboard, WIDGET_MAX_HEIGHT } from '../command-centre-dashboard'

const STORAGE_KEY = 'automatos:command-centre-v5'
const ALL = ['needs-you', 'activity', 'board-glance', 'schedule', 'agent-reports', 'cost-tracker', 'agent-performance', 'playbook-metrics', 'self-learning']

function cards(container: HTMLElement): HTMLElement[] {
  return Array.from(container.querySelectorAll<HTMLElement>('[data-widget]'))
}
const ids = (container: HTMLElement) => cards(container).map((card) => card.dataset.widget)

afterEach(() => {
  cleanup()
  window.localStorage.clear()
})

describe('every Summary widget has one maximum height (D6)', () => {
  it('is about 480 px', () => {
    expect(WIDGET_MAX_HEIGHT).toBe('max-h-[480px]')
  })

  it('every widget card carries it, keeps its minimum and lets its widget shrink to it', async () => {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ order: ALL, hidden: [] }))
    const { container } = render(<CommandCentreDashboard period="1d" />)
    await waitFor(() => expect(ids(container)).toEqual(ALL))
    for (const card of cards(container)) {
      expect(card, card.dataset.widget).toHaveClass(WIDGET_MAX_HEIGHT)
      expect(card.className, card.dataset.widget).toMatch(/\bmin-h-\[\d+px\]/)
      expect(card, card.dataset.widget).toHaveClass('flex', 'flex-col', 'overflow-hidden', '[&>*]:min-h-0')
    }
  })
})

describe('the default layout (D10)', () => {
  it('with nothing saved, opens with Needs you, Activity, Schedule and Agent Reports', () => {
    const { container } = render(<CommandCentreDashboard period="1d" />)
    expect(ids(container)).toEqual(['needs-you', 'activity', 'schedule', 'agent-reports'])
    expect(container.textContent).not.toContain('board-glance')
    expect(container.textContent).not.toContain('cost-tracker')
  })

  it('keeps a layout saved before the change exactly, Board at a glance and Cost Tracker included', async () => {
    const saved = {
      order: ['cost-tracker', 'needs-you', 'board-glance', 'activity', 'schedule', 'agent-reports', 'agent-performance', 'playbook-metrics', 'self-learning'],
      hidden: ['agent-performance', 'playbook-metrics', 'self-learning'],
    }
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(saved))
    const { container } = render(<CommandCentreDashboard period="1d" />)
    await waitFor(() =>
      expect(ids(container)).toEqual(['cost-tracker', 'needs-you', 'board-glance', 'activity', 'schedule', 'agent-reports']),
    )
    // Reading a saved layout does not rewrite it.
    expect(JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? '{}')).toEqual(saved)
  })

  it('keeps a saved layout that hides one of the new defaults hidden', async () => {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ order: ALL, hidden: ['schedule', 'board-glance', 'cost-tracker'] }))
    const { container } = render(<CommandCentreDashboard period="1d" />)
    await waitFor(() => expect(ids(container)).toEqual(['needs-you', 'activity', 'agent-reports', 'agent-performance', 'playbook-metrics', 'self-learning']))
  })
})
