/**
 * PRD-315 4.8: "Start something" is one row above the tabs, in both styles, and still starts the same four things.
 * Nothing sits between a tab and the list it changes.
 */
import type { ComponentType, ReactElement } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'

const nav = vi.hoisted(() => ({ push: vi.fn(), replace: vi.fn() }))
vi.mock('next/navigation', () => ({
  useRouter: () => nav,
  usePathname: () => '/assignments',
  useSearchParams: () => new URLSearchParams('tab=missions'),
}))
// next/dynamic as React.lazy: the module loads when the component first renders.
vi.mock('next/dynamic', async () => {
  const React = await import('react')
  return {
    default: (load: () => Promise<ComponentType<Record<string, unknown>>>) => {
      const Lazy = React.lazy(async () => ({ default: await load() }))
      return function Dynamic(props: Record<string, unknown>) {
        return React.createElement(React.Suspense, { fallback: null }, React.createElement(Lazy, props))
      }
    },
  }
})
vi.mock('@/hooks/use-mobile', () => ({ useIsMobile: () => false, useIsTabletOrBelow: () => false }))
vi.mock('@/hooks/use-studio-theme', () => ({ useIsStudio: () => false }))
vi.mock('@/hooks/use-workflows-api', () => ({ useWorkflows: () => ({ data: undefined }) }))
vi.mock('@/hooks/use-missions-api', () => ({ useMissions: () => ({ data: { missions: [], total: 0 } }) }))
vi.mock('@/hooks/use-playbook-api', () => ({ useWorkflowPlaybooks: () => ({ data: { items: [], total: 0 } }) }))
vi.mock('@/hooks/use-assignments-api', () => ({
  useRecommendedAssignments: () => ({ data: { items: [] }, isLoading: false }),
}))
vi.mock('@/components/missions/create-mission-modal', () => ({
  CreateMissionModal: ({ open }: { open: boolean }) => (open ? <div>The new Mission form</div> : null),
}))
vi.mock('@/components/workflows/create-playbook-modal', () => ({
  CreatePlaybookModal: ({ open }: { open: boolean }) => (open ? <div>The new Playbook form</div> : null),
}))
vi.mock('@/components/activity/board/create-task-dialog', () => ({
  CreateTaskDialog: ({ open }: { open: boolean }) => (open ? <div>The new ticket form</div> : null),
}))
vi.mock('@/components/assignments/studio/run-playbook-dialog', () => ({ RunPlaybookDialog: () => null }))
vi.mock('@/components/assignments/studio/missions-body', () => ({ MissionsBody: () => <div data-testid="list" /> }))
vi.mock('@/components/assignments/studio/playbooks-body', () => ({ PlaybooksBody: () => <div data-testid="list" /> }))
vi.mock('@/components/assignments/assignments-missions-grid', () => ({
  AssignmentsMissionsGrid: () => <div data-testid="list" />,
}))
vi.mock('@/components/assignments/assignments-playbooks-grid', () => ({
  AssignmentsPlaybooksGrid: () => <div data-testid="list" />,
}))

import { AssignmentsPage } from '../assignments-page'
import { StudioAssignmentsHub } from '../studio/assignments-hub'

const STYLES: [string, () => ReactElement][] = [
  ['Studio', () => <StudioAssignmentsHub />],
  ['Classic', () => <AssignmentsPage />],
]

const row = () => screen.getByRole('region', { name: 'Start something' })
/** Whether `first` comes before `second` on the page. */
const before = (first: Element, second: Element) =>
  Boolean(first.compareDocumentPosition(second) & Node.DOCUMENT_POSITION_FOLLOWING)

beforeEach(() => {
  nav.push.mockReset()
  Element.prototype.scrollIntoView = vi.fn()
})
afterEach(cleanup)

describe.each(STYLES)('Start something in %s', (_style, page) => {
  it('sits above the tabs, and the list comes right after them', () => {
    render(page())
    const missionsTab = screen.getAllByText('Missions')[0]
    expect(before(row(), missionsTab)).toBe(true)
    expect(before(missionsTab, screen.getByTestId('list'))).toBe(true)
  })

  it('is one row of four buttons', () => {
    render(page())
    expect(within(row()).getAllByRole('button').map((b) => b.getAttribute('aria-label'))).toEqual([
      'Mission', 'Playbook', 'Plan', 'Ticket',
    ])
  })

  it.each([
    ['Mission', 'The new Mission form'],
    ['Playbook', 'The new Playbook form'],
    ['Ticket', 'The new ticket form'],
  ])('%s opens its form', async (name, form) => {
    render(page())
    fireEvent.click(within(row()).getByRole('button', { name }))
    expect(await screen.findByText(form)).toBeInTheDocument()
  })

  it('Plan goes to the chat with Auto', () => {
    render(page())
    fireEvent.click(within(row()).getByRole('button', { name: 'Plan' }))
    expect(nav.push).toHaveBeenCalledWith('/chat?mode=plan&from=assignments')
  })
})
