/**
 * PRD-315 2.5, 2.6, 2.30, 2.31, 3.5, 3.7: the Missions lists of Assignments.
 * - an owner is a name, never an identifier, and its column cuts a long one;
 * - Paused is a group of its own in Studio and a filter of its own in Classic;
 * - the Missions tab counts what the server counts, not the rows it was handed;
 * - every card says Open, because opening is all it does;
 * - a failed read says so and asks again; a workspace with none gets one card with the button that makes one.
 * PRD-315 6.8: in Studio, finished work starts closed with its count, and a search never leaves a match hidden.
 */
import type { ComponentType } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'

type Row = Record<string, unknown>
const list = vi.hoisted(() => ({
  answer: { data: undefined, isLoading: false, isError: false } as {
    data?: { missions: Row[]; total?: number }
    isLoading: boolean
    isError: boolean
  },
  refetch: vi.fn(),
  asked: [] as unknown[],
}))
const nav = vi.hoisted(() => ({ push: vi.fn() }))

vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: nav.push, replace: vi.fn() }),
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
vi.mock('@/lib/auth-hooks', () => ({ useUser: () => ({ user: { id: 'u-1' } }) }))
vi.mock('@/hooks/use-workflows-api', () => ({ useWorkflows: () => ({ data: undefined }) }))
vi.mock('@/hooks/use-missions-api', () => ({
  useMissions: (filters: unknown) => {
    list.asked.push(filters)
    return { ...list.answer, refetch: list.refetch }
  },
}))
vi.mock('@/hooks/use-playbook-api', () => ({
  useWorkflowPlaybooks: () => ({ data: { items: [], total: 12 }, isLoading: false, isError: false, refetch: vi.fn() }),
  useExecutePlaybook: () => ({ mutateAsync: vi.fn(), isPending: false }),
}))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ canEdit: true }),
  useWorkspaceOptional: () => null,
}))
vi.mock('@/components/missions/create-mission-modal', () => ({
  CreateMissionModal: ({ open }: { open: boolean }) => (open ? <div>The new Mission form</div> : null),
}))
vi.mock('@/components/workflows/create-playbook-modal', () => ({ CreatePlaybookModal: () => null }))
vi.mock('@/components/activity/board/create-task-dialog', () => ({ CreateTaskDialog: () => null }))
vi.mock('@/components/missions/mission-card', () => ({
  MissionCard: ({ mission }: { mission: { goal: string } }) => <div>{mission.goal}</div>,
}))
vi.mock('@/components/proactive/row-status', () => ({ RowStatusLabel: () => null }))
vi.mock('@/components/proactive/use-row-retry', () => ({ missionRetryTarget: () => null }))

import { MissionList } from '@/components/missions/mission-list'
import { StudioAssignmentsHub } from '../studio/assignments-hub'
import { MissionsBody } from '../studio/missions-body'

const OWNER_ID = '0b6e3f0a-1111-4222-8333-444455556666'

function mission(over: Row = {}): Row {
  return {
    id: 'aaaa1111-2222', goal: 'Plan the launch', state: 'running', state_type: 'started', display_state: null,
    tokens_used: 10, parallel_groups: [], tasks: [], created_by: OWNER_ID, created_by_name: 'Sam Carter',
    created_at: '2026-12-01T10:00:00Z', updated_at: '2026-12-01T10:00:00Z', ...over,
  }
}

function answer(missions: Row[], total: number = missions.length): void {
  list.answer = { data: { missions, total }, isLoading: false, isError: false }
}

/** The list under a group's heading. */
function group(label: string): HTMLElement {
  return screen.getByText(label).closest('section') as HTMLElement
}

beforeEach(() => {
  localStorage.clear()
  answer([mission()])
  list.refetch.mockReset()
  list.asked = []
  nav.push.mockReset()
  Element.prototype.scrollIntoView = vi.fn()
})
afterEach(cleanup)

describe('the owner of a Mission (2.5)', () => {
  it('is a name in the grouped list, in a column that cuts a long one', () => {
    render(<MissionsBody />)
    const owner = screen.getByTestId('mission-owner')
    expect(owner).toHaveTextContent('Sam Carter')
    expect(owner).toHaveAttribute('title', 'Sam Carter')
    expect(owner).toHaveStyle({ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' })
  })

  it('is a name in the table too', () => {
    render(<MissionsBody />)
    fireEvent.click(screen.getByRole('button', { name: 'Table' }))
    expect(within(screen.getByRole('table')).getByText('Sam Carter')).toBeInTheDocument()
  })

  it('is a dash when no name could be read, never the identifier', () => {
    answer([mission({ created_by_name: null })])
    const { container } = render(<MissionsBody />)
    expect(screen.getByTestId('mission-owner')).toHaveTextContent('—')
    expect(container).not.toHaveTextContent(OWNER_ID)
  })

  it('is what the search finds a Mission by', () => {
    answer([mission(), mission({ id: 'bbbb', goal: 'Close the books', created_by_name: 'Former member' })])
    render(<MissionsBody />)
    fireEvent.change(screen.getByPlaceholderText(/owner/), { target: { value: 'former' } })
    expect(screen.getByText('Close the books')).toBeInTheDocument()
    expect(screen.queryByText('Plan the launch')).toBeNull()
  })
})

describe('Paused is not Running (2.6)', () => {
  it('has a group of its own in the Studio list', () => {
    answer([mission(), mission({ id: 'bbbb', goal: 'Waits for a person', state: 'paused' })])
    render(<MissionsBody />)
    expect(within(group('Paused')).getByText('Waits for a person')).toBeInTheDocument()
    expect(within(group('Running')).getByText('Plan the launch')).toBeInTheDocument()
    expect(within(group('Running')).queryByText('Waits for a person')).toBeNull()
  })

  it('has a filter of its own in the Classic list, which asks the server for paused Missions only', () => {
    render(<MissionList />)
    fireEvent.click(screen.getByRole('button', { name: 'Paused' }))
    expect(list.asked[list.asked.length - 1]).toEqual({ state: 'paused' })
  })

  it('is left out of the Active filter in the Classic list', () => {
    answer([mission(), mission({ id: 'bbbb', goal: 'Waits for a person', state: 'paused' })])
    render(<MissionList />)
    fireEvent.click(screen.getByRole('button', { name: 'Active' }))
    expect(screen.getByText('Plan the launch')).toBeInTheDocument()
    expect(screen.queryByText('Waits for a person')).toBeNull()
  })
})

describe('the count on the Missions tab (2.30)', () => {
  it('is the total the server gives, not the rows of one page', () => {
    answer([mission()], 214)
    const { container } = render(<StudioAssignmentsHub />)
    expect(container.querySelector('.cc-tab.active')).toHaveTextContent('214')
  })
})

describe('a Mission card (2.31)', () => {
  it.each(['pending', 'planning', 'replanning', 'awaiting_approval', 'awaiting_human', 'running', 'paused', 'failed', 'completed'])(
    'says Open for a %s Mission, and a click opens it',
    (state) => {
      answer([mission({ state })])
      const { container } = render(<MissionsBody />)
      fireEvent.click(screen.getByRole('button', { name: 'Cards' }))
      const cards = container.querySelector('.mis-cards') as HTMLElement
      fireEvent.click(within(cards).getByText('Open'))
      expect(nav.push).toHaveBeenCalledWith('/missions/aaaa1111-2222')
    },
  )
})

describe('a list that could not be read (3.5)', () => {
  beforeEach(() => { list.answer = { data: undefined, isLoading: false, isError: true } })

  it.each([
    ['Studio', () => <MissionsBody />],
    ['Classic', () => <MissionList />],
  ])('says so in %s, and asks again on the button', (_style, page) => {
    render(page())
    expect(screen.getByRole('alert')).toHaveTextContent('Missions did not load')
    expect(screen.queryByText(/No missions/)).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(list.refetch).toHaveBeenCalledTimes(1)
  })
})

describe('a workspace with no Missions (3.7)', () => {
  it('gets one card, and its button opens the new Mission form', async () => {
    answer([])
    render(<StudioAssignmentsHub />)
    const card = screen.getByText('No missions yet').closest('.pg-panel') as HTMLElement
    fireEvent.click(within(card).getByRole('button', { name: 'New mission' }))
    expect(await screen.findByText('The new Mission form')).toBeInTheDocument()
  })

  it('says a filter matched nothing when there are Missions, and offers no new one', () => {
    render(<MissionsBody onCreate={vi.fn()} />)
    fireEvent.click(screen.getByRole('button', { name: /Failed only/ }))
    expect(screen.getByText('No missions match this filter.')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'New mission' })).toBeNull()
  })
})

describe('groups that open and close (6.8)', () => {
  const ALL_STATES = ['awaiting_approval', 'running', 'paused', 'pending', 'failed', 'completed', 'cancelled']
  const oneOfEach = () => ALL_STATES.map((state) => mission({ id: `id-${state}`, goal: `Goal ${state}`, state }))
  const heading = (name: RegExp) => screen.getByRole('button', { name })
  const manyDone = (count: number) => Array.from({ length: count }, (_, index) => mission({ id: `done-${index}`, goal: `Done ${index}`, state: 'completed' }))
  const doneRows = () => screen.queryAllByText(/^Done \d+$/).length

  it('starts Completed and Cancelled closed with their counts, and everything else open', () => {
    answer(oneOfEach())
    render(<MissionsBody />)
    for (const name of [/^Needs your call/, /^Running/, /^Paused/, /^Drafts/, /^Failed · 1/]) {
      expect(heading(name)).toHaveAttribute('aria-expanded', 'true')
    }
    expect(heading(/^Completed · 1/)).toHaveAttribute('aria-expanded', 'false')
    expect(heading(/^Cancelled · 1/)).toHaveAttribute('aria-expanded', 'false')
    expect(screen.getByText('Goal awaiting_approval')).toBeInTheDocument()
    expect(screen.queryByText('Goal completed')).toBeNull()
    expect(screen.queryByText('Goal cancelled')).toBeNull()
  })

  it('opens from the heading, and is as it was left when the page is opened again', () => {
    answer(oneOfEach())
    const { unmount } = render(<MissionsBody />)
    fireEvent.click(heading(/^Completed/))
    fireEvent.click(heading(/^Running/))
    expect(screen.getByText('Goal completed')).toBeInTheDocument()
    unmount()
    render(<MissionsBody />)
    expect(screen.getByText('Goal completed')).toBeInTheDocument()
    expect(heading(/^Running/)).toHaveAttribute('aria-expanded', 'false')
  })

  it('a search opens the group that holds the match, and leaves the choice as it was', () => {
    answer(oneOfEach())
    render(<MissionsBody />)
    const search = screen.getByPlaceholderText(/owner/)
    fireEvent.change(search, { target: { value: 'goal completed' } })
    expect(screen.getByText('Goal completed')).toBeInTheDocument()
    fireEvent.change(search, { target: { value: '' } })
    expect(heading(/^Completed/)).toHaveAttribute('aria-expanded', 'false')
  })

  it('a group closed for one search opens again for the next one that finds something in it', () => {
    answer(oneOfEach())
    render(<MissionsBody />)
    const search = screen.getByPlaceholderText(/owner/)
    fireEvent.change(search, { target: { value: 'goal' } })
    fireEvent.click(heading(/^Completed/))
    expect(screen.queryByText('Goal completed')).toBeNull()
    fireEvent.change(search, { target: { value: 'goal completed' } })
    expect(screen.getByText('Goal completed')).toBeInTheDocument()
  })

  it('a filter opens the groups it finds something in', () => {
    answer([mission(), mission({ id: 'bbbb', goal: 'Mine and done', state: 'completed', created_by: 'u-1' })])
    render(<MissionsBody />)
    expect(screen.queryByText('Mine and done')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: /^Mine/ }))
    expect(screen.getByText('Mine and done')).toBeInTheDocument()
  })

  it('a long group shows its first ten, then more', () => {
    answer(manyDone(23))
    render(<MissionsBody />)
    fireEvent.click(heading(/^Completed · 23/))
    expect(doneRows()).toBe(10)
    expect(screen.getByText('10 of 23 shown')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Show more' }))
    fireEvent.click(screen.getByRole('button', { name: 'Show more' }))
    expect(doneRows()).toBe(23)
    expect(screen.queryByRole('button', { name: 'Show more' })).toBeNull()
  })

  it('says when the workspace has more Missions than the list holds', () => {
    answer([mission()], 214)
    render(<MissionsBody />)
    expect(screen.getByRole('status')).toHaveTextContent('Showing the newest 1 of 214 Missions.')
    cleanup()
    answer([mission()])
    render(<MissionsBody />)
    expect(screen.queryByRole('status')).toBeNull()
  })
})
