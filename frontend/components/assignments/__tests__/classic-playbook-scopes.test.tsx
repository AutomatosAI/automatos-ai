/**
 * The Classic Assignments page: All, Mine, Workspace and Imported each show their own Playbooks, by the same rule as
 * the Studio library, and a recommended Playbook opens in the Marketplace, where it is listed.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'

const nav = vi.hoisted(() => ({ push: vi.fn(), replace: vi.fn() }))
const library = vi.hoisted(() => ({ items: [] as Array<Record<string, unknown>> }))

vi.mock('next/navigation', () => ({
  useRouter: () => nav,
  usePathname: () => '/assignments',
  useSearchParams: () => new URLSearchParams('tab=playbooks'),
}))
vi.mock('@/hooks/use-studio-theme', () => ({ useIsStudio: () => false }))
vi.mock('@/lib/auth-hooks', () => ({
  useUser: () => ({ user: { id: 'u-1', primaryEmailAddress: { emailAddress: 'sam@example.com' } } }),
}))
vi.mock('@/hooks/use-playbook-api', () => ({
  useWorkflowPlaybooks: () => ({ data: { items: library.items }, isLoading: false, error: null, refetch: vi.fn() }),
  useRecordPlaybookUsage: () => ({ mutate: vi.fn() }),
  useExecutePlaybook: () => ({ mutateAsync: vi.fn() }),
  usePlaybookExecutions: () => ({ data: { items: [] } }),
}))
vi.mock('@/hooks/use-system-config-api', () => ({ useSystemIcons: () => ({ data: {} }) }))
vi.mock('@/hooks/use-agent-api', () => ({ useAgents: () => ({ data: [] }) }))
vi.mock('@/hooks/use-view-mode', () => ({ useViewMode: () => ['grid', vi.fn()] }))
vi.mock('@/hooks/use-missions-api', () => ({ useMissions: () => ({ data: { missions: [], total: 0 } }) }))
vi.mock('@/hooks/use-assignments-api', () => ({
  useRecommendedAssignments: () => ({
    data: { items: [{ id: 41, type: 'playbook', source: 'marketplace', name: 'Inbox sorter', description: '', icon: null, category: 'email' }] },
    isLoading: false,
  }),
}))
vi.mock('@/components/workflows/playbook-dialogs', () => ({ PlaybookDialogs: () => null }))
vi.mock('@/components/workflows/playbook-run-inputs-dialog', () => ({ PlaybookRunInputsDialog: () => null }))
vi.mock('@/components/workflows/playbook-run-dots', () => ({ PlaybookRunDots: () => null }))
vi.mock('@/components/workflows/create-playbook-modal', () => ({ CreatePlaybookModal: () => null }))
vi.mock('@/components/missions/create-mission-modal', () => ({ CreateMissionModal: () => null }))
vi.mock('@/components/activity/board/create-task-dialog', () => ({ CreateTaskDialog: () => null }))
vi.mock('@/components/assignments/assignments-missions-grid', () => ({ AssignmentsMissionsGrid: () => null }))

import { AssignmentsPage } from '../assignments-page'

const playbook = (id: number, name: string, over: Record<string, unknown> = {}) => ({
  id, template_id: `pb-${id}`, name, steps: [], workspace_id: 'w-1', created_by: 'alex@example.com', ...over,
})
const MINE = playbook(1, 'Made by me', { created_by: 'sam@example.com' })
const COLLEAGUES = playbook(2, 'Made by Alex')
const ADDED = playbook(3, 'Added from the Marketplace', { cloned_from_id: 90 })

const shown = () => [MINE, COLLEAGUES, ADDED].map((each) => each.name).filter((name) => screen.queryByText(name) !== null)
const pick = (scope: string) => fireEvent.click(screen.getByRole('button', { name: scope }))

beforeEach(() => {
  library.items = [MINE, COLLEAGUES, ADDED]
  nav.push.mockReset()
  Element.prototype.scrollIntoView = vi.fn()
})
afterEach(cleanup)

describe('the Classic Playbook filters', () => {
  it.each([
    ['Mine', [MINE.name]],
    ['Workspace', [COLLEAGUES.name]],
    ['Imported', [ADDED.name]],
  ])('%s shows only those, and All shows every one again', (scope, names) => {
    render(<AssignmentsPage />)
    expect(shown()).toHaveLength(3)

    pick(scope)
    expect(shown()).toEqual(names)
    expect(screen.getByRole('button', { name: scope })).toHaveAttribute('aria-pressed', 'true')

    pick('All')
    expect(shown()).toHaveLength(3)
  })

  it('say that nothing matches, not that there are no Playbooks', () => {
    library.items = [COLLEAGUES]
    render(<AssignmentsPage />)

    pick('Imported')

    expect(screen.getByText('No playbooks match this filter.')).toBeInTheDocument()
    expect(screen.queryByText('No playbooks yet.')).toBeNull()
  })
})

describe('a recommended Playbook', () => {
  it('opens in the Marketplace', () => {
    render(<AssignmentsPage />)
    fireEvent.click(screen.getByText('Inbox sorter'))
    expect(nav.push).toHaveBeenCalledWith('/marketplace?id=41&type=recipe')
  })
})
