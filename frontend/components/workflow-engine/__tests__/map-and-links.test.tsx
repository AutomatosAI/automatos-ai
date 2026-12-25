/** PRD-320: the map of a file with a branch, a Mission that a workflow made, and what tells such a Mission from any other. */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, screen } from '@testing-library/react'

const page = vi.hoisted(() => ({ replace: vi.fn(), mission: undefined as unknown }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ replace: page.replace }) }))
vi.mock('@/hooks/use-missions-api', () => ({ useMission: () => ({ data: page.mission }) }))

import { STATES } from '@/components/workflow-map/looks'
import { WorkflowMap } from '@/components/workflow-map/workflow-map'
import { MissionOrRun } from '../mission-or-run'
import { WorkflowMark } from '../workflow-mark'
import { PICTURE, show } from './stand-ins'

const [review, approve, merge] = PICTURE.cards
const BRANCHED = {
  ...PICTURE,
  cards: [review, { ...approve, after: ['review'] }, { ...merge, after: ['approve', 'review'] }],
  // From the first row to the third, past the second: the arrow has a place of its own beside the card there.
  arrows: [...PICTURE.arrows, { from: 'review', to: 'merge', through: [{ row: 1, column: 1 }], maybe: true }],
}
afterEach(() => {
  cleanup()
  page.replace.mockReset()
})

describe('the map', () => {
  it('keeps a place for an arrow that passes a row, and says in words what each step comes after', () => {
    const { container } = show(<WorkflowMap picture={BRANCHED} />)
    expect([...container.querySelectorAll('[data-place]')].map((spot) => spot.getAttribute('data-place'))).toEqual(['0-0', '1-0', '1-1', '2-0'])
    expect(screen.getByRole('article', { name: 'Merge it' }).textContent).toContain('After “Approve the change” and “Review the change”')
    expect(container.querySelectorAll('path[stroke-dasharray]').length).toBe(2)
  })

  it('never lets its arrows decide how large it is', () => {
    const { container } = show(<WorkflowMap picture={PICTURE} />)
    const drawing = container.querySelector('svg.absolute')
    expect([drawing?.getAttribute('width'), drawing?.getAttribute('height')]).toEqual([null, null])
  })

  it('says how each step of a run stands, also one that has not begun', () => {
    show(<WorkflowMap picture={PICTURE} look={(card) => STATES[({ review: 'done', approve: 'waiting' } as const)[card.id as 'review' | 'approve'] ?? 'ahead']} />)
    for (const name of ['Review the change: Done', 'Approve the change: Waiting', 'Merge it: Not reached yet']) expect(screen.getByRole('article', { name })).toBeTruthy()
  })
})

describe('a Mission that a workflow made', () => {
  const made = { config: { workflow: { run: 'run-1' } } }

  it('opens as its run', () => {
    page.mission = made
    show(<MissionOrRun missionId="m">the Mission page</MissionOrRun>)
    expect(page.replace).toHaveBeenCalledWith('/assignments?tab=workflows&run=run-1')
    expect(screen.queryByText('the Mission page')).toBeNull()
  })

  it.each([undefined, { config: null }, { config: { workflow: 'x' } }])('is not any other Mission', (mission) => {
    page.mission = mission
    show(<><MissionOrRun missionId="m">the Mission page</MissionOrRun>{mission && <WorkflowMark mission={mission as never} />}</>)
    expect(page.replace).not.toHaveBeenCalled()
    expect(screen.getByText('the Mission page')).toBeTruthy()
    expect(screen.queryByText('Workflow')).toBeNull()
  })

  it('is marked in a list', () => {
    show(<WorkflowMark mission={made} />)
    expect(screen.getByText('Workflow')).toBeTruthy()
  })
})
