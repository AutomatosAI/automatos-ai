/**
 * PRD-315 4.15: "Check each step with me" is no longer above the Mission page's own title. While the plan waits for a
 * person it is in the approval bar, before Approve; at any other time it is the last line of the page's header.
 * Approve and Reject send what they sent before the bar moved to a file of its own.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import type { MissionDetailResponse } from '@/types/missions'

type Sent = { onSuccess?: () => void; onError?: (err: Error) => void }
const server = vi.hoisted(() => ({
  mission: undefined as unknown,
  approve: vi.fn(),
  reject: vi.fn(),
  settings: vi.fn(),
}))
const toasts = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))

vi.mock('sonner', () => ({ toast: toasts }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn() }) }))
vi.mock('@/hooks/use-below-width', () => ({ useIsBelowWidth: () => false }))
vi.mock('@/stores/mission-store', () => ({
  useMissionStore: () => ({ selectedTaskId: null, setSelectedTaskId: vi.fn() }),
}))
vi.mock('@/hooks/use-missions-api', () => {
  const idle = () => ({ mutate: vi.fn(), isLoading: false })
  return {
    useMission: () => ({ data: server.mission, isLoading: false, isError: false, error: null, refetch: vi.fn() }),
    useApproveMission: () => ({ mutate: server.approve, isLoading: false }),
    useRejectMission: () => ({ mutate: server.reject, isLoading: false }),
    useUpdateMissionSettings: () => ({ mutate: server.settings, isLoading: false }),
    usePauseMission: idle,
    useResumeMission: idle,
    useCancelMission: idle,
    useSaveAsRoutine: idle,
    useReplanMission: idle,
    useRerunMission: idle,
  }
})
vi.mock('@/components/ui/resizable', () => ({
  ResizablePanelGroup: () => <div data-testid="work" />,
  ResizablePanel: () => null,
  ResizableHandle: () => null,
}))
vi.mock('../mission-dag-canvas', () => ({ MissionDAGCanvas: () => null }))
vi.mock('../mission-results-panel', () => ({ MissionResultsPanel: () => null }))
vi.mock('../mission-activity-feed', () => ({ MissionActivityFeed: () => null }))
vi.mock('../mission-deliverables-panel', () => ({ MissionDeliverablesPanel: () => null }))
vi.mock('../mission-field-panel', () => ({ MissionFieldPanel: () => null }))

import { MissionDetailPage } from '../mission-detail-page'

function open(state: string): void {
  server.mission = {
    id: 'mission-123', goal: 'Compile the quarterly report', state, config: null, tasks: [], recent_events: [],
    tokens_used: 0, token_budget_estimate: null, max_concurrent: 2, complexity_tier: 'standard',
    parallel_groups: [], has_synthesis_tasks: false, stop_detail: null, check_each_step: false,
  } as unknown as MissionDetailResponse
  render(<MissionDetailPage missionId="mission-123" />)
}

const bar = () => screen.queryByRole('region', { name: 'Plan approval' })
const theSwitch = () => screen.getByRole('switch', { name: 'Check each step' })
/** Whether `first` comes before `second` on the page. */
const before = (first: Element, second: Element) =>
  Boolean(first.compareDocumentPosition(second) & Node.DOCUMENT_POSITION_FOLLOWING)

beforeEach(() => {
  for (const spy of [server.approve, server.reject, server.settings, toasts.success, toasts.error]) spy.mockReset()
})
afterEach(cleanup)

describe('where the switch is', () => {
  it('a plan that waits for approval: once, inside the approval bar', () => {
    open('awaiting_approval')
    expect(bar()).toContainElement(theSwitch())
    expect(before(screen.getByTestId('page-title'), theSwitch())).toBe(true)
  })

  it.each(['running', 'paused', 'replanning', 'completed'])('a %s Mission has no bar: once, under the title', (state) => {
    open(state)
    expect(bar()).toBeNull()
    expect(before(screen.getByTestId('page-title'), theSwitch())).toBe(true)
    expect(before(theSwitch(), screen.getByTestId('work'))).toBe(true)
  })

  it.each(['awaiting_approval', 'running'])('still turns the setting on for a %s Mission', (state) => {
    open(state)
    fireEvent.click(theSwitch())
    expect(server.settings).toHaveBeenCalledWith(
      { id: 'mission-123', body: { check_each_step: true } },
      expect.objectContaining({ onError: expect.any(Function) }),
    )
  })
})

describe('the approval bar', () => {
  it('Approve sends the budget typed beside it', () => {
    open('awaiting_approval')
    fireEvent.change(screen.getByLabelText('Token budget for this mission'), { target: { value: '250000' } })
    fireEvent.click(screen.getByRole('button', { name: 'Approve' }))
    expect(server.approve).toHaveBeenCalledTimes(1)
    expect(server.approve.mock.calls[0][0]).toEqual({ id: 'mission-123', body: { token_budget_override: 250000 } })
  })

  it('says before anyone clicks that rejecting the plan cancels the Mission, which is what the server does', () => {
    open('awaiting_approval')
    expect(bar()).toHaveTextContent('Rejecting it cancels the Mission.')
  })

  it('Reject asks why, keeps what was typed while it is closed, and sends it', () => {
    open('awaiting_approval')
    const press = (name: string) => fireEvent.click(within(bar() as HTMLElement).getByRole('button', { name }))
    press('Reject')
    fireEvent.change(screen.getByRole('textbox', { name: 'Why reject the plan?' }), { target: { value: 'Too broad' } })
    press('Keep the plan')
    expect(screen.queryByRole('textbox', { name: 'Why reject the plan?' })).not.toBeInTheDocument()
    press('Reject')
    press('Reject')
    expect(server.reject.mock.calls[0][0]).toEqual({ id: 'mission-123', body: { reason: 'Too broad' } })

    const { onError } = server.reject.mock.calls[0][1] as Sent
    onError?.(new Error('The plan has changed'))
    expect(toasts.error).toHaveBeenCalledWith('The plan has changed')
    expect(screen.getByRole('textbox', { name: 'Why reject the plan?' })).toHaveValue('Too broad')
  })
})
