/**
 * PRD-315 7.4: a Mission's Cancel asks first, on its page and on its card's menu (Classic), and says what is lost.
 * Both cancelled the Mission on the click.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import type { MissionResponse } from '@/types/missions'

const calls = vi.hoisted(() => ({ cancel: vi.fn(), push: vi.fn() }))
const toasts = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))

vi.mock('@/hooks/use-missions-api', () => ({
  useCancelMission: () => ({ mutateAsync: calls.cancel, isLoading: false }),
  usePauseMission: () => ({ mutate: vi.fn() }),
  useResumeMission: () => ({ mutate: vi.fn() }),
  useDeleteMission: () => ({ mutateAsync: vi.fn() }),
}))
vi.mock('../mission-status-badge', () => ({ MissionRowStatus: () => null }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: calls.push }) }))
vi.mock('sonner', () => ({ toast: toasts }))

import { CancelMissionButton } from '../cancel-mission'
import { MissionCard } from '../mission-card'

const mission = {
  id: 'run-9', goal: 'Launch the autumn blend: plan and copy', state: 'running', plan: null, config: null, tokens_used: 0,
  token_budget_estimate: null, started_at: null, completed_at: null,
} as unknown as MissionResponse

const question = () => screen.getByRole('alertdialog', { name: 'Cancel this Mission?' })

beforeEach(() => {
  for (const spy of [...Object.values(calls), ...Object.values(toasts)]) spy.mockReset()
})
afterEach(cleanup)

const WAYS = [
  ['its page', async () => {
    render(<CancelMissionButton missionId="run-9" name="Launch the autumn blend" />)
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
  }],
  ["its card's menu", async () => {
    render(<MissionCard mission={mission} index={0} />)
    fireEvent.keyDown(screen.getByRole('button', { name: 'Mission actions' }), { key: 'Enter' })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Cancel' }))
  }],
] as const

describe.each(WAYS)('cancelling a Mission from %s', (_where, ask) => {
  it('asks first, says what is lost and what is kept, and cancels on yes', async () => {
    calls.cancel.mockResolvedValue({})
    await ask()
    expect(question()).toHaveTextContent('"Launch the autumn blend" stops now.')
    expect(question()).toHaveTextContent('what they have done so far is lost')
    expect(question()).toHaveTextContent('Finished steps keep their results.')
    expect(calls.cancel).not.toHaveBeenCalled()
    fireEvent.click(within(question()).getByRole('button', { name: 'Cancel Mission' }))
    expect(calls.cancel).toHaveBeenCalledWith('run-9')
    await waitFor(() => expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument())
  })

  it('"Keep Mission" cancels nothing and opens nothing', async () => {
    await ask()
    fireEvent.click(within(question()).getByRole('button', { name: 'Keep Mission' }))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument())
    expect(calls.cancel).not.toHaveBeenCalled()
    expect(calls.push).not.toHaveBeenCalled()
  })

  it('stays open and says why when it is refused', async () => {
    calls.cancel.mockRejectedValue(new Error('The Mission has already finished'))
    await ask()
    fireEvent.click(within(question()).getByRole('button', { name: 'Cancel Mission' }))
    await waitFor(() => expect(toasts.error).toHaveBeenCalledWith('The Mission has already finished'))
    expect(question()).toBeInTheDocument()
  })
})
