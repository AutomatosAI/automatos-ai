/** A ticket planned with AI, then edited back on the form, is filed as the form reads. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'

const calls = vi.hoisted(() => ({ create: vi.fn(), plan: vi.fn(), refine: vi.fn() }))

vi.mock('framer-motion', () => ({
  AnimatePresence: ({ children }: { children?: ReactNode }) => <>{children}</>,
  motion: { div: ({ children }: { children?: ReactNode }) => <div>{children}</div> },
}))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn() }) }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn(), warning: vi.fn() } }))
vi.mock('@/lib/api-client', () => ({ apiClient: {} }))
vi.mock('@/components/shared/premium-icon', () => ({ PremiumIcon: () => null }))
vi.mock('@/hooks/use-agent-api', () => ({ useAssignableAgents: () => ({ data: [] }) }))
vi.mock('@/hooks/use-scheduled-tasks-api', () => ({ useCreateScheduledBoardTask: () => ({ mutateAsync: vi.fn(), isLoading: false }) }))
vi.mock('@/hooks/use-board-tasks-api', () => ({
  useCreateTask: () => ({ mutateAsync: calls.create, isLoading: false }),
  usePlanTask: () => ({ mutateAsync: calls.plan, isLoading: false }),
  useRefineTask: () => ({ mutateAsync: calls.refine, isLoading: false }),
}))

import { CreateTaskDialog } from '../create-task-dialog'

const REFINED = { title: 'Autumn price list', description: 'The refined brief.', priority: 'high', suggested_tags: ['menu'] }
const press = (name: string) => fireEvent.click(screen.getByRole('button', { name }))

/** Plan, then Refine: the AI's version, ready to file. */
async function refine() {
  render(<CreateTaskDialog open onOpenChange={vi.fn()} />)
  fireEvent.change(screen.getByLabelText('Description'), { target: { value: 'Price list please' } })
  press('Plan with AI')
  fireEvent.click(await screen.findByRole('button', { name: 'Refine' }))
  await screen.findByText('The refined brief.')
}

beforeEach(() => {
  calls.create.mockReset().mockResolvedValue({ id: 12 })
  calls.plan.mockReset().mockResolvedValue({
    questions: [{ id: 'q1', question: 'Which season?', options: ['Autumn', 'Winter'], default: 0 }],
    suggested_title: 'Price list', suggested_priority: 'medium',
  })
  calls.refine.mockReset().mockResolvedValue(REFINED)
})
afterEach(cleanup)

describe('a ticket planned with AI', () => {
  it("is filed as the AI refined it from the AI's preview", async () => {
    await refine()
    press('Create Ticket')
    await waitFor(() => expect(calls.create).toHaveBeenCalled())
    expect(calls.create.mock.calls[0][0]).toMatchObject({ title: 'Autumn price list', description: 'The refined brief.', tags: ['menu'], planning_data: REFINED })
  })

  it('is filed as the form reads once the person went back and edited it', async () => {
    await refine()
    press('Back')
    press('Back')
    fireEvent.change(screen.getByLabelText('Title'), { target: { value: 'Winter price list' } })
    fireEvent.change(screen.getByLabelText('Description'), { target: { value: 'Soups first' } })
    press('Create')
    await waitFor(() => expect(calls.create).toHaveBeenCalled())
    expect(calls.create.mock.calls[0][0]).toMatchObject({ title: 'Winter price list', description: 'Soups first', planning_data: undefined })
  })
})
