/** PRD-252 R1 — "View on Board" after creating a task opens that ticket, not the whole board. */
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { renderHook, act } from '@testing-library/react'

const push = vi.hoisted(() => vi.fn())
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn(), warning: vi.fn() }))
const create = vi.hoisted(() => ({ mutateAsync: vi.fn(), isLoading: false }))
const schedule = vi.hoisted(() => ({ mutateAsync: vi.fn(), isLoading: false }))

vi.mock('next/navigation', () => ({ useRouter: () => ({ push }) }))
vi.mock('sonner', () => ({ toast }))
vi.mock('@/hooks/use-board-tasks-api', () => ({ useCreateTask: () => create }))
vi.mock('@/hooks/use-scheduled-tasks-api', () => ({ useCreateScheduledBoardTask: () => schedule }))

import { filedTicketHref, useCreateTaskSubmit } from '../create-task-submit'

const payload = { title: 'Welcome email', description: 'For the new café', priority: 'medium' as const }

beforeEach(() => {
  push.mockClear(); toast.success.mockClear(); toast.error.mockClear(); toast.warning.mockClear()
  create.mutateAsync.mockReset()
})

describe('filing a task now', () => {
  it('"View on Board" opens the ticket just filed', async () => {
    create.mutateAsync.mockResolvedValue({ id: 1206, title: 'Welcome email' })
    const onDone = vi.fn()
    const { result } = renderHook(() => useCreateTaskSubmit({
      buildPayload: () => payload, scheduleMode: 'now', scheduleAt: '', attachmentCount: 0, agentName: 'Words', onDone,
    }))

    await act(() => result.current.submit())

    expect(toast.success).toHaveBeenCalledWith('Ticket assigned to Words.', expect.anything())
    toast.success.mock.calls[0][1].action.onClick()
    expect(push).toHaveBeenCalledWith('/command-center/board?task_id=1206')   // it was the board alone; PRD-292: Board's own address
    expect(onDone).toHaveBeenCalled()
  })

  it('opens the board when the create returned no id', () => {
    expect(filedTicketHref(undefined)).toBe('/command-center/board')
    expect(filedTicketHref({ id: '7' })).toBe('/command-center/board?task_id=7')
  })

  // PRD-256 F430: a ticket for a CLI-session agent that cannot call what it names says so.
  it('shows the answer\'s warning beside the success, and only when there is one', async () => {
    const warning = 'Social Media Director runs as a CLI session and cannot call `platform_create_social_post`.'
    create.mutateAsync.mockResolvedValue({ id: 1207, cannot_call: ['platform_create_social_post'], warning })
    const options = {
      buildPayload: () => payload, scheduleMode: 'now' as const, scheduleAt: '', attachmentCount: 0,
      agentName: 'Social Media Director', onDone: vi.fn(),
    }
    const { result } = renderHook(() => useCreateTaskSubmit(options))
    await act(() => result.current.submit())
    expect(toast.success).toHaveBeenCalledWith('Ticket assigned to Social Media Director.', expect.anything())
    expect(toast.warning).toHaveBeenCalledWith(warning, expect.anything())
    expect(options.onDone).toHaveBeenCalled()                       // the ticket is filed all the same

    toast.warning.mockClear()
    create.mutateAsync.mockResolvedValue({ id: 1208 })
    await act(() => result.current.submit())
    expect(toast.warning).not.toHaveBeenCalled()
  })

  it('refuses an untitled task without filing it', async () => {
    const { result } = renderHook(() => useCreateTaskSubmit({
      buildPayload: () => ({ ...payload, title: '  ' }), scheduleMode: 'now', scheduleAt: '', attachmentCount: 0, agentName: null, onDone: vi.fn(),
    }))
    await act(() => result.current.submit())
    expect(toast.error).toHaveBeenCalledWith('Title is required')
    expect(create.mutateAsync).not.toHaveBeenCalled()
  })
})
