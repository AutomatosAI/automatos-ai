/** An answer or a message the session never got is not shown as given: the card and the text stay. */
import { act, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  post: vi.fn(),
  request: vi.fn(),
  getAuthHeaders: async () => ({}),
  getBaseUrl: () => 'https://api.test',
}))
const toastMock = vi.hoisted(() => ({ error: vi.fn() }))
vi.mock('@/lib/api-client', async (original) => ({ ...(await original<typeof import('@/lib/api-client')>()), apiClient: api }))
vi.mock('sonner', () => ({ toast: toastMock }))
vi.mock('../CanvasCommitControl', () => ({ CanvasCommitControl: () => null }))

import { CanvasSessionPanel } from '../CanvasSessionPanel'
import { CANVAS_EVENT_SCHEMA_VERSION, CanvasEventType } from '../canvasEvents'
import { useCanvasSession, type CanvasSessionController } from '../useCanvasSession'

/** The event stream: one running session asking to run a command, then silence. */
function streamAsking(taskId?: string) {
  const frame = (event_type: string, data: Record<string, unknown>) =>
    `data: ${JSON.stringify({
      schema_version: CANVAS_EVENT_SCHEMA_VERSION,
      event_type,
      workspace_id: 'ws-1',
      timestamp: '2026-01-01T00:00:00Z',
      data: { ...data, ...(taskId ? { task_id: taskId } : {}) },
    })}\n\n`
  const text =
    frame(CanvasEventType.SessionStatus, { status: 'running' }) +
    frame(CanvasEventType.PermissionRequest, { request_id: 'r1', tool_name: 'Bash' })
  const read = vi
    .fn()
    .mockResolvedValueOnce({ value: new TextEncoder().encode(text), done: false })
    .mockReturnValue(new Promise(() => {}))
  return { ok: true, status: 200, body: { getReader: () => ({ read }) } }
}

async function sessionAsking(taskId?: string) {
  vi.stubGlobal('fetch', vi.fn(async () => streamAsking(taskId)))
  const { result } = renderHook(() => useCanvasSession('ws-1', { taskId }))
  await waitFor(() => expect(result.current.approvals.cards).toHaveLength(1))
  return result
}

const refusal = (status: number, message: string) => Object.assign(new Error(message), { status })

beforeEach(() => {
  api.post.mockReset().mockResolvedValue({})
  toastMock.error.mockClear()
  // jsdom has none; the panel's switch and scroll area measure themselves with it.
  vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} })
})
afterEach(() => vi.unstubAllGlobals())

describe('answering a request', () => {
  it('keeps the card and says so when the answer is refused', async () => {
    const session = await sessionAsking()
    api.post.mockRejectedValueOnce(refusal(403, 'You need the editor role'))
    await act(async () => session.current.decide('r1', 'approve'))

    expect(session.current.approvals.cards[0].status).toBe('pending')
    expect(session.current.ui.pendingPermissions).toHaveLength(1)
    expect(toastMock.error).toHaveBeenCalledWith("Your answer wasn't sent", { description: 'You need the editor role' })
  })

  it('settles the card once the session has the answer', async () => {
    const session = await sessionAsking()
    await act(async () => session.current.decide('r1', 'deny'))

    expect(api.post).toHaveBeenCalledWith('/api/workspaces/ws-1/canvas/decision', { request_id: 'r1', approved: false })
    expect(session.current.approvals.cards[0].status).toBe('denied')
    expect(session.current.ui.pendingPermissions).toHaveLength(0)
  })

  it('takes away the card of a request that no longer waits, and says so', async () => {
    const session = await sessionAsking('71')
    api.post.mockRejectedValueOnce(refusal(404, 'no pending permission question r1'))
    await act(async () => session.current.decide('r1', 'approve'))

    expect(api.post).toHaveBeenCalledWith('/api/v1/tasks/71/session-decision', { request_id: 'r1', approved: true })
    expect(session.current.approvals.cards).toHaveLength(0)
    expect(toastMock.error).toHaveBeenCalledWith('This request is no longer waiting for an answer')
  })
})

describe('sending a message', () => {
  it('takes the echo back when the message did not arrive', async () => {
    const session = await sessionAsking()
    api.post.mockRejectedValueOnce(refusal(503, 'worker unreachable'))
    let sent: boolean | undefined
    await act(async () => { sent = await session.current.send('add a test') })

    expect(sent).toBe(false)
    expect(session.current.ui.turns).toHaveLength(0)
    expect(toastMock.error).toHaveBeenCalledWith("Your message wasn't sent", { description: 'worker unreachable' })
  })

  it('puts the text back in the box, ahead of what was typed since', async () => {
    const running = await sessionAsking()
    let fail: () => void = () => {}
    const session: CanvasSessionController = {
      ...running.current,
      send: () => new Promise((resolve) => { fail = () => resolve(false) }),
    }
    render(<CanvasSessionPanel session={session} workspaceId="ws-1" />)
    const box = screen.getByTestId('canvas-composer-input')
    fireEvent.change(box, { target: { value: 'add a test' } })
    fireEvent.click(screen.getByTestId('canvas-composer-send'))
    expect(box).toHaveValue('')
    fireEvent.change(box, { target: { value: 'and run it' } })
    await act(async () => fail())

    expect(box).toHaveValue('add a test\nand run it')
  })
})
