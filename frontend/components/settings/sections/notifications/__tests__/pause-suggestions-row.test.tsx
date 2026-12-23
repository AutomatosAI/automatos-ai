/**
 * PRD-268 §6.9, PRD-293 §4.2 — "Pause suggestions", the person's own, in Settings → Notifications.
 *
 * - It writes the person's own settings, PUT /api/proactive/me `{paused}`, for every role, says what a pause does,
 *   says "Saved", and asks the open suggestions for again once it lands.
 * - A refused pause goes back to what it was, with the server's sentence.
 * - Read-only, it says the state in words and draws no switch.
 */
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const requestMock = vi.hoisted(() => vi.fn())
const putMock = vi.hoisted(() => vi.fn())
const current = vi.hoisted(() => ({ role: 'owner' }))

vi.mock('@/lib/api-client', () => ({
  apiClient: {
    request: (...args: unknown[]) => requestMock(...args),
    put: (...args: unknown[]) => putMock(...args),
  },
}))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspaceOptional: () => ({ workspace: { id: 'ws-1', name: 'Acme', role: current.role, settings: {} } }),
}))

import { suggestionQueryKeys } from '@/hooks/use-suggestions'
import { PAUSE_LABEL, PAUSE_LINE } from '../copy'
import { SuggestionsCard } from '../pause-suggestions-row'

const ME_PATH = '/api/proactive/me'
const ME = { paused: false, quiet_start: null, quiet_end: null, timezone: null, effective_mode: 'live' }

function refusal(status: number, code: string, detail: string): Error {
  return Object.assign(new Error(detail), { status, body: { code, detail } })
}

function deferred<T>() {
  let resolve: (value: T) => void = () => undefined
  let reject: (reason: unknown) => void = () => undefined
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

function renderRow(readOnly = false) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const invalidate = vi.spyOn(client, 'invalidateQueries')
  render(
    <QueryClientProvider client={client}>
      <SuggestionsCard readOnly={readOnly} />
    </QueryClientProvider>,
  )
  const refreshed = (key: readonly unknown[]) =>
    invalidate.mock.calls.some(([filters]) => JSON.stringify(filters) === JSON.stringify({ queryKey: key }))
  return { refreshed }
}

const pauseSwitch = () => screen.findByRole('switch', { name: PAUSE_LABEL })

beforeEach(() => {
  requestMock.mockReset()
  putMock.mockReset()
  current.role = 'owner'
  requestMock.mockImplementation(async (path: string) => {
    if (path === ME_PATH) return ME
    throw new Error(`unexpected read of ${path}`)
  })
})

describe('Pause suggestions', () => {
  it.each(['owner', 'admin', 'editor', 'viewer'])('writes the %s’s own settings, and says what a pause does', async (role) => {
    current.role = role
    putMock.mockResolvedValue({ ...ME, paused: true })
    const { refreshed } = renderRow()

    const pause = await pauseSwitch()
    expect(pause).toHaveAttribute('aria-checked', 'false')
    expect(screen.getByText(PAUSE_LINE)).toBeInTheDocument()

    fireEvent.click(pause)
    await waitFor(() => expect(putMock).toHaveBeenCalledWith(ME_PATH, { paused: true }))
    await waitFor(() => expect(pause).toHaveAttribute('aria-checked', 'true'))
    await waitFor(() => expect(refreshed(suggestionQueryKeys.all)).toBe(true))
    expect(await screen.findByText('Saved')).toBeInTheDocument()
    expect(putMock).toHaveBeenCalledTimes(1)
  })

  it('read-only, says the state in words and draws no switch', async () => {
    renderRow(true)

    expect(await screen.findByTestId('setting-row-value')).toHaveTextContent('Off')
    expect(screen.queryByRole('switch')).toBeNull()
  })

  it('a refused pause goes back to what it was, with the server’s sentence', async () => {
    const sentence = 'The check-in settings could not be saved right now. Try again in a minute.'
    requestMock.mockResolvedValue({ ...ME, paused: true })
    const put = deferred<unknown>()
    putMock.mockReturnValue(put.promise)
    renderRow()

    const pause = await pauseSwitch()
    expect(pause).toHaveAttribute('aria-checked', 'true')
    fireEvent.click(pause)
    await waitFor(() => expect(putMock).toHaveBeenCalledWith(ME_PATH, { paused: false }))
    await waitFor(() => expect(pause).toHaveAttribute('aria-checked', 'false'))

    put.reject(refusal(503, 'settings_unavailable', sentence))
    expect(await screen.findByRole('alert')).toHaveTextContent(sentence)
    expect(pause).toHaveAttribute('aria-checked', 'true')
  })
})
