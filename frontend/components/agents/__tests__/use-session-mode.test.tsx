/**
 * PRD-290 D19 — `useSessionModeOn()` reads `GET /health`'s `cli_runtime_enabled` through the shared
 * `/health` query (hooks/use-backend-health.ts), the one Settings → Session mode reads: true, false, null
 * while the read is in flight, and false for a read that failed on every retry (reported as `failed`, so no
 * screen says the mode is off when it could not ask). The apiClient is a stand-in and the timers are fake.
 */
import { act, cleanup, render, screen } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ request: vi.fn(), getBaseUrl: () => 'http://localhost:8000' }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))

import { BACKEND_HEALTH_RETRIES, BACKEND_HEALTH_RETRY_DELAY_MS } from '@/hooks/use-backend-health'
import { sessionModeOf, useSessionMode, useSessionModeOn } from '../use-session-mode'

function Probe() {
  const on = useSessionModeOn()
  const { failed } = useSessionMode()
  return <p role="status">{`${String(on)}|${failed ? 'failed' : 'read'}`}</p>
}

const newClient = () => new QueryClient({ defaultOptions: { queries: { retry: false } } })

function renderProbe() {
  render(
    <QueryClientProvider client={newClient()}>
      <Probe />
    </QueryClientProvider>,
  )
}

const elapse = (ms: number) =>
  act(async () => {
    await vi.advanceTimersByTimeAsync(ms)
  })

const healthCalls = () => api.request.mock.calls.filter(([endpoint]) => endpoint === '/health').length

beforeEach(() => {
  vi.useFakeTimers()
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  api.request.mockReset()
  vi.restoreAllMocks()
})

describe('sessionModeOf', () => {
  it('reads the answer: on, off, and no body (enterprise) as off', () => {
    expect(sessionModeOf({ data: { cli_runtime_enabled: true }, isError: false })).toEqual({ on: true, failed: false })
    expect(sessionModeOf({ data: { cli_runtime_enabled: false }, isError: false })).toEqual({ on: false, failed: false })
    expect(sessionModeOf({ data: {}, isError: false })).toEqual({ on: false, failed: false })
    expect(sessionModeOf({ data: null, isError: false })).toEqual({ on: false, failed: false })
  })

  it('is null while nothing has answered, and off and failed once the read failed', () => {
    expect(sessionModeOf({ data: undefined, isError: false })).toEqual({ on: null, failed: false })
    expect(sessionModeOf({ data: undefined, isError: true })).toEqual({ on: false, failed: true })
  })

  it('keeps the last answer when a later ask fails', () => {
    expect(sessionModeOf({ data: { cli_runtime_enabled: true }, isError: true })).toEqual({ on: true, failed: false })
  })
})

describe('useSessionModeOn', () => {
  it('is true when the server says session mode is on', async () => {
    api.request.mockResolvedValue({ status: 'healthy', edition: 'local', cli_runtime_enabled: true })
    renderProbe()
    await elapse(0)
    expect(screen.getByRole('status')).toHaveTextContent('true|read')
    expect(healthCalls()).toBe(1)
  })

  it('is false when the server says it is off', async () => {
    api.request.mockResolvedValue({ status: 'healthy', edition: 'local', cli_runtime_enabled: false })
    renderProbe()
    await elapse(0)
    expect(screen.getByRole('status')).toHaveTextContent('false|read')
  })

  it('is null while the read is in flight', async () => {
    api.request.mockReturnValue(new Promise(() => undefined))
    renderProbe()
    await elapse(0)
    expect(screen.getByRole('status')).toHaveTextContent('null|read')
  })

  it('is false, and failed, once every retry of the read has failed, and the failure is logged', async () => {
    const logged = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    api.request.mockRejectedValue(new Error('offline'))
    renderProbe()
    await elapse(0)
    // still asking again: not yet known, so nothing is drawn either way
    expect(screen.getByRole('status')).toHaveTextContent('null|read')
    await elapse(BACKEND_HEALTH_RETRIES * BACKEND_HEALTH_RETRY_DELAY_MS + 1)
    expect(screen.getByRole('status')).toHaveTextContent('false|failed')
    expect(healthCalls()).toBe(1 + BACKEND_HEALTH_RETRIES)
    expect(logged).toHaveBeenCalledWith(expect.stringContaining('session mode'), expect.any(Error))
  })
})
