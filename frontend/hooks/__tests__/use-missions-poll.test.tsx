/**
 * A Mission and its field are read again while the Mission runs. Once it has finished they are read one last time and
 * then left alone, until something makes it run again.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const request = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({ apiClient: { request } }))

import { missionQueryKeys, useMission, useMissionField, type FieldScope } from '@/hooks/use-missions-api'

const ID = 'm-1'
const SECOND = 1_000
const MINUTE = 60 * SECOND
let state: string
let client: QueryClient

const wrapper = ({ children }: { children: ReactNode }) => (
  <QueryClientProvider client={client}>{children}</QueryClientProvider>
)
/** Time goes by a second at a time, each in its own `act`: a page draws again as its answers come, not at the end. */
async function pass(ms: number) {
  for (let left = ms; left > 0; left -= SECOND) {
    await act(async () => { await vi.advanceTimersByTimeAsync(SECOND) })
  }
}
const missionReads = () => request.mock.calls.filter(([url]) => url === `/api/missions/${ID}`).length
const fieldReads = () => request.mock.calls.filter(([url]) => String(url).includes('/field?')).length

function openField(scope: FieldScope) {
  renderHook(() => {
    useMission(ID)
    useMissionField(ID, true, scope)
  }, { wrapper })
}

beforeEach(() => {
  vi.useFakeTimers()
  state = 'running'
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  request.mockReset().mockImplementation(async (url: string) =>
    url.includes('/field?') ? { field_id: 'f-1', patterns: [] } : { id: ID, state })
})
afterEach(() => {
  cleanup()
  client.clear()
  vi.useRealTimers()
})

describe('a Mission left open', () => {
  it('is read again while it runs', async () => {
    renderHook(() => useMission(ID), { wrapper })
    await pass(MINUTE)
    expect(missionReads()).toBeGreaterThan(4)
  })

  it.each(['completed', 'failed', 'cancelled'])('is read once more after it is %s, then left alone', async (finished) => {
    state = finished
    renderHook(() => useMission(ID), { wrapper })
    await pass(MINUTE)
    expect(missionReads()).toBe(2)
  })

  it('is read again once a retry has it running', async () => {
    state = 'failed'
    renderHook(() => useMission(ID), { wrapper })
    await pass(MINUTE)
    state = 'running'
    await act(async () => { await client.invalidateQueries({ queryKey: missionQueryKeys.detail(ID) }) })
    const before = missionReads()
    await pass(MINUTE)
    expect(missionReads()).toBeGreaterThan(before + 3)
  })
})

describe('its field', () => {
  it('is left alone too once the Mission has finished', async () => {
    state = 'completed'
    openField('mission')
    await pass(MINUTE)
    const settled = fieldReads()
    expect(settled).toBeGreaterThan(0)
    await pass(MINUTE)
    expect(fieldReads()).toBe(settled)
  })

  it('is read again while the Mission runs, and always for the whole workspace', async () => {
    openField('mission')
    await pass(MINUTE)
    expect(fieldReads()).toBeGreaterThan(5)
    cleanup()

    state = 'completed'
    client.clear()
    openField('workspace')
    await pass(MINUTE)
    const before = fieldReads()
    await pass(MINUTE)
    expect(fieldReads()).toBeGreaterThan(before + 5)
  })
})
