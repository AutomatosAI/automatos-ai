/**
 * PRD-294 §4.5 (US-207) — a test run that is queued or running is read again every RUN_POLL_MS; reading stops when
 * it is done or failed, when the screen goes away, and when another prompt's run is opened. A read that fails while
 * the run is followed is tried again, up to RUN_POLL_RETRIES times in a row, then following stops and says so.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ getTestRun: vi.fn() }))

vi.mock('@/lib/api/system-prompts', () => ({
  getTestRun: api.getTestRun, listPrompts: vi.fn(), listCategories: vi.fn(), listVersions: vi.fn(), listChanges: vi.fn(),
  listTestCases: vi.fn(), listTestRuns: vi.fn(), compareVersions: vi.fn(), estimateTestRun: vi.fn(),
}))

import type { PromptTestRun } from '@/lib/api/system-prompts'
import { RUN_POLL_MS, RUN_POLL_RETRIES } from '../prompt-model'
import { promptKeys } from '../prompt-queries'
import { useTestRun } from '../use-test-run'
import { runWith } from './prompts-fixtures'

let client = new QueryClient()

function wrapper({ children }: { children: ReactNode }) {
  return <QueryClientProvider client={client}>{children}</QueryClientProvider>
}

function run(state: PromptTestRun['state']): PromptTestRun {
  return runWith({ state })
}

async function advance(ms: number) {
  await act(async () => { await vi.advanceTimersByTimeAsync(ms) })
}

beforeEach(() => {
  vi.useFakeTimers()
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  api.getTestRun.mockReset()
})
afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

describe('useTestRun', () => {
  it('reads a running run again every RUN_POLL_MS and stops once it is done', async () => {
    api.getTestRun.mockResolvedValueOnce(run('queued')).mockResolvedValueOnce(run('running')).mockResolvedValue(run('done'))
    const { result } = renderHook(() => useTestRun('p1', 'r1'), { wrapper })

    await advance(0)
    expect(api.getTestRun).toHaveBeenCalledTimes(1)
    expect(result.current.read).toMatchObject({ kind: 'ready', run: { state: 'queued' } })

    await advance(RUN_POLL_MS)
    expect(api.getTestRun).toHaveBeenCalledTimes(2)
    await advance(RUN_POLL_MS)
    expect(api.getTestRun).toHaveBeenCalledTimes(3)
    expect(result.current.read).toMatchObject({ kind: 'ready', run: { state: 'done' } })

    await advance(RUN_POLL_MS * 4)
    expect(api.getTestRun).toHaveBeenCalledTimes(3)
    expect(api.getTestRun).toHaveBeenCalledWith('p1', 'r1')
  })

  it('stops on a failed run', async () => {
    api.getTestRun.mockResolvedValue(run('failed'))
    renderHook(() => useTestRun('p1', 'r1'), { wrapper })
    await advance(RUN_POLL_MS * 3)
    expect(api.getTestRun).toHaveBeenCalledTimes(1)
  })

  it('stops reading when the screen goes away', async () => {
    api.getTestRun.mockResolvedValue(run('running'))
    const { unmount } = renderHook(() => useTestRun('p1', 'r1'), { wrapper })
    await advance(0)
    unmount()
    await advance(RUN_POLL_MS * 3)
    expect(api.getTestRun).toHaveBeenCalledTimes(1)
  })

  it('stops reading the old run when another prompt is opened', async () => {
    api.getTestRun.mockResolvedValue(run('running'))
    const { rerender } = renderHook(({ prompt, id }) => useTestRun(prompt, id), {
      wrapper, initialProps: { prompt: 'p1', id: 'r1' },
    })
    await advance(0)
    rerender({ prompt: 'p2', id: 'r2' })
    await advance(RUN_POLL_MS)
    expect(api.getTestRun.mock.calls.filter(([prompt]) => prompt === 'p1')).toHaveLength(1)
    expect(api.getTestRun).toHaveBeenCalledWith('p2', 'r2')
  })

  it('reads nothing without a prompt and a run', async () => {
    const { result } = renderHook(() => useTestRun(null, null), { wrapper })
    await advance(RUN_POLL_MS)
    expect(api.getTestRun).not.toHaveBeenCalled()
    expect(result.current.read).toEqual({ kind: 'none' })
  })

  it('tries a failed read again and keeps following the run', async () => {
    const down = Object.assign(new Error('Service unavailable'), { status: 503 })
    api.getTestRun.mockResolvedValueOnce(run('running')).mockRejectedValueOnce(down).mockResolvedValueOnce(run('running'))
      .mockResolvedValue(run('done'))
    const { result } = renderHook(() => useTestRun('p1', 'r1'), { wrapper })

    await advance(0)
    await advance(RUN_POLL_MS)
    expect(result.current.read).toMatchObject({ kind: 'ready', run: { state: 'running' } })
    expect(result.current.stalled).toBe(false)
    await advance(RUN_POLL_MS * 2)
    expect(api.getTestRun).toHaveBeenCalledTimes(4)
    expect(result.current.read).toMatchObject({ kind: 'ready', run: { state: 'done' } })
  })

  it('reads the prompt’s versions again when a Retry finds that the run ended meanwhile', async () => {
    const down = Object.assign(new Error('Service unavailable'), { status: 503 })
    api.getTestRun.mockResolvedValueOnce(run('running')).mockRejectedValue(down)
    const invalidate = vi.spyOn(client, 'invalidateQueries')
    const { result } = renderHook(() => useTestRun('p1', 'r1'), { wrapper })
    await advance(0)
    await advance(RUN_POLL_MS * (RUN_POLL_RETRIES + 1))
    expect(result.current.stalled).toBe(true)
    expect(invalidate).not.toHaveBeenCalled()

    api.getTestRun.mockResolvedValue(run('done'))
    act(() => { result.current.retry() })
    await advance(0)
    expect(invalidate).toHaveBeenCalledTimes(1)
    expect(invalidate).toHaveBeenCalledWith({ queryKey: promptKeys.prompt('p1') })
  })

  it('stops after RUN_POLL_RETRIES failed reads in a row, says so, keeps the last answer, and Retry follows again', async () => {
    const down = Object.assign(new Error('Service unavailable'), { status: 503 })
    api.getTestRun.mockResolvedValueOnce(run('running')).mockRejectedValue(down)
    const { result } = renderHook(() => useTestRun('p1', 'r1'), { wrapper })

    await advance(0)
    await advance(RUN_POLL_MS * (RUN_POLL_RETRIES + 1))
    expect(api.getTestRun).toHaveBeenCalledTimes(RUN_POLL_RETRIES + 2)
    expect(result.current.stalled).toBe(true)
    expect(result.current.read).toMatchObject({ kind: 'ready', run: { state: 'running' } })
    await advance(RUN_POLL_MS * 4)
    expect(api.getTestRun).toHaveBeenCalledTimes(RUN_POLL_RETRIES + 2)

    api.getTestRun.mockResolvedValue(run('done'))
    act(() => { result.current.retry() })
    await advance(0)
    expect(result.current.stalled).toBe(false)
    expect(result.current.read).toMatchObject({ kind: 'ready', run: { state: 'done' } })
  })
})
