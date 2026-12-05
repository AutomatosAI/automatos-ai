/**
 * PRD-294 §4.5 (US-207) — a test run that is queued or running is read again every RUN_POLL_MS; reading stops when
 * it is done or failed, when the screen goes away, and when another prompt's run is opened.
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
import { RUN_POLL_MS } from '../prompt-model'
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
})
