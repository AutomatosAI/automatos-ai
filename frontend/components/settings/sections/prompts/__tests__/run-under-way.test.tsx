/**
 * A test run left to finish on its own: while the prompt's text is on screen its runs are read again until the run
 * ends, and then its versions are, so Make live says what the test found.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ listTestRuns: vi.fn(), listVersions: vi.fn() }))

vi.mock('@/lib/api/system-prompts', () => ({
  listTestRuns: api.listTestRuns, listVersions: api.listVersions, listPrompts: vi.fn(), listCategories: vi.fn(),
  listChanges: vi.fn(), listTestCases: vi.fn(), compareVersions: vi.fn(), estimateTestRun: vi.fn(),
}))

import { RUN_POLL_MS } from '../prompt-model'
import { usePromptVersions, useRunUnderWay } from '../prompt-queries'
import { RUN_DONE, versionsWith } from './prompts-fixtures'

const RUNNING = { ...RUN_DONE, state: 'running' as const, finished_at: null }

async function advance(ms: number) {
  await act(async () => { await vi.advanceTimersByTimeAsync(ms) })
}

function open(following: boolean) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return renderHook(() => ({
    versions: usePromptVersions('p1').data, underWay: useRunUnderWay('p1', following),
  }), { wrapper }).result
}

beforeEach(() => {
  vi.useFakeTimers()
  api.listTestRuns.mockReset().mockResolvedValue([RUNNING])
  api.listVersions.mockReset().mockResolvedValue(versionsWith(RUNNING))
})
afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

describe('useRunUnderWay', () => {
  it('follows the run until it ends, then the versions have its result', async () => {
    const result = open(true)
    await advance(10)
    expect(result.current.underWay?.id).toBe(RUNNING.id)
    await advance(RUN_POLL_MS)
    expect(api.listTestRuns).toHaveBeenCalledTimes(2)
    expect(api.listVersions).toHaveBeenCalledTimes(1)

    api.listTestRuns.mockResolvedValue([RUN_DONE])
    api.listVersions.mockResolvedValue(versionsWith(RUN_DONE))
    await advance(RUN_POLL_MS + 10)
    await advance(10)
    expect(result.current.underWay).toBeUndefined()
    expect(result.current.versions?.[0].latest_run?.state).toBe('done')

    const reads = api.listTestRuns.mock.calls.length
    await advance(RUN_POLL_MS * 3)
    expect(api.listTestRuns).toHaveBeenCalledTimes(reads)
  })

  it('leaves the reading to the run’s own view while that is shown', async () => {
    open(false)
    await advance(RUN_POLL_MS * 3)
    expect(api.listTestRuns).toHaveBeenCalledTimes(1)
  })
})
