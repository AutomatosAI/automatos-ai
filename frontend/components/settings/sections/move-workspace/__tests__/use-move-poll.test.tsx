/**
 * An export or import runs on the server and only its id finds it again. A server that does not answer for a while
 * (a restart) is waited for, on the page and after a reload; only an answer that the job is gone forgets it.
 */
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { moveJobStorageKey, useMoveJobPoll, useRestoreMoveJob, writeStoredJobId } from '../use-move-poll'

interface Job {
  readonly id: string
  readonly status: string
}

const KEY = moveJobStorageKey('export', 'ws-1')
const RUNNING: Job = { id: 'job-1', status: 'running' }
const LONG_ENOUGH_MS = 60_000

function httpError(status: number): Error {
  return Object.assign(new Error(`HTTP ${status}`), { status })
}

const fetcher = vi.fn<(id: string) => Promise<Job>>()

async function wait(ms: number) {
  await act(async () => { await vi.advanceTimersByTimeAsync(ms) })
}

beforeEach(() => {
  vi.useFakeTimers()
  fetcher.mockReset()
  window.sessionStorage.clear()
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

describe('useMoveJobPoll', () => {
  function poll() {
    const onUpdate = vi.fn()
    const onError = vi.fn()
    renderHook(() => useMoveJobPoll(RUNNING.id, true, fetcher, onUpdate, onError))
    return { onUpdate, onError }
  }

  it('goes on through more than a few server errors, and takes the answer when it comes', async () => {
    for (let n = 0; n < 4; n += 1) fetcher.mockRejectedValueOnce(httpError(503))
    fetcher.mockResolvedValue(RUNNING)
    const { onUpdate, onError } = poll()
    await wait(LONG_ENOUGH_MS)
    expect(onError).toHaveBeenCalledTimes(4)
    expect(onError.mock.calls.every(([, stopped]) => stopped === false)).toBe(true)
    expect(onUpdate).toHaveBeenCalledWith(RUNNING)
  })

  it('stops when the server says the job is gone', async () => {
    fetcher.mockRejectedValue(httpError(404))
    const { onError } = poll()
    await wait(LONG_ENOUGH_MS)
    expect(fetcher).toHaveBeenCalledTimes(1)
    expect(onError).toHaveBeenCalledWith(expect.any(Error), true)
  })
})

describe('useRestoreMoveJob', () => {
  function restore() {
    const onRestored = vi.fn()
    const onRetrying = vi.fn()
    renderHook(() => useRestoreMoveJob(KEY, fetcher, () => true, onRestored, onRetrying))
    return { onRestored, onRetrying }
  }

  it('keeps the id and reads again when the first read after a reload fails', async () => {
    writeStoredJobId(KEY, RUNNING.id)
    fetcher.mockRejectedValueOnce(httpError(502)).mockResolvedValue(RUNNING)
    const { onRestored, onRetrying } = restore()
    await wait(0)
    expect(onRetrying).toHaveBeenCalledTimes(1)
    expect(window.sessionStorage.getItem(KEY)).toBe(RUNNING.id)
    await wait(LONG_ENOUGH_MS)
    expect(onRestored).toHaveBeenCalledTimes(1)
    expect(onRestored).toHaveBeenCalledWith(RUNNING)
  })

  it('forgets a job the server says is gone', async () => {
    writeStoredJobId(KEY, RUNNING.id)
    fetcher.mockRejectedValue(httpError(410))
    const { onRestored } = restore()
    await wait(LONG_ENOUGH_MS)
    expect(fetcher).toHaveBeenCalledTimes(1)
    expect(window.sessionStorage.getItem(KEY)).toBeNull()
    expect(onRestored).not.toHaveBeenCalled()
  })

  it('leaves a newer job alone', async () => {
    writeStoredJobId(KEY, RUNNING.id)
    fetcher.mockRejectedValueOnce(httpError(502)).mockResolvedValue(RUNNING)
    const { onRestored } = restore()
    await wait(0)
    writeStoredJobId(KEY, 'job-2')
    await wait(LONG_ENOUGH_MS)
    expect(onRestored).not.toHaveBeenCalled()
    expect(window.sessionStorage.getItem(KEY)).toBe('job-2')
  })
})
