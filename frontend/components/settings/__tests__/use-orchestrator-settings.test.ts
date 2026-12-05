/**
 * PRD-263 US-017 — picking a HARNESS mode keeps the rest of the HARNESS settings.
 *
 * HarnessSettingsSection sends only ('mode', value). useOrchestratorConfig merges it
 * into the loaded HARNESS block, so the save still carries the schedule the API
 * returned, and the other settings blocks are untouched.
 *
 * PRD-293 US-107 — the heartbeat's history answers `{results, total}` and the tab shows
 * its first result; a failed read is reported, not dropped; a Run now refused by the
 * rate limit says why.
 */
import { afterEach, beforeEach, describe, it, expect, vi } from 'vitest'
import { act, renderHook, waitFor } from '@testing-library/react'

const requestMock = vi.hoisted(() => vi.fn())
const toastError = vi.hoisted(() => vi.fn())

vi.mock('@/lib/api-client', () => ({
  apiClient: { request: requestMock },
}))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: toastError } }))

import { useOrchestratorConfig, useOrchestratorHeartbeatRun } from '../use-orchestrator-settings'
import { fallbackOrchestratorConfig } from '../orchestrator-settings-config'

const HISTORY = '/api/heartbeat/orchestrator/history?limit=1'
const RUN = '/api/heartbeat/orchestrator/run'
const LAST = {
  id: 7, status: 'success', findings: [{ check: 'llm_analysis', detail: 'All agents healthy' }],
  actions_taken: [], tokens_used: 120, cost: 0.01, created_at: '2026-12-05T09:00:00',
}

beforeEach(() => {
  requestMock.mockReset()
  toastError.mockReset()
})

afterEach(() => vi.restoreAllMocks())

describe('useOrchestratorConfig().handleHarnessChange (PRD-263 US-017)', () => {
  it('sets the mode and keeps the schedule and the other blocks', async () => {
    const loaded = { ...fallbackOrchestratorConfig(), harness: { schedule: 'weekly', mode: 'report_only' } }
    requestMock.mockResolvedValue(loaded)

    const { result } = renderHook(() => useOrchestratorConfig())
    await waitFor(() => expect(result.current.orchLoading).toBe(false))

    act(() => result.current.handleHarnessChange('mode', 'disabled'))

    expect(result.current.orchConfig?.harness).toEqual({ schedule: 'weekly', mode: 'disabled' })
    expect(result.current.orchConfig?.heartbeat).toEqual(loaded.heartbeat)
    expect(loaded.harness).toEqual({ schedule: 'weekly', mode: 'report_only' })
  })
})

describe('useOrchestratorHeartbeatRun (PRD-293 US-107)', () => {
  it('shows the first result of the history the server answers', async () => {
    requestMock.mockResolvedValue({ results: [LAST], total: 1 })

    const { result } = renderHook(() => useOrchestratorHeartbeatRun())

    await waitFor(() => expect(result.current.lastHeartbeatResult).toEqual(LAST))
    expect(requestMock).toHaveBeenCalledWith(HISTORY)
  })

  it('shows nothing for an empty history', async () => {
    requestMock.mockResolvedValue({ results: [], total: 0 })

    const { result } = renderHook(() => useOrchestratorHeartbeatRun())

    await waitFor(() => expect(requestMock).toHaveBeenCalledWith(HISTORY))
    expect(result.current.lastHeartbeatResult).toBeNull()
  })

  it('reports a failed read instead of dropping it', async () => {
    const logged = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const failure = new Error('Permission denied: workspace:manage')
    requestMock.mockRejectedValue(failure)

    renderHook(() => useOrchestratorHeartbeatRun())

    await waitFor(() =>
      expect(logged).toHaveBeenCalledWith('Failed to load the last orchestrator heartbeat result:', failure),
    )
    expect(toastError).not.toHaveBeenCalled()
  })

  it('says why when Run now is refused by its rate limit', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const limit = 'Run now is limited to 3 runs every 300 seconds in a workspace. Try again in 240 seconds.'
    requestMock.mockImplementation(async (route: string) => {
      if (route === RUN) throw Object.assign(new Error(limit), { status: 429 })
      return { results: [], total: 0 }
    })
    const { result } = renderHook(() => useOrchestratorHeartbeatRun())

    await act(async () => {
      await result.current.runHeartbeatNow()
    })

    expect(toastError).toHaveBeenCalledWith(limit)
    expect(result.current.heartbeatRunning).toBe(false)
  })

  it('keeps the plain failure for any other refusal', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    requestMock.mockImplementation(async (route: string) => {
      if (route === RUN) throw Object.assign(new Error('Internal server error'), { status: 500 })
      return { results: [], total: 0 }
    })
    const { result } = renderHook(() => useOrchestratorHeartbeatRun())

    await act(async () => {
      await result.current.runHeartbeatNow()
    })

    expect(toastError).toHaveBeenCalledWith('Failed to run orchestrator heartbeat')
  })
})
