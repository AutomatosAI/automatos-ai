import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { readFileSync } from 'fs'
import path from 'path'
import { renderHook, act } from '@testing-library/react'
import { apiClient } from '@/lib/api-client'
import { useGlobalSearch } from '@/hooks/use-global-search'

// PRD-154 S10 — global search hit /api/v1/activity/feed and /api/v1/agents,
// neither of which exist (the real routers are /api/activity and /api/agents),
// and every failure was swallowed with `catch { return [] }`, so the box went
// silently blank. Routes are corrected and failures now surface via `error`.

const HOOK = path.resolve(__dirname, '..', '..', 'hooks', 'use-global-search.ts')

describe('S10 global search — real routes', () => {
  it('targets the real, non-v1 routers', () => {
    const src = readFileSync(HOOK, 'utf8')
    expect(src).toContain('/api/activity/feed')
    expect(src).toContain('/api/v1/tasks?')
    // The list answers with the slash; without it, each search is redirected first.
    expect(src).toContain('/api/agents/?')
    expect(src).not.toContain('/api/v1/activity/feed')
    expect(src).not.toContain('/api/v1/agents')
  })

  it('no longer swallows errors with catch { return [] }', () => {
    const src = readFileSync(HOOK, 'utf8')
    expect(src).toContain('allSettled')
    expect(src).not.toMatch(/catch\s*\{\s*return\s*\[\]\s*\}/)
  })
})

describe('S10 global search — behaviour', () => {
  beforeEach(() => vi.useFakeTimers())
  afterEach(() => {
    vi.runOnlyPendingTimers()
    vi.useRealTimers()
    vi.restoreAllMocks()
  })

  it('returns live results for a seeded agent', async () => {
    vi.spyOn(apiClient, 'request').mockImplementation((url: string) => {
      if (url.startsWith('/api/agents')) {
        return Promise.resolve([{ id: 7, name: 'Seeded Agent', role: 'tester' }]) as any
      }
      return Promise.resolve([]) as any
    })

    const { result } = renderHook(() => useGlobalSearch())
    act(() => result.current.setQuery('seeded'))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(300)
    })

    expect(result.current.agents).toHaveLength(1)
    expect(result.current.agents[0].label).toBe('Seeded Agent')
    expect(result.current.error).toBeNull()
  })

  it('PRD-291 US-111: picking an agent opens the agent page at /agents/<id>', async () => {
    vi.spyOn(apiClient, 'request').mockImplementation((url: string) => {
      if (url.startsWith('/api/agents')) return Promise.resolve([{ id: 7, name: 'Seeded Agent' }]) as any
      return Promise.resolve([]) as any
    })

    const { result } = renderHook(() => useGlobalSearch())
    act(() => result.current.setQuery('seeded'))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(300)
    })

    expect(result.current.agents[0].path).toBe('/agents/7')
  })

  /** The tickets GET /api/v1/tasks finds, and the activity feed's newest items. */
  function answerWith(tasks: unknown[], items: unknown[]) {
    return vi.spyOn(apiClient, 'request').mockImplementation(((url: string) => {
      if (url.startsWith('/api/v1/tasks')) return Promise.resolve({ tasks, total: tasks.length })
      return Promise.resolve(url.startsWith('/api/activity/feed') ? { items } : [])
    }) as never)
  }

  async function search(result: { current: ReturnType<typeof useGlobalSearch> }, text: string) {
    act(() => result.current.setQuery(text))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(300)
    })
  }

  it('asks the ticket list for the query, so an old ticket is found, and opens it on the board', async () => {
    const request = answerWith([{ id: 12, title: 'Order the beans', status: 'in_progress', number: '#0892', agent: { name: 'Ada' } }], [])
    const { result } = renderHook(() => useGlobalSearch())
    await search(result, '#0892')

    expect(request).toHaveBeenCalledWith('/api/v1/tasks?search=%230892&limit=5')
    expect(result.current.tasks).toEqual([
      expect.objectContaining({ label: 'Order the beans', path: '/command-center/board?task_id=12', foundBy: '#0892' }),
    ])
    expect(result.current.tasks[0].description).toMatch(/^#0892 · .+ · Ada$/)
  })

  it('matches recent runs and routines by name, and reads them once while the query is typed', async () => {
    const request = answerWith([], [
      { id: 'routine-4', type: 'routine', name: 'Order the milk', status: 'completed' },
      { id: 'routine-5', type: 'routine', name: 'Water the plants', status: 'completed' },
    ])
    const { result } = renderHook(() => useGlobalSearch())
    await search(result, 'ord')
    await search(result, 'order')

    expect(result.current.tasks.map((found) => found.label)).toEqual(['Order the milk'])
    const asked = (path: string) => request.mock.calls.filter(([url]) => String(url).startsWith(path)).length
    expect(asked('/api/v1/tasks')).toBe(2)
    expect(asked('/api/activity/feed')).toBe(1)

    // A search begun again reads them again.
    act(() => result.current.handleOpenChange(false))
    await search(result, 'milk')
    expect(asked('/api/activity/feed')).toBe(2)
  })

  it('surfaces an error when a source fails instead of blanking silently', async () => {
    vi.spyOn(apiClient, 'request').mockImplementation((url: string) => {
      if (url.startsWith('/api/agents')) return Promise.reject(new Error('boom')) as any
      return Promise.resolve([]) as any
    })

    const { result } = renderHook(() => useGlobalSearch())
    act(() => result.current.setQuery('seeded'))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(300)
    })

    expect(result.current.error).toBeTruthy()
  })
})
