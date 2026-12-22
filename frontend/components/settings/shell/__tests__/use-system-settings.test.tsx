/**
 * PRD-293 §4.2 — the install-wide settings read that the operator's cards and Blocked actions draw from: one read
 * per mount, the rows offered by category, a loading state until it answers, and a failed read kept as an error
 * with its message (never an empty list) that `reload` reads again. The writes are each section's own and are
 * tested with it (sections/limits/, sections/logging/, sections/models/, sections/voice/, sections/socials/,
 * sections/blocked-actions/).
 */
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ getSettingsByCategory: vi.fn() }))
vi.mock('@/lib/api/system-settings', () => api)
vi.mock('sonner', () => ({ toast: { error: vi.fn() } }))

import { useSystemSettings } from '../use-system-settings'

function row(id: number, category: string, key: string) {
  return { id, category, key, value: 'v', default_value: 'v' }
}

const CATEGORIES = [
  { category: 'api_rate_limiting', total_count: 2, settings: [row(1, 'api_rate_limiting', 'a'), row(2, 'api_rate_limiting', 'b')] },
  { category: 'system_logging', total_count: 1, settings: [row(3, 'system_logging', 'log_level')] },
]

beforeEach(() => {
  api.getSettingsByCategory.mockReset().mockResolvedValue(CATEGORIES)
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('useSystemSettings', () => {
  it('reads once and offers each category’s own rows, and none for a category the read lacks', async () => {
    const { result } = renderHook(() => useSystemSettings())

    await waitFor(() => expect(result.current.loading).toBe(false))
    expect(result.current.error).toBeNull()
    expect(result.current.settingsOf('api_rate_limiting').map((setting) => setting.key)).toEqual(['a', 'b'])
    expect(result.current.settingsOf('system_logging').map((setting) => setting.key)).toEqual(['log_level'])
    expect(result.current.settingsOf('voice')).toEqual([])
    expect(api.getSettingsByCategory).toHaveBeenCalledTimes(1)
  })

  it('is loading until the rows are read, with no rows yet', () => {
    api.getSettingsByCategory.mockReturnValue(new Promise(() => {}))
    const { result } = renderHook(() => useSystemSettings())

    expect(result.current.loading).toBe(true)
    expect(result.current.settingsOf('api_rate_limiting')).toEqual([])
  })

  it('keeps a failed read as an error with its message, never an empty list, and reload reads again', async () => {
    api.getSettingsByCategory.mockRejectedValueOnce(new Error('Service unavailable'))
    const { result } = renderHook(() => useSystemSettings())

    await waitFor(() => expect(result.current.error).toBe('Service unavailable'))
    expect(result.current.loading).toBe(false)

    await act(async () => { await result.current.reload() })
    expect(result.current.error).toBeNull()
    expect(result.current.settingsOf('system_logging')).toHaveLength(1)
    expect(api.getSettingsByCategory).toHaveBeenCalledTimes(2)
  })
})
