/**
 * PRD-292 §4.9 (US-207, D8) — the period comes from the address, and choosing one replaces the address in place:
 * same page, every other parameter kept, the default leaving the parameter out, the scroll position kept.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { act, renderHook } from '@testing-library/react'

const nav = vi.hoisted(() => ({
  pathname: '/command-center/activity',
  search: '',
  replace: vi.fn(),
  push: vi.fn(),
}))

vi.mock('next/navigation', () => ({
  useRouter: () => ({ replace: nav.replace, push: nav.push }),
  usePathname: () => nav.pathname,
  useSearchParams: () => new URLSearchParams(nav.search),
}))

import { useCommandCenterPeriod } from '../use-command-center-period'

beforeEach(() => {
  nav.pathname = '/command-center/activity'
  nav.search = ''
  nav.replace.mockClear()
  nav.push.mockClear()
})

describe('useCommandCenterPeriod', () => {
  it('reads the period from ?period=', () => {
    nav.search = 'period=30d'
    const { result } = renderHook(() => useCommandCenterPeriod())
    expect(result.current.period).toBe('30d')
  })

  it('shows the default for no parameter or an unknown one', () => {
    expect(renderHook(() => useCommandCenterPeriod()).result.current.period).toBe('1d')
    nav.search = 'period=forever'
    expect(renderHook(() => useCommandCenterPeriod()).result.current.period).toBe('1d')
  })

  it('replaces the address with the period set and every other parameter kept, without scrolling', () => {
    nav.search = 'report=9&status=failed'
    const { result } = renderHook(() => useCommandCenterPeriod())
    act(() => result.current.setPeriod('7d'))
    expect(nav.replace).toHaveBeenCalledWith('/command-center/activity?report=9&status=failed&period=7d', { scroll: false })
    expect(nav.push).not.toHaveBeenCalled()
  })

  it('removes the parameter when the default is chosen', () => {
    nav.pathname = '/command-center'
    nav.search = 'period=90d&suggestion=s1'
    const { result } = renderHook(() => useCommandCenterPeriod())
    act(() => result.current.setPeriod('1d'))
    expect(nav.replace).toHaveBeenCalledWith('/command-center?suggestion=s1', { scroll: false })
  })
})
