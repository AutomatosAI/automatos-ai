/**
 * PRD-291 §4.10 (O2) — useSubEntriesDrawn reads what MainLayout reads to choose the chrome (the theme's width through
 * useThemeLayout, Studio's style, the 1024 px line through useIsTabletOrBelow) and the theme host the frame slot
 * reads, and answers whether the chrome on screen draws the menu's sub-entries: the core's chrome always; a theme's
 * frame only when the theme asks for SDK 1.8.0 or newer.
 *
 * The real width source runs over a window of a given width (hooks/__tests__/window-width.ts); only the style
 * context is stood in for. The case that used to go wrong: a theme whose minWidth is 1280 px in a window of 1100 px.
 * Its layout reads 'fallback' there, but the Studio desktop shell draws the theme's frame, so a theme that asks for
 * ^1.7.0 draws no sub-entries and the pages must keep their tab rows.
 */
import React from 'react'
import { act, cleanup, renderHook } from '@testing-library/react'
import { renderToString } from 'react-dom/server'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ThemeEntry } from '@/lib/theme-host/registry-types'
import type { FrameComponent, ThemeHostStatus } from '@/lib/theme-host/types'

const style = vi.hoisted(() => ({ value: null as { isStudio: boolean; activeTheme: unknown } | null }))

vi.mock('@/contexts/ui-style-context', () => ({ useUiStyleOptional: () => style.value }))

import { stubWindowWidth, type WindowWidth } from '@/hooks/__tests__/window-width'
import { FIXTURE_THEME_ENTRY } from '@/lib/theme-host/__tests__/fixture-theme-entry'

import { ThemeHostContext, type ThemeHostContextValue } from '../theme-host-context'
import { useSubEntriesDrawn } from '../use-sub-entries-drawn'

const WIDE_THEME_MIN_WIDTH = 1280
const BETWEEN_1024_AND_THE_THEME = 1100
const BELOW_1024 = 900
const DESKTOP = 1440
const PHONE = 390

const WIDE_THEME: ThemeEntry = { ...FIXTURE_THEME_ENTRY, minWidth: WIDE_THEME_MIN_WIDTH }

const Frame: FrameComponent = ({ children }) => <section>{children}</section>

function host(sdkRange: string | null, status: ThemeHostStatus = 'active'): ThemeHostContextValue {
  const frame = status === 'active' ? Frame : null
  return { status, reason: null, frame, slots: null, sdkRange, reportRenderFailure: vi.fn() }
}

const OFF = host(null, 'off')

let windowWidth: WindowWidth | null = null

/** Studio's style (an installed theme's too) or Classic's, with the theme's registry entry or none. */
function inStyle(isStudio: boolean, activeTheme: ThemeEntry | null, width: number): void {
  style.value = { isStudio, activeTheme }
  windowWidth = stubWindowWidth(width)
}

function wrapperFor(value: ThemeHostContextValue | null) {
  return function Wrapper({ children }: { children: React.ReactNode }) {
    return value === null ? <>{children}</> : <ThemeHostContext.Provider value={value}>{children}</ThemeHostContext.Provider>
  }
}

function drawn(value: ThemeHostContextValue | null): boolean {
  return renderHook(() => useSubEntriesDrawn(), { wrapper: wrapperFor(value) }).result.current
}

afterEach(() => {
  cleanup()
  windowWidth?.restore()
  windowWidth = null
  style.value = null
})

describe("PRD-291 §4.10 — useSubEntriesDrawn, the core's own chrome", () => {
  it('is true under Classic and under Studio with no theme, on a desktop and on a phone', () => {
    for (const [isStudio, width] of [[false, DESKTOP], [true, DESKTOP], [true, PHONE], [false, PHONE]] as const) {
      inStyle(isStudio, null, width)
      expect(drawn(OFF), `${isStudio ? 'Studio' : 'Classic'} at ${width}`).toBe(true)
      cleanup()
      windowWidth?.restore()
    }
  })

  it('is true outside the theme provider', () => {
    inStyle(true, null, DESKTOP)
    expect(drawn(null)).toBe(true)
  })

  it.each(['^1.5.0', '^1.7.0', '^1.8.0'])("is true on a phone under a theme, whatever it asks for (%s)", (range) => {
    inStyle(true, WIDE_THEME, PHONE)
    expect(drawn(host(range))).toBe(true)
  })

  it.each<ThemeHostStatus>(['failed', 'safe-mode'])("is true under a theme the host cannot run (%s)", (status) => {
    inStyle(true, WIDE_THEME, DESKTOP)
    expect(drawn(host('^1.7.0', status))).toBe(true)
    cleanup()
    windowWidth?.restore()
    inStyle(true, null, BETWEEN_1024_AND_THE_THEME)
    expect(drawn(host('^1.7.0', status))).toBe(true)
  })
})

describe("PRD-291 §4.10 — useSubEntriesDrawn, a theme's frame", () => {
  it.each<[string, boolean]>([
    ['^1.5.0', false],
    ['^1.7.0', false],
    ['^1.8.0', true],
    ['1.8.0', true],
  ])("at or above the theme's minWidth, asking for %s: %s", (range, expected) => {
    inStyle(true, WIDE_THEME, DESKTOP)
    expect(drawn(host(range))).toBe(expected)
  })

  it.each<[string, boolean]>([
    ['^1.7.0', false],
    ['^1.8.0', true],
  ])('at 1100 px under a theme whose minWidth is 1280, asking for %s: %s (the Studio shell draws the frame)', (range, expected) => {
    inStyle(true, WIDE_THEME, BETWEEN_1024_AND_THE_THEME)
    expect(drawn(host(range))).toBe(expected)
  })

  it('follows the window from 1100 px to below 1024 px, where the core chrome takes over', () => {
    inStyle(true, WIDE_THEME, BETWEEN_1024_AND_THE_THEME)
    const { result } = renderHook(() => useSubEntriesDrawn(), { wrapper: wrapperFor(host('^1.7.0')) })
    expect(result.current).toBe(false)
    act(() => windowWidth?.resize(BELOW_1024))
    expect(result.current).toBe(true)
  })
})

describe("PRD-291 §4.10 — useSubEntriesDrawn, nothing on screen yet: the frame's answer", () => {
  it.each<[string, boolean]>([
    ['^1.7.0', false],
    ['^1.8.0', true],
  ])('while the host loads the theme (%s)', (range, expected) => {
    inStyle(true, WIDE_THEME, BETWEEN_1024_AND_THE_THEME)
    expect(drawn(host(range, 'loading'))).toBe(expected)
  })

  it.each<[string, boolean]>([
    ['^1.7.0', false],
    ['^1.8.0', true],
  ])('on the server, where the width is not known (%s)', (range, expected) => {
    style.value = { isStudio: true, activeTheme: WIDE_THEME }
    function Probe() {
      return <span>{String(useSubEntriesDrawn())}</span>
    }
    const Wrapper = wrapperFor(host(range))
    expect(renderToString(<Wrapper><Probe /></Wrapper>)).toContain(String(expected))
  })
})
