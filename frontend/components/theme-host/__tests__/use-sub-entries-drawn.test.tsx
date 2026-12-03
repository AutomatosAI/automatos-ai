/**
 * PRD-291 §4.10 (O2) — useSubEntriesDrawn reads the width source (useThemeLayout, stood in for here) and the theme
 * host (its frame, its status and the theme's `engines.sdk`) as the Discuss bar does, and answers whether the chrome
 * on screen draws the menu's sub-entries: the core's chrome always; a theme's frame only when the theme asks for SDK
 * 1.8.0 or newer.
 */
import React from 'react'
import { renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ThemeLayout } from '@/lib/theme-host/registry-types'
import type { FrameComponent, ThemeHostStatus } from '@/lib/theme-host/types'

const state = vi.hoisted(() => ({ layout: 'fallback' as ThemeLayout }))

vi.mock('@/hooks/use-studio-theme', () => ({ useThemeLayout: () => state.layout }))

import { ThemeHostContext, type ThemeHostContextValue } from '../theme-host-context'
import { useSubEntriesDrawn } from '../use-sub-entries-drawn'

const Frame: FrameComponent = ({ children }) => <section>{children}</section>

function host(sdkRange: string | null | undefined, status: ThemeHostStatus = 'active', frame: FrameComponent | null = Frame): ThemeHostContextValue {
  return { status, reason: null, frame, slots: null, sdkRange, reportRenderFailure: vi.fn() }
}

function drawn(layout: ThemeLayout, value: ThemeHostContextValue | null): boolean {
  state.layout = layout
  const wrapper = ({ children }: { children: React.ReactNode }) =>
    value === null ? <>{children}</> : <ThemeHostContext.Provider value={value}>{children}</ThemeHostContext.Provider>
  return renderHook(() => useSubEntriesDrawn(), { wrapper }).result.current
}

afterEach(() => {
  state.layout = 'fallback'
})

describe('PRD-291 §4.10 — useSubEntriesDrawn', () => {
  it("is true with the core's chrome and no theme host (Classic, Studio)", () => {
    expect(drawn('fallback', null)).toBe(true)
  })

  it.each(['^1.5.0', '^1.7.0', '^1.8.0', '1.8.0', null])(
    "is true below the theme's minimum width, whatever the theme asks for (%s)",
    (range) => {
      expect(drawn('fallback', host(range))).toBe(true)
    },
  )

  it.each<[string | null | undefined, boolean]>([
    ['^1.5.0', false],
    ['^1.7.0', false],
    ['^1.8.0', true],
    ['1.8.0', true],
    [null, false],
    [undefined, false],
  ])("under a theme's frame asking for %s: %s", (range, expected) => {
    expect(drawn('theme', host(range))).toBe(expected)
  })

  it("is true under 'theme' when the theme failed and the core's chrome draws", () => {
    expect(drawn('theme', host('^1.7.0', 'failed', null))).toBe(true)
    expect(drawn('theme', null)).toBe(true)
  })

  it.each<[string | null, boolean]>([
    ['^1.7.0', false],
    ['^1.8.0', true],
  ])("gives the frame's answer while the width or the theme is not known yet (%s)", (range, expected) => {
    expect(drawn('pending', host(range))).toBe(expected)
    expect(drawn('theme', host(range, 'loading', null))).toBe(expected)
  })
})
