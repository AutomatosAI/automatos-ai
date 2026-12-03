/**
 * PRD-291 §4.10 (O2) — whether the chrome on screen draws the menu's sub-entries.
 *
 * - The core's chrome ('fallback': no theme, below the theme's minWidth, no frame) draws them, whatever the range.
 * - A theme's frame ('theme') draws them only when the theme's `engines.sdk` asks for 1.8.0 or newer; 'pending' gives
 *   the frame's answer.
 * - The layout on screen: under 'theme', a host that is loading reads as 'pending', and no host or no active frame as
 *   'fallback' (the frame slot draws the core's chrome then).
 */
import { describe, expect, it } from 'vitest'

import { SUB_ENTRIES_SDK, layoutOnScreen, subEntriesDrawn, type FrameOnScreen } from '../sub-entries'
import type { ThemeLayout } from '../registry-types'

const FRAME = (): null => null

describe('PRD-291 §4.10 — are sub-entries drawn', () => {
  it('names SDK 1.8.0 as the one whose frame draws them', () => {
    expect(SUB_ENTRIES_SDK).toBe('1.8.0')
  })

  it.each<[ThemeLayout, string | null | undefined, boolean]>([
    ['fallback', '^1.5.0', true],
    ['fallback', '^1.7.0', true],
    ['fallback', '^1.8.0', true],
    ['fallback', '1.8.0', true],
    ['fallback', null, true],
    ['fallback', undefined, true],
    ['theme', '^1.5.0', false],
    ['theme', '^1.7.0', false],
    ['theme', '^1.8.0', true],
    ['theme', '1.8.0', true],
    ['theme', '^1.9.0', true],
    ['theme', '1.7.9', false],
    ['theme', null, false],
    ['theme', undefined, false],
    ['theme', 'not a range', false],
    ['pending', '^1.5.0', false],
    ['pending', '^1.7.0', false],
    ['pending', '^1.8.0', true],
    ['pending', '1.8.0', true],
    ['pending', null, false],
  ])('under %s with the range %s: %s', (layout, range, drawn) => {
    expect(subEntriesDrawn(layout, range)).toBe(drawn)
  })
})

describe('PRD-291 §4.10 — the layout on screen', () => {
  it.each<ThemeLayout>(['fallback', 'pending'])('keeps %s as it is, whatever the host', (layout) => {
    expect(layoutOnScreen(layout, null)).toBe(layout)
    expect(layoutOnScreen(layout, { status: 'active', frame: FRAME })).toBe(layout)
  })

  it("is the theme's frame under 'theme' with an active frame", () => {
    expect(layoutOnScreen('theme', { status: 'active', frame: FRAME })).toBe('theme')
  })

  it("is pending under 'theme' while the host loads the theme", () => {
    expect(layoutOnScreen('theme', { status: 'loading', frame: null })).toBe('pending')
  })

  it.each<[string, FrameOnScreen | null]>([
    ['no theme host', null],
    ['a failed theme', { status: 'failed', frame: null }],
    ['safe mode', { status: 'safe-mode', frame: null }],
    ['an active host with no frame', { status: 'active', frame: undefined }],
  ])("is the core's chrome under 'theme' with %s", (_label, host) => {
    expect(layoutOnScreen('theme', host)).toBe('fallback')
  })
})
