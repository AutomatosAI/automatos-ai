/**
 * PRD-291 §4.10 (O2) — whether the chrome on screen draws the menu's sub-entries.
 *
 * - The core's chrome draws them, whatever the range.
 * - A theme's frame draws them only when the theme's `engines.sdk` asks for 1.8.0 or newer; nothing on screen yet
 *   gives the frame's answer.
 *
 * Which chrome is on screen is chrome-on-screen.ts's rule, tested in chrome-on-screen.test.ts.
 */
import { describe, expect, it } from 'vitest'

import type { ChromeOnScreen } from '../chrome-on-screen'
import { SUB_ENTRIES_SDK, subEntriesDrawn } from '../sub-entries'

describe('PRD-291 §4.10 — are sub-entries drawn', () => {
  it('names SDK 1.8.0 as the one whose frame draws them', () => {
    expect(SUB_ENTRIES_SDK).toBe('1.8.0')
  })

  it.each<[ChromeOnScreen, string | null | undefined, boolean]>([
    ['core', '^1.5.0', true],
    ['core', '^1.7.0', true],
    ['core', '^1.8.0', true],
    ['core', '1.8.0', true],
    ['core', null, true],
    ['core', undefined, true],
    ['frame', '^1.5.0', false],
    ['frame', '^1.7.0', false],
    ['frame', '^1.8.0', true],
    ['frame', '1.8.0', true],
    ['frame', '^1.9.0', true],
    ['frame', '1.7.9', false],
    ['frame', null, false],
    ['frame', undefined, false],
    ['frame', 'not a range', false],
    ['nothing', '^1.5.0', false],
    ['nothing', '^1.7.0', false],
    ['nothing', '^1.8.0', true],
    ['nothing', '1.8.0', true],
    ['nothing', null, false],
  ])('under %s with the range %s: %s', (chrome, range, drawn) => {
    expect(subEntriesDrawn(chrome, range)).toBe(drawn)
  })
})
