/**
 * PRD-300 US-210 — helpers for the tiles' tests: a fixed clock (only `Date` is faked, so the library's timers and
 * Testing Library's waits run as usual), the page's context for a manager and for anyone else, and a stored message
 * drawn by the live surface with the real catalogue. The surface fills on its second frame: tests use `findBy…`.
 */
import { render } from '@testing-library/react'
import { afterEach, beforeEach, vi } from 'vitest'

import type { PageMessage } from '@/lib/dashboards/types'

import { LiveSurface } from '../live-surface'
import { INERT_TILE, type TileContextValue } from '../tile-context'

export const NOW = new Date('2026-12-10T12:00:00Z')

/** Fixes the clock at NOW for each test of the file. */
export function fixClock(): void {
  beforeEach(() => {
    vi.useFakeTimers({ toFake: ['Date'] })
    vi.setSystemTime(NOW)
  })
  afterEach(() => {
    vi.useRealTimers()
  })
}

export const MEMBER: TileContextValue = INERT_TILE
export const MANAGER: TileContextValue = { ...INERT_TILE, canManage: true }

/** Draws one stored message as a screen does. */
export function drawn(message: PageMessage, tile: TileContextValue = INERT_TILE) {
  return render(<LiveSurface messages={[message]} tile={tile} />)
}
