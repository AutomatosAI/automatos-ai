/**
 * PRD-300, more chart kinds (14 Dec 2026), review fix — a trend line that starts with fewer than two points and is
 * later refreshed to twelve is drawn. The tile's width is measured once, when the measured box mounts
 * (../use-element-width.ts); the box used to come only with the points, so it was never measured and the line stayed
 * blank. The real width hook runs here, over a `ResizeObserver` that reports a width as soon as it observes; the
 * chart library is stood in for.
 */
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('recharts', async () => (await import('./recharts-stub')).RECHARTS_STUB)

import { StatView } from '../stat-view'

const WIDTH = 320
const TWELVE = Array.from({ length: 12 }, (_unused, at) => ({ x: `Week ${at + 1}`, y: 100 + at * 10 }))

beforeEach(() => {
  vi.stubGlobal('ResizeObserver', class {
    private readonly report: ResizeObserverCallback
    constructor(report: ResizeObserverCallback) {
      this.report = report
    }
    observe(target: Element) {
      this.report([{ target, contentRect: { width: WIDTH } } as unknown as ResizeObserverEntry], this as unknown as ResizeObserver)
    }
    unobserve() {}
    disconnect() {}
  })
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('a trend refreshed from one point to twelve', () => {
  it('is drawn at the tile’s measured width', () => {
    const { rerender } = render(<StatView value={100} trend={TWELVE.slice(0, 1)} showsFigures />)
    expect(screen.queryByTestId('LineChart')).toBeNull()
    rerender(<StatView value={210} trend={TWELVE} showsFigures />)
    const line = screen.getByTestId('LineChart')
    expect(line.getAttribute('data-width')).toBe(String(WIDTH))
    expect(line.getAttribute('data-count')).toBe(String(TWELVE.length))
  })
})
