/**
 * PRD-300 live streaming spike: verifies real @a2ui/react PageSurface applies 180 consecutive
 * `updateDataModel` delta frames in place with bounded latency, stable DOM identity (no remount
 * flicker), and bounded JS heap growth.
 */
import { render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { pagesCatalog } from '@/lib/a2ui/catalog'
import { dataMessage, readMessage } from '@/lib/dashboards/__tests__/fixtures'

import { PageSurface } from '../page-surface'
import { TEST_IMPLEMENTATIONS } from './test-implementations'

const catalog = pagesCatalog(TEST_IMPLEMENTATIONS)

describe('PageSurface 180-frame live updateDataModel soak', () => {
  it('applies 180 consecutive updateDataModel frames in place with low latency and flat heap', async () => {
    const onProblem = vi.fn()
    const messages = [readMessage(0)]
    const view = render(<PageSurface catalog={catalog} messages={messages} onProblem={onProblem} />)
    await screen.findByText('Orders since Monday: 0')

    // Capture heading DOM node before streaming to prove in-place data updates (no full remount flicker).
    const headingBefore = screen.getByRole('heading', { name: 'Orders and tasks this week' })
    const gc = (globalThis as unknown as { gc?: () => void }).gc
    gc?.()
    const heapBefore = process.memoryUsage().heapUsed
    const frameTimesMs: number[] = []
    let heapAt90 = heapBefore

    for (let i = 1; i <= 180; i += 1) {
      const start = performance.now()
      view.rerender(<PageSurface catalog={catalog} messages={messages} data={dataMessage(i)} onProblem={onProblem} />)
      await screen.findByText(`Orders since Monday: ${i}`)
      frameTimesMs.push(performance.now() - start)
      if (i === 90) {
        gc?.()
        heapAt90 = process.memoryUsage().heapUsed
      }
    }

    const headingAfter = screen.getByRole('heading', { name: 'Orders and tasks this week' })
    gc?.()
    const heapAfter = process.memoryUsage().heapUsed
    const sorted = [...frameTimesMs].sort((a, b) => a - b)
    const p50 = sorted[Math.floor(sorted.length * 0.5)]
    const p95 = sorted[Math.floor(sorted.length * 0.95)]
    const heapDeltaMb = (heapAfter - heapBefore) / (1024 * 1024)
    const secondHalfDeltaMb = (heapAfter - heapAt90) / (1024 * 1024)

    // eslint-disable-next-line no-console
    console.log(
      `A2UI REACT 180-FRAME SOAK: frames=180 p50=${p50.toFixed(2)}ms p95=${p95.toFixed(2)}ms ` +
        `post_gc_heap_delta=${heapDeltaMb.toFixed(2)}MB second_half_delta=${secondHalfDeltaMb.toFixed(2)}MB remounted=${headingBefore !== headingAfter}`,
    )

    expect(onProblem).not.toHaveBeenCalled()
    expect(headingAfter).toBe(headingBefore)
    expect(p95).toBeLessThan(250)
    if (gc !== undefined) {
      expect(heapDeltaMb).toBeLessThan(15)
    }
  })
})
