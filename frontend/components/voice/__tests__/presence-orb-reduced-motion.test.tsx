/**
 * The voice background with reduced motion on is one still frame. Sizing a canvas clears it, and the observer that
 * sizes it reports once right after it starts, so the frame is painted again each time the canvas is sized.
 */
import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PresenceOrb } from '@/components/voice/PresenceOrb'

const LEVELS = { current: { user: 0, agent: 0 } }
const sized: (() => void)[] = []
/** What was done to the canvas, in order: a `width` that cleared it, or a stroke that drew on it. */
const steps: string[] = []

class FakeResizeObserver {
  constructor(callback: () => void) {
    sized.push(callback)
  }
  observe() {}
  unobserve() {}
  disconnect() {}
}

const nothing = () => undefined

function fakeContext() {
  const gradient = { addColorStop: nothing }
  return {
    setTransform: nothing, scale: nothing, clearRect: nothing, beginPath: nothing, moveTo: nothing, lineTo: nothing,
    arc: nothing, fill: nothing, fillRect: nothing, stroke: () => { steps.push('drawn') },
    createLinearGradient: () => gradient, createRadialGradient: () => gradient,
  }
}

beforeEach(() => {
  sized.length = 0
  steps.length = 0
  vi.stubGlobal('ResizeObserver', FakeResizeObserver)
  vi.stubGlobal('matchMedia', (query: string) => ({ matches: query.includes('reduce') }))
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(fakeContext() as unknown as RenderingContext)
  vi.spyOn(HTMLCanvasElement.prototype, 'width', 'set').mockImplementation(() => { steps.push('cleared') })
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('PresenceOrb with reduced motion', () => {
  it('is still drawn after the observer has sized the canvas, first and later', () => {
    render(<PresenceOrb state="listening" levelsRef={LEVELS} fullBleed />)
    expect(steps[steps.length - 1]).toBe('drawn')
    expect(sized).toHaveLength(1)
    for (const round of ['first report', 'a later resize']) {
      act(() => sized[0]())
      expect(steps.filter((step) => step === 'cleared').length, round).toBeGreaterThan(1)
      expect(steps[steps.length - 1], round).toBe('drawn')
    }
  })
})
