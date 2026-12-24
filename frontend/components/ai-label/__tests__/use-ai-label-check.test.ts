/** The AI label's repeated check rests while the tab is hidden and runs as soon as the tab shows again. */
import { renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const hiddenReason = vi.hoisted(() => vi.fn())
vi.mock('@/lib/ai-label/visibility', () => ({ aiLabelHiddenReason: hiddenReason }))

import { RECHECK_INTERVAL_MS, useAiLabelCheck } from '../use-ai-label-check'

const onHiddenChange = vi.fn()
const label = { current: document.createElement('p') }
let tabHidden = false

function turnTab(hidden: boolean): void {
  tabHidden = hidden
  document.dispatchEvent(new Event('visibilitychange'))
}

/** The hook, mounted in a tab that shows; its check on mount is not counted. */
function mountCheck() {
  const mounted = renderHook(() => useAiLabelCheck(label, 'page', onHiddenChange))
  expect(hiddenReason).toHaveBeenCalledTimes(1)
  hiddenReason.mockClear()
  return mounted
}

beforeEach(() => {
  vi.useFakeTimers()
  hiddenReason.mockReset().mockReturnValue(null)
  onHiddenChange.mockReset()
  tabHidden = false
  vi.spyOn(Document.prototype, 'hidden', 'get').mockImplementation(() => tabHidden)
  vi.spyOn(console, 'warn').mockImplementation(() => undefined)
})

afterEach(() => {
  vi.useRealTimers()
  vi.restoreAllMocks()
})

describe('useAiLabelCheck', () => {
  it('checks on every tick while the tab shows', () => {
    mountCheck()
    vi.advanceTimersByTime(RECHECK_INTERVAL_MS * 3)
    expect(hiddenReason).toHaveBeenCalledTimes(3)
  })

  it('checks nothing while the tab is hidden', () => {
    mountCheck()
    turnTab(true)
    vi.advanceTimersByTime(RECHECK_INTERVAL_MS * 5)
    expect(hiddenReason).not.toHaveBeenCalled()
  })

  it('finds a label hidden meanwhile as soon as the tab shows, and goes on checking', () => {
    mountCheck()
    turnTab(true)
    hiddenReason.mockReturnValue('display')
    turnTab(false)
    expect(hiddenReason).toHaveBeenCalledTimes(1)
    expect(onHiddenChange).toHaveBeenLastCalledWith(true)
    vi.advanceTimersByTime(RECHECK_INTERVAL_MS)
    expect(hiddenReason).toHaveBeenCalledTimes(2)
  })

  it('stops once it is unmounted', () => {
    mountCheck().unmount()
    turnTab(false)
    vi.advanceTimersByTime(RECHECK_INTERVAL_MS)
    expect(hiddenReason).not.toHaveBeenCalled()
  })
})
