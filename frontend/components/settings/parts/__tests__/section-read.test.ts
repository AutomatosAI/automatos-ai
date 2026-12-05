/**
 * PRD-293 §4.5 — a section's reads, together: ready once every read has answered; loading while any is out,
 * including again after Retry; failed only when a read never answered, and then Retry reads again only what
 * failed. A read that answered once keeps its answer when a later refresh fails.
 */
import { describe, expect, it, vi } from 'vitest'

import { sectionReadOf } from '../section-read'
import type { ReadLike } from '../section-read'

function aRead(state: Partial<ReadLike>): ReadLike {
  return { data: undefined, isError: false, isFetching: false, refetch: vi.fn(), ...state }
}

describe('sectionReadOf', () => {
  it('is ready when every read has answered', () => {
    expect(sectionReadOf([aRead({ data: {} }), aRead({ data: 'default' })])).toEqual({ state: 'ready' })
  })

  it('is loading while a read is out', () => {
    expect(sectionReadOf([aRead({ data: {} }), aRead({ isFetching: true })])).toEqual({ state: 'loading' })
  })

  it('is loading while a failed read is tried again', () => {
    expect(sectionReadOf([aRead({ isError: true, isFetching: true })])).toEqual({ state: 'loading' })
  })

  it('is failed when a read never answered; Retry reads again only that read', () => {
    const answered = aRead({ data: {} })
    const failed = aRead({ isError: true })
    const read = sectionReadOf([answered, failed], 'Auto keeps working.')
    expect(read.state).toBe('failed')
    if (read.state !== 'failed') return
    expect(read.detail).toBe('Auto keeps working.')
    read.retry()
    expect(failed.refetch).toHaveBeenCalledOnce()
    expect(answered.refetch).not.toHaveBeenCalled()
  })

  it('keeps an answer on the screen when a later refresh failed', () => {
    expect(sectionReadOf([aRead({ data: {}, isError: true })])).toEqual({ state: 'ready' })
  })
})
