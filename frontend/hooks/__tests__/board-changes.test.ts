/**
 * The board stream's changes are gathered: one refresh for many, never on top of a board read already on its way, and
 * nothing lost when the page leaves.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { BOARD_CHANGES_HELD_MS, MAX_TURNS_WAITED, gatherBoardChanges } from '@/hooks/board-changes'

const changed = (task_id?: number) => ({ event: 'board_changed', data: { task_id } })

function gathering() {
  const reading = { current: false }
  const invalidateBoard = vi.fn()
  const dispatch = vi.fn()
  const changes = gatherBoardChanges({ invalidateBoard, dispatch }, () => reading.current)
  return { changes, reading, invalidateBoard, dispatch }
}

beforeEach(() => {
  vi.useFakeTimers()
})
afterEach(() => {
  vi.useRealTimers()
})

describe('gatherBoardChanges', () => {
  it('refreshes once for the changes of one moment, and again for a later one', () => {
    const { changes, invalidateBoard, dispatch } = gathering()
    for (let id = 0; id < 5; id += 1) changes.add(changed(id))
    expect(invalidateBoard).not.toHaveBeenCalled()
    vi.advanceTimersByTime(BOARD_CHANGES_HELD_MS)
    expect(invalidateBoard).toHaveBeenCalledTimes(1)
    expect(dispatch).toHaveBeenCalledTimes(5)

    changes.add(changed(1))
    vi.advanceTimersByTime(BOARD_CHANGES_HELD_MS)
    expect(invalidateBoard).toHaveBeenCalledTimes(2)
  })

  it('keeps showing a steady flow: a later change does not push the refresh back', () => {
    const { changes, invalidateBoard } = gathering()
    changes.add(changed(1))
    vi.advanceTimersByTime(BOARD_CHANGES_HELD_MS - 1)
    changes.add(changed(2))
    vi.advanceTimersByTime(1)
    expect(invalidateBoard).toHaveBeenCalledTimes(1)
  })

  it('waits for a board read on its way, then refreshes', () => {
    const { changes, reading, invalidateBoard, dispatch } = gathering()
    reading.current = true
    changes.add(changed(1))
    vi.advanceTimersByTime(BOARD_CHANGES_HELD_MS)
    expect(dispatch).toHaveBeenCalledTimes(1)
    expect(invalidateBoard).not.toHaveBeenCalled()
    reading.current = false
    vi.advanceTimersByTime(BOARD_CHANGES_HELD_MS)
    expect(invalidateBoard).toHaveBeenCalledTimes(1)
  })

  it('stops waiting for a read that does not end', () => {
    const { changes, reading, invalidateBoard } = gathering()
    reading.current = true
    changes.add(changed(1))
    vi.advanceTimersByTime(BOARD_CHANGES_HELD_MS * MAX_TURNS_WAITED)
    expect(invalidateBoard).not.toHaveBeenCalled()
    vi.advanceTimersByTime(BOARD_CHANGES_HELD_MS)
    expect(invalidateBoard).toHaveBeenCalledTimes(1)
  })

  it('tells what it holds when it closes, and nothing after', () => {
    const { changes, invalidateBoard, dispatch } = gathering()
    changes.add(changed(1))
    changes.close()
    expect(invalidateBoard).toHaveBeenCalledTimes(1)
    expect(dispatch).toHaveBeenCalledTimes(1)
    changes.add(changed(2))
    vi.advanceTimersByTime(BOARD_CHANGES_HELD_MS * 2)
    expect(invalidateBoard).toHaveBeenCalledTimes(1)
    expect(dispatch).toHaveBeenCalledTimes(1)
  })
})
