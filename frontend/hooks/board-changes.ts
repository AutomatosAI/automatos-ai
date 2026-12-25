/**
 * Gathers the board stream's `board_changed` frames, so many changes in one moment cost one read of the board.
 *
 * Changes are held for a short time from the first one, then told together: each changed ticket's event once, with its
 * last frame (a task card follows its own ticket's id), and one refresh of the board. The timer is not pushed back by
 * later changes, so a steady flow still shows. A refresh never cuts off a board read already on its way: it waits for
 * the next turn, for a few turns at most, and then goes ahead.
 */
import { routeFrame, type FrameSinks, type StreamFrame } from '@/lib/live/route-frame'

/** The frame that says the board changed. */
export const BOARD_CHANGED_FRAME = 'board_changed'
/** How long changes are gathered before they are told. */
export const BOARD_CHANGES_HELD_MS = 500
/** How many turns a refresh waits for a read on its way. */
export const MAX_TURNS_WAITED = 10

/**
 * The window event for "the stream is back after a break": what was sent in between is lost, so whoever follows chats or
 * rooms reads the open one again. The board needs no telling: the stream's first frame after a connect refreshes it.
 */
export const STREAM_RESUMED_EVENT = 'automatos:stream-resumed'

export interface BoardChanges {
  readonly add: (frame: StreamFrame) => void
  /** Tells what is still held, at once, and stops. */
  readonly close: () => void
}

/** The ticket a frame names; the stream's opening frame names none. */
export function ticketOf(frame: StreamFrame): string | null {
  const id = (frame.data as { task_id?: unknown } | null | undefined)?.task_id
  return id === undefined || id === null ? null : String(id)
}

/** `isReading` says whether a read of the board is on its way. */
export function gatherBoardChanges(sinks: FrameSinks, isReading: () => boolean): BoardChanges {
  let held: ReadonlyMap<string | null, StreamFrame> = new Map()
  let stale = false
  let closed = false
  let waited = 0
  let timer: ReturnType<typeof setTimeout> | null = null

  const tell = () => {
    const frames = [...held.values()]
    held = new Map()
    const markStale = () => { stale = true }
    frames.forEach((frame) => routeFrame(frame, { dispatch: sinks.dispatch, invalidateBoard: markStale }))
  }
  const refresh = () => {
    if (stale) sinks.invalidateBoard()
    stale = false
    waited = 0
  }
  const turn = () => {
    timer = null
    tell()
    if (stale && waited < MAX_TURNS_WAITED && isReading()) {
      waited += 1
      timer = setTimeout(turn, BOARD_CHANGES_HELD_MS)
      return
    }
    refresh()
  }

  return {
    add: (frame) => {
      if (closed) return
      held = new Map([...held, [ticketOf(frame), frame]])
      timer ??= setTimeout(turn, BOARD_CHANGES_HELD_MS)
    },
    close: () => {
      closed = true
      if (timer) clearTimeout(timer)
      timer = null
      tell()
      refresh()
    },
  }
}
