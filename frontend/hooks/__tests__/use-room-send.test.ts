/**
 * PRD-289 Wave 1 (US-108, §5.7) — sending ends in the refetch that puts the saved rows in place, whether or not the
 * saved message's id was known (no `X-Room-Message-Id` header across origins, and no room-turn to name it), and the
 * pending messages are dropped after it. A refused send asks nothing again. The pending message remembers the
 * messages held when it was sent, so none of them is taken for its saved row.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, renderHook } from '@testing-library/react'
import type { RoomPostOutcome } from '@/lib/rooms/post-message'

const postRoomMessage = vi.hoisted(() => vi.fn())
vi.mock('@/lib/rooms/post-message', () => ({ postRoomMessage }))
const cancelRoomTurn = vi.hoisted(() => vi.fn())
vi.mock('@/lib/rooms/api', () => ({ cancelRoomTurn }))

import { useRoomSend } from '../use-room-send'

const INPUT = { text: 'hello @Auto', mentions: [{ type: 'agent' as const, id: 7 }] }
const HELD = () => ['m-0'] as const

afterEach(() => vi.clearAllMocks())

async function sendWith(outcome: RoomPostOutcome) {
  postRoomMessage.mockResolvedValueOnce(outcome)
  const settle = vi.fn(async () => undefined)
  const hook = renderHook(() => useRoomSend('room-1', settle, HELD))
  let result: unknown
  await act(async () => {
    result = await hook.result.current.send(INPUT)
  })
  return { hook, settle, result }
}

describe('useRoomSend', () => {
  it('refetches when the stream named no saved id, then drops the pending message', async () => {
    const { hook, settle, result } = await sendWith({ kind: 'streamed', messageId: null, error: null })
    expect(settle).toHaveBeenCalledTimes(1)
    expect(result).toEqual({ sent: true, error: null })
    expect(hook.result.current.own).toBeNull()
    expect(hook.result.current.sending).toBe(false)
  })

  it('refetches after a message saved with no agent mentioned', async () => {
    const saved = { id: 'm-1', role: 'user', author: null, mentions: [], replyTo: null, parts: [], createdAt: null }
    const { settle, result } = await sendWith({ kind: 'saved', message: saved })
    expect(settle).toHaveBeenCalledTimes(1)
    expect(result).toEqual({ sent: true, error: null })
  })

  it('asks nothing again when the send was refused', async () => {
    const { settle, result } = await sendWith({ kind: 'refused', status: 403, message: 'Only members can write here.' })
    expect(settle).not.toHaveBeenCalled()
    expect(result).toEqual({ sent: false, error: 'Only members can write here.' })
  })

  it('sends nothing while a message is going out, also through a function held from before it', async () => {
    const { hook } = await sendWith({ kind: 'refused', status: 403, message: 'No.' })
    postRoomMessage.mockClear()
    postRoomMessage.mockReturnValueOnce(new Promise(() => undefined))
    const heldFromBefore = hook.result.current.send
    act(() => {
      void hook.result.current.send(INPUT)
    })
    await act(async () => {
      expect(await heldFromBefore({ text: 'My answers', mentions: [] })).toEqual({ sent: false, error: null })
    })
    expect(postRoomMessage).toHaveBeenCalledTimes(1)
    expect(hook.result.current.own?.text).toBe(INPUT.text)
  })

  it('shows the pending message at once, remembering the messages held', () => {
    postRoomMessage.mockReturnValueOnce(new Promise(() => undefined))
    const hook = renderHook(() => useRoomSend('room-1', async () => undefined, HELD))
    act(() => {
      void hook.result.current.send(INPUT)
    })
    expect(hook.result.current.own).toMatchObject({ text: 'hello @Auto', savedId: null, heldIds: ['m-0'] })
    expect(hook.result.current.sending).toBe(true)
  })

  describe('Stop', () => {
    /** A send that stays open; `onPosted` is the handlers' callback the post reads the saved id with. */
    function openStream() {
      let finish: (outcome: RoomPostOutcome) => void = () => undefined
      let posted: (id: string) => void = () => undefined
      postRoomMessage.mockImplementationOnce((_room, _input, handlers) => {
        posted = handlers.onPosted
        return new Promise<RoomPostOutcome>((resolve) => {
          finish = resolve
        })
      })
      const hook = renderHook(() => useRoomSend('room-1', async () => undefined, HELD))
      act(() => {
        void hook.result.current.send(INPUT)
      })
      return { hook, posted: (id: string) => act(() => posted(id)), finish: (o: RoomPostOutcome) => act(async () => finish(o)) }
    }

    it('cannot stop before the saved id is known, then names it in the cancel body', async () => {
      cancelRoomTurn.mockResolvedValueOnce({ cancelled: true })
      const { hook, posted } = openStream()
      expect(hook.result.current.canStop).toBe(false)
      await act(async () => {
        expect(await hook.result.current.stop()).toBeNull()
      })
      expect(cancelRoomTurn).not.toHaveBeenCalled()
      posted('m-9')
      expect(hook.result.current.canStop).toBe(true)
      await act(async () => {
        expect(await hook.result.current.stop()).toBeNull()
      })
      expect(cancelRoomTurn).toHaveBeenCalledWith('room-1', 'm-9')
    })

    it('forgets the id when the stream ends', async () => {
      const { hook, posted, finish } = openStream()
      posted('m-9')
      expect(hook.result.current.canStop).toBe(true)
      await finish({ kind: 'streamed', messageId: 'm-9', error: null })
      expect(hook.result.current.canStop).toBe(false)
      expect(hook.result.current.own).toBeNull()
    })

    it('answers the server sentence when Stop is refused, and the stream keeps running', async () => {
      cancelRoomTurn.mockRejectedValueOnce({ status: 403, body: { detail: 'Only the author or the room’s owner can stop this.' } })
      const { hook, posted } = openStream()
      posted('m-9')
      let sentence: string | null = null
      await act(async () => {
        sentence = await hook.result.current.stop()
      })
      expect(sentence).toBe('Only the author or the room’s owner can stop this.')
      expect(hook.result.current.sending).toBe(true)
      expect(hook.result.current.canStop).toBe(true)
    })
  })
})
