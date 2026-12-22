'use client'

/**
 * PRD-289 Wave 1 (US-108, §5.7, D11) — sending in the open room. The person's message shows at once (pending); when it
 * mentions agents, each agent's reply shows as it is written (lib/rooms/post-message.ts). When the post ends, the newest
 * messages are asked again (`onSettled`) and only then are the pending ones dropped, so the saved rows replace them
 * with no gap and no duplicate (lib/rooms/pending.ts). A refusal removes the pending message and answers the backend's
 * sentence, so the composer can put the draft back. Stop asks the server to cancel the replies
 * to that message (`POST /api/rooms/{id}/cancel` with its id, known once the post names it); the stream then ends as it
 * does in chat.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import { useChatApprovalsStore } from '@/lib/chat-controller/approvals'
import { cancelRoomTurn } from '@/lib/rooms/api'
import { roomErrorMessage } from '@/lib/rooms/errors'
import type { PendingOwn } from '@/lib/rooms/pending'
import { postRoomMessage, type RoomPostOutcome, type RoomTurn } from '@/lib/rooms/post-message'
import type { PostRoomMessageInput } from '@/lib/rooms/types'

export const STOP_FAILED = 'The reply could not be stopped.'

export interface SendResult {
  /** The message was saved (the draft is spent). */
  readonly sent: boolean
  /** A sentence to show: the refusal, or the reply's own error. */
  readonly error: string | null
}

export interface RoomSendHandle {
  readonly own: PendingOwn | null
  readonly turns: readonly RoomTurn[]
  readonly sending: boolean
  /** The saved message's id of the stream in progress is known, so Stop can name it. */
  readonly canStop: boolean
  readonly send: (input: PostRoomMessageInput) => Promise<SendResult>
  /** Null when the server took the stop; else its sentence. */
  readonly stop: () => Promise<string | null>
}

function resultOf(outcome: RoomPostOutcome): SendResult {
  switch (outcome.kind) {
    case 'saved':
      return { sent: true, error: null }
    case 'streamed':
      return { sent: true, error: outcome.error }
    case 'refused':
    case 'failed':
      return { sent: false, error: outcome.message }
    default:
      return { sent: false, error: null }
  }
}

function fileRoomTurnApprovals(
  approvalScope: string,
  sendKey: string,
  turns: readonly RoomTurn[],
  filedKeys: Set<string>,
): void {
  const store = useChatApprovalsStore.getState()
  turns.forEach((turn, idx) => {
    if (!turn.approvals || turn.approvals.length === 0) return
    const fresh = turn.approvals.filter((card) => !filedKeys.has(card.key))
    if (fresh.length === 0) return
    fresh.forEach((card) => filedKeys.add(card.key))
    store.file(approvalScope, fresh, turn.replyTo ?? `${sendKey}:${idx}:${turn.agentId}`, new Date())
  })
}

/**
 * `heldIds` answers the ids of the saved messages on the page when a message is sent, so a saved row that was
 * already there is never taken for the new one (lib/rooms/pending.ts).
 */
export function useRoomSend(roomId: string, onSettled: () => Promise<void>, heldIds: () => readonly string[]): RoomSendHandle {
  const [own, setOwn] = useState<PendingOwn | null>(null)
  const [turns, setTurns] = useState<readonly RoomTurn[]>([])
  const [sending, setSending] = useState(false)
  const controller = useRef<AbortController | null>(null)
  const settle = useRef(onSettled)
  const held = useRef(heldIds)
  settle.current = onSettled
  held.current = heldIds

  // Leaving the room (or the page) abandons the reading; the server keeps the reply and the room shows it.
  useEffect(() => {
    const reading = controller
    return () => reading.current?.abort()
  }, [roomId])

  const send = useCallback(async (input: PostRoomMessageInput): Promise<SendResult> => {
    // One at a time, asked now: a caller may hold this function from before another message began (PRD-306).
    if (controller.current && !controller.current.signal.aborted) return { sent: false, error: null }
    const key = `${Date.now()}`
    setOwn({ key, text: input.text, savedId: null, sentAt: new Date().toISOString(), replyTo: input.replyTo ?? null, heldIds: held.current() })
    setTurns([])
    setSending(true)
    const reading = new AbortController()
    controller.current = reading
    const markSaved = (savedId: string) => setOwn((held) => (held && held.key === key ? { ...held, savedId } : held))
    const filedKeys = new Set<string>()
    const handleTurns = (nextTurns: readonly RoomTurn[]) => {
      setTurns(nextTurns)
      fileRoomTurnApprovals(`room:${roomId}`, key, nextTurns, filedKeys)
    }
    const outcome = await postRoomMessage(roomId, input, { onPosted: markSaved, onTurns: handleTurns }, reading.signal)
    if (outcome.kind === 'saved') markSaved(outcome.message.id)
    if (outcome.kind === 'saved' || outcome.kind === 'streamed') await settle.current()
    if (controller.current === reading) controller.current = null
    setOwn(null)
    setTurns([])
    setSending(false)
    return resultOf(outcome)
  }, [roomId])

  const streamingId = sending ? own?.savedId ?? null : null
  const stop = useCallback(async (): Promise<string | null> => {
    if (!streamingId) return null
    try {
      await cancelRoomTurn(roomId, streamingId)
      return null
    } catch (failure) {
      return roomErrorMessage(failure, STOP_FAILED)
    }
  }, [roomId, streamingId])

  return { own, turns, sending, canStop: streamingId !== null, send, stop }
}
