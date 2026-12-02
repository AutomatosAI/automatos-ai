'use client'

/**
 * PRD-289 Wave 1 (US-108) — the open room's messages: the newest page on open, the newest page again whenever the
 * room changes (`reloadLatest`, after a room_changed event or the end of a reply), and older pages on request
 * (`loadEarlier`). Merging is lib/rooms/messages-state.ts: by id, oldest first, never twice. An answer for a room that
 * is no longer open is dropped.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import { getRoomMessages } from '@/lib/rooms/api'
import { roomErrorMessage } from '@/lib/rooms/errors'
import { EMPTY_MESSAGES, withNewestPage, withOlderPage, type RoomMessagesState } from '@/lib/rooms/messages-state'

export const MESSAGES_LOAD_FAILED = 'The messages could not be loaded.'
export const EARLIER_LOAD_FAILED = 'Earlier messages could not be loaded.'

export interface RoomMessagesHandle extends RoomMessagesState {
  readonly error: string | null
  readonly loadingEarlier: boolean
  readonly reloadLatest: () => Promise<void>
  readonly loadEarlier: () => Promise<void>
}

export function useRoomMessages(roomId: string | null): RoomMessagesHandle {
  const [state, setState] = useState<RoomMessagesState>(EMPTY_MESSAGES)
  const [error, setError] = useState<string | null>(null)
  const [loadingEarlier, setLoadingEarlier] = useState(false)
  const openRoom = useRef(roomId)
  const cursor = useRef<string | null>(null)
  openRoom.current = roomId
  cursor.current = state.nextBefore

  const reloadLatest = useCallback(async () => {
    if (!roomId) return
    try {
      const page = await getRoomMessages(roomId)
      if (openRoom.current !== roomId) return
      setState((held) => withNewestPage(held, page))
      setError(null)
    } catch (failure) {
      if (openRoom.current === roomId) setError(roomErrorMessage(failure, MESSAGES_LOAD_FAILED))
    }
  }, [roomId])

  const loadEarlier = useCallback(async () => {
    const before = cursor.current
    if (!roomId || !before) return
    setLoadingEarlier(true)
    try {
      const page = await getRoomMessages(roomId, before)
      if (openRoom.current === roomId) setState((held) => withOlderPage(held, page))
    } catch (failure) {
      if (openRoom.current === roomId) setError(roomErrorMessage(failure, EARLIER_LOAD_FAILED))
    } finally {
      setLoadingEarlier(false)
    }
  }, [roomId])

  useEffect(() => {
    setState(EMPTY_MESSAGES)
    setError(null)
    void reloadLatest()
  }, [reloadLatest])

  return { ...state, error, loadingEarlier, reloadLatest, loadEarlier }
}
