'use client'

/**
 * PRD-289 Wave 1 (US-108, §5.7) — everything the open room needs: the room (members, the person's room role,
 * `turnInFlight`), its messages, sending, and the room_changed events that name it. When a message lands in the open
 * room, or a reply ends, its newest messages are asked again and so are the room and the list (whose newest message
 * and order changed). The same is asked when the event stream comes back after a break: what it missed is not sent
 * again. A change made here (rename, a member) is written into the cache at once.
 */
import { useCallback, useEffect, useRef } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import type { Room } from '@/lib/rooms/types'
import { STREAM_RESUMED_EVENT } from './board-changes'
import { useRoomEvents } from './use-room-events'
import { useRoomMessages } from './use-room-messages'
import { useRoomSend } from './use-room-send'
import { roomsQueryKeys, useMarkRoomRead, useRoomDetail } from './use-rooms'

export function useOpenRoom(roomId: string) {
  const queryClient = useQueryClient()
  const detail = useRoomDetail(roomId)
  const messages = useRoomMessages(roomId)
  const { mutate: markRead } = useMarkRoomRead()
  const markedRoomRef = useRef<string | null>(null)
  const { reloadLatest } = messages

  // Issue #1806: once an accessible room loads, advance the caller's read watermark on the server.
  useEffect(() => {
    if (detail.data?.id !== roomId || markedRoomRef.current === roomId) return
    markedRoomRef.current = roomId
    markRead(roomId)
  }, [detail.data?.id, roomId, markRead])

  const refreshRoom = useCallback(async () => {
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: roomsQueryKeys.room(roomId) }),
      queryClient.invalidateQueries({ queryKey: roomsQueryKeys.list }),
    ])
  }, [queryClient, roomId])

  const settle = useCallback(async () => {
    await reloadLatest()
    await refreshRoom()
  }, [reloadLatest, refreshRoom])

  const shown = useRef(messages.messages)
  shown.current = messages.messages
  const heldIds = useCallback(() => shown.current.map((message) => message.id), [])
  const send = useRoomSend(roomId, settle, heldIds)

  useRoomEvents(roomId, (route) => {
    if (route.target !== 'open-room') return
    if (route.messageId !== null) markRead(roomId)
    void settle()
  })

  useEffect(() => {
    const onStreamResumed = () => {
      markRead(roomId)
      void settle()
    }
    window.addEventListener(STREAM_RESUMED_EVENT, onStreamResumed)
    return () => window.removeEventListener(STREAM_RESUMED_EVENT, onStreamResumed)
  }, [markRead, roomId, settle])

  const changed = useCallback((room: Room) => {
    queryClient.setQueryData(roomsQueryKeys.room(room.id), room)
    void queryClient.invalidateQueries({ queryKey: roomsQueryKeys.list })
  }, [queryClient])

  return { detail, messages, send, changed }
}
