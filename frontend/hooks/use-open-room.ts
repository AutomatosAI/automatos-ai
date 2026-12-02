'use client'

/**
 * PRD-289 Wave 1 (US-108, §5.7) — everything the open room needs: the room (members, the person's room role,
 * `turnInFlight`), its messages, sending, and the room_changed events that name it. When a message lands in the open
 * room, or a reply ends, its newest messages are asked again and so are the room and the list (whose newest message
 * and order changed). A change made here (rename, a member) is written into the cache at once.
 */
import { useCallback, useRef } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import type { Room } from '@/lib/rooms/types'
import { useRoomEvents } from './use-room-events'
import { useRoomMessages } from './use-room-messages'
import { useRoomSend } from './use-room-send'
import { roomsQueryKeys, useRoomDetail } from './use-rooms'

export function useOpenRoom(roomId: string) {
  const queryClient = useQueryClient()
  const detail = useRoomDetail(roomId)
  const messages = useRoomMessages(roomId)
  const { reloadLatest } = messages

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
    if (route.target === 'open-room') void settle()
  })

  const changed = useCallback((room: Room) => {
    queryClient.setQueryData(roomsQueryKeys.room(room.id), room)
    void queryClient.invalidateQueries({ queryKey: roomsQueryKeys.list })
  }, [queryClient])

  return { detail, messages, send, changed }
}
