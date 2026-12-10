'use client'

/**
 * PRD-289 Wave 1 (US-108) — the Rooms page's reads: the person's rooms, one room, and search over their rooms
 * (lib/rooms/api.ts). The list and an open room are asked again when a room_changed event names them
 * (components/rooms/rooms-screen.tsx, room-view.tsx).
 */
import { useQuery } from '@tanstack/react-query'
import { getRoom, listRooms, searchRooms } from '@/lib/rooms/api'

export const roomsQueryKeys = {
  all: ['rooms'] as const,
  list: ['rooms', 'list'] as const,
  room: (roomId: string) => ['rooms', 'room', roomId] as const,
  search: (words: string) => ['rooms', 'search', words] as const,
  people: (workspaceId: string) => ['rooms', 'people', workspaceId] as const,
  agents: (workspaceId: string) => ['rooms', 'agents', workspaceId] as const,
  kinds: (workspaceId: string) => ['rooms', 'kinds', workspaceId] as const,
  crew: (workspaceId: string, moduleId: string, kindName: string) =>
    ['rooms', 'crew', workspaceId, moduleId, kindName] as const,
}

const SEARCH_STALE_MS = 10_000

/** The person's rooms, most recent activity first. */
export function useRoomList() {
  return useQuery({ queryKey: roomsQueryKeys.list, queryFn: listRooms, retry: false })
}

/** One room, its members and the person's room role; nothing while no room is open. */
export function useRoomDetail(roomId: string | null) {
  return useQuery({
    queryKey: roomsQueryKeys.room(roomId ?? ''),
    queryFn: () => getRoom(roomId as string),
    enabled: Boolean(roomId),
    retry: false,
  })
}

/** Messages holding the words, over the person's rooms; nothing for blank words. */
export function useRoomSearch(words: string) {
  const wanted = words.trim()
  return useQuery({
    queryKey: roomsQueryKeys.search(wanted),
    queryFn: () => searchRooms(wanted),
    enabled: wanted.length > 0,
    staleTime: SEARCH_STALE_MS,
    retry: false,
  })
}
