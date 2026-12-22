'use client'

/**
 * PRD-290 §5.4 (US-201) — the kinds a room can be made of in this workspace (`GET /api/rooms/kinds`): core's, then
 * those of the modules on in it. Read only while the make-a-room dialog is open, through apiClient (lib/rooms/api.ts).
 */
import { useQuery } from '@tanstack/react-query'
import { listRoomKinds } from '@/lib/rooms/api'
import { roomsQueryKeys } from './use-rooms'

const KINDS_STALE_MS = 30_000

export function useRoomKinds(workspaceId: string | null, open: boolean) {
  return useQuery({
    queryKey: roomsQueryKeys.kinds(workspaceId ?? ''),
    queryFn: listRoomKinds,
    enabled: open && Boolean(workspaceId),
    staleTime: KINDS_STALE_MS,
    retry: false,
  })
}
