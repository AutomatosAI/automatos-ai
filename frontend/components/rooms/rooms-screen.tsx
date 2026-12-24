'use client'

/**
 * PRD-289 Wave 1 (US-108, §5.7) — the Rooms page: the list beside the open room (`?room=`), and on a phone one or the
 * other. The page holds the board stream open (hooks/use-board-event-stream.ts), whose room_changed frames the server
 * sends only to the room's members; the client never filters them by person. A message in a room that is not open
 * marks it unread, as the chat marks a tab, and refreshes the list; the open room refreshes itself (room-view.tsx).
 */
import { useCallback, useEffect, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { useRouter, useSearchParams } from 'next/navigation'
import { Hash } from 'lucide-react'
import { EmptyState } from '@/components/shared'
import { useWorkspace } from '@/components/workspace-provider'
import { STREAM_RESUMED_EVENT } from '@/hooks/board-changes'
import { useBoardEventStream } from '@/hooks/use-board-event-stream'
import { useProfile } from '@/hooks/use-profile'
import { useRoomEvents } from '@/hooks/use-room-events'
import { roomsQueryKeys } from '@/hooks/use-rooms'
import { isLocal } from '@/lib/auth-edition'
import { ROOM_PARAM } from '@/lib/rooms/constants'
import { roomHref } from '@/lib/rooms/links'
import { withUnread, withoutUnread } from '@/lib/rooms/live'
import { mayCreateRooms, mayRunAgents } from '@/lib/rooms/permissions'
import type { Room } from '@/lib/rooms/types'
import { cn } from '@/lib/utils'
import { CreateRoomDialog } from './create-room-dialog'
import { RoomSidebar } from './room-sidebar'
import { RoomView } from './room-view'

export const PICK_A_ROOM = 'Pick a room'

export function RoomsScreen() {
  useBoardEventStream(true)
  const router = useRouter()
  const queryClient = useQueryClient()
  const { workspace } = useWorkspace()
  const me = useProfile().data?.id ?? null
  const openRoomId = useSearchParams()?.get(ROOM_PARAM) || null
  const [unread, setUnread] = useState<readonly string[]>([])
  const [creating, setCreating] = useState(false)
  const role = workspace?.role ?? null
  const canCreate = mayCreateRooms(role)

  useRoomEvents(openRoomId, (route) => {
    setUnread((held) => withUnread(held, route))
    if (route.target === 'other-room') void queryClient.invalidateQueries({ queryKey: roomsQueryKeys.list })
  })

  // Changes to the rooms while the stream was down were not told. An open room asks for the list itself.
  useEffect(() => {
    if (openRoomId) return
    const onStreamResumed = () => void queryClient.invalidateQueries({ queryKey: roomsQueryKeys.list })
    window.addEventListener(STREAM_RESUMED_EVENT, onStreamResumed)
    return () => window.removeEventListener(STREAM_RESUMED_EVENT, onStreamResumed)
  }, [openRoomId, queryClient])

  // However the room was opened (the list, a link, back and forward), it is read now.
  useEffect(() => {
    if (openRoomId) setUnread((held) => withoutUnread(held, openRoomId))
  }, [openRoomId])

  const open = useCallback((roomId: string | null) => {
    router.push(roomHref(roomId))
  }, [router])

  const created = (room: Room) => {
    queryClient.setQueryData(roomsQueryKeys.room(room.id), room)
    void queryClient.invalidateQueries({ queryKey: roomsQueryKeys.list })
    open(room.id)
  }

  const gone = () => {
    void queryClient.invalidateQueries({ queryKey: roomsQueryKeys.list })
    open(null)
  }

  return (
    <div className="flex h-full min-h-0 overflow-hidden rounded-xl border border-border bg-card">
      <div className={cn('w-full shrink-0 border-r border-border md:block md:w-80', openRoomId ? 'hidden' : 'block')}>
        <RoomSidebar openRoomId={openRoomId} unread={unread} canCreate={canCreate} onOpen={open} onCreate={() => setCreating(true)} />
      </div>
      <div className={cn('min-w-0 flex-1', openRoomId ? 'block' : 'hidden md:block')}>
        {openRoomId ? (
          <RoomView
            key={openRoomId}
            roomId={openRoomId}
            workspaceId={workspace?.id ?? null}
            workspaceRole={role}
            onBack={() => open(null)}
            onGone={gone}
          />
        ) : (
          <EmptyState icon={Hash} title={PICK_A_ROOM} description="Open a room from the list to read it and write in it." />
        )}
      </div>
      {canCreate && (
        <CreateRoomDialog
          open={creating}
          onOpenChange={setCreating}
          workspaceId={workspace?.id ?? null}
          people={!isLocal}
          agents={mayRunAgents(role)}
          me={me}
          onCreated={created}
        />
      )}
    </div>
  )
}
