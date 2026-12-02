'use client'

/**
 * PRD-289 Wave 1 (US-108) — the Rooms page's list column: the person's rooms (newest activity first), a search over
 * their messages, and "Make a room" for someone who may make one. Every read has its loading, empty and error state;
 * an error shows the backend's sentence.
 */
import { useState } from 'react'
import { Hash, Plus } from 'lucide-react'
import { EmptyState, ErrorState, LoadingState, SearchInput } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { useDebouncedValue } from '@/components/workspace/gallery-view/use-debounced-value'
import { useRoomList } from '@/hooks/use-rooms'
import { ROOMS_LABEL } from '@/lib/rooms/constants'
import { roomErrorMessage } from '@/lib/rooms/errors'
import { RoomListItem } from './room-list-item'
import { RoomSearchResults } from './room-search-results'

export const LIST_FAILED = 'Your rooms could not be loaded.'
export const MAKE_ROOM = 'Make a room'
const SEARCH_DELAY_MS = 300

export interface RoomSidebarProps {
  readonly openRoomId: string | null
  readonly unread: readonly string[]
  readonly canCreate: boolean
  readonly onOpen: (roomId: string) => void
  readonly onCreate: () => void
}

function RoomListBody({ openRoomId, unread, canCreate, onOpen, onCreate }: RoomSidebarProps) {
  const list = useRoomList()
  if (list.isInitialLoading) return <LoadingState variant="list" count={4} label="Loading your rooms" />
  if (list.error) {
    return <ErrorState title="Rooms failed to load" description={roomErrorMessage(list.error, LIST_FAILED)} onRetry={() => void list.refetch()} />
  }
  const rooms = list.data ?? []
  if (rooms.length === 0) {
    return (
      <EmptyState
        icon={Hash}
        title="No rooms yet"
        description={canCreate ? 'A room holds people and agents together.' : 'You are not in a room yet. Someone can add you to one.'}
        action={canCreate ? <Button onClick={onCreate}>{MAKE_ROOM}</Button> : undefined}
      />
    )
  }
  return (
    <ul className="space-y-0.5" aria-label={ROOMS_LABEL}>
      {rooms.map((room) => (
        <RoomListItem key={room.id} room={room} active={room.id === openRoomId} unread={unread.includes(room.id)} onOpen={onOpen} />
      ))}
    </ul>
  )
}

export function RoomSidebar(props: RoomSidebarProps) {
  const [typed, setTyped] = useState('')
  const words = useDebouncedValue(typed, SEARCH_DELAY_MS).trim()
  return (
    <aside className="flex h-full min-h-0 flex-col gap-3 p-3" aria-label={ROOMS_LABEL}>
      <div className="flex items-center gap-2">
        <h1 className="flex-1 text-lg font-semibold text-foreground">{ROOMS_LABEL}</h1>
        {props.canCreate && (
          <Button size="sm" onClick={props.onCreate}>
            <Plus aria-hidden className="mr-1 h-4 w-4" />
            {MAKE_ROOM}
          </Button>
        )}
      </div>
      <div role="search" aria-label="Search the rooms">
        <label className="block">
          <span className="sr-only">Search the messages in your rooms</span>
          <SearchInput value={typed} onChange={setTyped} placeholder="Search messages" />
        </label>
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto">
        {words ? <RoomSearchResults words={words} onOpen={props.onOpen} /> : <RoomListBody {...props} />}
      </div>
    </aside>
  )
}
