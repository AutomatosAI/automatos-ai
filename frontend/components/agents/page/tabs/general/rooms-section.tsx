'use client'

/**
 * PRD-291 §4.3 "Rooms" (PRD-289) — the rooms this agent is a member of, read-only, each a link to the room.
 * Read with `GET /api/rooms?agent_id=` (`listAgentRooms`), which answers only from the rooms the reader is a
 * member of. The tab draws this section only where rooms are switched on. A failed read says so and leaves
 * the rest of the tab alone.
 */
import { useEffect } from 'react'
import Link from 'next/link'
import { MessagesSquare } from 'lucide-react'
import { useQuery } from '@tanstack/react-query'

import { listAgentRooms } from '@/lib/rooms/api'
import { roomHref } from '@/lib/rooms/links'
import type { RoomSummary } from '@/lib/rooms/types'
import { READABLE_CLASS } from '@/components/shared/page/columns'
import { SECTION_HEADING } from '@/components/shared/page/page-parts'
import * as copy from './general-copy'

/** The read's own key, under the rooms' `['rooms']` so a rooms-wide refresh reaches it. */
export function agentRoomsQueryKey(agentId: number) {
  return ['rooms', 'agent', agentId] as const
}

function useAgentRooms(agentId: number, active: boolean) {
  const query = useQuery({
    queryKey: agentRoomsQueryKey(agentId),
    queryFn: () => listAgentRooms(agentId),
    enabled: active,
    retry: false,
  })
  useEffect(() => {
    if (query.error) console.error('Reading the agent’s rooms failed:', query.error)
  }, [query.error])
  return query
}

function RoomRow({ room }: { room: RoomSummary }) {
  return (
    <li>
      <Link
        href={roomHref(room.id)}
        className="flex items-center gap-3 rounded-md border border-border px-3.5 py-2.5 text-sm text-foreground hover:bg-secondary"
      >
        <MessagesSquare className="h-4 w-4 shrink-0 text-muted-foreground" aria-hidden="true" />
        <span className="min-w-0 flex-1 truncate">{room.title}</span>
        <span className="shrink-0 text-xs text-muted-foreground">{copy.roomMembersLine(room.memberCount)}</span>
      </Link>
    </li>
  )
}

function RoomsBody({ rooms, loading, failed }: { rooms: readonly RoomSummary[] | undefined; loading: boolean; failed: boolean }) {
  if (failed) return <p className="text-sm text-muted-foreground" role="status">{copy.ROOMS_FAILED}</p>
  if (loading || !rooms) return <p className="text-sm text-muted-foreground" aria-busy="true">{copy.ROOMS_LOADING}</p>
  if (rooms.length === 0) return <p className="text-sm text-muted-foreground">{copy.ROOMS_EMPTY}</p>
  return (
    <ul className="flex flex-col gap-2" data-testid="agent-rooms-list">
      {rooms.map((room) => <RoomRow key={room.id} room={room} />)}
    </ul>
  )
}

export interface RoomsSectionProps {
  readonly agentId: number
  /** True while the tab is open; the first read waits for it. */
  readonly active: boolean
}

export function RoomsSection({ agentId, active }: RoomsSectionProps) {
  const { data, isLoading, isError } = useAgentRooms(agentId, active)
  return (
    <section className="flex flex-col gap-3" aria-labelledby="agent-general-rooms" data-testid="agent-rooms">
      <h2 id="agent-general-rooms" className={SECTION_HEADING}>{copy.ROOMS_HEADING}</h2>
      <p className={`text-xs text-muted-foreground ${READABLE_CLASS}`}>{copy.ROOMS_HELP}</p>
      <RoomsBody rooms={data} loading={isLoading} failed={isError} />
    </section>
  )
}
