'use client'

/**
 * PRD-289 Wave 1 (US-108) — search over the person's rooms (`GET /api/rooms/search?q=`): each message found, with its
 * room, who wrote it and when. Picking one opens its room.
 */
import { Search } from 'lucide-react'
import { EmptyState, ErrorState, LoadingState } from '@/components/shared'
import { useRoomSearch } from '@/hooks/use-rooms'
import { formatRelative } from '@/lib/format-relative'
import { FORMER_MEMBER } from '@/lib/rooms/constants'
import { roomErrorMessage } from '@/lib/rooms/errors'
import { stripMarkdown } from '@/lib/strip-markdown'

export const SEARCH_FAILED = 'The search could not be run.'

export interface RoomSearchResultsProps {
  readonly words: string
  readonly onOpen: (roomId: string) => void
}

export function RoomSearchResults({ words, onOpen }: RoomSearchResultsProps) {
  const search = useRoomSearch(words)
  if (search.isInitialLoading) return <LoadingState variant="list" count={3} label="Searching the rooms" />
  if (search.error) {
    return <ErrorState title="Search failed" description={roomErrorMessage(search.error, SEARCH_FAILED)} onRetry={() => void search.refetch()} />
  }
  const found = search.data ?? []
  if (found.length === 0) {
    return <EmptyState icon={Search} title="Nothing found" description={`No message in your rooms holds “${words.trim()}”.`} />
  }
  return (
    <ul className="space-y-1" aria-label="Search results">
      {found.map((hit) => (
        <li key={hit.messageId}>
          <button
            type="button"
            onClick={() => onOpen(hit.roomId)}
            className="w-full rounded-lg px-2 py-2 text-left hover:bg-muted"
          >
            <span className="flex items-center gap-2 text-xs text-muted-foreground">
              <span className="truncate font-medium text-foreground">{hit.roomTitle}</span>
              {hit.createdAt && <span className="ml-auto shrink-0">{formatRelative(hit.createdAt)}</span>}
            </span>
            <span className="line-clamp-2 text-sm">{`${hit.author?.name ?? FORMER_MEMBER}: ${stripMarkdown(hit.text)}`}</span>
          </button>
        </li>
      ))}
    </ul>
  )
}
