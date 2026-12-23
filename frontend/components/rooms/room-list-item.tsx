'use client'

/**
 * PRD-289 Wave 1 (US-108) — one room in the list: its name, kind, the newest message (who and what), when, and the
 * unread mark the chat tabs use (a small primary dot named "Unread", components/chatbot/chat-tabs.tsx), and a muted
 * mark (PRD-289 Wave 4, D12: a crossed bell named "Muted") when the person muted the room.
 */
import { BellOff, Hash } from 'lucide-react'
import { formatRelative } from '@/lib/format-relative'
import { FORMER_MEMBER } from '@/lib/rooms/constants'
import { roomKindLabel } from '@/lib/rooms/kinds'
import type { RoomSummary } from '@/lib/rooms/types'
import { stripMarkdown } from '@/lib/strip-markdown'
import { cn } from '@/lib/utils'

export const MUTED_MARK = 'Muted'

export interface RoomListItemProps {
  readonly room: RoomSummary
  readonly active: boolean
  readonly unread: boolean
  readonly onOpen: (roomId: string) => void
}

function preview(room: RoomSummary): string {
  const last = room.lastMessage
  if (!last) return 'No messages yet'
  const who = last.author?.name ?? FORMER_MEMBER
  return `${who}: ${stripMarkdown(last.text)}`
}

export function RoomListItem({ room, active, unread, onOpen }: RoomListItemProps) {
  const when = room.lastMessage?.createdAt ?? room.updatedAt
  const unreadCount = active ? 0 : Math.max(0, room.unreadCount ?? 0)
  const hasUnread = !active && (unreadCount > 0 || unread)
  const unreadBadge = unreadCount > 99 ? '99+' : String(unreadCount)
  // PRD-315 2.15: the open room is filled with the accent, so its small print takes the accent's own text colour.
  const quiet = active ? 'text-accent-foreground' : 'text-muted-foreground'
  return (
    <li>
      <button
        type="button"
        onClick={() => onOpen(room.id)}
        aria-current={active ? 'page' : undefined}
        className={cn(
          'flex w-full items-start gap-2 rounded-lg px-2 py-2 text-left transition-colors',
          active ? 'bg-accent text-accent-foreground' : 'hover:bg-muted',
        )}
      >
        <Hash aria-hidden className={cn('mt-0.5 h-4 w-4 shrink-0', quiet)} />
        <span className="min-w-0 flex-1">
          <span className="flex items-center gap-2">
            <span className={cn('truncate text-sm', hasUnread ? 'font-semibold text-foreground' : 'font-medium')}>{room.title}</span>
            {unreadCount > 0 ? (
              <span
                aria-label={`${unreadCount} unread`}
                className="inline-flex h-4 min-w-[16px] shrink-0 items-center justify-center rounded-full bg-primary px-1 text-[10px] font-semibold text-primary-foreground"
              >
                {unreadBadge}
              </span>
            ) : hasUnread ? (
              <span aria-label="Unread" role="img" className="h-1.5 w-1.5 shrink-0 rounded-full bg-primary" />
            ) : null}
            {room.myMuted === true && (
              <BellOff aria-label={MUTED_MARK} role="img" className={cn('h-3.5 w-3.5 shrink-0', quiet)} />
            )}
            {when && <span className={cn('ml-auto shrink-0 text-xs', quiet)}>{formatRelative(when)}</span>}
          </span>
          <span className={cn('block truncate text-xs', quiet)}>
            {`${roomKindLabel(room)} · ${preview(room)}`}
          </span>
        </span>
      </button>
    </li>
  )
}
