'use client'

import { MessageSquare } from 'lucide-react'
import { FOCUS_RING, TOUCH_TARGET } from '@/components/shared/fold/chips'
import { Badge } from '@/components/ui/badge'
import { cn, truncate } from '@/lib/utils'
import type { Chat } from '@/types'
import { ThreadMenu } from './threads/thread-menu'
import type { ThreadActions } from './threads/use-thread-actions'

/** The longest title the row shows; the whole one is its tooltip. */
const TITLE_SHOWN = 30

export interface SidebarHistoryItemProps {
  readonly chat: Chat
  readonly isActive?: boolean
  /** Its messages are being read. */
  readonly opening?: boolean
  readonly onOpen: () => void
  /** PRD-315 5.1: Rename and Delete, in the row's menu. */
  readonly ask: ThreadActions['ask']
}

export function SidebarHistoryItem({ chat, isActive = false, opening = false, onOpen, ask }: SidebarHistoryItemProps) {
  return (
    <div
      className={cn(
        'group flex w-full items-center rounded-lg pr-1 transition-all',
        isActive
          ? 'bg-primary/10 border border-primary/30 text-foreground'
          : 'text-muted-foreground hover:bg-primary/5 hover:border hover:border-primary/20 hover:text-foreground',
      )}
    >
      <button
        type="button"
        onClick={onOpen}
        aria-current={isActive || undefined}
        aria-busy={opening || undefined}
        title={chat.title}
        className={cn('flex min-w-0 flex-1 items-center space-x-3 rounded-lg px-3 py-2 text-left', FOCUS_RING, TOUCH_TARGET)}
      >
        <MessageSquare aria-hidden className="w-4 h-4 flex-shrink-0" />
        <span className="flex-1 text-sm truncate">{truncate(chat.title, TITLE_SHOWN)}</span>
        {/* PRD-205 S7: subtle marker for the thread where Auto speaks unprompted */}
        {chat.kind === 'auto' && (
          <Badge variant="outline" className="shrink-0 px-1.5 py-0 text-[10px] bg-warning/10 border-warning/20 text-warning">
            Auto
          </Badge>
        )}
      </button>
      <ThreadMenu
        thread={chat}
        ask={ask}
        className="opacity-0 group-focus-within:opacity-100 group-hover:opacity-100 data-[state=open]:opacity-100 [@media(pointer:coarse)]:opacity-100"
      />
    </div>
  )
}
