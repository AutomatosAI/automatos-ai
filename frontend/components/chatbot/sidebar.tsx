'use client'

import { useRef } from 'react'
import { Plus, Search, Settings } from 'lucide-react'
import { ListEnd } from '@/components/shared/list-end'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { ScrollArea } from '@/components/ui/scroll-area'
import { Separator } from '@/components/ui/separator'
import type { ThreadList } from '@/hooks/use-thread-list'
import type { Chat, ChatMessage } from '@/types'
import { SidebarHistoryItem } from './sidebar-history-item'
import { ThreadDialogs } from './threads/thread-dialogs'
import { type OpenThread, useOpenThread } from './threads/use-open-thread'
import { type ThreadActions, useThreadActions } from './threads/use-thread-actions'
import { useThreadSearch } from './threads/use-thread-search'

export interface AppSidebarProps {
  user?: {
    id: string
    name?: string
    email?: string
  }
  onChatSelect?: (chat: Chat, messages: ChatMessage[]) => void
  onNewChat?: () => void
  /** PRD-237: the conversation on screen — highlighted in the list. */
  activeChatId?: string | null
  /** PRD-237: a deleted conversation also leaves the tab strip. */
  onChatClosed?: (chatId: string) => void
}

interface DayGroup {
  readonly label: string
  readonly chats: readonly Chat[]
}

/** The chats under the day they started: today, yesterday, or before that. A day with none has no heading. */
function byDay(chats: readonly Chat[], now: Date): readonly DayGroup[] {
  const today = now.toDateString()
  const yesterday = new Date(now.getFullYear(), now.getMonth(), now.getDate() - 1).toDateString()
  const dayOf = (chat: Chat) => new Date(chat.createdAt).toDateString()
  return [
    { label: 'Today', chats: chats.filter((chat) => dayOf(chat) === today) },
    { label: 'Yesterday', chats: chats.filter((chat) => dayOf(chat) === yesterday) },
    { label: 'Older', chats: chats.filter((chat) => dayOf(chat) !== today && dayOf(chat) !== yesterday) },
  ].filter((group) => group.chats.length > 0)
}

interface HistoryRowsProps {
  readonly list: ThreadList
  readonly searching: boolean
  readonly activeChatId: string | null
  readonly opener: OpenThread
  readonly actions: ThreadActions
}

/** A read that failed says so and offers it again: it used to say there was no history. */
function ReadFailed({ onRetry }: { readonly onRetry: () => void }) {
  return (
    <div role="alert" className="flex flex-col items-center gap-2 py-4 text-sm text-muted-foreground">
      <span>Couldn&apos;t load your chats</span>
      <Button type="button" variant="outline" size="sm" onClick={onRetry}>Retry</Button>
    </div>
  )
}

function HistoryRows({ list, searching, activeChatId, opener, actions }: HistoryRowsProps) {
  if (list.status === 'loading') {
    return (
      <div className="flex items-center justify-center py-8" role="status" aria-label="Loading chats">
        <div className="w-6 h-6 border-2 border-primary border-t-transparent rounded-full animate-spin" />
      </div>
    )
  }
  if (list.status === 'failed') return <ReadFailed onRetry={list.retry} />
  return (
    <>
      {list.chats.length === 0 && (
        <div className="text-center py-8 text-muted-foreground text-sm">
          {searching ? 'No chats found' : 'No chat history'}
        </div>
      )}
      {byDay(list.chats, new Date()).map((group) => (
        <div key={group.label}>
          <div className="px-3 py-2 text-xs font-semibold text-muted-foreground uppercase tracking-wider">
            {group.label}
          </div>
          <div className="space-y-1">
            {group.chats.map((chat) => (
              <SidebarHistoryItem
                key={chat.id}
                chat={chat}
                isActive={chat.id === activeChatId}
                opening={chat.id === opener.openingId}
                onOpen={() => void opener.open(chat.id, chat)}
                ask={actions.ask}
              />
            ))}
          </div>
        </div>
      ))}
      {list.stale && <ReadFailed onRetry={list.retry} />}
      <ListEnd shown={list.chats.length} hasMore={list.hasMore} busy={list.loadingMore} onMore={list.showMore} />
    </>
  )
}

/** Classic's chat history. PRD-315 5.1: the same list, search, Show more, Rename and Delete as Studio's threads panel. */
export function AppSidebar({ user, onChatSelect, onNewChat, activeChatId = null, onChatClosed }: AppSidebarProps) {
  const listRef = useRef<HTMLDivElement>(null)
  const { typed, setTyped, searching, list, found } = useThreadSearch(activeChatId)
  const opener = useOpenThread({ onSelectChat: onChatSelect })

  // A deleted chat leaves the tabs too. When it was the one on screen, a new chat takes its place first.
  const handleDeleted = (chatId: string) => {
    if (chatId === activeChatId) onNewChat?.()
    onChatClosed?.(chatId)
  }
  const actions = useThreadActions({ onDeleted: handleDeleted, fallback: listRef })

  return (
    <div className="flex flex-col h-full w-full bg-transparent">
      {/* Header */}
      <div className="p-4 space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-semibold text-foreground/80 uppercase tracking-wider">Chats</h2>
        </div>

        <Button
          onClick={() => onNewChat?.()}
          className="w-full rounded-2xl shadow-[0_0_18px_hsla(var(--primary)/0.25)]"
        >
          <Plus className="w-4 h-4 mr-2" />
          New Chat
        </Button>

        {/* Search */}
        <div className="relative">
          <Search className="pointer-events-none absolute left-3 top-1/2 z-10 transform -translate-y-1/2 w-4 h-4 text-muted-foreground" />
          <Input
            value={typed}
            onChange={(e) => setTyped(e.target.value)}
            placeholder="Search chats..."
            aria-label="Search chats"
            className="pl-10 rounded-full"
          />
          <p role="status" className="sr-only">{found}</p>
        </div>
      </div>

      <Separator className="bg-border/50" />

      {/* Chat History. The scroll area's inner box is a table, which grows past the panel with a long title and takes
          the row's menu with it: here it is a block, as wide as the panel. */}
      <ScrollArea className="flex-1 px-2 [&_[data-radix-scroll-area-viewport]>div]:!block">
        <div
          ref={listRef}
          tabIndex={-1}
          role="group"
          aria-label={searching ? 'Chats found' : 'Your chats'}
          className="space-y-4 py-4 outline-none [@media(pointer:coarse)]:[&_button]:min-h-[44px]"
        >
          <HistoryRows list={list} searching={searching} activeChatId={activeChatId} opener={opener} actions={actions} />
        </div>
      </ScrollArea>

      <Separator className="bg-border/50" />

      {/* User Section */}
      {user && (
        <div className="p-4">
          <div className="flex items-center space-x-3 p-2 rounded-2xl bg-secondary/30 border border-border/40">
            <div className="w-8 h-8 rounded-full gradient-accent flex items-center justify-center">
              <span className="text-sm font-semibold text-primary-foreground">
                {user.name?.[0] || user.email?.[0] || 'U'}
              </span>
            </div>
            <div className="flex-1 min-w-0">
              <div className="text-sm font-medium text-foreground truncate">
                {user.name || user.email || 'User'}
              </div>
            </div>
            <Button aria-label="User settings" variant="ghost" size="sm" className="text-muted-foreground hover:text-foreground p-1">
              <Settings className="w-4 h-4" aria-hidden="true" />
            </Button>
          </div>
        </div>
      )}
      <ThreadDialogs actions={actions} />
    </div>
  )
}
