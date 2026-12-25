'use client'

/**
 * The bar above the conversation in Auto's floating panel: which chat is open, the list of open chats (the same tabs
 * as the chat page), a new chat, and the way to the chat page.
 */
import { useCallback, useEffect, useState, type KeyboardEvent } from 'react'
import { ArrowUpRight, ChevronDown, Plus, X } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { getChatHistory } from '@/lib/chat/api'
import { sessionTabs, threadTimeAgo } from '@/lib/chat/chat-session'
import { useChatSessionStore } from '@/stores/chat-session-store'
import type { Chat } from '@/types'

/** Recent rows fetched for row metadata (kind badge, time, preview). */
const WIDGET_HISTORY_ROWS = 10
const ICON_BUTTON = 'h-6 w-6 p-0 shrink-0 text-muted-foreground hover:text-foreground'

/** The recent chats, for what a row says beside its title; read again for a new chat that just got its id, to name it. */
function useThreadRows(hydrated: boolean, shownChatId: string | null) {
  const shownIsUntitled = useChatSessionStore((s) => shownChatId !== null && !s.session.titles[shownChatId])
  const setTitles = useChatSessionStore((s) => s.setTitles)
  const [rows, setRows] = useState<Chat[]>([])

  const refresh = useCallback(async () => {
    try {
      const recent = await getChatHistory(WIDGET_HISTORY_ROWS)
      setRows(recent)
      setTitles(Object.fromEntries(recent.map((row) => [row.id, row.title])))
    } catch (error) {
      // A row without its time and preview still opens its chat.
      console.warn('The recent chats could not be read:', error)
    }
  }, [setTitles])

  useEffect(() => {
    if (hydrated) void refresh()
  }, [hydrated, refresh])
  useEffect(() => {
    if (shownIsUntitled) void refresh()
  }, [shownIsUntitled, shownChatId, refresh])

  return { rowById: new Map(rows.map((row) => [row.id, row])), refresh }
}

interface ThreadRowProps {
  readonly title: string
  readonly row: Chat | undefined
  readonly active: boolean
  readonly unread: boolean
  readonly onOpen: () => void
  readonly onCloseTab: () => void
}

function ThreadRow({ title, row, active, unread, onOpen, onCloseTab }: ThreadRowProps) {
  const openWithKey = (e: KeyboardEvent) => {
    if (e.key !== 'Enter' && e.key !== ' ') return
    e.preventDefault()
    onOpen()
  }
  return (
    <div
      role="button"
      tabIndex={0}
      onClick={onOpen}
      onKeyDown={openWithKey}
      className={`group flex w-full cursor-pointer flex-col gap-0.5 px-3 py-2 text-left transition-colors hover:bg-secondary/40 ${
        active ? 'bg-secondary/30' : ''
      }`}
    >
      <div className="flex items-center gap-1.5">
        {unread && <span className="w-1.5 h-1.5 rounded-full bg-primary shrink-0" aria-label="Unread" />}
        <span className="min-w-0 flex-1 truncate text-xs font-medium text-foreground">{title}</span>
        {/* PRD-205 S7: mark the thread where Auto speaks unprompted */}
        {row?.kind === 'auto' && (
          <span className="shrink-0 rounded-full border border-warning/20 bg-warning/10 px-1.5 text-[9px] leading-4 text-warning">
            Auto
          </span>
        )}
        {row && <span className="shrink-0 text-[10px] text-muted-foreground">{threadTimeAgo(row.updatedAt)}</span>}
        {/* Closes the tab everywhere: the conversation itself stays in history. */}
        <button
          onClick={(e) => {
            e.stopPropagation()
            onCloseTab()
          }}
          className="shrink-0 text-muted-foreground opacity-0 transition-opacity hover:text-foreground group-hover:opacity-100"
          title="Close chat"
          aria-label={`Close chat ${title}`}
        >
          <X className="w-3 h-3" />
        </button>
      </div>
      {row?.lastMessagePreview && (
        <p className="truncate text-[11px] text-muted-foreground">{row.lastMessagePreview}</p>
      )}
    </div>
  )
}

interface ThreadListProps {
  readonly rowById: ReadonlyMap<string, Chat>
  readonly onDismiss: () => void
  readonly onNewChat: () => void
  readonly onOpenFullChat: () => void
}

function ThreadList({ rowById, onDismiss, onNewChat, onOpenFullChat }: ThreadListProps) {
  const session = useChatSessionStore((s) => s.session)
  const openChat = useChatSessionStore((s) => s.openChat)
  const closeTab = useChatSessionStore((s) => s.closeTab)
  const openTabs = sessionTabs(session).filter((tab) => !tab.isDraft).map((tab) => tab.id as string)

  return (
    <>
      {/* Click-outside catcher */}
      <button
        type="button"
        tabIndex={-1}
        aria-label="Close the list of chats"
        className="fixed inset-0 z-10 cursor-default"
        onClick={onDismiss}
      />
      <div className="absolute left-2 right-2 top-7 z-20 overflow-hidden rounded-xl border border-border/60 bg-background/95 backdrop-blur-xl shadow-xl">
        <button
          onClick={onNewChat}
          className="flex w-full items-center gap-2 px-3 py-2 text-xs text-foreground hover:bg-secondary/40 transition-colors"
        >
          <Plus className="w-3 h-3" />
          New chat
        </button>
        {openTabs.length > 0 && <div className="h-px bg-border/50" />}
        <div className="max-h-56 overflow-y-auto">
          {openTabs.map((chatId) => (
            <ThreadRow
              key={chatId}
              title={session.titles[chatId] ?? rowById.get(chatId)?.title ?? 'Chat'}
              row={rowById.get(chatId)}
              active={chatId === session.activeChatId}
              unread={session.unreadChatIds.includes(chatId)}
              onOpen={() => {
                onDismiss()
                openChat(chatId)
              }}
              onCloseTab={() => closeTab(chatId)}
            />
          ))}
        </div>
        <div className="h-px bg-border/50" />
        <button
          onClick={onOpenFullChat}
          className="flex w-full items-center gap-2 px-3 py-2 text-xs text-muted-foreground hover:bg-secondary/40 hover:text-foreground transition-colors"
        >
          <ArrowUpRight className="w-3 h-3" />
          Open in full chat
        </button>
      </div>
    </>
  )
}

interface WidgetThreadSwitcherProps {
  readonly hydrated: boolean
  /** The chat under the bar; null for a new chat without an id yet, and while one is read. */
  readonly shownChatId: string | null
  readonly onNewChat: () => void
  readonly onOpenFullChat: () => void
}

export function WidgetThreadSwitcher({ hydrated, shownChatId, onNewChat, onOpenFullChat }: WidgetThreadSwitcherProps) {
  const session = useChatSessionStore((s) => s.session)
  const [listOpen, setListOpen] = useState(false)
  const { rowById, refresh } = useThreadRows(hydrated, shownChatId)
  const { activeChatId } = session
  const activeTitle = activeChatId ? session.titles[activeChatId] ?? 'Chat' : 'New chat'

  const toggleList = () => {
    if (!listOpen) void refresh()
    setListOpen(!listOpen)
  }
  const startNewChat = () => {
    setListOpen(false)
    onNewChat()
  }

  return (
    <div className="relative px-3 pb-1.5">
      <div className="flex items-center gap-1">
        <button
          onClick={toggleList}
          className="flex min-w-0 flex-1 items-center gap-1 text-xs text-muted-foreground hover:text-foreground transition-colors"
          title="Chats"
        >
          <ChevronDown className={`w-3 h-3 shrink-0 transition-transform ${listOpen ? 'rotate-180' : ''}`} />
          <span className="truncate">{activeTitle}</span>
          {session.unreadChatIds.length > 0 && (
            <span className="w-1.5 h-1.5 rounded-full bg-primary shrink-0" aria-label="Unread messages" />
          )}
        </button>
        <Button variant="ghost" size="sm" onClick={startNewChat} className={ICON_BUTTON} title="New chat" aria-label="New chat">
          <Plus className="w-3.5 h-3.5" aria-hidden="true" />
        </Button>
        <Button
          variant="ghost"
          size="sm"
          onClick={onOpenFullChat}
          className={ICON_BUTTON}
          title="Open in full chat" aria-label="Open in full chat"
        >
          <ArrowUpRight className="w-3.5 h-3.5" aria-hidden="true" />
        </Button>
      </div>
      {listOpen && (
        <ThreadList
          rowById={rowById}
          onDismiss={() => setListOpen(false)}
          onNewChat={startNewChat}
          onOpenFullChat={onOpenFullChat}
        />
      )}
    </div>
  )
}
