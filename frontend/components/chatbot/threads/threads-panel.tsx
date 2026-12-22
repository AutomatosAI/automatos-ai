'use client'

/**
 * Studio's threads panel: a new chat, a search, the open chats, then every chat a page at a time (PRD-315 5.1).
 * A search looks through all of them on the backend and shows only what it found. The shell puts this one panel
 * in its left column on a desktop and in a sheet below 1024 px.
 */
import type { RefObject } from 'react'
import { Plus } from 'lucide-react'
import { ListEnd } from '@/components/shared/list-end'
import { SearchInput } from '@/components/shared/search-input'
import type { ThreadList } from '@/hooks/use-thread-list'
import { cn } from '@/lib/utils'
import type { Chat } from '@/types'
import { INSET_FOCUS_RING, ThreadRow } from './thread-row'
import { threadTime } from './thread-time'
import type { OpenThread } from './use-open-thread'
import type { ThreadActions } from './use-thread-actions'
import { useThreadSearch } from './use-thread-search'

const SEARCH_BOX = cn(
  '[&_input]:h-8 [&_input]:text-[12.5px]',
  '[@media(pointer:coarse)]:[&_input]:!h-11 [@media(pointer:coarse)]:[&_input]:!text-base',
)
const TOUCH_BUTTONS = '[@media(pointer:coarse)]:[&_button]:min-h-[44px]'

export interface ThreadsPanelProps {
  /** In the sheet: room for the sheet's own close button. */
  readonly compact: boolean
  readonly selectedChatId: string
  readonly openChatIds: readonly string[]
  readonly unreadChatIds: readonly string[]
  readonly titles: Readonly<Record<string, string>>
  readonly opener: OpenThread
  readonly actions: ThreadActions
  readonly onNew: () => void
  readonly onCloseTab?: (chatId: string) => void
  /** The list below the search: it takes the keyboard when the row that had it is gone. */
  readonly listRef: RefObject<HTMLDivElement>
}

type OpenThreadsProps = Omit<ThreadsPanelProps, 'compact' | 'onNew' | 'listRef'> & { readonly chats: readonly Chat[] }

function OpenThreads({ selectedChatId, openChatIds, unreadChatIds, titles, opener, actions, onCloseTab, chats }: OpenThreadsProps) {
  return (
    <div className="sh-chat-thread-list open" role="group" aria-label="Open conversations">
      <div className="sh-chat-thread-empty" style={{ paddingBottom: 2 }}>Open</div>
      {openChatIds.map((id) => {
        const known = chats.find((chat) => chat.id === id)
        const unread = unreadChatIds.includes(id)
        return (
          <ThreadRow
            key={id}
            thread={{ id, title: actions.renamed[id] ?? known?.title ?? titles[id] ?? 'Conversation' }}
            active={id === selectedChatId}
            opening={id === opener.openingId}
            unread={unread}
            mark={unread ? 'new' : undefined}
            onOpen={() => void opener.open(id, known)}
            ask={actions.ask}
            onClose={onCloseTab && (() => onCloseTab(id))}
          />
        )
      })}
    </div>
  )
}

/** A read that failed says so and offers it again. */
function ReadFailed({ onRetry }: { readonly onRetry: () => void }) {
  return (
    <div className="sh-chat-thread-empty flex flex-col items-start gap-2" role="alert">
      <span>Couldn&apos;t load conversations</span>
      <button type="button" className="sh-chat-act" onClick={onRetry}>Retry</button>
    </div>
  )
}

interface ThreadRowsProps extends Pick<ThreadsPanelProps, 'selectedChatId' | 'opener' | 'actions'> {
  readonly list: ThreadList
  readonly searching: boolean
}

function ThreadRows({ list, searching, selectedChatId, opener, actions }: ThreadRowsProps) {
  if (list.status === 'loading') return <div className="sh-chat-thread-empty">Loading…</div>
  if (list.status === 'failed') return <ReadFailed onRetry={list.retry} />
  return (
    <>
      {list.chats.length === 0 && (
        <div className="sh-chat-thread-empty">{searching ? 'No chats found' : 'No conversations yet'}</div>
      )}
      {list.chats.map((chat) => (
        <ThreadRow
          key={chat.id}
          thread={chat}
          active={chat.id === selectedChatId}
          opening={chat.id === opener.openingId}
          mark={chat.kind === 'auto' ? 'Auto' : undefined} // PRD-205 S7: the thread where Auto speaks unprompted
          when={threadTime(chat.createdAt)}
          onOpen={() => void opener.open(chat.id, chat)}
          ask={actions.ask}
        />
      ))}
      {list.stale && <ReadFailed onRetry={list.retry} />}
      <ListEnd shown={list.chats.length} hasMore={list.hasMore} busy={list.loadingMore} onMore={list.showMore} />
    </>
  )
}

export function ThreadsPanel({ compact, onNew, listRef, ...shared }: ThreadsPanelProps) {
  const { typed, setTyped, searching, list, found } = useThreadSearch(shared.selectedChatId)
  const showOpen = !searching && shared.openChatIds.length > 0
  return (
    <>
      <div className={compact ? 'sh-chat-threads-head !pr-11' : 'sh-chat-threads-head'}>
        <span className="sh-chat-eyebrow-mono">Threads</span>
        <button type="button" className="sh-chat-act" onClick={onNew}>
          <Plus style={{ width: 11, height: 11 }} />
          <span>New</span>
        </button>
      </div>
      <div className="shrink-0 px-1.5 pb-2">
        <SearchInput value={typed} onChange={setTyped} placeholder="Search chats" ariaLabel="Search chats" className={SEARCH_BOX} />
        <p role="status" className="sr-only">{found}</p>
      </div>
      {showOpen && <OpenThreads {...shared} chats={list.chats} />}
      {showOpen && <div className="sh-chat-thread-empty" style={{ paddingTop: 8, paddingBottom: 2 }}>Recent</div>}
      <div
        ref={listRef}
        tabIndex={-1}
        role="group"
        aria-label={searching ? 'Chats found' : 'Recent conversations'}
        className={cn('sh-chat-thread-list', TOUCH_BUTTONS, INSET_FOCUS_RING)}
      >
        <ThreadRows list={list} searching={searching} selectedChatId={shared.selectedChatId} opener={shared.opener} actions={shared.actions} />
      </div>
    </>
  )
}
