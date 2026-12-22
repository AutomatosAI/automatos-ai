'use client'

import { useCallback, useMemo } from 'react'
import { type InfiniteData, type QueryClient, useInfiniteQuery } from '@tanstack/react-query'
import { useChatScope } from '@/hooks/use-chat-session'
import { CHAT_HISTORY_QUERY_PREFIX } from '@/hooks/use-refresh-history-on-turn-end'
import { useRefreshOnActiveChat } from '@/hooks/use-refresh-on-active-chat'
import { getChatHistory } from '@/lib/chat/api'
import { withoutRepeats } from '@/lib/without-repeats'
import type { Chat } from '@/types'

/**
 * PRD-315 5.1: the chat page's list of chats, in Studio's threads panel and Classic's sidebar. It is read a page
 * at a time (getChatHistory's cursor), most recent activity first, or only the chats holding the words searched
 * for: the backend looks through every chat, however old. The cache is the account's own (useChatScope). The list
 * is asked again each time it opens, when the chat on screen changes, and after a rename or a delete.
 */

/** How many chats one read brings. One more is asked for, which says whether there are others. */
export const THREADS_PER_PAGE = 20
export const THREAD_LIST_QUERY_KEY = [...CHAT_HISTORY_QUERY_PREFIX, 'threads'] as const

const NO_CHATS: readonly Chat[] = []

export interface ThreadPage {
  readonly chats: readonly Chat[]
  /** The chat the next page starts after; null when this page is the last. */
  readonly next: string | null
}

export interface ThreadList {
  readonly status: 'loading' | 'failed' | 'ready'
  readonly chats: readonly Chat[]
  readonly hasMore: boolean
  readonly loadingMore: boolean
  /** A later read failed: the chats are those read before it. */
  readonly stale: boolean
  readonly showMore: () => void
  readonly retry: () => void
}

async function readPage(words: string, after: string | undefined): Promise<ThreadPage> {
  try {
    const rows = await getChatHistory(THREADS_PER_PAGE + 1, after, words || undefined)
    const chats = rows.slice(0, THREADS_PER_PAGE)
    return { chats, next: rows.length > THREADS_PER_PAGE ? chats[chats.length - 1].id : null }
  } catch (error) {
    console.error('[threads] the list of chats could not be read:', error)
    throw error
  }
}

export function useThreadList(words: string, activeChatId: string | null): ThreadList {
  const scope = useChatScope()
  useRefreshOnActiveChat(activeChatId, THREAD_LIST_QUERY_KEY)
  const query = useInfiniteQuery({
    queryKey: [...THREAD_LIST_QUERY_KEY, scope, words],
    queryFn: ({ pageParam }: { pageParam?: string }) => readPage(words, pageParam),
    getNextPageParam: (last: ThreadPage) => last.next ?? undefined,
    enabled: scope !== null,
    refetchOnMount: 'always',
  })
  const { data, refetch, fetchNextPage } = query
  const chats = useMemo(() => (data ? withoutRepeats(data.pages.flatMap((page) => page.chats)) : NO_CHATS), [data])
  const showMore = useCallback(() => void fetchNextPage(), [fetchNextPage])
  const retry = useCallback(() => void refetch(), [refetch])
  const failed = query.isError && !query.isFetching // Retry shows the loading line, not the old failure
  return {
    status: data ? 'ready' : failed ? 'failed' : 'loading',
    chats,
    hasMore: query.hasNextPage ?? false,
    loadingMore: query.isFetchingNextPage,
    stale: data !== undefined && failed,
    showMore,
    retry,
  }
}

/** Every loaded list with its chats passed through `change`; then all the chat lists are asked again. */
function changeLists(client: QueryClient, change: (chats: readonly Chat[]) => readonly Chat[]): void {
  client.setQueriesData<InfiniteData<ThreadPage>>({ queryKey: THREAD_LIST_QUERY_KEY }, (data) =>
    data && { ...data, pages: data.pages.map((page) => ({ ...page, chats: change(page.chats) })) },
  )
  void client.invalidateQueries({ queryKey: CHAT_HISTORY_QUERY_PREFIX })
}

/** Shows a renamed chat under its new title in every list, at once. */
export function renameInThreadLists(client: QueryClient, chatId: string, title: string): void {
  changeLists(client, (chats) => chats.map((chat) => (chat.id === chatId ? { ...chat, title } : chat)))
}

/** Takes a deleted chat out of every list, at once. */
export function dropFromThreadLists(client: QueryClient, chatId: string): void {
  changeLists(client, (chats) => chats.filter((chat) => chat.id !== chatId))
}
