'use client'

import { useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useChatScope } from '@/hooks/use-chat-session'
import { CHAT_HISTORY_QUERY_PREFIX } from '@/hooks/use-refresh-history-on-turn-end'
import { useRefreshOnActiveChat } from '@/hooks/use-refresh-on-active-chat'
import { getChatHistory } from '@/lib/chat/api'
import { useChatSessionStore } from '@/stores/chat-session-store'
import type { Chat } from '@/types'

/**
 * PRD-260 T-004 — the latest conversations for Play's sidebar (its Recent list),
 * from getChatHistory (lib/chat/api.ts). One list per account (useChatScope);
 * asked again when the conversation on screen changes, so a new chat joins the
 * list once it has an id, and after every turn (useRefreshHistoryOnTurnEnd):
 * P260-FX-10.
 */

/** The most the Recent list shows. */
export const RECENT_CHATS_LIMIT = 8
export const RECENT_CHATS_QUERY_KEY = [...CHAT_HISTORY_QUERY_PREFIX, 'recent'] as const

const NO_CHATS: readonly Chat[] = []

export function useRecentChats(limit: number = RECENT_CHATS_LIMIT): readonly Chat[] {
  const scope = useChatScope()
  const activeChatId = useChatSessionStore((s) => s.session.activeChatId)
  useRefreshOnActiveChat(activeChatId, RECENT_CHATS_QUERY_KEY)
  const { data } = useQuery({
    queryKey: [...RECENT_CHATS_QUERY_KEY, scope, limit],
    queryFn: () => getChatHistory(limit),
    enabled: scope !== null,
  })
  return useMemo(() => (data ? data.slice(0, limit) : NO_CHATS), [data, limit])
}
