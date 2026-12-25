'use client'

import { useEffect, useRef } from 'react'
import { useQueryClient, type QueryKey } from '@tanstack/react-query'
import type { ChatStatus } from '@/lib/chat/chat-status'

import { AGENTS_KEY } from './agent-roster'

/**
 * PRD-260 P260-FX-10 (M44) — a turn changes the chat history: a new chat joins
 * it, an old one moves to the top with a new title or last line. When the chat's
 * status leaves streaming (the reply finished, was stopped or failed), every
 * history list (Conversations, Recent) is asked again, rather than waiting out
 * the root QueryClient's staleTime.
 */

/** Every chat-history query's key starts with this, so one invalidation refreshes them all. */
export const CHAT_HISTORY_QUERY_PREFIX = ['chat-history'] as const

const STREAMING: ChatStatus = 'streaming'

/** Asks every query under `queryKey` again when the chat's status leaves streaming. */
function useAskAgainOnTurnEnd(status: ChatStatus, queryKey: QueryKey): void {
  const queryClient = useQueryClient()
  const previous = useRef(status)
  useEffect(() => {
    const turnEnded = previous.current === STREAMING && status !== STREAMING
    previous.current = status
    if (turnEnded) void queryClient.invalidateQueries({ queryKey })
  }, [status, queryClient, queryKey])
}

export function useRefreshHistoryOnTurnEnd(status: ChatStatus): void {
  useAskAgainOnTurnEnd(status, CHAT_HISTORY_QUERY_PREFIX)
}

/** Auto's floating panel lies over the agent pages, and a turn in it may have changed the agent that is on screen. */
export function useRefreshAgentsOnTurnEnd(status: ChatStatus): void {
  useAskAgainOnTurnEnd(status, AGENTS_KEY)
}
