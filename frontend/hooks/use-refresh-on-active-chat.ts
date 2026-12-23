'use client'

import { useEffect, useRef } from 'react'
import { useQueryClient } from '@tanstack/react-query'

/**
 * Asks a chat list again when the chat on screen changes, so a new chat joins the list once it has an id
 * (P260-FX-10). Not when the list first shows: that load is under way. `queryKey` is a constant.
 */
export function useRefreshOnActiveChat(activeChatId: string | null, queryKey: readonly unknown[]): void {
  const queryClient = useQueryClient()
  const shown = useRef(activeChatId)
  useEffect(() => {
    if (shown.current === activeChatId) return
    shown.current = activeChatId
    void queryClient.invalidateQueries({ queryKey })
  }, [activeChatId, queryClient, queryKey])
}
