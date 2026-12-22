'use client'

import { useState } from 'react'
import { useDebouncedValue } from '@/components/workspace/gallery-view/use-debounced-value'
import { type ThreadList, useThreadList } from '@/hooks/use-thread-list'

/** How long the person has stopped typing before the backend is asked. */
export const THREAD_SEARCH_DELAY_MS = 300
/** The most words the backend takes (consumers/chatbot/chat_history.py HISTORY_WORDS_MAX_CHARS). */
export const THREAD_SEARCH_MAX = 200

export interface ThreadSearch {
  readonly typed: string
  readonly setTyped: (typed: string) => void
  /** The list is what the words found, not every chat. */
  readonly searching: boolean
  readonly list: ThreadList
  /** What a screen reader hears once a search has answered; empty while there is nothing to say. */
  readonly found: string
}

function foundWords(list: ThreadList): string {
  if (list.status !== 'ready') return ''
  if (list.hasMore) return `More than ${list.chats.length} chats found`
  return list.chats.length === 1 ? '1 chat found' : `${list.chats.length} chats found`
}

/** PRD-315 5.1: the search box over the chats, and the list it asks for. One in Studio, the same one in Classic. */
export function useThreadSearch(activeChatId: string | null): ThreadSearch {
  const [typed, setTyped] = useState('')
  const words = useDebouncedValue(typed, THREAD_SEARCH_DELAY_MS).trim()
  const list = useThreadList(words, activeChatId)
  const searching = words !== ''
  return {
    typed,
    setTyped: (next) => setTyped(next.slice(0, THREAD_SEARCH_MAX)),
    searching,
    list,
    found: searching ? foundWords(list) : '',
  }
}
