'use client'

/**
 * The labels of the chat page's open tabs; the chat on screen names its own. The page asks the recent history once when
 * it opens, because a chat in another tab may have been renamed on another device. A tab without a label that is not in
 * there is read by itself.
 */
import { useEffect, useRef } from 'react'

import { getChat, getChatHistory } from '@/lib/chat/api'
import { useChatSessionStore } from '@/stores/chat-session-store'

/** How many recent conversations are asked for their titles. */
const RECENT_ROWS = 20

type Titles = Record<string, string>

/** One chat's title, or none when it cannot be read: its tab keeps the label 'Chat'. */
async function titleOf(id: string): Promise<Titles> {
  const chat = await getChat(id).catch(() => null)
  return chat?.title ? { [id]: chat.title } : {}
}

/** The titles of the recent chats, and of the `unnamed` ones that are not among them. */
async function readTitles(unnamed: readonly string[]): Promise<Titles> {
  const rows = await getChatHistory(RECENT_ROWS).catch(() => [])
  const recent: Titles = Object.fromEntries(rows.map((row) => [row.id, row.title]))
  const others = await Promise.all(unnamed.filter((id) => !recent[id]).map(titleOf))
  return Object.assign({}, recent, ...others)
}

export function useTabTitles(hydrated: boolean): void {
  const sessionKey = useChatSessionStore((s) => s.key)
  const session = useChatSessionStore((s) => s.session)
  const otherTabs = session.openChatIds.filter((id) => id !== session.activeChatId)
  const hasOtherTabs = otherTabs.length > 0
  const unnamedKey = otherTabs.filter((id) => !session.titles[id]).join(',')
  /** The session whose tabs this page has asked the history about. */
  const askedFor = useRef<string | null>(null)

  useEffect(() => {
    if (!hydrated || !hasOtherTabs || (askedFor.current === sessionKey && !unnamedKey)) return
    askedFor.current = sessionKey
    void readTitles(unnamedKey ? unnamedKey.split(',') : []).then((titles) => {
      const store = useChatSessionStore.getState()
      if (store.key === sessionKey) store.setTitles(titles) // the person may have changed workspace meanwhile
    })
  }, [hydrated, sessionKey, hasOtherTabs, unnamedKey])
}
